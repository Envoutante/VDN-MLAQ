"""在文字环境上运行 MLAQ / C² 的案例流程。

流程与 Sort 的 roco_runner 一致：先想象，再真实执行，最多执行三次；执行达到标注最优步数、决策失败、
临时树超过 40 个节点或执行满三次时结束；有评审的版本在每次执行后评审；有认证的版本在以最优步数结束后写证书。
与 Sort 的差别只有两点：执行用环境的精确规则代替机械臂仿真；证书按目标分表保存（各案例目标可能不同）。
"""
import copy
import json
import shutil
from pathlib import Path

import torch

from benchmarks.endpoint import CaseRequestLimit

MAX_EXECUTIONS = 3
TREE_LIMIT = 40


def single_agent_forbidden(agent, forbidden_actions):
    """单机器人任务的禁用动作说明（原文面向多机器人协商）。"""
    if not forbidden_actions:
        return '[Forbidden Actions]\nNo forbidden actions.\n'
    lines = [line.split(' ACTION ', 1)[1] for action in forbidden_actions for line in action.split('\n') if ' ACTION ' in line]
    return ('[Forbidden Actions]\nThe following actions are forbidden:\n' + ''.join(f'- {line}\n' for line in lines)
            + 'Propose an action that is not in this list. If there is no other available action, output an [ERROR]!!\n')


def goal_aware_known_actions(prompter, state_desp, temp_node=None):
    """多目标任务中"不再提议"的联合动作：临时树里已有的，以及记忆中后继已有通往当前目标路线的。

    原规则（known_joint_actions）把该状态在记忆中的全部动作都禁掉，前提是所有案例同一目标。目标一换，
    旧案例走过的动作可能正是新目标的最优动作，却既不能提议、也不在临时树里。12/17 的 Blocks World 日志中，
    31 次扩展有 7 次当前目标的全部最优动作被禁用。
    """
    from prompting.lang_tree import parse_joint_action, preprocess_state
    known = list((temp_node or prompter.temp_lang_tree.get_node(state_desp)).children)
    memory, goal = prompter.lang_tree, preprocess_state(prompter.env.target_state_desp)
    node = memory.get_node(state_desp)
    if node is not None and memory.get_node(goal) is not None:
        memory.compute_values(target_state=goal)
        known += [child for child in node.children if child['child'].value > 0]
    return list(dict.fromkeys(child['action'] for child in known
                              if parse_joint_action(child['action'], prompter.robot_agent_names) is not None))


def certificates_by_goal():
    """当前算法版本的证书表是否已按目标分表。"""
    import prompting.certified as certified
    return getattr(certified, 'GOAL_KEYED', False)


def certificate_tables(tree):
    """{目标: {状态: 最优剩余步数}}，两种存法统一。"""
    return tree.certified if certificates_by_goal() else tree.certified_by_goal


def adapt_to_many_goals(prompter):
    """各案例目标不同的任务：已知动作的禁用规则改为按目标判断（没有这条规则的版本不受影响）。"""
    if hasattr(prompter, 'known_joint_actions') and not getattr(prompter, 'GOAL_AWARE', False):
        prompter.known_joint_actions = lambda *args: goal_aware_known_actions(prompter, *args)


class TextRunner:
    def __init__(self, env, epoch_id, data_dir, llm_source, ledger, max_steps=20, resume_tree=None):
        from prompting.dialog_model_prompter import DialogModelPrompter
        from prompting.feedback import TextFeedbackManager
        from benchmarks.critic import build_feedback

        self.env, self.ledger, self.max_steps = env, ledger, max_steps
        self.prompter = DialogModelPrompter(
            env=env, parser=None, feedback_manager=TextFeedbackManager(env), epoch_id=epoch_id, data_dir=data_dir,
            max_tokens=3000, robot_name_map=env.robot_name_map, num_replans=5, max_calls_per_round=10,
            use_history=True, use_feedback=True, temperature=1.0, llm_source=llm_source, load=resume_tree is not None)
        if len(env.agent_names) == 1:
            self.prompter.get_forbidden_action_prompt = single_agent_forbidden
        if env.multi_goal:
            adapt_to_many_goals(self.prompter)
        self.reviews = hasattr(self.prompter, 'review_episode')
        if self.reviews:
            self.prompter.trajectory_feedback = build_feedback(env)
        self.certifies = hasattr(self.prompter.lang_tree, 'certified')
        # v6 起证书表本身按目标分表，并随 lang_tree.pth 恢复；更早的版本由这里在案例之间切换
        self.swap_tables = self.certifies and not certificates_by_goal()
        if self.swap_tables:
            saved = torch.load(resume_tree) if resume_tree else None
            self.prompter.lang_tree.certified_by_goal = getattr(saved, 'certified_by_goal', {})

    # ---------- 单个案例 ----------
    def run_case(self, case_id, case_dir):
        prompter, env = self.prompter, self.env
        prompter.set_case_dir(str(case_dir))
        prompter.lang_tree.refine_tree()
        state = env.get_state_prompt(env.reset(case_id))
        goal, optimal = env.target_state_desp, env.optimal_steps
        if self.swap_tables:  # 证书只对同一目标有效
            prompter.lang_tree.certified = prompter.lang_tree.certified_by_goal.setdefault(goal, {})
        prompter.case_reset()
        prompter.state_desp = copy.deepcopy(state)
        prompter.initial_temp_lang_tree(state_desp=state, target_state_desp=goal)
        (Path(case_dir) / 'Task.txt').write_text(f'Original state:\n{state}\nTarget state:\n{goal}\nOptimal steps: {optimal}\n', encoding='utf-8')

        result = dict(optimal_steps=optimal, success_end_step=None, end_step=None, episodes=[])
        try:
            end = self.search_and_execute(case_id, result)
        except CaseRequestLimit:
            end = 'request_limit'

        result.update(end_reason=end, requests=self.ledger.case_requests, tree_nodes=len(prompter.temp_lang_tree.nodes),
                      imagination_failure=prompter.imagination_failure)
        if self.certifies:
            from prompting.certified import certify_solved_route
            added = certify_solved_route(prompter, state, goal, optimal) if end == 'optimal' else 0
            result['certified'] = dict(prompter.cert_counts, added=added, total=sum(map(len, certificate_tables(prompter.lang_tree).values())))
        if self.reviews:
            result['trajectory_feedback'] = prompter.trajectory_feedback.summary()
        prompter.lang_tree.save()
        shutil.copy(prompter.lang_tree.tree_path, Path(case_dir) / 'lang_tree.pth')
        torch.save(prompter.memory, Path(case_dir) / 'memory.pth')
        result['finished'] = True
        (Path(case_dir) / 'case_result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result

    def search_and_execute(self, case_id, result):
        """想象与执行交替进行，返回结束原因。"""
        prompter, env, optimal = self.prompter, self.env, result['optimal_steps']
        self.episode_id = 0
        while True:
            obs = env.reset(case_id)
            prompter.round_reset()
            prompter.imagine_with_ucb(obs=obs, horizon=12, interrupt_flag=False)
            if prompter.imagination_failure >= 3:
                return 'imagination_failed'
            episode, round_log = self.execute(obs)
            steps = len(episode['steps'])
            reached = episode['outcome'] == 'goal_reached'
            result['episodes'].append(dict(outcome=episode['outcome'], steps=steps))
            result['end_step'] = steps if reached else -1
            if reached and result['success_end_step'] is None:
                result['success_end_step'] = steps
            end = ('optimal' if reached and steps <= optimal else 'decision_failed' if episode['outcome'] == 'decision_failed'
                   else 'tree_limit' if len(prompter.temp_lang_tree.nodes) > TREE_LIMIT
                   else 'executions_used' if self.episode_id >= MAX_EXECUTIONS else None)
            # 现版 C² 每次执行后都评审；v6 在案例已经结束、没有下一次执行时不再评审
            if self.reviews and not (end and getattr(prompter, 'SKIP_FINAL_REVIEW', False)):
                prompter.review_episode(episode, round_log)
            if end:
                return end

    def execute(self, obs):
        """在环境中执行一次，返回经过与日志文本。"""
        prompter, env = self.prompter, self.env
        state, goal = env.get_state_prompt(obs), env.target_state_desp
        path_exist = prompter.check_path_exist(state, goal)
        round_dir = Path(prompter.interact_save_dir) / f'round_{self.episode_id}'
        prompter.set_env_round_dir(str(round_dir))
        prompter.log(f'-------------- Start testing case {self.episode_id} --------------', if_test=True)
        log_path = round_dir / 'log.txt'
        log_start = log_path.stat().st_size
        prompter.log(f'Initial state: {state}', if_test=True)
        prompter.log(f'Target state: {goal}', if_test=True)

        steps, outcome = [], 'step_limit'
        while len(steps) < self.max_steps:
            prompter.log(f'------ Step {len(steps) + 1} ------', if_test=True)
            prompter.fill_temp_lang_tree(state, goal)
            try:
                ready, plan, path_exist = prompter.decision_with_model(obs, path_exist=path_exist)
            except UnboundLocalError:
                # MLAQ 原代码在某一步首次尝试就放弃决策时，返回前引用了未赋值的 action 而崩溃。
                # 基线代码保持原样，这里按其本意（决策终止）记为决策失败。
                ready = False
            if not ready:
                outcome = 'decision_failed'
                break
            obs, reward, done, _ = env.step(plan)
            next_state = env.get_state_prompt(obs)
            versions = prompter.trajectory_feedback.versions_for_execution(goal, state, prompter.action) if self.reviews else {}
            steps.append(dict(step=len(steps) + 1, state=state, joint_action=prompter.action, next_state=next_state,
                              reward=reward, done=done, execution='complete', feedback_versions=versions))
            state = next_state
            prompter.log(f'Action: \n{plan}', if_test=True)
            prompter.log(f'State: \n{state}', if_test=True)
            if done:
                outcome = 'goal_reached'
                break
        prompter.log(f'Run finished after {len(steps)} timesteps ({outcome})\n', if_test=True)
        with log_path.open(encoding='utf-8') as file:
            file.seek(log_start)
            round_log = file.read()
        episode = dict(episode=self.episode_id, outcome=outcome, steps=steps)
        (round_dir / 'episode.json').write_text(json.dumps(episode, ensure_ascii=False, indent=1), encoding='utf-8')
        self.episode_id += 1
        return episode, round_log

    # ---------- 整个批次 ----------
    def run(self, batch_dir, maps, limit=None, first=0):
        """依次运行各地图（或步长）的案例，共用同一份记忆；已完成的案例跳过。first：从第几例起（12/18 加，默认 0 与以前相同）。"""
        for run_id, map_name in enumerate(maps):
            self.env.load(map_name)
            for case_id in range(first, min(self.env.case_number, first + (limit or self.env.case_number))):
                case_dir = Path(batch_dir) / f'run_{run_id}' / f'case_{case_id}'
                if finished(case_dir):
                    continue
                set_aside(case_dir)
                self.ledger.start_case(f'{run_id}/{case_id}')
                print(f'============ {map_name} case {case_id} starts ============', flush=True)
                result = self.run_case(case_id, case_dir)
                print(f"============ {map_name} case {case_id} ends: {result['end_reason']} "
                      f"{[e['steps'] if e['outcome'] == 'goal_reached' else e['outcome'] for e in result['episodes']]} "
                      f"optimal {result['optimal_steps']} ============\n", flush=True)


def set_aside(case_dir):
    """中断的案例从头重跑，旧输出改名留档。"""
    if case_dir.exists():
        case_dir.rename(next(path for path in (case_dir.with_name(f'{case_dir.name}.interrupted{k}') for k in range(100)) if not path.exists()))


def finished(case_dir):
    try:
        return json.loads((Path(case_dir) / 'case_result.json').read_text(encoding='utf-8')).get('finished') is True
    except (OSError, ValueError):
        return False


def last_snapshot(batch_dir, maps_count):
    """最后一个已完成案例的目录（含记忆快照）；没有则为 None。"""
    def number(path):
        tail = path.name.split('_', 1)[1]
        return int(tail) if tail.isdigit() else None

    cases = [path for run_id in range(maps_count)
             for path in sorted((path for path in (Path(batch_dir) / f'run_{run_id}').glob('case_*') if number(path) is not None), key=number)
             if finished(path)]
    return cases[-1] if cases else None
