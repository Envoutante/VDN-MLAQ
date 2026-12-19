"""RoCo Make Sandwich：沿用仓库原有的机械臂仿真环境与提示词，补上 C² 需要的任务说明。

环境、解析器与案例流程都用各算法版本自带的 rocobench 和 roco_runner；这里只提供
评审模块的规则说明、动作写法，以及按目标分表的证书（每个案例的配方不同）。
"""
import json
import re
from types import SimpleNamespace

import torch

from benchmarks.endpoint import CaseRequestLimit
from benchmarks.runner import adapt_to_many_goals, certificates_by_goal, finished, set_aside

FOODS = ('bread_slice1', 'bread_slice2', 'bacon', 'cheese', 'tomato', 'cucumber', 'ham', 'beef_patty')


class SandwichSpec:
    """供 benchmarks.critic.build_feedback 使用的任务说明；配方从环境实时读取。"""
    agent_names = ('Chad', 'Dave')
    action_format = 'PICK <food>, PUT <food> <target> or WAIT'
    plan_checks = 'the sides of the table, the stacking order and the rules for PICK and PUT'
    max_plan_steps = 16
    goal = 'set by the environment'

    def __init__(self, env):
        self.env = env

    def rules(self):
        sides = self.env.reachable_items or {agent: [] for agent in self.agent_names}
        return (f"The food has to be stacked in this order: {', '.join(self.env.recipe_order)}. bread_slice1 goes on cutting_board, and every other item goes on the item before it.\n"
                f"Chad can only pick food from the right side of the table. Of this recipe he can pick: {', '.join(sides['Chad'])}.\n"
                f"Dave can only pick food from the left side of the table. Of this recipe he can pick: {', '.join(sides['Dave'])}.\n"
                'In one step each robot does one action, and both robots act at the same time:\n'
                '- PICK <food>: only if the gripper of the robot is empty and the food is still on its side of the table.\n'
                '- PUT <food> <target>: only if the robot is holding <food>, and <target> is the item before it in the order and is already stacked.\n'
                '- WAIT: do nothing.\n'
                'Only one robot can PUT in a step. The other robot can PICK or WAIT in the same step.\n')

    def review_context(self):
        return ('Read the execution log. Could the robots reach the same goal in fewer steps?\n'
                'Even if they succeeded, check whether a robot that waited could already pick its next item,\n'
                'so that a PUT and a PICK happen in the same step. Suggest the exact move and any\n'
                'teammate move it depends on. Use completed moves as evidence and treat alternatives as untested.\n\n' + self.rules() + '\n')

    def parse_command(self, text):
        match = re.search(r'\bPICK\s+(\w+)', text)
        if match and match.group(1) in FOODS:
            return f'PICK {match.group(1)}'
        match = re.search(r'\bPUT\s+(\w+)\s+(?:(?:ON|ATOP|ONTO)\s+)?(\w+)', text, flags=re.I)
        if match and match.group(1) in FOODS and match.group(2) in FOODS + ('cutting_board',):
            return f'PUT {match.group(1)} {match.group(2)}'
        return 'WAIT' if re.search(r'\bWAIT\b', text) else None

    def joint_text(self, joint):
        return 'EXECUTE\n' + ''.join(f'NAME {agent} ACTION {joint[agent]}\n' for agent in self.agent_names)


def make_env():
    """与 run_MLAQ.py 中 Sort / Sandwich 的环境参数相同（control_freq 15，不渲染视频）。"""
    from rocobench.dialog_envs import MakeSandwichTask

    class SandwichTask(MakeSandwichTask):
        def describe_food_state(self, obs, item_name='bacon'):
            """食材位置的文字描述。原实现把所有接触到的下方食材拼在一起（如 'atop hamatop tomato'），这里只取最上面的一个。"""
            item = obs.objects[item_name]
            height = item.xpos[2]
            if 'table' in item.contacts and 'cutting_board' not in item.contacts:
                return f"{item_name}: on {'left' if item.xpos[0] < 0 else 'right'} side"
            below = [(obs.objects[other].xpos[2], other) for other in list(self.food_items) + ['cutting_board']
                     if other != item_name and other in item.contacts and obs.objects[other].xpos[2] < height]
            if below:
                return f'{item_name}: atop {max(below)[1]}'
            for robot, agent in self.robot_name_map.items():
                if robot in item.contacts:
                    return f'{item_name}: gripped by {agent}'
            return super().describe_food_state(obs, item_name)

    env = SandwichTask(render_freq=1200, image_hw=(400, 400), sim_forward_steps=300, error_freq=30, error_threshold=1e-5,
                       randomize_init=True, render_point_cloud=0, render_cameras=['face_panda', 'face_ur5e', 'teaser'], one_obj_each=True)
    env.record_video = False
    return env


def runner_class():
    """在当前算法版本自己的 roco_runner 上补充：每个案例切换证书表与评审说明。"""
    from runner.roco_runner import LLMRunner
    from benchmarks.critic import build_feedback

    class SandwichRunner(LLMRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            adapt_to_many_goals(self.prompter)
            if hasattr(self.prompter, 'review_episode'):
                self.prompter.trajectory_feedback = build_feedback(SandwichSpec(self.env))

        def one_run_with_model(self, case_id):
            self.reset_env(case_id)  # 先载入本案例的配方与目标
            tree = self.prompter.lang_tree
            if hasattr(tree, 'certified') and not certificates_by_goal():
                tables = tree.__dict__.setdefault('certified_by_goal', {})
                tree.certified = tables.setdefault(self.env.target_state_desp, {})
            if hasattr(self.prompter, 'trajectory_feedback'):
                self.prompter.trajectory_feedback.reset(self.prompter.case_dir)
            return super().one_run_with_model(case_id)

    return SandwichRunner


def make_runner(env, epoch_id, data_dir, llm_source, tree_load):
    """与 run_MLAQ.py 的默认参数一致。"""
    return runner_class()(
        env=env, data_dir=data_dir, robots=env.get_sim_robots(), max_runner_steps=20, num_runs=1, run_name='test', epoch_id=epoch_id,
        overwrite=True, skip_display=True, llm_output_mode='action_only', llm_comm_mode='dialog', llm_num_replans=5,
        policy_kwargs=dict(control_freq=15, use_weld=1, skip_direct_path=0, skip_smooth_path=0, check_relative_pose=False),
        direct_waypoints=5, max_failed_waypoints=1, debug_mode=False, split_parsed_plans=False, use_history=True, use_feedback=True,
        temperature=1.0, llm_source=llm_source, tree_load=tree_load, skip_check_memory=False)


def run(args, batch_dir, epoch_id, data_dir, maps, ledger, resume_tree):
    """逐例调用各版本 roco_runner 的原流程；maps 为最优步数（6、8、10），同一批次共用记忆。"""
    env = make_env()
    env.set_optimal_steps(int(maps[0]))
    runner = make_runner(env, epoch_id, data_dir, args.llm_source, tree_load=resume_tree is not None)
    if resume_tree and hasattr(runner.prompter.lang_tree, 'certified') and not certificates_by_goal():
        runner.prompter.lang_tree.certified_by_goal = getattr(torch.load(resume_tree), 'certified_by_goal', {})
    for run_id, steps in enumerate(maps):
        env.set_optimal_steps(int(steps))
        for case_id in range(min(env.case_number, args.num_cases or env.case_number)):
            case_dir = batch_dir / f'run_{run_id}' / f'case_{case_id}'
            if finished(case_dir):
                continue
            set_aside(case_dir)
            ledger.start_case(f'{run_id}/{case_id}')
            options = SimpleNamespace(start_run_id=run_id, start_case_id=case_id, num_cases=1, optimal_steps=int(steps),
                                      algorithm=args.algorithm, llm_source=args.llm_source, reasoning_effort=args.reasoning_effort)
            try:
                runner.run(options)
            except (CaseRequestLimit, UnboundLocalError) as error:
                # UnboundLocalError：MLAQ 原代码放弃决策时的崩溃，见 benchmarks/runner.py；此前执行的结果保留
                path = case_dir / 'case_result.json'
                result = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(success_end_step=None)
                result.update(optimal_steps=int(steps), end_step=-1, requests=ledger.case_requests, finished=True,
                              end_reason='request_limit' if isinstance(error, CaseRequestLimit) else 'decision_failed')
                path.write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(f'============ sandwich {steps} case {case_id} done, {ledger.case_requests} requests ============', flush=True)
