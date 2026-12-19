"""离线自检：用一个会出错的模拟模型跑完整流程，不调用接口。

    python -m benchmarks.selftest --algorithm mlaq_langmarl_v5_cert --task mapf --maps bays --num_cases 6

模拟模型读提示词中的状态与禁用动作，按给定概率给出最优 / 随机 / 非法动作和错误预测。检查：
执行步数不小于最优步数；每条证书等于广度优先搜索给出的真实剩余步数；中断后续跑与账本可用。
"""
import argparse
import json
import random
import re
import shutil
import sys
import threading

from benchmarks import make_cases
from benchmarks.run import ROOT, load_algorithm, task_class


class FakeModel:
    def __init__(self, env, seed, p_best=0.45, p_illegal=0.1, p_wrong=0.1, p_fail=0.02):
        self.env, self.rng, self.p = env, random.Random(seed), (p_best, p_illegal, p_wrong, p_fail)
        self.distance = {}

    def dist(self, goal):
        if goal not in self.distance:
            self.distance[goal] = make_cases.distances(self.env, goal)
        return self.distance[goal]

    def joint_choice(self, state, forbidden):
        best, illegal, _, _ = self.p
        agents, env = self.env.agent_names, self.env
        if self.rng.random() < illegal:
            return {agent: self.rng.choice(env.options(state, agent)) for agent in agents}
        moves = {after: joint for after, joint in make_cases.successors(env, state).items() if env.joint_text(joint) not in forbidden}
        if not moves:
            return None
        table = self.dist(env.goal)
        if self.rng.random() < best:
            return moves[min(moves, key=lambda after: (table[after], after))]
        return moves[self.rng.choice(sorted(moves))]

    def answer(self, text):
        env = self.env
        if 'You are an action checker' in text:
            tail = text[text.rindex('Now you should check the following [Action]'):]
            state = env.parse_state(tail[:tail.index('EXECUTE')])
            try:
                problems = env.transition(state, env.parse_joint(tail[tail.index('EXECUTE'):]))[1]
            except ValueError as error:
                problems = [str(error)]
            return 'VERDICT ' + ('ERROR ' + ' '.join(problems) if problems else 'VALID')
        if 'feedback from an action checker' in text or 'feedback from a prediction checker' in text:
            verdict = re.search(r'VERDICT (VALID|ERROR.*)', text).group(1)
            return f'[{verdict}]' if verdict == 'VALID' else f'[ERROR] {verdict[6:]}'
        if 'You are a state predictor' in text:
            tail = text[text.rindex('Now, you should predict the next [State]'):]
            cut = tail.index('EXECUTE')
            state, joint = env.parse_state(tail[:cut]), env.parse_joint(tail[cut:])
            after = env.transition(state, joint)[0]
            return 'Thinking...\n[Prediction] is:\n' + env.render(state if self.rng.random() < self.p[2] else after)
        if 'You are a prediction checker' in text:
            tail = text[text.rindex('The original state is:'):]
            first, rest = tail.split('The action is:', 1)
            action, prediction = rest.split('The prediction is:', 1)
            right = env.transition(env.parse_state(first), env.parse_joint(action))[0] == env.parse_state(prediction)
            return 'VERDICT ' + ('VALID' if right or self.rng.random() < 0.2 else 'ERROR wrong state')
        if 'Read the execution log' in text:
            return self.review(text)
        if text.startswith('Plan a route from the start state'):
            return self.replan(text)
        # 对话：状态取自提示词，禁用动作由 "If ... simultaneously! Then, you cannot choose ..." 还原
        state = env.parse_state(text[text.rindex('At current round:'):].split('\n\n')[0] if len(env.agent_names) > 1
                                else text[text.rindex('At current round:'):text.rindex('[Target State]')].replace('At current round:', '[State]'))
        forbidden = set()
        for block in re.findall(r'\[Forbidden Action \d+\]\n(.*)\n', text):
            parts = dict(re.findall(r'NAME (\w+) ACTION (.*?)(?=, \w+ chooses| simultaneously!|\.$)', block))
            forbidden.add(env.joint_text(parts))
        for line in re.findall(r'(?m)^- (.*)$', text[text.find('The following actions are forbidden:'):]) if 'The following actions are forbidden:' in text else []:
            forbidden.add(env.joint_text({'Bob': line}))
        joint = self.joint_choice(state, forbidden)
        return '[ERROR] no other action' if joint is None else 'I agree.\n' + env.joint_text(joint)

    def review(self, text):
        env = self.env
        start = env.parse_state(text[text.index('Initial state:'):text.index('Target state:')])
        goal, plan = env.goal, None
        if self.rng.random() < 0.6:
            table, state, actions = self.dist(goal), start, []
            while state != goal:
                options = make_cases.successors(env, state)
                state = min(options, key=lambda after: (table[after], after))
                actions.append(options[state])
            plan = dict(from_step=1, joint_actions=actions)
        first = make_cases.successors(env, start)
        joint = first[self.rng.choice(sorted(first))]
        versions = {int(step): {} for step in ()}
        previous = {(agent): int(version) for step, agent, version in re.findall(r'Step (\d+), (\w+), version (\d+)', text) if step == '1'}
        updates = [dict(step=1, agent=agent, decision='keep' if agent in previous else 'add', evidence_step=1, reason='test', condition='always',
                        advice='try this', action=joint[agent], **({'previous_version': previous[agent]} if agent in previous else {})) for agent in env.agent_names]
        return json.dumps(dict(updates=updates, plan=plan))

    def replan(self, text):
        """从起点重新规划：多数时候给出最优路线（仅当它满足提示中的步数上限），偶尔给出不合法的路线或答没有。"""
        env = self.env
        start = env.parse_state(text[text.index('Start state:'):text.index('Target state:')])
        assert env.parse_state(text[text.index('Target state:'):]) == env.goal
        table, state, actions = self.dist(env.goal), start, []
        while state != env.goal:
            options = make_cases.successors(env, state)
            state = min(options, key=lambda after: (table[after], after))
            actions.append(options[state])
        limit, luck = re.search(r'at most (\d+) step', text), self.rng.random()
        if limit and len(actions) > int(limit.group(1)) or luck < 0.3:
            return json.dumps(dict(plan=None))
        if luck < 0.4:
            return json.dumps(dict(plan=dict(joint_actions=actions[1:] or actions * 2)))
        return json.dumps(dict(plan=dict(joint_actions=actions)))

    def create(self, messages, **_):
        if self.rng.random() < self.p[3]:
            raise ConnectionError('simulated transport failure')
        text = self.answer('\n'.join(message['content'] for message in messages))
        yield {'choices': [{'delta': {'content': text}, 'finish_reason': None}]}
        yield {'choices': [{'delta': {}, 'finish_reason': 'stop'}]}
        yield {'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 10}}


class NoLabel:
    """环境的代理：规划器读取标注最优步数时报错，用来核对 LABEL_FREE 的版本确实没有使用它。"""
    def __init__(self, env):
        self.__dict__['_env'] = env

    def __getattr__(self, name):
        assert name != 'optimal_steps', 'the planner read the labelled optimal steps'
        return getattr(self._env, name)

    def __setattr__(self, name, value):
        setattr(self._env, name, value)


def check_text(env, rng):
    """状态与动作的文字往返，以及全部提示词能否生成。"""
    table = make_cases.distances(env, env.goal)
    for state in rng.sample(sorted(table, key=str), min(200, len(table))):
        text = env.render(state)
        assert text.endswith('\n') and env.parse_state(text) == state and env.process_state('noise\n' + text + '\n') == text
        env.state = state
        for after, joint in list(make_cases.successors(env, state).items())[:20]:
            action = env.joint_text(joint)
            assert env.process_action('I think so.\n' + action + '\n') == action and env.parse_joint(action) == joint
            assert env.get_task_feedback(action)[1]['dynamics_error'] is False
        for agent in env.agent_names:
            assert env.get_agent_prompt(text, agent) and env.get_action_constrains(text)
    return len(table)


def main(args):
    load_algorithm(args.algorithm)
    import prompting.dialog_model_prompter as prompter_module
    from benchmarks import endpoint
    from benchmarks.runner import TextRunner, certificate_tables, last_snapshot
    prompter_module.wait_before_retry = lambda attempt, reason, elapsed, **_: attempt < 5
    prompter_module.handle_api_error = lambda error: None
    passed = getattr(prompter_module.DialogModelPrompter, 'passed', None)
    if passed:  # v7 起：检查结论以回复开头为准
        assert passed('[VALID] One WAIT, with no ERROR moves.') and not passed('[ERROR] This is not a VALID move.') and not passed('')

    maps, rng = args.maps.split(','), random.Random(0)
    env = task_class(args.task)(maps[0])
    env.reset(0)
    print('states checked against the text parsers:', check_text(env, rng))
    batch = ROOT / 'data' / '_scratch' / f'selftest_{args.algorithm}_{args.task}_{args.maps}'
    shutil.rmtree(batch, ignore_errors=True)
    fake = FakeModel(env, args.seed, p_best=args.p_best)
    epoch, folder = f'{args.algorithm}/{args.task}', batch / env.name / args.algorithm / args.task
    folder.mkdir(parents=True)
    ledger = endpoint.Ledger(folder / 'requests.jsonl', create=fake.create, case_limit=args.case_requests)
    ledger.install()

    half = max(1, args.num_cases // 2)
    runner = TextRunner(env, epoch, str(batch), 'gpt-6.1-sol', ledger)
    label_free = getattr(runner.prompter, 'LABEL_FREE', False)
    if label_free:
        runner.prompter.env = NoLabel(env)
    runner.run(folder, maps, limit=half)
    snapshot = last_snapshot(folder, len(maps))  # 模拟中断后续跑
    for name in ('lang_tree.pth', 'memory.pth'):
        shutil.copy(snapshot / name, folder / name)
    runner = TextRunner(env, epoch, str(batch), 'gpt-6.1-sol', ledger, resume_tree=str(snapshot / 'lang_tree.pth'))
    if label_free:
        runner.prompter.env = NoLabel(env)
    before = len(runner.prompter.lang_tree.nodes)
    if runner.certifies:  # 续跑前写下的证书必须全部恢复
        written = sum(json.loads(path.read_text())['certified']['added'] for path in folder.glob('run_*/case_*/case_result.json'))
        restored = sum(map(len, certificate_tables(runner.prompter.lang_tree).values()))
        assert restored == written, ('certificates lost on resume', written, restored)
        print('certificates restored on resume:', restored)
    runner.run(folder, maps, limit=args.num_cases)

    rows = []
    for run_id, map_name in enumerate(maps):
        for k in range(args.num_cases):
            path = folder / f'run_{run_id}' / f'case_{k}' / 'case_result.json'
            if path.exists():
                rows.append(json.loads(path.read_text()))
    for row in rows:
        assert row['success_end_step'] is None or row['success_end_step'] >= row['optimal_steps'], 'shorter than the optimum'
    checked = 0
    if runner.certifies:
        for goal_text, table in certificate_tables(runner.prompter.lang_tree).items():
            truth = fake.dist(env.parse_state(goal_text))
            for state_text, remaining in table.items():
                assert truth[env.parse_state(state_text)] == remaining, ('wrong certificate', state_text, remaining)
                checked += 1
    print(f"\nSELFTEST OK {args.algorithm} {args.task} {maps}: {len(rows)} cases, first-optimal {sum(r['success_end_step'] == r['optimal_steps'] for r in rows)}, "
          f"final-optimal {sum(r['end_reason'] == 'optimal' for r in rows)}, ends {sorted({r['end_reason'] for r in rows})}, nodes after resume {before}, "
          f"certificates checked {checked}, ledger {endpoint.totals(folder / 'requests.jsonl')}")
    if runner.reviews:
        total = {}
        for row in rows:
            for key, value in row['trajectory_feedback'].items():
                if isinstance(value, int):
                    total[key] = total.get(key, 0) + value
        print('review counters', {k: v for k, v in total.items() if v})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('--algorithm', '--task', '--maps'):
        parser.add_argument(name, required=True)
    parser.add_argument('--num_cases', type=int, default=6)
    parser.add_argument('--case_requests', type=int, default=600)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--p_best', type=float, default=0.45, help='模拟模型给出最优动作的概率')
    arguments = parser.parse_args()
    sys.setrecursionlimit(100000)
    threading.stack_size(512 * 1024 * 1024)
    outcome = []
    worker = threading.Thread(target=lambda: (main(arguments), outcome.append(True)))
    worker.start()
    worker.join()
    sys.exit(0 if outcome else 1)
