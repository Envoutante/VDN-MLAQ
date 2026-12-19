"""生成并冻结各环境的案例：用广度优先搜索求最优步数，再按固定规则抽样。不调用模型。

    python -m benchmarks.make_cases            # 生成 cases/*.json（已存在的不覆盖）
    python -m benchmarks.make_cases --stats    # 只看各最优步数的状态数与协调需求

协调需求：最优步数大于"每个对象单独行动时所需步数的最大值"，即必须等待、绕行或换手。
"""
import collections
import glob
import itertools
import json
import random
import re
import sys

from benchmarks.base import CASES_DIR
from benchmarks.blocksworld import BLOCKS, BlocksWorldTask
from benchmarks.boxnet2 import BoxNet2Task
from benchmarks.hospital import HospitalTask
from benchmarks.mapf import MAPFTask

SEED = 20261217
# (任务, 地图, {最优步数: 例数})，按步数从小到大运行；Hospital 单例最贵，按 8、9、10 步轮流排列，跑完任意一轮都可停。
# MAPF 5-7 步、BoxNet2 3-4 步、Hospital 8-10 步与同门报告的范围相同（地图与案例为本仓库自建，并非同一批）；
# MAPF 8-9 步和 BoxNet2 row 为另加的更难部分。
PLAN = [
    (MAPFTask, 'bays', {5: 4, 6: 4, 7: 4, 8: 4, 9: 4}),
    (MAPFTask, 'bridge', {5: 4, 6: 4, 7: 4, 8: 4, 9: 4}),
    (BoxNet2Task, 'packNW', {3: 6, 4: 6}),
    (BoxNet2Task, 'packSE', {3: 6, 4: 6}),
    (BoxNet2Task, 'row', {5: 6, 6: 6}),
    (HospitalTask, 'pockets', {8: 3, 9: 3, 10: 3}),
    (HospitalTask, 'cross', {8: 3, 9: 3, 10: 3}),
    # 更难的新案例（12/17 直接规划探底）：每个任务四档，每档 4 例
    (MAPFTask, 'ring5', {8: 4}),
    (MAPFTask, 'tee4', {10: 4}),
    (MAPFTask, 'tee5', {12: 4, 14: 4}),
    (BoxNet2Task, 'row5', {6: 4, 7: 4}),
    (BoxNet2Task, 'long5', {7: 4, 8: 4}),
    (HospitalTask, 'tee', {12: 4, 16: 4, 20: 4, 24: 4}),
]


def successors(task, state):
    """{下一状态: 一个产生它的联合动作}，只含合法动作。"""
    out = {}
    for commands in itertools.product(*(task.options(state, agent) for agent in task.agent_names)):
        joint = dict(zip(task.agent_names, commands))
        after, problems = task.transition(state, joint)
        if not problems and after not in out:
            out[after] = joint
    return out


def distances(task, goal):
    """这些环境的转移都可逆，从目标出发的广度优先搜索即得到每个状态的最优步数。"""
    dist, queue = {goal: 0}, collections.deque([goal])
    while queue:
        state = queue.popleft()
        for after in successors(task, state):
            if after not in dist:
                dist[after] = dist[state] + 1
                queue.append(after)
    return dist


def lone_distance(task, state, goal):
    """各对象在没有其他对象时到达目标所需步数的最大值（BoxNet2 按箱子，其余按机器人）。"""
    def walk(adjacent, start, end):
        dist, queue = {start: 0}, collections.deque([start])
        while queue:
            cell = queue.popleft()
            for nxt in adjacent[cell]:
                if nxt not in dist:
                    dist[nxt] = dist[cell] + 1
                    queue.append(nxt)
        return dist[end]
    if isinstance(task, BoxNet2Task):
        reaches = list(task.reach.values())
        adjacent = {p: {q for reach in reaches if p in reach for q in reach if q != p} for p in set().union(*reaches)}
        return max(walk(adjacent, a, b) for a, b in zip(state, goal))
    return max(walk(task.adjacent, a, b) for a, b in zip(state, goal))


def blocksworld_cases(steps):
    """与原实现相同：full_data 中 4 块积木的前 30 例，目标为参考方案执行后的完整状态。"""
    root = CASES_DIR.parents[1] / 'algorithms' / 'mlaq' / 'environments' / 'blocksworld'
    names = dict(a='red block', b='blue block', c='orange block', d='yellow block')
    task, cases = BlocksWorldTask.__new__(BlocksWorldTask), []
    for source, plan, length in json.loads((root / 'full_data' / f'step_{steps}.json').read_text()):
        text = (root / 'blocksworld_cases' / '/'.join(source.split('/')[-2:])).read_text().lower()
        init = text[text.index('(:init'):text.index('(:goal')]
        on = {upper: lower for upper, lower in re.findall(r'\(on (\w+) (\w+)\)', init)}
        table = re.findall(r'\(ontable (\w+)\)', init)
        if len(on) + len(table) != 4:
            continue
        state = tuple({**{names[x]: names[y] for x, y in on.items()}, **{names[x]: 'table' for x in table}}[block] for block in BLOCKS)
        start = state
        for line in filter(str.strip, plan.split('\n')):
            kind, block, target = re.search(r'(pick-up|put-down|unstack|stack)\s(\w+)\s?(\w+)?', line).groups()
            action = dict([('pick-up', f'PICK UP {names[block]}'), ('put-down', f'PUT DOWN {names[block]}'),
                           ('unstack', f'UNSTACK {names[block]}'), ('stack', f'STACK {names[block]} ON {names.get(target)}')])[kind]
            state, problems = task.transition(state, {'Bob': action})
            assert not problems, (source, action, problems)
        assert distances(task, state)[start] == length == steps, (source, length)
        cases.append(dict(start=start, goal=state, optimal_steps=length, source=source.split('/')[-1]))
        if len(cases) == 30:
            break
    return cases


def main(stats_only):
    CASES_DIR.mkdir(exist_ok=True)
    for cls, map_name, wanted in PLAN:
        task = cls(map_name)
        order = getattr(task, 'objects', None) or getattr(task, 'boxes', None) or task.agent_names
        goal = tuple(task.goals[name] for name in order)
        dist = distances(task, goal)
        groups = collections.defaultdict(list)
        for state in sorted(dist):
            groups[dist[state]].append(state)
        table = {d: (len(states), sum(d > lone_distance(task, s, goal) for s in states)) for d, states in sorted(groups.items())}
        print(f'{task.key} {map_name}: {len(dist)} states; steps -> (states, need coordination):', table)
        path = CASES_DIR / f'{task.key}_{map_name}.json'
        if stats_only or path.exists():
            continue
        rng, cases = random.Random(f'{SEED}-{task.key}-{map_name}'), []
        for steps, count in wanted.items():
            for state in rng.sample(groups[steps], count):
                cases.append(dict(start=state, goal=goal, optimal_steps=steps, needs_coordination=steps > lone_distance(task, state, goal)))
        if cls is HospitalTask:
            rounds = [cases[k::count] for k in range(count)]
            cases = [case for group in rounds for case in group]
        path.write_text(json.dumps(dict(task=task.key, map=map_name, seed=SEED, cases=cases), indent=1), encoding='utf-8')
        print('  wrote', path.name, len(cases), 'cases')
    for steps in (2, 4, 6, 8, 10, 12):
        cases = blocksworld_cases(steps)
        print(f'blocksworld {steps}: {len(cases)} cases, {len({c["goal"] for c in cases})} goals')
        path = CASES_DIR / f'blocksworld_{steps}.json'
        if not stats_only and not path.exists():
            path.write_text(json.dumps(dict(task='blocksworld', map=str(steps), cases=cases), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main('--stats' in sys.argv)
