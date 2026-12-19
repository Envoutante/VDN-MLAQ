"""RoCoBench Sort 的文字版，只供直接规划对照（direct.py）使用；MLAQ 与 C² 在 Sort 上仍用原来的仿真环境。

案例、标注和状态写法取自原环境，规则说明取自 C² 评审在 Sort 上使用的同一段文字。“地图”为最优步数 1–6，
案例编号与 data/sort_dialog/<算法>/<批次>/run_<步数-1>/case_<编号> 一致，可以逐例比较。
"""
import json
import re

from benchmarks.base import TextTask, last_int
from benchmarks.run import ROOT

CUBES = ('blue_square', 'pink_polygon', 'yellow_trapezoid')
GOAL = (2, 4, 6)
REACH = dict(Alice=(1, 2, 3), Bob=(3, 4, 5), Chad=(5, 6, 7))
CASES = ROOT / 'algorithms' / 'mlaq' / 'environments' / 'rocobench' / 'dialog_envs' / 'task_sort_cases.json'


def c2_text(name):
    """C² 评审在 Sort 上的任务说明（须先用 load_algorithm 载入 v7）。"""
    import prompting.trajectory_feedback as source
    return getattr(source, name)


class SortTask(TextTask):
    key = 'sort'
    name = 'sort_dialog'
    agent_names = tuple(REACH)
    action_format = property(lambda self: c2_text('SORT_ACTION'))
    plan_checks = property(lambda self: c2_text('SORT_CHECKS'))

    def load(self, map_name):
        super().load(map_name)
        steps = int(map_name)
        self.cases = [dict(start=[case['state'][key] for key in 'ABC'], goal=GOAL, optimal_steps=steps)
                      for case in json.loads(CASES.read_text(encoding='utf-8')) if case['optimal_steps'] == steps]
        self.case_number = len(self.cases)
        self.goals = dict(zip(CUBES, GOAL))
        self.reach = dict(REACH)  # 规则与实际有出入的探底（mismatch.py）会改动实际环境的这一项

    def rules(self):
        return c2_text('SORT_RULES')

    def transition(self, state, joint):
        moves = {agent: (command.split()[1], int(command.split()[3][5:])) for agent, command in joint.items() if command != 'WAIT'}
        problems, after, picked, targets = [], dict(zip(CUBES, state)), [cube for cube, _ in moves.values()], [panel for _, panel in moves.values()]
        for agent, (cube, panel) in moves.items():
            here = state[CUBES.index(cube)]
            if here not in self.reach[agent]:
                problems.append(f'{agent} cannot PICK {cube}, panel{here} is out of reach.')
            if panel not in self.reach[agent]:
                problems.append(f'{agent} cannot PLACE {cube} on panel{panel}, it is out of reach.')
            if panel == here:
                problems.append(f'{cube} is already on panel{panel}.')
            elif panel in state and CUBES[state.index(panel)] not in picked:
                problems.append(f'{agent} cannot PLACE {cube} on panel{panel}, {CUBES[state.index(panel)]} is there and is not picked in this step.')
            if picked.count(cube) > 1:
                problems.append(f'{cube} is picked by more than one robot.')
            if targets.count(panel) > 1:
                problems.append(f'panel{panel} is the destination of more than one cube.')
            after[cube] = panel
        if not moves:
            problems.append('Not all robots can WAIT.')
        return tuple(after[cube] for cube in CUBES), problems

    def options(self, state, agent):
        return ['WAIT'] + [f'PICK {cube} PLACE panel{panel}' for cube, here in zip(CUBES, state) if here in self.reach[agent]
                           for panel in self.reach[agent] if panel != here]

    def render(self, state):
        return '[State]\n[Cube States]\n' + ''.join(f'{cube} is on panel{panel}\n' for cube, panel in zip(CUBES, state))

    def parse_state(self, text):
        panels = [last_int(rf'{cube} is on panel(\d+)', text) for cube in CUBES]
        return None if any(panel is None for panel in panels) else tuple(panels)

    def parse_command(self, text):
        match = re.search(r'\bPICK\s+(\w+)\s+PLACE\s+(?:ON\s+)?panel\s*(\d+)\b', text, flags=re.I)
        if match:
            cube = next((cube for cube in CUBES if match.group(1).lower() in (cube, cube.split('_')[0])), None)
            return f'PICK {cube} PLACE panel{match.group(2)}' if cube else None
        return 'WAIT' if re.search(r'\bWAIT\b', text, flags=re.I) else None
