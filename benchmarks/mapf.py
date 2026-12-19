"""多机器人路径规划（MAPF）：固定地图、固定目标，窄道里需要互相避让。

规则取标准 MAPF：每步每个机器人移动到相邻格或等待；步后不得同格，不得互换位置；
可以进入同一步被别人让出的格子。
"""
import re

from benchmarks.base import CHECK_INTRO, DIALOG_RULES, TextTask, last_int, line_format_checks

MAPS = {
    # 1-2-3-4-5-6-7 单行道，3 和 5 各带一个避让位
    'bays': dict(
        picture='        8       9\n        |       |\n1 - 2 - 3 - 4 - 5 - 6 - 7',
        edges=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (3, 8), (5, 9)],
        goal=dict(Alice=7, Bob=1, Chad=4)),
    # 两个 2x2 房间由两格宽度为 1 的桥相连
    'bridge': dict(
        picture='1 - 2           7 - 8\n|   |           |   |\n3 - 4 - 5 - 6 - 9 - 10',
        edges=[(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 6), (6, 9), (7, 8), (7, 9), (8, 10), (9, 10)],
        goal=dict(Alice=8, Bob=1, Chad=10)),
}
# 更难的新地图（12/17 直接规划探底）：机器人更多、步数更长。名字末位是机器人数
TEE = dict(picture='1 - 2 - 3 - 4 - 5 - 6 - 7\n            |\n            8\n            |\n            9\n            |\n            10',
           edges=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (4, 8), (8, 9), (9, 10)])
RING = dict(picture='    9\n    |\n1 - 2 - 3\n|       |\n8       4\n|       |\n7 - 6 - 5\n    |\n    10',
            edges=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 1), (2, 9), (6, 10)])
MAPS.update(
    tee4=dict(TEE, goal=dict(Alice=7, Bob=1, Chad=10, Dave=4)),
    tee5=dict(TEE, goal=dict(Alice=7, Bob=1, Chad=10, Dave=4, Eve=9)),
    ring5=dict(RING, goal=dict(Alice=9, Bob=10, Chad=4, Dave=8, Eve=1)),
)


class MAPFTask(TextTask):
    key = 'mapf'
    name = 'mapf_dialog'
    agent_names = ('Alice', 'Bob', 'Chad')
    action_format = 'MOVE <cell> or WAIT'
    plan_checks = 'the map and the joint-move rules'
    review_hint = ('Even if they succeeded, check whether a robot that waited or took a detour could move earlier,\n'
                   'or step aside one step sooner so that a teammate can pass.')

    def setup(self, map_name):
        spec = MAPS[map_name]
        self.picture = spec['picture']
        self.adjacent = {}
        for a, b in spec['edges']:
            self.adjacent.setdefault(a, set()).add(b)
            self.adjacent.setdefault(b, set()).add(a)
        self.cells = sorted(self.adjacent)
        self.goals = spec['goal']
        self.agent_names = tuple(self.goals)

    # ---------- 动力学 ----------
    def transition(self, state, joint):
        problems, after = [], list(state)
        for i, agent in enumerate(self.agent_names):
            if joint[agent] == 'WAIT':
                continue
            target = int(joint[agent].split()[1])
            if target not in self.adjacent[state[i]]:
                problems.append(f'{agent} cannot MOVE to {target}, it is not connected to cell {state[i]}.')
            after[i] = target
        if all(command == 'WAIT' for command in joint.values()):
            problems.append('Not all robots can WAIT.')
        for i, agent in enumerate(self.agent_names):
            for j in range(i + 1, len(self.agent_names)):
                other = self.agent_names[j]
                if after[i] == after[j]:
                    problems.append(f'{agent} and {other} would both be in cell {after[i]}.')
                elif after[i] == state[j] and after[j] == state[i]:
                    problems.append(f'{agent} and {other} would swap cells.')
        return tuple(after), problems

    def options(self, state, agent):
        here = state[self.agent_names.index(agent)]
        return ['WAIT'] + [f'MOVE {cell}' for cell in sorted(self.adjacent[here])]

    # ---------- 文字 ----------
    def render(self, state):
        return '[State]\n[Robot Positions]\n' + ''.join(
            f'{agent} is at cell {cell}\n' for agent, cell in zip(self.agent_names, state))

    def parse_state(self, text):
        cells = [last_int(rf'{agent} is at cell (\d+)', text) for agent in self.agent_names]
        return None if any(cell is None for cell in cells) else tuple(cells)

    def parse_command(self, text):
        match = re.search(r'\bMOVE\s+(?:TO\s+)?(?:CELL\s+)?<?(\d+)\b', text, flags=re.I)
        if match:
            return f'MOVE {match.group(1)}'
        return 'WAIT' if re.search(r'\bWAIT\b', text, flags=re.I) else None

    # ---------- 提示词 ----------
    def map_text(self):
        return '[Map]\n' + self.picture + '\nConnected cells:\n' + ''.join(
            f"{cell}: {', '.join(map(str, sorted(self.adjacent[cell])))}\n" for cell in self.cells)

    def goal_text(self):
        return ', '.join(f'{agent} must end at cell {self.goals[agent]}' for agent in self.agent_names)

    def rules(self):
        return (self.map_text() + f'Goals: {self.goal_text()}.\n'
                'In one step every robot either moves to a connected cell or waits, and all robots act at the same time.\n'
                'After a step no two robots may be in the same cell, and two robots may not swap cells within one step.\n'
                'A robot may enter a cell that another robot leaves in the same step.\n')

    def get_action_prompt(self):
        return ('[Action Options]\n'
                '- MOVE <cell>: move to <cell>, which must be connected to your current cell\n'
                '- WAIT: stay in your current cell\n\n'
                '[Action Template]\n' + self.action_template() + '\n'
                '[Action Output Instructions]\n'
                "1. Commence the output with 'EXECUTE'. Follow with exactly one action per robot on separate lines.\n"
                + ("2. Alice's action should be listed first, followed by Bob's action, and then Chad's action.\n" if len(self.agent_names) == 3
                   else f"2. The order of the actions should be {', '.join(self.agent_names)}.\n")
                + "Example:\n'EXECUTE\nNAME Alice ACTION MOVE 4\nNAME Bob ACTION WAIT\nNAME Chad ACTION MOVE 6"
                + ''.join(f'\nNAME {agent} ACTION WAIT' for agent in self.agent_names[3:]) + "'\n\n"
                + self.rules())

    def get_agent_prompt(self, state_desp, agent_name):
        state = self.parse_state(state_desp)
        here = state[self.agent_names.index(agent_name)]
        return (f'You are robot {agent_name}. You are collaborating with {self.others(agent_name)} so that every robot reaches its own goal cell.\n'
                f'{self.goal_text()}.\n'
                'The task is NOT done until all robots are at their goal cells at the same time\n\n'
                'At current round:\n' + '\n'.join(state_desp.strip().split('\n')[2:]) + '\n\n'
                f'Never forget you are {agent_name}!\n'
                f'1. You are at cell {here}. You can only move to these connected cells: '
                f"{', '.join(map(str, sorted(self.adjacent[here])))}\n"
                f'2. Your goal is cell {self.goals[agent_name]}\n\n'
                'Tip 1: Two robots cannot pass each other in a one-lane part of the map. One of them has to step aside into a cell off the lane.\n'
                'Tip 2: A robot that is already at its goal may have to leave it for a while to let others pass.\n'
                'Tip 3: In order to reduce the total number of steps, robots could minimize the selection of WAIT actions without violating constraints.\n'
                + DIALOG_RULES)

    def get_policy_tail(self):
        return '\nI am ..., and my goal is cell ..., and other robots ..., Since ...'

    def get_task_prompt(self):
        return ('[Task Description]\nTask: Cooperative Path Finding in a Multi-Agent System\n\n'
                f"Agents: {', '.join(self.agent_names)}\nObjective: every robot reaches its own goal cell. {self.goal_text()}.\n")

    def get_action_constrains(self, state_desp):
        state = self.parse_state(state_desp)
        lines = '\n'.join(f"{agent} at cell {cell}: {', '.join(map(str, sorted(self.adjacent[cell])))}"
                          for agent, cell in zip(self.agent_names, state))
        return (CHECK_INTRO.format(what='Action') + line_format_checks(self.agent_names)
                + '4. [MOVE Check] For each robot whose action is MOVE <cell>: its current cell is [], the cells connected to it are [], <cell> should be one of them: []\n'
                  '5. [Same Cell Check] List the cell of every robot after the step (a robot that waits keeps its cell): []. All of them should be different: []\n'
                  '6. [Swap Check] For each pair of robots that both move: they should not exchange their cells: []\n'
                  '* A robot may move into a cell that another robot leaves in the same step.\n'
                  f'[Connected Cells]\n{lines}\n')

    def get_state_space_prompt(self):
        return ('[State Space Definition]\nThe state lists the cell of every robot.\n\n' + self.get_state_template() + '\n\n'
                '[Detailed Constraints for State]\n'
                '1. [Title Check] A header titled [State], then a header titled [Robot Positions]\n'
                f"2. [Position Check] One line per robot, in this order: {', '.join(self.agent_names)}. "
                'Each line should be formatted as "<robot> is at cell <number>"\n')

    def get_state_template(self):
        return '[State]\n[Robot Positions]\n' + '\n'.join(f'{agent} is at cell <number>' for agent in self.agent_names)

    def get_predicting_prompt(self):
        return ('[Predicting Instruction]\n'
                'You will be provided with the [State] and the [Action] of the multi-agent system. Think step by step to output the [Prediction] of the next [State]. '
                'The format of the [Prediction] should follow the [Detailed Constraints for State]\n'
                "1. [Action Forward Rule] List the action of each robot: []\n"
                "  + If the action is 'MOVE <cell>', the robot will be at cell <cell>\n"
                "  + If the action is 'WAIT', the robot stays in its current cell\n"
                '2. [Prediction Conclusion] Conclude the [Prediction] based on the [Action Forward Rule]\n'
                'Example:\n[State] ...\n[Action] ...\n[Prediction] is:\n[State] ...')

    def get_prediction_constrains(self):
        return (CHECK_INTRO.format(what='Prediction')
                + '1. [Header Check] A header titled [State] -> A header titled [Robot Positions] -> one line per robot: []\n'
                  f"2. [Order Check] Robots should be listed in this order: {', '.join(self.agent_names)}: []\n"
                  "3. [MOVE Rule Check] For each robot whose action is MOVE <cell>: its line in the prediction is [], it should be '<robot> is at cell <cell>': []\n"
                  '4. [WAIT Rule Check] For each robot whose action is WAIT: its line in the prediction should be the same as in the state: []\n')
