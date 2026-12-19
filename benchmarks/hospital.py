"""Hospital（MAvis 多智能体课程的规则）：三名机器人、两个箱子的窄图。

动作只能进入步前就空着的格子（不允许跟随），PUSH / PULL 只能用于同色箱子：
Alice 管 red_box，Bob 管 blue_box，Chad 不能动箱子。目标固定全部机器人与箱子的格子。
"""
import re

from benchmarks.base import CHECK_INTRO, DIALOG_RULES, TextTask, last_int, line_format_checks

MAPS = {
    # 走廊 1-7，2、4、6 各带一个避让位
    'pockets': dict(
        picture='    8       9       10\n    |       |       |\n1 - 2 - 3 - 4 - 5 - 6 - 7',
        edges=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (2, 8), (4, 9), (6, 10)],
        goal=dict(Alice=6, Bob=2, Chad=4, red_box=7, blue_box=1)),
    # 十字路口，每臂两格
    'cross': dict(
        picture='        1\n        |\n        2\n        |\n3 - 4 - 5 - 6 - 7\n        |\n        8\n        |\n        9',
        edges=[(1, 2), (2, 5), (3, 4), (4, 5), (5, 6), (6, 7), (5, 8), (8, 9)],
        goal=dict(Alice=6, Bob=4, Chad=2, red_box=7, blue_box=3)),
    # 丁字走廊，中间的岔路两格（12/17 直接规划探底，步数可以很长）
    'tee': dict(
        picture='1 - 2 - 3 - 4 - 5 - 6 - 7\n            |\n            8\n            |\n            9',
        edges=[(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (4, 8), (8, 9)],
        goal=dict(Alice=2, Bob=6, Chad=8, red_box=1, blue_box=7)),
}
BOXES = ('red_box', 'blue_box')
OWNER = dict(red_box='Alice', blue_box='Bob')


class HospitalTask(TextTask):
    key = 'hospital'
    name = 'hospital_dialog'
    agent_names = ('Alice', 'Bob', 'Chad')
    objects = agent_names + BOXES
    action_format = 'MOVE <cell>, PUSH <box> <cell>, PULL <box> <cell> or WAIT'
    plan_checks = 'the map and the rules for MOVE, PUSH and PULL'
    review_hint = ('Even if they succeeded, check whether a robot that waited or took a detour could move earlier,\n'
                   'push or pull its box in parallel, or clear the way for a teammate one step sooner.')

    def setup(self, map_name):
        spec = MAPS[map_name]
        self.picture = spec['picture']
        self.adjacent = {}
        for a, b in spec['edges']:
            self.adjacent.setdefault(a, set()).add(b)
            self.adjacent.setdefault(b, set()).add(a)
        self.cells = sorted(self.adjacent)
        self.goals = spec['goal']

    # ---------- 动力学 ----------
    def transition(self, state, joint):
        before = dict(zip(self.objects, state))
        problems, after, entered = [], dict(before), {}

        def enter(mover, cell, agent):
            occupant = next((name for name, place in before.items() if place == cell), None)
            if occupant is not None:
                problems.append(f'{agent}: cell {cell} is not free, {occupant} is there before the step.')
            if cell in entered:
                problems.append(f'{agent}: cell {cell} is also entered by {entered[cell]} in this step.')
            entered[cell] = mover
            after[mover] = cell

        for agent in self.agent_names:
            parts, here = joint[agent].split(), before[agent]
            if parts[0] == 'WAIT':
                continue
            cell = int(parts[-1])
            if parts[0] == 'MOVE':
                if cell not in self.adjacent[here]:
                    problems.append(f'{agent} cannot MOVE to {cell}, it is not connected to cell {here}.')
                enter(agent, cell, agent)
                continue
            box = parts[1]
            place = before[box]
            if OWNER[box] != agent:
                problems.append(f'{agent} cannot {parts[0]} {box}, only {OWNER[box]} can.')
            if place not in self.adjacent[here]:
                problems.append(f'{agent} cannot {parts[0]} {box}, it is at cell {place}, which is not connected to cell {here}.')
            if parts[0] == 'PUSH':
                if cell not in self.adjacent[place]:
                    problems.append(f'{agent} cannot PUSH {box} to {cell}, it is not connected to cell {place}.')
                enter(box, cell, agent)
                after[agent] = place
            else:
                if cell not in self.adjacent[here]:
                    problems.append(f'{agent} cannot PULL {box} towards {cell}, it is not connected to cell {here}.')
                enter(agent, cell, agent)
                after[box] = here
        if all(command == 'WAIT' for command in joint.values()):
            problems.append('Not all robots can WAIT.')
        return tuple(after[name] for name in self.objects), problems

    def options(self, state, agent):
        place = dict(zip(self.objects, state))
        here, taken = place[agent], set(state)
        free = [cell for cell in sorted(self.adjacent[here]) if cell not in taken]
        out = ['WAIT'] + [f'MOVE {cell}' for cell in free]
        for box in BOXES:
            if OWNER[box] == agent and place[box] in self.adjacent[here]:
                out += [f'PUSH {box} {cell}' for cell in sorted(self.adjacent[place[box]]) if cell not in taken]
                out += [f'PULL {box} {cell}' for cell in free]
        return out

    # ---------- 文字 ----------
    def render(self, state):
        place = dict(zip(self.objects, state))
        return ('[State]\n[Robot Positions]\n' + ''.join(f'{name} is at cell {place[name]}\n' for name in self.agent_names)
                + '[Box Positions]\n' + ''.join(f'{box} is at cell {place[box]}\n' for box in BOXES))

    def parse_state(self, text):
        cells = [last_int(rf'{name} is at cell (\d+)', text) for name in self.objects]
        return None if any(cell is None for cell in cells) else tuple(cells)

    def parse_command(self, text):
        match = re.search(r'\b(PUSH|PULL)\s+<?(red|blue)[_ ]box>?\s+(?:(?:TO|TOWARDS?|INTO)\s+)?(?:CELL\s+)?<?(\d+)\b', text, flags=re.I)
        if match:
            return f'{match.group(1).upper()} {match.group(2).lower()}_box {match.group(3)}'
        match = re.search(r'\bMOVE\s+(?:TO\s+)?(?:CELL\s+)?<?(\d+)\b', text, flags=re.I)
        if match:
            return f'MOVE {match.group(1)}'
        return 'WAIT' if re.search(r'\bWAIT\b', text, flags=re.I) else None

    # ---------- 提示词 ----------
    def goal_text(self):
        return ', '.join(f'{name} at cell {self.goals[name]}' for name in self.objects)

    def rules(self):
        return ('[Map]\n' + self.picture + '\nConnected cells:\n'
                + ''.join(f"{cell}: {', '.join(map(str, sorted(self.adjacent[cell])))}\n" for cell in self.cells)
                + f'Goal: {self.goal_text()}.\n'
                'Alice is the only robot that can push or pull red_box. Bob is the only robot that can push or pull blue_box. Chad cannot touch boxes.\n'
                'In one step every robot does one action, and all robots act at the same time:\n'
                '- MOVE <cell>: the robot moves to a connected free cell.\n'
                '- PUSH <box> <cell>: the box is next to the robot. The box moves to <cell>, a free cell connected to the box, and the robot moves into the cell the box leaves.\n'
                "- PULL <box> <cell>: the box is next to the robot. The robot moves to <cell>, a free cell connected to the robot, and the box moves into the cell the robot leaves.\n"
                '- WAIT: the robot stays.\n'
                'A cell is free only if no robot and no box is in it before the step. A cell that is being left in this step is not free yet.\n'
                'Two robots or boxes may not enter the same cell in one step.\n')

    def get_action_prompt(self):
        return ('[Action Options]\n'
                '- MOVE <cell>: move to <cell>, a free cell connected to your current cell\n'
                '- PUSH <box> <cell>: push your own box, which is next to you, to <cell>, a free cell connected to the box. You take the cell the box leaves\n'
                '- PULL <box> <cell>: go to <cell>, a free cell connected to your current cell, and pull your own box, which is next to you, into the cell you leave\n'
                '- WAIT: stay in your current cell\n\n'
                '[Action Template]\n' + self.action_template() + '\n'
                '[Action Output Instructions]\n'
                "1. Commence the output with 'EXECUTE'. Follow with exactly one action per robot on separate lines.\n"
                "2. Alice's action should be listed first, followed by Bob's action, and then Chad's action.\n"
                "Example:\n'EXECUTE\nNAME Alice ACTION PUSH red_box 6\nNAME Bob ACTION MOVE 3\nNAME Chad ACTION WAIT'\n\n"
                + self.rules())

    def neighbours(self, state, agent):
        place = dict(zip(self.objects, state))
        taken = {cell: name for name, cell in place.items()}
        return ', '.join(f"{cell} ({taken[cell] if cell in taken else 'free'})" for cell in sorted(self.adjacent[place[agent]]))

    def get_agent_prompt(self, state_desp, agent_name):
        state = self.parse_state(state_desp)
        here = state[self.objects.index(agent_name)]
        box = next((box for box in BOXES if OWNER[box] == agent_name), None)
        own = f'You are the only robot that can push or pull {box}.' if box else 'You cannot push or pull boxes.'
        return (f'You are robot {agent_name}. You are collaborating with {self.others(agent_name)} in a hospital with narrow corridors.\n'
                f'Goal: {self.goal_text()}.\n'
                'The task is NOT done until all robots and boxes are at their goal cells at the same time\n\n'
                'At current round:\n' + '\n'.join(state_desp.strip().split('\n')[1:]) + '\n\n'
                f'Never forget you are {agent_name}! {own}\n'
                f'1. You are at cell {here}. The cells connected to you are: {self.neighbours(state, agent_name)}\n'
                f'2. Your goal is cell {self.goals[agent_name]}' + (f', and {box} must end at cell {self.goals[box]}' if box else '') + '\n\n'
                'Tip 1: Robots and boxes cannot pass each other in a one-lane corridor. Something has to be moved aside first.\n'
                'Tip 2: A robot that is already at its goal may have to leave it for a while to let others pass.\n'
                'Tip 3: In order to reduce the total number of steps, robots could minimize the selection of WAIT actions without violating constraints.\n'
                + DIALOG_RULES)

    def get_policy_tail(self):
        return '\nI am ..., and my target is ..., and other robots ..., Since ...'

    def get_task_prompt(self):
        return ('[Task Description]\nTask: Moving Robots and Boxes in Narrow Hospital Corridors\n\n'
                f"Agents: {', '.join(self.agent_names)}\nObjective: {self.goal_text()}.\n")

    def get_action_constrains(self, state_desp):
        state = self.parse_state(state_desp)
        lines = '\n'.join(f'{name} at cell {cell}: {self.neighbours(state, name)}' for name, cell in zip(self.objects, state))
        return (CHECK_INTRO.format(what='Action') + line_format_checks(self.agent_names)
                + '4. [MOVE Check] For each MOVE <cell>: <cell> should be connected to the cell of the robot and free before the step: []\n'
                  '5. [Box Owner Check] Only Alice may PUSH or PULL red_box and only Bob may PUSH or PULL blue_box: []\n'
                  '6. [PUSH Check] For each PUSH <box> <cell>: the box should be in a cell connected to the robot: []. <cell> should be connected to the cell of the box and free before the step: []\n'
                  '7. [PULL Check] For each PULL <box> <cell>: the box should be in a cell connected to the robot: []. <cell> should be connected to the cell of the robot and free before the step: []\n'
                  '8. [Same Cell Check] List the cells that are newly entered from outside: <cell> of every MOVE, PUSH and PULL: []. All of them should be different: []\n'
                  '* A cell is free only if no robot and no box is in it before the step. A cell that is left in this step is not free.\n'
                  f'[Connected Cells]\n{lines}\n')

    def get_state_space_prompt(self):
        return ('[State Space Definition]\nThe state lists the cell of every robot and every box.\n\n' + self.get_state_template() + '\n\n'
                '[Detailed Constraints for State]\n'
                '1. [Title Check] A header titled [State], then a header titled [Robot Positions] with the robots, then a header titled [Box Positions] with the boxes\n'
                f"2. [Position Check] One line each, in this order: {', '.join(self.objects)}. "
                'Each line should be formatted as "<name> is at cell <number>"\n')

    def get_state_template(self):
        return ('[State]\n[Robot Positions]\n' + ''.join(f'{name} is at cell <number>\n' for name in self.agent_names)
                + '[Box Positions]\n' + '\n'.join(f'{box} is at cell <number>' for box in BOXES))

    def get_predicting_prompt(self):
        return ('[Predicting Instruction]\n'
                'You will be provided with the [State] and the [Action] of the multi-agent system. Think step by step to output the [Prediction] of the next [State]. '
                'The format of the [Prediction] should follow the [Detailed Constraints for State]\n'
                '1. [Action Forward Rule] List the action of each robot: []\n'
                "  + 'MOVE <cell>': the robot will be at <cell>\n"
                "  + 'PUSH <box> <cell>': the box will be at <cell>, and the robot will be at the cell where the box was before the step\n"
                "  + 'PULL <box> <cell>': the robot will be at <cell>, and the box will be at the cell where the robot was before the step\n"
                "  + 'WAIT': the robot stays in its current cell\n"
                '  + Boxes that are not pushed or pulled do not move\n'
                '2. [Prediction Conclusion] Conclude the [Prediction] based on the [Action Forward Rule]\n'
                'Example:\n[State] ...\n[Action] ...\n[Prediction] is:\n[State] ...')

    def get_prediction_constrains(self):
        return (CHECK_INTRO.format(what='Prediction')
                + '1. [Header Check] A header titled [State] -> [Robot Positions] -> three robot lines -> [Box Positions] -> two box lines: []\n'
                  f"2. [Order Check] The order should be: {', '.join(self.objects)}: []\n"
                  '3. [MOVE Rule Check] For each MOVE <cell>: the robot should be at <cell> in the prediction: []\n'
                  '4. [PUSH Rule Check] For each PUSH <box> <cell>: the box should be at <cell>, the robot should be at the cell where the box was in the state: []\n'
                  '5. [PULL Rule Check] For each PULL <box> <cell>: the robot should be at <cell>, the box should be at the cell where the robot was in the state: []\n'
                  '6. [Other Check] Robots that WAIT and boxes that are not pushed or pulled should have the same line as in the state: []\n')
