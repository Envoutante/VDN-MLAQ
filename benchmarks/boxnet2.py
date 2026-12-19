"""BoxNet2：每个单元格一条固定机械臂，箱子只能停在单元格的角点上。

机械臂把箱子从本格的一个角点搬到本格的另一个角点。目标角点必须在步前就空着（同一步腾出的不算），
同一个箱子一步内只能被一条臂搬动。packNW / packSE 为 2x2 单元格；row 为一排三个单元格，步数更长。
"""
import re

from benchmarks.base import CHECK_INTRO, DIALOG_RULES, TextTask, last_int, line_format_checks

SQUARE = dict(rows='1 2 3\n4 5 6\n7 8 9', count='Nine points in three rows',
              reach=dict(Alice=(1, 2, 4, 5), Bob=(2, 3, 5, 6), Chad=(4, 5, 7, 8), Dave=(5, 6, 8, 9)))
ROW = dict(rows='1 2 3 4\n5 6 7 8', count='Eight points in two rows',
           reach=dict(Alice=(1, 2, 5, 6), Bob=(2, 3, 6, 7), Chad=(3, 4, 7, 8)))
MAPS = {  # 固定交付点
    'packNW': dict(SQUARE, goal=dict(red_box=1, blue_box=2, green_box=4, yellow_box=5)),
    'packSE': dict(SQUARE, goal=dict(red_box=9, blue_box=8, green_box=6, yellow_box=5)),
    'row': dict(ROW, goal=dict(red_box=1, blue_box=5, green_box=2, yellow_box=6)),
}
# 更难的新布局（12/17 直接规划探底）：row5 为 row 加一个箱子，long 为一排四个单元格。名字末位是箱子数
LONG = dict(rows='1 2 3 4 5\n6 7 8 9 10', count='Ten points in two rows',
            reach=dict(Alice=(1, 2, 6, 7), Bob=(2, 3, 7, 8), Chad=(3, 4, 8, 9), Dave=(4, 5, 9, 10)))
MAPS.update(
    row5=dict(ROW, goal=dict(red_box=1, blue_box=5, green_box=2, yellow_box=6, orange_box=3)),
    long5=dict(LONG, goal=dict(red_box=1, blue_box=6, green_box=2, yellow_box=7, orange_box=3)),
)


class BoxNet2Task(TextTask):
    key = 'boxnet2'
    name = 'boxnet2_dialog'
    action_format = 'MOVE <box> <point> or WAIT'
    plan_checks = 'the reach ranges and the joint-move rules'
    review_hint = ('Even if they succeeded, check whether a robot that waited could safely move a box\n'
                   'in parallel or prepare a handoff one step earlier.')

    def setup(self, map_name):
        spec = MAPS[map_name]
        self.reach, self.goals, self.rows, self.count = spec['reach'], spec['goal'], spec['rows'], spec['count']
        self.agent_names, self.boxes = tuple(self.reach), tuple(self.goals)

    # ---------- 动力学 ----------
    def transition(self, state, joint):
        problems, after, moved = [], dict(zip(self.boxes, state)), {}
        for agent in self.agent_names:
            if joint[agent] == 'WAIT':
                continue
            _, box, point = joint[agent].split()
            point, here = int(point), state[self.boxes.index(box)]
            if here not in self.reach[agent]:
                problems.append(f'{agent} cannot MOVE {box}, point {here} is out of reach.')
            if point not in self.reach[agent]:
                problems.append(f'{agent} cannot MOVE {box} to point {point}, it is out of reach.')
            if point == here:
                problems.append(f'{box} is already on point {point}.')
            elif point in state:
                problems.append(f'{agent} cannot MOVE {box} to point {point}, {self.boxes[state.index(point)]} is there before the step.')
            if box in moved:
                problems.append(f'{box} cannot be moved by {moved[box]} and {agent} in the same step.')
            moved[box] = agent
            after[box] = point
        if not moved:
            problems.append('Not all robots can WAIT.')
        for point in sorted(set(after.values())):
            boxes = [box for box in self.boxes if after[box] == point]
            if len(boxes) > 1:
                problems.append(f"{' and '.join(boxes)} would both be on point {point}.")
        return tuple(after[box] for box in self.boxes), problems

    def options(self, state, agent):
        return ['WAIT'] + [f'MOVE {box} {point}' for box, here in zip(self.boxes, state) if here in self.reach[agent]
                           for point in self.reach[agent] if point not in state]

    # ---------- 文字 ----------
    def render(self, state):
        return '[State]\n[Box Positions]\n' + ''.join(f'{box} is on point {point}\n' for box, point in zip(self.boxes, state))

    def parse_state(self, text):
        points = [last_int(rf'{box} is on point (\d+)', text) for box in self.boxes]
        return None if any(point is None for point in points) else tuple(points)

    def parse_command(self, text):
        match = re.search(rf'\bMOVE\s+<?({"|".join(box[:-4] for box in self.boxes)})[_ ]box>?\s+(?:(?:TO|ON|ONTO)\s+)?(?:POINT\s+)?<?(\d+)\b', text, flags=re.I)
        if match:
            return f'MOVE {match.group(1).lower()}_box {match.group(2)}'
        return 'WAIT' if re.search(r'\bWAIT\b', text, flags=re.I) else None

    # ---------- 提示词 ----------
    def goal_text(self):
        return ', '.join(f'{box} on point {self.goals[box]}' for box in self.boxes)

    def rules(self):
        return (f'[Layout]\n{self.count}:\n{self.rows}\n'
                + 'Each robot arm is fixed in the middle of four points and reaches only them:\n'
                + ''.join(f"{agent}: points {', '.join(map(str, self.reach[agent]))}\n" for agent in self.agent_names)
                + f'Goal: {self.goal_text()}.\n'
                'In one step every robot either moves one box from a point it reaches to another point it reaches, or waits. All robots act at the same time.\n'
                'A point can hold only one box. A box can only be put on a point that is free before the step. A point that a box is leaving in this step is not free yet.\n'
                'Two robots may not move the same box, and may not use the same target point in one step.\n')

    def get_action_prompt(self):
        return ('[Action Options]\n'
                '- MOVE <box> <point>: pick up <box> from a point you reach and put it on <point>, another point you reach that is free\n'
                '- WAIT: do nothing\n\n'
                '[Action Template]\n' + self.action_template() + '\n'
                '[Action Output Instructions]\n'
                "1. Commence the output with 'EXECUTE'. Follow with exactly one action per robot on separate lines.\n"
                f"2. The order of the actions should be {', '.join(self.agent_names)}.\n"
                "Example:\n'EXECUTE\nNAME Alice ACTION MOVE red_box 2\nNAME Bob ACTION WAIT\n"
                + ''.join(f"NAME {agent} ACTION {'MOVE green_box 7' if agent == 'Chad' else 'WAIT'}\n" for agent in self.agent_names[2:]).rstrip('\n') + "'\n\n"
                + self.rules())

    def reachable(self, state, agent):
        return [f'{box} (point {point})' for box, point in zip(self.boxes, state) if point in self.reach[agent]] or ['none']

    def get_agent_prompt(self, state_desp, agent_name):
        state = self.parse_state(state_desp)
        return (f'You are robot arm {agent_name}. You are collaborating with {self.others(agent_name)} to bring all boxes to their goal points.\n'
                f'Goal: {self.goal_text()}.\n'
                'The task is NOT done until all boxes are on their goal points\n\n'
                'At current round:\n' + '\n'.join(state_desp.strip().split('\n')[2:]) + '\n\n'
                f'Never forget you are {agent_name}!\n'
                f"1. You can only move these boxes: {', '.join(self.reachable(state, agent_name))}\n"
                f"2. You can only put them on these points: {', '.join(map(str, self.reach[agent_name]))}\n\n"
                'Tip 1: A box that is far from its goal has to be handed over: one robot puts it on a point that the next robot also reaches.\n'
                'Tip 2: If a box blocks a point that is needed, it has to be moved away one step earlier.\n'
                'Tip 3: In order to reduce the total number of steps, robots could minimize the selection of WAIT actions without violating constraints.\n'
                + DIALOG_RULES)

    def get_policy_tail(self):
        return '\nI am ..., and I can reach ..., and other robots ..., Since ...'

    def get_task_prompt(self):
        return ('[Task Description]\nTask: Cooperative Box Moving in a Multi-Agent System\n\n'
                f"Agents: {', '.join(self.agent_names)}\nObjective: bring the boxes to their goal points: {self.goal_text()}.\n")

    def get_action_constrains(self, state_desp):
        state = self.parse_state(state_desp)
        lines = '\n'.join(f"{agent}: {', '.join(self.reachable(state, agent))}" for agent in self.agent_names)
        ranges = '\n'.join(f"{agent}: {', '.join(map(str, self.reach[agent]))}" for agent in self.agent_names)
        return (CHECK_INTRO.format(what='Action') + line_format_checks(self.agent_names)
                + '4. [Box Check] List all moved boxes: []. There should be no duplicates: []\n'
                  '5. [Reach Check] For each robot whose action is MOVE <box> <point>: the point where <box> is now is [], the points the robot reaches are []. '
                  'Both the current point and <point> should be among them: []\n'
                  '6. [Target Check] For each MOVE <box> <point>: the box that is on <point> before the step is [], it should be none: []. No two robots should use the same <point>: []\n'
                  '* A point that a box leaves in this step is not free yet.\n'
                  f'[Reachable Points]\n{ranges}\n[Reachable Boxes]\n{lines}\n')

    def get_state_space_prompt(self):
        return ('[State Space Definition]\nThe state lists the point of every box.\n\n' + self.get_state_template() + '\n\n'
                '[Detailed Constraints for State]\n'
                '1. [Title Check] A header titled [State], then a header titled [Box Positions]\n'
                f"2. [Position Check] One line per box, in this order: {', '.join(self.boxes)}. "
                'Each line should be formatted as "<box> is on point <number>"\n')

    def get_state_template(self):
        return '[State]\n[Box Positions]\n' + '\n'.join(f'{box} is on point <number>' for box in self.boxes)

    def get_predicting_prompt(self):
        return ('[Predicting Instruction]\n'
                'You will be provided with the [State] and the [Action] of the multi-agent system. Think step by step to output the [Prediction] of the next [State]. '
                'The format of the [Prediction] should follow the [Detailed Constraints for State]\n'
                '1. [Action Forward Rule] List the action of each robot: []\n'
                "  + If the action is 'MOVE <box> <point>', <box> will be on point <point>\n"
                "  + If the action is 'WAIT', the robot moves nothing\n"
                '  + Boxes that are not moved: [], their points should not change\n'
                '2. [Prediction Conclusion] Conclude the [Prediction] based on the [Action Forward Rule]\n'
                'Example:\n[State] ...\n[Action] ...\n[Prediction] is:\n[State] ...')

    def get_prediction_constrains(self):
        return (CHECK_INTRO.format(what='Prediction')
                + '1. [Header Check] A header titled [State] -> A header titled [Box Positions] -> one line per box: []\n'
                  f"2. [Order Check] Boxes should be listed in this order: {', '.join(self.boxes)}: []\n"
                  "3. [MOVE Rule Check] For each action MOVE <box> <point>: the line of <box> in the prediction is [], it should be '<box> is on point <point>': []\n"
                  '4. [Other Box Check] For each box that is not moved: its line in the prediction should be the same as in the state: []\n')
