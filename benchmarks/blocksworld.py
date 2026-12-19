"""Blocks World（4 块积木、一只手）：案例取自仓库自带的 full_data，每个步长取前 30 例。

状态文字与 MLAQ 原实现相同；动作改写为单机器人的联合动作格式（NAME Bob ACTION ...），
从而与其他任务共用对话规划器。状态用四块积木各自的支撑物表示：'table'、'hand' 或另一块积木。
"""
import re

from benchmarks.base import CHECK_INTRO, TextTask

BLOCKS = ('blue block', 'orange block', 'red block', 'yellow block')
COLOR = r'(blue|orange|red|yellow) block'


class BlocksWorldTask(TextTask):
    key = 'blocksworld'
    name = 'blocksworld_dialog'
    agent_names = ('Bob',)
    multi_goal = True
    action_format = 'PICK UP <block>, UNSTACK <block>, PUT DOWN <block> or STACK <block> ON <target>'
    plan_checks = 'the conditions of each action'
    review_hint = ('Even if it succeeded, check for detours: a block that was put down although it could go straight to its\n'
                   'final place, or a block that was moved although it was already in its final place.')

    # ---------- 动力学 ----------
    def transition(self, state, joint):
        on, action, problems = dict(zip(BLOCKS, state)), joint['Bob'], []
        held = next((block for block in BLOCKS if on[block] == 'hand'), None)
        covered = set(on.values())
        if action.startswith(('PICK UP ', 'UNSTACK ')):
            block = action.split(' ', 2)[2] if action.startswith('PICK UP ') else action.split(' ', 1)[1]
            if held is not None:
                problems.append(f'The hand is not empty, it is holding {held}.')
            if block in covered:
                problems.append(f'{block} has another block on it.')
            if action.startswith('PICK UP ') and on[block] != 'table':
                problems.append(f'{block} is not on the table, so it cannot be PICKed UP.')
            if action.startswith('UNSTACK ') and on[block] in ('table', 'hand'):
                problems.append(f'{block} is not on another block, so it cannot be UNSTACKed.')
            on[block] = 'hand'
        else:
            if action.startswith('PUT DOWN '):
                block, target = action.split(' ', 2)[2], 'table'
            else:
                block, target = action.split(' ', 1)[1].split(' ON ')
                if target in covered:
                    problems.append(f'{target} has another block on it, so nothing can be STACKed ON it.')
                if target in (block, held):
                    problems.append(f'{block} cannot be STACKed ON {target}.')
            if held != block:
                problems.append(f'{block} is not in the hand.')
            on[block] = target
        return tuple(on[block] for block in BLOCKS), problems

    def options(self, state, agent):
        return ([f'PICK UP {block}' for block in BLOCKS] + [f'UNSTACK {block}' for block in BLOCKS]
                + [f'PUT DOWN {block}' for block in BLOCKS]
                + [f'STACK {block} ON {target}' for block in BLOCKS for target in BLOCKS if block != target])

    # ---------- 文字 ----------
    def render(self, state):
        held = next((block for block, support in zip(BLOCKS, state) if support == 'hand'), None)
        return ('[State]\n[Hand State]\n' + (f'Holding {held}\n' if held else 'Empty\n') + '[Block States]\n'
                + ''.join(f"{block}: {'in hand' if support == 'hand' else 'on ' + support}\n" for block, support in zip(BLOCKS, state)))

    def parse_state(self, text):
        text = text[text.rfind('[State]'):] if '[State]' in text else text
        state = []
        for block in BLOCKS:
            found = re.findall(rf'{block}: (in hand|on table|on {COLOR})', text)
            if not found:
                return None
            support = found[-1][0]
            state.append('hand' if support == 'in hand' else support[3:])
        held = [block for block, support in zip(BLOCKS, state) if support == 'hand']
        hand = re.findall(rf'(?m)^\s*(Empty|Holding (?:{COLOR}))', text)
        if len(held) > 1 or not hand or hand[-1][0] != (f'Holding {held[0]}' if held else 'Empty'):
            return None  # 手的状态与积木状态不一致
        return tuple(state)

    def parse_command(self, text):
        for pattern, form in ((rf'PICK UP\s+(?:the\s+)?{COLOR}', 'PICK UP {} block'), (rf'UNSTACK\s+(?:the\s+)?{COLOR}', 'UNSTACK {} block'),
                              (rf'PUT DOWN\s+(?:the\s+)?{COLOR}', 'PUT DOWN {} block'),
                              (rf'\bSTACK\s+(?:the\s+)?{COLOR}\s+ON\s+(?:the\s+)?{COLOR}', 'STACK {} block ON {} block')):
            match = re.search(pattern, text, flags=re.I)
            if match:
                return form.format(*(color.lower() for color in match.groups()))
        return None

    # ---------- 提示词 ----------
    def goal_text(self):
        return '; '.join(f'{block} on {support}' for block, support in zip(BLOCKS, self.goal)) + '; hand empty'

    def rules(self):
        return ('[Rules]\nThere are four blocks (blue block, orange block, red block, yellow block), a table, and one hand that holds at most one block.\n'
                '- PICK UP <block>: only if the hand is empty, <block> is on the table and no block is on it. Afterwards the hand holds <block>.\n'
                '- UNSTACK <block>: only if the hand is empty, <block> is on another block and no block is on it. Afterwards the hand holds <block>.\n'
                '- PUT DOWN <block>: only if the hand holds <block>. Afterwards <block> is on the table and the hand is empty.\n'
                '- STACK <block> ON <target>: only if the hand holds <block> and no block is on <target>. Afterwards <block> is on <target> and the hand is empty.\n'
                f'Goal: {self.goal_text()}.\n')

    def get_action_prompt(self):
        return ('[Action Options]\n- PICK UP <block>\n- UNSTACK <block>\n- PUT DOWN <block>\n- STACK <block> ON <target>\n\n'
                '[Action Template]\nEXECUTE\nNAME Bob ACTION <action>\n\n'
                "[Action Output Instructions]\nCommence the output with 'EXECUTE'. Follow with exactly one action line.\n"
                "Example:\n'EXECUTE\nNAME Bob ACTION STACK blue block ON red block'\n\n" + self.rules())

    def get_agent_prompt(self, state_desp, agent_name):
        return ('You are robot Bob. You rearrange the blocks with one hand, one action per round.\n\n'
                'At current round:\n' + '\n'.join(state_desp.strip().split('\n')[1:]) + '\n\n'
                '[Target State]\n' + '\n'.join(self.target_state_desp.strip().split('\n')[1:]) + '\n\n'
                'Tip 1: A block that has other blocks on it cannot be moved. The blocks above it have to be moved first.\n'
                'Tip 2: Stacks are built from the bottom. A block can only go to its final place when the block below it is already in its final place.\n'
                'Tip 3: In order to reduce the total number of steps, avoid moves that have to be undone later.\n'
                'Think step-by-step about the task.\nImprove your plans if given [Environment Feedback]\n\n'
                'Propose exactly one action for the **current** round, select from [Action Options]\n'
                'End your response with EXECUTE and the action. It must strictly follow [Action Output Instructions]!\n')

    def get_policy_tail(self):
        return '\nThe current state is ..., the target state is ..., Since ...'

    def get_task_prompt(self):
        return f'[Task Description]\nTask: Rearrange the blocks on the table\nObjective: {self.goal_text()}.\n'

    def get_action_constrains(self, state_desp):
        state = self.parse_state(state_desp)
        above = {block: next((upper for upper, support in zip(BLOCKS, state) if support == block), None) for block in BLOCKS}
        return (CHECK_INTRO.format(what='Action')
                + '1. [Line Number Check] There should be exactly one action line: []\n'
                  '2. [PICK UP Check] For PICK UP <block>: the hand should be empty: []. <block> should be on the table: []. No block should be on <block>: []\n'
                  '3. [UNSTACK Check] For UNSTACK <block>: the hand should be empty: []. <block> should be on another block: []. No block should be on <block>: []\n'
                  '4. [PUT DOWN Check] For PUT DOWN <block>: the hand should be holding <block>: []\n'
                  '5. [STACK Check] For STACK <block> ON <target>: the hand should be holding <block>: []. No block should be on <target>: []\n'
                  '[Block Above]\n' + '\n'.join(f'{block}: {above[block]}' for block in BLOCKS) + '\n')

    def get_state_space_prompt(self):
        return ('[State Space Definition]\nThe state lists the hand and every block.\n\n' + self.get_state_template() + '\n\n'
                '[Detailed Constraints for State]\n'
                '1. [Title Check] A header titled [State], then [Hand State] with one line, then [Block States] with four lines\n'
                '2. [Hand Check] The hand state is "Empty" or "Holding <block>"\n'
                f"3. [Block Check] One line per block, in this order: {', '.join(BLOCKS)}. "
                'Each line is "<block>: on table", "<block>: on <another block>" or "<block>: in hand"\n')

    def get_state_template(self):
        return '[State]\n[Hand State]\n<hand state>\n[Block States]\n' + '\n'.join(f'{block}: <block state>' for block in BLOCKS)

    def get_predicting_prompt(self):
        return ('[Predicting Instruction]\n'
                'You will be provided with the [State] and the [Action]. Think step by step to output the [Prediction] of the next [State]. '
                'The format of the [Prediction] should follow the [Detailed Constraints for State]\n'
                '1. [Action Forward Rule] List the action: []\n'
                '  + PICK UP <block> or UNSTACK <block>: <block> is "in hand" and the hand state is "Holding <block>"\n'
                '  + PUT DOWN <block>: <block> is "on table" and the hand state is "Empty"\n'
                '  + STACK <block> ON <target>: <block> is "on <target>" and the hand state is "Empty"\n'
                '  + The state of all other blocks does not change\n'
                '2. [Prediction Conclusion] Conclude the [Prediction] based on the [Action Forward Rule]\n'
                'Example:\n[State] ...\n[Action] ...\n[Prediction] is:\n[State] ...')

    def get_prediction_constrains(self):
        return (CHECK_INTRO.format(what='Prediction')
                + '1. [Header Check] [State] -> [Hand State] -> one line -> [Block States] -> four block lines: []\n'
                  f"2. [Order Check] Blocks should be listed in this order: {', '.join(BLOCKS)}: []\n"
                  '3. [PICK UP and UNSTACK Rule Check] For PICK UP <block> or UNSTACK <block>: <block> should be "in hand" and the hand state "Holding <block>": []\n'
                  '4. [PUT DOWN Rule Check] For PUT DOWN <block>: <block> should be "on table" and the hand state "Empty": []\n'
                  '5. [STACK Rule Check] For STACK <block> ON <target>: <block> should be "on <target>" and the hand state "Empty": []\n'
                  '6. [Other Block Check] The state of every other block should not change: []\n')
