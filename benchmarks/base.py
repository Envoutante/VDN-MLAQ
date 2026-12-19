"""文字环境的公共部分：状态与动作的文字往返、执行校验、对话规则。

每个环境给出精确的转移规则（transition），提示词与 Sort 的写法一致。MLAQ 与 C² 的
DialogModelPrompter 只依赖这里的接口，因此各算法版本共用同一套环境、提示和案例。
"""
import json
import re
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent / 'cases'

DIALOG_RULES = """Think step-by-step about the task and others' response. Carefully check and correct them if they made a mistake.
Improve your plans if given [Environment Feedback]

When you respond, tell others about your goal and all constraints. Respond very concisely but informatively, and do not repeat what others have said.
Discuss with others to come up with the best plan.
Propose exactly one action for yourself at the **current** round, select from [Action Options]
End your response by either:
1) output PROCEED, if the plans require further discussion.
or
2) output EXECUTE and the final plan, if everyone has made proposals and got approved, the final plan must strictly follow [Action Output Instructions]!

* An agent cannot make final decisions without getting approval from the other agents. The final plan must be approved by all agents before execution.
"""

CHECK_INTRO = ("[Detailed Constraints for {what}]\nCheck the following constraints one by one: 1, 2... Do not forget any constraint! "
               "Repeat each constraint, fill in the blanks '[]' with the true values, and give the line conclusion (yes/no/not applicable).\n")


class TextTask:
    key = ''               # 案例文件前缀
    name = ''              # 输出目录名，须含 'dialog'
    agent_names = ()
    multi_goal = False     # 各案例的目标是否不同
    # 评审（C²）用到的任务说明
    review_hint = ''       # 该看什么
    action_format = ''     # 单个机器人动作的写法
    plan_checks = 'the rules above'
    max_plan_steps = 16    # 修正路线的长度上限（Sort 为 8）；最长任务 12 步

    def __init__(self, map_name):
        self.load(map_name)

    def load(self, map_name):
        """切换到一张地图（Blocks World 为一种步长）及其案例。"""
        self.map_name = map_name
        self.setup(map_name)
        self.robot_name_map = {agent: agent for agent in self.agent_names}
        path = CASES_DIR / f'{self.key}_{map_name}.json'
        self.cases = json.loads(path.read_text(encoding='utf-8'))['cases'] if path.exists() else []
        self.case_number = len(self.cases)
        self.optimal_steps = None
        self.state = self.goal = self.target_state_desp = None

    # ---------- 环境动力学 ----------
    def setup(self, map_name):
        """读入地图。"""

    def transition(self, state, joint):
        """返回 (下一状态, 违规说明列表)；joint 为 {机器人: 规范化动作}。"""
        raise NotImplementedError

    def options(self, state, agent):
        """单个机器人在该状态下可尝试的规范化动作（供求最短步数与离线测试使用）。"""
        raise NotImplementedError

    def decode(self, raw):
        """案例文件中的 JSON 值 -> 状态。"""
        return tuple(raw)

    def reset(self, case_id):
        case = self.cases[case_id]
        self.state, self.goal = self.decode(case['start']), self.decode(case['goal'])
        self.optimal_steps = case['optimal_steps']
        self.target_state_desp = self.render(self.goal)
        return self.state

    def step(self, action_text):
        next_state, problems = self.transition(self.state, self.parse_joint(action_text))
        if problems:
            raise ValueError('illegal action reached the simulator: ' + ' '.join(problems))
        self.state = next_state
        done = next_state == self.goal
        return next_state, float(done), done, {}

    def get_task_feedback(self, action_text):
        """执行前的规则检查，接口与 TextFeedbackManager 一致。"""
        try:
            _, problems = self.transition(self.state, self.parse_joint(action_text))
        except ValueError as error:
            problems = [str(error)]
        return ' '.join(problems), {'dynamics_error': bool(problems), 'task_error': False}

    # ---------- 文字 <-> 状态 / 动作 ----------
    def render(self, state):
        raise NotImplementedError

    def parse_state(self, text):
        """从模型回复中读出状态；缺项时返回 None。同一对象多次出现时以最后一次为准。"""
        raise NotImplementedError

    def parse_command(self, text):
        """单个机器人的动作 -> 规范写法；无法识别时返回 None。"""
        raise NotImplementedError

    def joint_text(self, joint):
        return 'EXECUTE\n' + ''.join(f'NAME {agent} ACTION {joint[agent]}\n' for agent in self.agent_names)

    def parse_joint(self, action_text):
        joint = {}
        for line in action_text.split('\n'):
            match = re.match(r'\s*NAME\s+(\S+)\s+ACTION\s+(.*\S)', line)
            if match and match.group(1) in self.agent_names:
                command = self.parse_command(match.group(2))
                if command is None:
                    raise ValueError(f"{match.group(1)}'s action '{match.group(2)}' is not one of the [Action Options].")
                joint[match.group(1)] = command
        missing = [agent for agent in self.agent_names if agent not in joint]
        if missing:
            raise ValueError(f"No action was given for {', '.join(missing)}.")
        return joint

    def process_action(self, response):
        """对话末尾的联合动作 -> 规范文本。能识别的动作写成规范形式，识别不了的原样保留，交给检查器。"""
        if 'ERROR' in response:
            return 'ERROR\n'
        lines = {}
        for line in re.sub('[*`]', '', response).split('\n'):  # 去掉 Markdown 标记
            match = re.search(r'NAME\s+(\w+)\s+ACTION\s+(.*\S)', line)
            if match and match.group(1) in self.agent_names:
                lines[match.group(1)] = self.parse_command(match.group(2)) or match.group(2).strip()
        if len(self.agent_names) == 1 and not lines:
            return 'ERROR\n'
        return self.joint_text({agent: lines.get(agent, 'WAIT') for agent in self.agent_names})

    def process_state(self, response):
        state = self.parse_state(re.sub('[*`]', '', response))
        return 'ERROR' if state is None else self.render(state)

    # ---------- MLAQ 提示词接口 ----------
    def get_obs(self):
        return self.state

    def get_state_prompt(self, obs):
        return self.render(obs)

    def get_target_prompt(self, obs=None):
        return self.target_state_desp

    def get_initial_information(self):
        return f'{self.name} {self.map_name}'

    def if_fail(self, state_desp):
        return False

    def get_action_space_prompt(self):
        return self.get_action_prompt()

    def action_template(self):
        return 'EXECUTE\n' + ''.join(f'NAME {agent} ACTION <action>\n' for agent in self.agent_names)

    def others(self, agent):
        return ', '.join(name for name in self.agent_names if name != agent)

    def get_check_tail(self):
        return {'predicting': '[Start]\n1. [Header Check] ...\n...\n[Conclusion] ...',
                'action': '[Start]\n1. [Line Number Check] ...\n...\n[Conclusion] ...'}

    # ---------- 评审提示（C²） ----------
    def review_context(self):
        return ('Read the execution log. Could the robots reach the same goal in fewer steps?\n' + self.review_hint
                + ' Suggest the exact move and any\nteammate move it depends on. Use completed moves as evidence and treat '
                  'alternatives as untested.\n\n' + self.rules() + '\n')

    def rules(self):
        raise NotImplementedError


def line_format_checks(agents):
    """动作检查里三条与任务无关的格式约束。"""
    words = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}
    count = len(agents)
    return (f'1. [Line Number Check] The line of the actions should be equal to {words[count]}: []\n'
            f"2. [Agent Order Check] The order of the agents' actions should be {', '.join(agents)}: []\n"
            f'3. [WAIT Number Check] The number of WAIT actions should be less than or equal to {words[count - 1]}: []\n')


def last_int(pattern, text):
    """pattern 最后一次出现时第一个捕获组的整数值，没有则为 None。"""
    found = re.findall(pattern, text)
    return int(found[-1]) if found else None
