import os
import re
import json
import copy
import time
import shutil
import torch
import openai
import tiktoken
import os.path as path
from pathlib import Path
from typing import Dict
from datetime import datetime

from prompting.lang_tree import LangTree, preprocess_state, preprocess_action, parse_joint_action
from prompting.certified import apply_to_temp_tree, memory_route
from prompting.paths import exp_output_dir
from llm_options import request_kwargs
from prompting.trajectory_feedback import TrajectoryFeedback
from tools.minimax_quota import handle_api_error
from tools.llm_retry import stream_failed, wait_before_retry
from tools.q_consistency import QConsistencyRecorder
from rocobench.envs import EnvState

# assert os.path.exists("openai_key.json"), "Please put your OpenAI API key in a string in robot-collab/openai_key.json"
# OPENAI_KEY = str(json.load(open("openai_key.json")))
# openai.api_key = OPENAI_KEY


PATH_PLAN_INSTRUCTION = """
[Path Plan Instruction]
Each <coord> is a tuple (x,y,z) for gripper location, follow these steps to plan:
1) Decide target location (e.g. an object you want to pick), and your current gripper location.
2) Plan a list of <coord> that move smoothly from current gripper to the target location.
3) The <coord>s must be evenly spaced between start and target.
4) Each <coord> must not collide with other robots, and must stay away from table and objects.  
[How to Incorporate [Environment Feedback] to improve plan]
    If IK fails, propose more feasible step for the gripper to reach. 
    If detected collision, move robot so the gripper and the inhand object stay away from the collided objects. 
    If collision is detected at a Goal Step, choose a different action.
    To make a path more evenly spaced, make distance between pair-wise steps similar.
        e.g. given path [(0.1, 0.2, 0.3), (0.2, 0.2. 0.3), (0.3, 0.4. 0.7)], the distance between steps (0.1, 0.2, 0.3)-(0.2, 0.2. 0.3) is too low, and between (0.2, 0.2. 0.3)-(0.3, 0.4. 0.7) is too high. You can change the path to [(0.1, 0.2, 0.3), (0.15, 0.3. 0.5), (0.3, 0.4. 0.7)] 
    If a plan failed to execute, re-plan to choose more feasible steps in each PATH, or choose different actions.
"""


class DialogModelPrompter:
    """
    Each round contains multiple prompts, query LLM once per each agent
    """
    LABEL_FREE = True        # v7：执行之前不读取标注最优步数（自检据此核对）
    ASKS_WITHOUT_PROGRESS = 3  # 路线连续几次询问没有变短就先回到想象
    MAX_LLM_ROUNDS = 7       # 已有路线时，调用过规划模型的想象轮数上限（与 MLAQ 的 round_index >= 8 相同）
    MAX_IDLE_ROUNDS = 30     # 连续多少轮全程只走记忆就停止
    SKIP_FINAL_REVIEW = True # 没有下一次执行时不再评审（供 runner 读取）
    GOAL_AWARE = True        # 已知动作按当前目标判断是否禁用

    def __init__(
            self,
            env, parser, feedback_manager,
            epoch_id=0,
            data_dir: str = "data",
            max_tokens: int = 512,
            debug_mode: bool = False,
            use_waypoints: bool = False,
            robot_name_map: Dict[str, str] = {"panda": "Bob"},
            num_replans: int = 3,
            max_calls_per_round: int = 10,
            use_history: bool = True,
            use_feedback: bool = True,
            temperature: float = 0,
            llm_source: str = "gpt-4",
            load: bool = False,
            skip_check_memory: bool = False,
            algo: str = 'mlaq',     # 固定算法标记，仅保留旧调用兼容
            compare_q: bool = False,  # 旁路记录两套 Q 与动作选择的一致性（见 tools/q_consistency.py）
    ):
        self.max_tokens = max_tokens
        self.debug_mode = debug_mode
        self.use_waypoints = use_waypoints
        self.use_history = use_history
        self.use_feedback = use_feedback
        self.robot_name_map = robot_name_map
        self.robot_agent_names = list(robot_name_map.values())
        self.trajectory_feedback = TrajectoryFeedback(self.robot_agent_names)
        self.algo = 'mlaq'   # "mlaq"(值迭代) / "vdn-mlaq"(遍历式 VDN)
        # 旁路记录器：只读树、不写节点属性，关闭时为 None（不产生任何开销）
        self.q_recorder = QConsistencyRecorder() if compare_q else None
        self.num_replans = num_replans
        self.env = env
        self.feedback_manager = feedback_manager
        self.parser = parser
        self.round_history = []
        self.failed_plans = []
        self.latest_chat_history = []
        self.max_calls_per_round = max_calls_per_round
        self.temperature = temperature
        self.llm_source = llm_source
        self.memory_path = path.join(exp_output_dir(self.env.name, epoch_id, data_dir), 'memory.pth')

        self.skip_check_memory = skip_check_memory
        self.state_desp = None

        self.token_encoder = tiktoken.get_encoding("cl100k_base")
        self.last_end_step = 100

        # add the assumed tokens of each round into this list
        self.consumed_token = {
            'input_token': [],
            'output_token': []
        }
        # this memory ratio is used to statistics the calling frequency of the memory's transition data
        self.memory_ratio = {
            'llm_count': [],
            'memory_count': []
        }
        # this dict is used for temporary storage of the assumed tokens of each round
        self.temp_consumed_token = {
            'input_token': 0,
            'output_token': 0
        }
        self.temp_memory_ratio = {
            'llm_count': 0,
            'memory_count': 0
        }

        if load:
            try:
                self.memory = torch.load(self.memory_path)
            except:
                self.memory = {
                    'prediction': {},
                    'policy': {},
                }
        else:
            self.memory = {
                'prediction': {},
                'policy': {},
            }

        self.temporary_memory = {
            'prediction': {},
            'policy': {},
        }

        self.epoch_id = epoch_id
        self.state = None
        self.action = None

        # 实例化永久语言树
        self.lang_tree = LangTree(
            load=load,
            if_temp_tree=False,
            tree_path=path.join(exp_output_dir(self.env.name, epoch_id, data_dir), 'lang_tree.pth'),
            agent_names=self.robot_agent_names,
        )

        self.temp_lang_tree = LangTree(load=False, if_temp_tree=True, agent_names=self.robot_agent_names)
        self.case_dir, self.simulate_save_dir, self.interact_save_dir = None, None, None
        self.round_save_dir, self.env_round_save_dir = None, None
        self.round_index = 1
        self.env_round_index = 1
        self.interaction_failure = 0
        self.imagination_failure = 0
        self.env_replans = 0
        self.query_tag = ''  # 查询文件名前缀

        assert llm_source in ["gpt-4", "gpt-3.5-turbo", 'gpt-4-1106-preview', 'gpt-4-0125-preview',  "claude", "deepseek-v4-flash", "deepseek-v4-pro", "MiniMax-M3", "gpt-6.1-sol"], \
            f"llm_source must be one of [gpt4, gpt-3.5-turbo, gpt-4-1106-preview, gpt-4-0125-preview, claude, deepseek-v4-flash, deepseek-v4-pro, MiniMax-M3], got {llm_source}"

    """
    --------------------------------------- 语言树管理 (起) ---------------------------------------
    """

    # ===== Q 一致性旁路记录（--compare_q 开启时才生效；逻辑在 tools/q_consistency.py）=====
    def _qcompare(self, tree, *, owner=None, ucb=False, loop=20):
        """主算法算完后，只在副本上计算对照算法；不计入主算法耗时。"""
        if self.q_recorder is None:
            return
        try:
            self.q_recorder.observe_compute(
                tree, self.algo, self.env.target_state_desp,
                owner=owner, ucb=ucb, loop=loop)
        except Exception as e:
            self.log(f'[q_consistency] comparison failed: {e}')

    def _qrec(self, tree, state, phase, actual_action, site=None, ucb=False,
              without_virtual=False, owner=None):
        """记录一次 get_best：两套 Q/UCB + 各自选中的动作。记录失败不影响实验。"""
        if self.q_recorder is None:
            return
        if site is None:
            import sys as _sys
            site = _sys._getframe(1).f_code.co_name   # 调用点所在函数名
        try:
            self.q_recorder.record_get_best(tree, state, phase, site,
                                            algo=self.algo, actual_action=actual_action,
                                            owner=owner, ucb=ucb,
                                            without_virtual=without_virtual)
        except Exception as e:
            self.log(f'[q_consistency] record_get_best failed: {e}')

    def finish_q_consistency(self):
        """case 收尾：整棵树的 Q 表 → <case_dir>/q_consistency.xlsx"""
        if self.q_recorder is None:
            return None
        try:
            self.q_recorder.record_case_end(self.lang_tree, algo=self.algo)
        except Exception as e:
            self.log(f'[q_consistency] case_end snapshot failed: {e}')
        try:
            return self.q_recorder.finish_case(self.lang_tree)
        except Exception as e:
            self.log(f'[q_consistency] export failed: {e}')
            return None

    def check_path_exist(self, state_desp, target_state_desp):
        """
        判断永久树中是否存在从当前状态到目标状态的最优轨迹
        本版本使用 MLAQ 原有的状态价值判断。
        """
        pass
        # MLAQ（值迭代）
        lang_tree = copy.deepcopy(self.lang_tree)  # 深拷贝 (避免影响永久树上的 value 值)
        state_node = lang_tree.get_node(state_desp)  # 根据状态描述获取当前节点
        target_state_desp_node = lang_tree.get_node(target_state_desp)  # 根据状态描述获取目标节点
        if target_state_desp_node is None or state_node is None:
            return False
        lang_tree.compute_values(target_state=target_state_desp, loop=10)
        self._qcompare(lang_tree, owner=self.lang_tree, loop=10)
        return state_node.value > 0.5

    def initial_temp_lang_tree(self, state_desp, target_state_desp):
        """
        初始化临时语言树
        检查永久树中是否存在最优轨迹，若有则在临时树里添加，并计算 UCB 值
        """
        self.temp_lang_tree = LangTree(load=False, if_temp_tree=True, agent_names=self.robot_agent_names)  # 创建临时语言树

        self.temp_lang_tree.build_virtual_node(state_desp)  # 为初始状态节点创建虚拟子节点
        self.temp_lang_tree.get_node(state_desp).visit_num += 1

        # 判断是否存在最优轨迹
        path_exist = self.check_path_exist(state_desp, target_state_desp=target_state_desp)  # 在语言树上粗略计算状态价值
        
        # 若从初始状态到目标状态存在最优轨迹，则把该轨迹复制到临时语言树上
        if path_exist:
            self.lang_tree.compute_values(target_state=preprocess_state(target_state_desp), loop=20)

            self._qcompare(self.lang_tree)

            # 把永久树上的最优轨迹复制到临时树上
            reach_target = False
            while not reach_target:
                state_node = self.lang_tree.get_node(preprocess_state(state_desp))  # 在永久树上找到初始状态对应的节点
                action, next_state_node = state_node.get_best()
                self._qrec(self.lang_tree, state_node.state, 'imagine', action)

                # 把 (s, a, s') 复制到临时树上
                self.temp_lang_tree.update(transition=[state_node.state, action, next_state_node.state])  # 把 (s, a, s') 加入到临时树上
                self.temp_lang_tree.build_virtual_node(next_state_node.state)  # 为 s' 创建虚拟子节点
                self.temp_lang_tree.get_node(next_state_node.state).visit_num += 1

                state_desp = next_state_node.state  # 指针移动到下一节点

                # 判断是否到达目标状态节点
                if preprocess_state(state_desp) == preprocess_state(target_state_desp):
                    reach_target = True

                    self.temp_lang_tree.update(transition=[state_desp, 'nothing', 'Success'])
                    self.temp_lang_tree.remove_node(state_desp, 'action_virtual', virtual=True)  # 移除目标状态节点的虚拟子节点
                    success_node = self.temp_lang_tree.get_node('Success')
                    success_node.visit_num += 1
                    success_node.value = 1

            self.temp_lang_tree.compute_ucb_values(loop=20)
            self._qcompare(self.temp_lang_tree, ucb=True)

    def fill_temp_lang_tree(self, state_desp, target_state_desp):
        """
        填充临时语言树
        检查永久树中是否存在新发现的最优轨迹，若有则在临时树里覆盖或添加，并刷新 UCB 值
        """
        self.temp_lang_tree.build_virtual_node(state_desp)
        # 若对临时树中来说是新节点，则将其 visit_num 置为 1
        if self.temp_lang_tree.get_node(state_desp).visit_num == 0:
            self.temp_lang_tree.get_node(state_desp).visit_num = 1

        # 判断是否存在最优轨迹
        path_exist = self.check_path_exist(state_desp, target_state_desp=target_state_desp)

        # 若从当前状态到目标状态存在最优轨迹，则把该轨迹复制到临时语言树上
        if path_exist:
            self.lang_tree.compute_values(target_state=preprocess_state(target_state_desp), loop=20)

            self._qcompare(self.lang_tree)

            # 把永久树上的最优轨迹复制到临时树上
            reach_target = False
            while not reach_target:
                state_node = self.lang_tree.get_node(preprocess_state(state_desp))  # 在永久树上找到当前状态对应的节点
                action, next_state_node = state_node.get_best()
                self._qrec(self.lang_tree, state_node.state, 'imagine', action)

                self.temp_lang_tree.update(transition=[state_node.state, action, next_state_node.state])  # 把 (s, a, s') 加入到临时树上
                self.temp_lang_tree.build_virtual_node(next_state_node.state)  # 为 s' 创建虚拟子节点

                # 若对临时树中来说是新节点，则将其 visit_num 置为 1
                if self.temp_lang_tree.get_node(state_node.state).visit_num == 0:
                    self.temp_lang_tree.get_node(state_node.state).visit_num = 1
                if self.temp_lang_tree.get_node(next_state_node.state).visit_num == 0:
                    self.temp_lang_tree.get_node(next_state_node.state).visit_num = 1

                state_desp = next_state_node.state  # 指针移动到下一节点

                self.temp_memory_ratio['memory_count'] += 1  # 统计使用已知 transition 的次数

                if preprocess_state(state_desp) == preprocess_state(target_state_desp):
                    reach_target = True

                    self.temp_lang_tree.update(transition=[state_desp, 'nothing', 'Success'])
                    self.temp_lang_tree.remove_node(state_desp, 'action_virtual', virtual=True)
                    success_node = self.temp_lang_tree.get_node('Success')  # 移除目标状态节点的虚拟子节点
                    # 若对临时树中来说是新节点，则将其 visit_num 置为 1
                    if success_node.visit_num == 0:
                        success_node.visit_num += 1
                    success_node.value = 1

        apply_to_temp_tree(self, target_state_desp)  # cert：已认证状态不再调用 LLM，接入记忆中的最短路线
        self.temp_lang_tree.compute_ucb_values(loop=20)
        self._qcompare(self.temp_lang_tree, ucb=True)

    """
    --------------------------------------- 语言树管理 (终) ---------------------------------------
    """

    def get_end_step(self, target_state_desp):
        """
        计算最优轨迹的步数，若不存在最优轨迹则返回 100
        仅用于效率评估
        """
        self.temp_lang_tree.build_virtual_node(self.state_desp)
        path_exist = self.check_path_exist(self.state_desp, target_state_desp=target_state_desp)
        end_step = 0
        if path_exist:
            self.lang_tree.compute_values(target_state=preprocess_state(target_state_desp), loop=20)
            self._qcompare(self.lang_tree)
            reach_target = False
            state_desp = self.state_desp
            while not reach_target:
                state_node = self.lang_tree.get_node(preprocess_state(state_desp))
                action, next_state_node = state_node.get_best()
                self._qrec(self.lang_tree, state_node.state, 'evaluation', action)
                end_step += 1
                state_desp = next_state_node.state

                if preprocess_state(state_desp) == preprocess_state(target_state_desp):
                    reach_target = True

        if end_step == 0:
            end_step = 100
        else:
            return end_step

    def round_reset(self):
        self.state = None
        self.action = None
        self.temporary_memory = copy.deepcopy(self.memory)  # 重置临时 memory

    def case_reset(self):
        self.cert_counts = {'virtual_removed': 0, 'adopted_edges': 0}  # cert：本 case 的认证统计
        self.known_action_rejections = 0  # 本 case 中因重复已知动作被退回的提案数
        self.trajectory_feedback.reset(self.case_dir)
        self.advice_attempts = {}  # v3：(状态, 建议版本) -> 按建议强制扩展的次数
        self.advised_tried = set()  # v4：本 case 已验证过的 (状态, 建议联合动作)
        self.interaction_failure = 0
        self.imagination_failure = 0
        self.env_replans = 0
        self.last_end_step = 100
        self.lang_tree.q_time = {'total': 0.0, 'calls': 0}   # 清零本 case 的"算 Q/V 值"计时

        # 获取永久记忆 (包含 policy 和 prediction 错误历史) 的副本 (避免在测试用例中修改永久记忆)
        self.temporary_memory = copy.deepcopy(self.memory)

        # 用于统计每个用例中 LLM 想象所耗 token 数量
        self.consumed_token = {
            'input_token': [],
            'output_token': []
        }
        # 用于统计每个用例中 LLM 想象次数和复用 memory 的次数
        self.memory_ratio = {
            'llm_count': [],
            'memory_count': []
        }

        self.round_index = 1  # 想象轮次的目录编号
        self.llm_rounds = 0  # v7：本 case 调用过规划模型的想象轮数，决定何时停止想象
        self.idle_rounds = 0  # v7：连续没有调用规划模型的轮数
        self.state_desp = None

        # 旁路记录：开启一个新 case 的 Q 一致性记录
        if self.q_recorder is not None:
            self.q_recorder.start_case(self.case_dir, self.env.target_state_desp)

    def get_summary(self):
        return copy.deepcopy(self.consumed_token), copy.deepcopy(self.memory_ratio)

    def _evaluate_with_retry(self, prompt):
        """评估超时或返回空内容时重试一次（v3）。"""
        response = ''
        for attempt in range(2):
            response = self.new_query_once(prompt, max_query=1, use_stream=True, evaluation=True)
            if response.strip():
                break
            self.trajectory_feedback.counts['evaluation_retries'] += 1
            self.trajectory_feedback.log('evaluation_retry', attempt=attempt + 1)
        return response

    def review_episode(self, episode, round_log):
        self.trajectory_feedback.review(
            self.env.target_state_desp,
            episode,
            round_log,
            self._evaluate_with_retry,
            round_save_dir=self.round_save_dir,
        )

    """
    --------------------------------------- 设置输出目录相关 ---------------------------------------
    """

    def set_case_dir(self, save_dir):
        assert save_dir is not None, "save_dir cannot be None"
        
        # 创建用例目录
        self.case_dir = save_dir
        if not os.path.exists(self.case_dir):
            os.makedirs(self.case_dir)

        # 在用例目录下创建 simulate 目录
        self.simulate_save_dir = path.join(self.case_dir, "simulate")
        if not os.path.exists(self.simulate_save_dir):
            os.makedirs(self.simulate_save_dir)

        # 在用例目录下创建 interact 目录
        self.interact_save_dir = path.join(self.case_dir, "interact")
        if not os.path.exists(self.interact_save_dir):
            os.makedirs(self.interact_save_dir)

    def set_round_dir(self, round_save_dir):
        assert round_save_dir is not None, "round_save_dir cannot be None"
        self.round_save_dir = round_save_dir
        if not os.path.exists(self.round_save_dir):
            os.makedirs(self.round_save_dir)

    def set_env_round_dir(self, env_round_save_dir):
        assert env_round_save_dir is not None, "env_round_save_dir cannot be None"
        self.env_round_save_dir = env_round_save_dir
        if not os.path.exists(self.env_round_save_dir):
            os.makedirs(self.env_round_save_dir)

    """
    --------------------------------------- 记录日志相关 ---------------------------------------
    """

    def log(self, message, file_name="/log.txt", if_test=False):
        if if_test:
            save_file_name = self.env_round_save_dir + file_name
        else:
            save_file_name = self.round_save_dir + file_name

        with open(save_file_name, "a") as f:
            f.write(message + "\n")

        print(message)

    """
    --------------------------------------- LLM 提示词相关 ---------------------------------------
    """
    def get_role_prompt(self, role: str, state=None, action=None, next_state=None, info=None) -> dict:
        # role: predictor, action_checker, prediction_checker, policy
        if role == 'predictor':
            prompt = self._get_predictor_prompt(state, action, info)
        elif role == 'action_checker':
            prompt = self._get_action_checker_prompt(state, action)
        elif role == 'prediction_checker':
            prompt = self._get_prediction_checker_prompt(state, action, next_state)
        else:
            raise ValueError(
                f"role must be one of ['predictor', 'action_checker', 'prediction_checker', 'policy'], got {role}"
            )

        return prompt

    def _get_predictor_prompt(self, state, action, info) -> dict:
        """
        LLM 预测下一状态 s' 的提示词
        """
        state_space_desp = self.env.get_state_space_prompt()
        memory_prompt = '[Prediction Mistakes]\n'
        if preprocess_state(state) in self.memory['prediction'].keys():
            for memory in self.memory['prediction'][preprocess_state(state)]:
                wrong_prediction, true_prediction = memory
                memory_prompt += (
                    f"In the current state and action, you have outputted a wrong prediction. The prediction is as follows:\n"
                    f"{wrong_prediction}\n"
                    f"The true (correct) prediction is:\n"
                    f"{true_prediction}\n"
                )
        else:
            memory_prompt += 'No prediction mistakes.'

        system_prompt = (
            f"You are a state predictor. You will be given a [State] and an [Action] as input. should predict the [State] after the [Action] is applied to the given [State]. You should follow the [Predicting Instruction] to predict the [State].\n"
            f"{self.env.get_predicting_prompt()}\n"
        )
        system_prompt = (
            f"{system_prompt}\n"
            f"The following lists the [State Space Definition].\n"
            f"{state_space_desp}\n"
            f"{memory_prompt}\n"
            f"{info['feedbacks']}\n"
            f"Follow the [Predicting Instruction] strictly and think step-by-step."
        )
        user_prompt = (
            f"Now, you should predict the next [State] after the following [Action] is applied to the given [State]. You have to follow the instructions strictly rather than your own thoughts.\n"
            f"{state}\n"
            f"{action}\n"
        )
        return {'system_prompt': system_prompt, 'user_prompt': user_prompt}

    def _get_action_checker_prompt(self, state: str, action: str) -> dict:
        """
        LLM 动作检查器
        """
        action_constrains = self.env.get_action_constrains(state)
        task_prompt = self.env.get_task_prompt()
        memory_prompt = '[Action Mistakes]\n'
        if preprocess_state(state) in self.memory['policy'].keys():
            for memory in self.memory['policy'][preprocess_state(state)]:
                wrong_action, feedback = memory
                memory_prompt += (
                    f"In the current state, you mistakenly believed that a wrong action was the correct one. The action is as follows:\n"
                    f"{wrong_action}\n"
                    f"The environment provides the [Feedback] as follows:\n"
                    f"{feedback}\n"
                )
        else:
            memory_prompt += 'No action mistakes.'

        system_prompt = (
            f"You are an action checker. You should check if the [Action] is valid based on the given [State].\n"
            f"You should follow the check instructions in [Detailed Constraints for Action] to check the [Action] step-by-step. Take the mistakes in the [Action Mistakes] into consideration.\n"
        )
        system_prompt = (
            f"{system_prompt}\n"
            f"The following lists the [Task Description], and [Detailed Constraints for Action]. \n"
            f"{task_prompt}\n"
            f"{action_constrains}\n"
            f"{memory_prompt}\n"
        )
        system_prompt += f"Follow the [Detailed Constraints for Action] strictly and think step-by-step, then give the [Conclusion]\n"

        user_prompt = (
            f"Now you should check the following [Action] based on the given [State]\n"
            f"{state}\n"
            f"{action}\n"
            f"{self.env.get_check_tail()['action']}\n"
        )
        return {'system_prompt': system_prompt, 'user_prompt': user_prompt}

    def _get_prediction_checker_prompt(self, state: str, action: str, prediction: str) -> dict:
        """
        LLM 预测检查器
        """
        memory_prompt = '[Prediction Mistakes]\n'
        search_feature = preprocess_state(state) + preprocess_action(action)
        if search_feature in self.memory['prediction'].keys():
            for memory in self.memory['prediction'][search_feature]:
                wrong_prediction, true_prediction = memory
                memory_prompt += (
                    f"In the current state and action, you mistakenly believed that a wrong prediction was the correct one. The prediction is as follows:\n"
                    f"{wrong_prediction}\n"
                    f"The true (correct) prediction is:\n"
                    f"{true_prediction}\n"
                )
        else:
            memory_prompt += 'No prediction mistakes.'

        system_prompt = (
            f"You are a prediction checker. You will receive a [State], an [Action], and the subsequent [Prediction].\n"
            f"You should follow the instructions in [Detailed Constraints for Prediction] to check if the [Prediction] is valid based on the given [State] and [Action]. Take the mistakes in the [Prediction Mistakes] into consideration.\n"
        )
        system_prompt = (
            f"{system_prompt}\n"
            f"{self.env.get_state_template()}\n"
            f"{self.env.get_prediction_constrains()}\n"
            f"{memory_prompt}\n"
        )
        system_prompt += f"Follow the [Detailed Constraints for Prediction] strictly and think step-by-step, then give the [Conclusion]\n"

        user_prompt = (
            f"Now you should check the following [Action] based on the given [State] \n"
            f"The original state is:\n"
            f"{state}\n"
            f"The action is:\n"
            f"{action}\n"
            f"The prediction is:\n"
            f"{prediction}\n"
            f"{self.env.get_check_tail()['predicting']}\n"
        )

        return {'system_prompt': system_prompt, 'user_prompt': user_prompt}

    def get_forbidden_action_prompt(self, agent: str, forbidden_actions: list):
        prompt = '[Forbidden Actions]\n'
        if len(forbidden_actions) == 0:
            prompt += 'No forbidden actions.'
        else:
            prompt += 'The following joint actions are forbidden:\n'
            for i, action in enumerate(forbidden_actions):
                prompt += '[Forbidden Action {}]\n If '.format(i + 1)
                agent_names = self.env.agent_names
                agent_action = action.split('\n')
                action_dict = {}
                for temp_agent in agent_names:
                    for temp_action in agent_action:
                        if temp_agent in temp_action:
                            action_dict[temp_agent] = temp_action

                logged_agens = []
                for temp_agent in agent_names:
                    if temp_agent == agent:
                        continue
                    else:
                        if len(logged_agens) != 0:
                            prompt += ', '
                        prompt += f'{temp_agent} chooses {action_dict[temp_agent]}'
                        logged_agens.append(temp_agent)

                prompt += f' simultaneously! Then, you cannot choose {action_dict[agent]}.\n'

        prompt += (
            '1. You should try your best to output an action that is not in the list above. However, if you insist on choosing a forbidden action, you can persuade other agents to modify their actions, but you need to pay attention to whether there is still an available action\n'
            '2. IMPORTANT: If there is no available action after 2 rounds of chat with other agents, you need to output an [ERROR]!!\n'
        )

        return prompt

    def _extract_action(self, action_prompt: str, info=None) -> str:
        prompt = (
            f"There is a description of an action space description and the action space definition as follows:\n"
            f"[----- Action Space Description Begin -----]\n"
            f"{self.env.get_action_space_prompt()}.\n"
            f"[----- Action Space Description End -----]\n"
            f"Now, I will provide you the decision process of the agent as follows:\n"
            f"[----- Decision Process Begin -----]\n"
            f"{action_prompt}\n"
            f"[----- Decision Process End -----]\n"
            f"Now, read the above paragraphs especially the conclusion, and help me to extract the [Action] in the format of [Action Space Definition]. If there is no action, please output [ERROR].\n"
            f"The only thing you should output is the [Action] and do not include any other information. Please note that do not include any marks like quotations."
        )
        response = self.new_query_once(prompt, use_stream=True, info=info)

        return response

    def _extract_state(self, state_prompt: str, info=None) -> str:
        prompt = (
            f"There is a description of a state space as follows:\n"
            f"[----- State Space Description Begin -----]\n"
            f"{self.env.get_state_space_prompt()}.\n"
            f"[----- State Space Description End -----]\n"
            f"Now, I will provide you the predicting process of the agent as follows:\n"
            f"[----- Predicting Process Begin -----]\n"
            f"{state_prompt}\n"
            f"[----- Predicting Process End -----]\n"
            f"Now, read the above paragraphs especially the conclusion, and help me to extract the [State] in the format of [State Space Definition].\n"
            f"The only thing you should output is the [State] and do not include any other information. Please note that do not include any marks like quotations."
        )
        response = self.new_query_once(prompt, use_stream=True, info=info)

        return response

    """
    --------------------------------------- LLM 调用相关 (起) ---------------------------------------
    """

    def compose_system_prompt(
            self,
            state_desp: str,
            agent_name: str,
            action_history = [],
            forbidden_actions = [],
            chat_history = [],  # chat from previous replan rounds
            current_chat = [],  # chat from current round, this comes AFTER env feedback
            feedback_history = []
    ) -> str:
        """
        组装系统提示词
        """
        # 获取动作空间描述
        action_desp = self.env.get_action_prompt()
        # 若使用中间路径点则需加入路径规划指令
        if self.use_waypoints:
            action_desp += PATH_PLAN_INSTRUCTION

        # 设置环境反馈作为提示词
        execute_feedback = ""
        if len(self.failed_plans) > 0:
            execute_feedback = "Plans below failed to execute, improve them to avoid collision and smoothly reach the targets:\n"
            execute_feedback += "\n".join(self.failed_plans) + "\n"

        # 获取角色提示词
        agent_prompt = self.env.get_agent_prompt(state_desp, agent_name)

        # 设置对话历史作为提示词
        chat_history = "[Previous Chat]\n" + "\n".join(chat_history) if len(chat_history) > 0 else ""

        # 设置系统提示词 = 动作空间描述 + 环境反馈 + 角色提示词 + 对话历史
        system_prompt = f"{action_desp}\n{execute_feedback}{agent_prompt}\n{chat_history}\n"

        # 设置 LLM Checker 反馈作为提示词
        if self.use_feedback and len(feedback_history) > 0:
            for i, feedback in enumerate(feedback_history):
                system_prompt += f"[Feedback {i + 1}]" + '\n'
                system_prompt += feedback['action'] + 'fails, and the feedback is:' + '\n'
                system_prompt += feedback['feedback'] + '\n'

        # 设置动作历史作为提示词
        if len(action_history) > 0:
            system_prompt += f"[Action History]\n"
            for i, action in enumerate(action_history):
                system_prompt += f"Round {i + 1}:\n{action}\n"

        # 设置禁用动作作为提示词
        if len(forbidden_actions) > 0:
            forbidden_action_prompt = self.get_forbidden_action_prompt(agent_name, forbidden_actions)
            system_prompt += forbidden_action_prompt

        # 设置当前对话作为提示词
        if len(current_chat) > 0:
            system_prompt += "[Current Chat]\n" + "\n".join(current_chat) + "\n"

        system_prompt += self.trajectory_feedback.advice_for_prompt(
            self.env.target_state_desp, state_desp, agent_name,
        )
        return system_prompt

    def new_query_once(self, prompt, max_query=10, use_stream=False, info=None, evaluation=False):
        """
        LLM 调用接口
        """
        if type(prompt) == str:
            # 注：MiniMax 等厂商要求 messages 里至少有一条 user 消息，
            # 只发 system 会报 "chat content is empty (2013)"；故 str 提示词按 user 发送
            messages = [
                {"role": "user", "content": prompt},
            ]
            input_str = prompt
        else:
            messages = [
                {"role": "system", "content": prompt['system_prompt']},
                {"role": "user", "content": prompt['user_prompt']},
            ]
            input_str = prompt['system_prompt'] + prompt['user_prompt']

        est_input_token = len(self.token_encoder.encode(input_str))  # API 未返回 usage 时的估算兜底

        start_time = time.time()
        usage = None
        requests = 0
        if use_stream:
            request_options = {'request_timeout': 180} if evaluation else {}  # v3：长执行日志的评估常超过 45 秒
            # 12/03：无 finish_reason 或无内容的流式回复视为传输失败，与异常一样退避重试（见 tools/llm_retry.py）。
            # 评审调用以前出错即放弃；健康接口下它从未出错（11/28–11/29 共 406 次），现在同样重试，
            # 以复现健康接口的条件。流式分支不再用 max_query，重试次数由 RETRY_WAITS 决定
            attempt = 0
            while True:
                response, usage = '', None
                finish_reason = None
                has_reasoning = False
                attempt_start = time.time()
                try:
                    requests += 1
                    stream = openai.ChatCompletion.create(
                        model=self.llm_source,
                        messages=messages,
                        **request_kwargs(self.llm_source, temperature=0.0),  # 推理模型改用默认温度与推理强度
                        stream=True,
                        stream_options={'include_usage': True},
                        **request_options)
                    for chunk in stream:
                        if 'usage' in chunk and chunk['usage']:
                            usage = chunk['usage']  # 末个 choices 为空的 chunk 携带 usage
                        if len(chunk['choices']) > 0:
                            choice = chunk['choices'][0]
                            delta = choice.get('delta') or {}  # 部分接口的流式分片不带 delta
                            if delta.get('content') is not None:
                                response += delta['content']
                            finish_reason = choice.get('finish_reason') or finish_reason
                            has_reasoning = has_reasoning or bool(delta.get('reasoning_content'))
                    failure = stream_failed(response, finish_reason)
                except Exception as e:
                    if evaluation:
                        self.trajectory_feedback.log('evaluation_api_error', error_type=type(e).__name__)
                        response = ''
                    else:
                        handle_api_error(e)
                    failure = f'{type(e).__name__} raised'
                if failure is None or not wait_before_retry(attempt, failure, time.time() - attempt_start):
                    break
                if evaluation:
                    self.trajectory_feedback.log('evaluation_transport_retry', attempt=attempt + 1, failure=failure)
                attempt += 1
            if evaluation:
                token_details = (usage or {}).get('completion_tokens_details') or {}
                self.trajectory_feedback.log(
                    'evaluation_stream', finish_reason=finish_reason, has_reasoning=has_reasoning,
                    reasoning_tokens=token_details.get('reasoning_tokens'), content_chars=len(response),
                )
        else:
            response, usage = None, None
            for _ in range(max_query):
                try:
                    requests += 1
                    resp = openai.ChatCompletion.create(
                        model=self.llm_source,
                        messages=messages,
                        **request_kwargs(self.llm_source, temperature=self.temperature,
                                         max_tokens=self.max_tokens),
                    )
                    response = resp['choices'][0]['message']["content"]
                    usage = resp['usage'] if 'usage' in resp else None
                    break
                except Exception as e:
                    handle_api_error(e)
                continue

        # token 统计：优先 API 真实 usage，缺失则回退 tiktoken 估算
        response = response or ''
        if usage:
            input_token = usage.get('prompt_tokens', est_input_token)
            output_token = usage.get('completion_tokens', len(self.token_encoder.encode(response)))
        else:
            input_token = est_input_token
            output_token = len(self.token_encoder.encode(response))

        end_time = time.time()
        print("Time elapsed: {:.2f}".format(end_time - start_time))

        if info is not None:
            assert 'role' in info.keys(), "info must have key 'role'"
            assert 'timestep' in info.keys(), "info must have key 'timestep'"
            assert 'id' in info.keys(), "info must have key 'id'"
            assert 'property' in info.keys(), "info must have key 'property'"
            save_dir = path.join(self.round_save_dir, f"timestep_{info['timestep']}")
            save_dir = path.join(save_dir, f"{info['role']}_query")
            save_dir = path.join(save_dir, f"trial_{self.query_tag}{info['id']}")
            if not path.exists(save_dir):
                os.makedirs(save_dir)

            with open(path.join(save_dir, "{}_prompt.txt".format(info['property'])), "w") as f:
                if type(prompt) == str:
                    f.write(prompt)
                else:
                    f.write(prompt['system_prompt'] + prompt['user_prompt'])

            with open(path.join(save_dir, "{}_response.txt".format(info['property'])), "w") as f:
                f.write(response)

        self.trajectory_feedback.record_usage(
            evaluation, requests, input_token, output_token, not usage,
            not response.strip() if evaluation else not response,
        )
        if info is not None and info['property'] == 'main':
            self.temp_consumed_token['input_token'] += input_token
            self.temp_consumed_token['output_token'] += output_token

        return response

    def prompt_one_dialog_round(
            self,
            obs,
            feedback_history,
            action_history=[],
            forbidden_actions=[],
            replan_idx=0,
            timestep=0
    ):
        """
        多智能体协商得到联合动作
        持续提问直至输出 EXECUTE 或达到单轮最大调用次数上限
        """
        chat_history = []
        agent_responses = []
        dialog_done = False
        num_responses = {agent_name: 0 for agent_name in self.robot_agent_names}

        # 循环调用多智能体
        n_calls = 0  # 调用 LLM 的次数
        while n_calls < self.max_calls_per_round:
            # 依次提问每个智能体
            for agent_name in self.robot_agent_names:
                # 设置系统提示词
                system_prompt = self.compose_system_prompt(
                    obs,
                    agent_name,
                    action_history=action_history,
                    forbidden_actions=forbidden_actions,
                    chat_history=chat_history,
                    current_chat=agent_responses,
                    feedback_history=feedback_history,
                )

                # 设置用户提示词
                if n_calls < self.max_calls_per_round - 1:
                    # 非最后一轮
                    agent_prompt = (
                        f"You are {agent_name}, before you make decisions, you should check "
                        f"if the [Action] is violating the [Forbidden Actions].\nYour response is:\n"
                    )
                else:
                    # 最后一轮
                    agent_prompt = (
                        f"You are {agent_name}, before you make decisions, you should check "
                        f"if the [Action] is violating the [Forbidden Actions].\n"
                        f"This is the last call, you must end your response by incorporating "
                        f"all previous discussions and output the best plan via EXECUTE.\n"
                        f"Your response is:\n"
                    )

                # 调用 LLM
                response = self.new_query_once(
                    prompt={
                        "system_prompt": system_prompt,
                        "user_prompt": agent_prompt + self.env.get_policy_tail(),
                    },
                    info={'role': agent_name + '{}'.format(replan_idx), 'timestep': timestep, 'id': n_calls,
                        'property': 'main'},
                    use_stream=True
                )

                num_responses[agent_name] += 1  # 调用当前智能体的次数加一
                pruned_response = response.strip()  # 去掉 response 中多余的换行和空格
                agent_responses.append(f"[{agent_name}]:\n{pruned_response}")  # 将回复添加到 agent_responses 中
                n_calls += 1  # 调用 LLM 的次数加一

                # 判断是否结束
                if 'EXECUTE' in response:
                    # 要求第一轮对话 replan_idx = 0 时每个智能体都必须发言一次
                    # 重试 replan_idx > 0 时有智能体输出 EXECUTE 即可结束
                    if replan_idx > 0 or all([v > 0 for v in num_responses.values()]):
                        dialog_done = True
                        break

            if dialog_done:
                break

        return agent_name, response, agent_responses

    """
    --------------------------------------- memory 更新相关 ---------------------------------------
    """

    def update_memory_policy(self, state: str, action: str, feedback: str, temporary: bool = False):
        """
        更新 memory 中的动作 a 预测错误记录
        注：动作 a 由 basic policy 预测
        """
        if not temporary:  # 永久记住
            if preprocess_state(state) not in self.memory['policy'].keys():
                self.memory['policy'][preprocess_state(state)] = [[action, feedback]]
                self.temporary_memory['policy'][preprocess_state(state)] = [[action, feedback]]
            else:
                self.memory['policy'][preprocess_state(state)].append([action, feedback])
                self.temporary_memory['policy'][preprocess_state(state)].append([action, feedback])

            torch.save(self.memory, self.memory_path)
        else:  # 临时记住
            if preprocess_state(state) not in self.temporary_memory['policy'].keys():
                self.temporary_memory['policy'][preprocess_state(state)] = [[action, feedback]]
            else:
                self.temporary_memory['policy'][preprocess_state(state)].append([action, feedback])

    def update_memory_prediction(self, transition, true_transition, temporary: bool = False):
        """
        更新 memory 中的下一状态 s' 预测错误记录
        注：下一状态 s' 由 world model 预测
        """
        if not temporary:  # 永久记住
            state, action, next_state = transition
            true_next_state = true_transition[-1]
            search_feature = preprocess_state(state) + preprocess_action(action)
            if search_feature not in self.memory['prediction'].keys():
                self.memory['prediction'][search_feature] = [[next_state, true_next_state]]
                self.temporary_memory['prediction'][search_feature] = [[next_state, true_next_state]]
            else:  # 临时记住
                self.memory['prediction'][search_feature].append([next_state, true_next_state])
                self.temporary_memory['prediction'][search_feature].append([next_state, true_next_state])

            torch.save(self.memory, self.memory_path)
        else:
            state, action, next_state = transition
            true_next_state = true_transition[-1]
            search_feature = preprocess_state(state) + preprocess_action(action)
            if search_feature not in self.temporary_memory['prediction'].keys():
                self.temporary_memory['prediction'][search_feature] = [[next_state, true_next_state]]
            else:
                self.temporary_memory['prediction'][search_feature].append([next_state, true_next_state])

    """
    --------------------------------------- 辅助一次动作选择 ---------------------------------------
    """
    def get_round_history(self):
        if len(self.round_history) == 0:
            return ""
        ret = "[History]\n"
        for i, history in enumerate(self.round_history):
            ret += f"== Round#{i} ==\n{history}\n"
        ret += f"== Current Round ==\n"
        return ret

    def get_imagine_flag(self, state_desp):
        """
        判断是否需要通过 LLM 想象来探索新轨迹
        """
        result = False
        # if the current state is not in the temporary language tree
        if self.temp_lang_tree.get_node(state_desp) is None:  # 临时树中没有该状态节点
            result = True
        else:
            # if the current state has no children (only the virtual action)
            if self.temp_lang_tree.get_node(state_desp).num_children == 1:  # 临时树中该状态节点只有虚拟子节点
                result = True

        return result

    """
    --------------------------------------- 一次动作选择 ---------------------------------------
    """
    def decision_with_model(self, obs: EnvState, path_exist: bool = False):
        """
        根据 value 值为当前状态选择一个动作
        并通过环境检测该动作是否合理
        """
        # 根据当前观测 obs 获取当前状态的描述 state_desp
        state_desp = self.env.get_state_prompt(obs)

        # 若当前状态不是初始状态，则会检查上次预测的 s' 是否预测正确
        if self.state is not None:
            # 检查 LLM 预测的 (s, a, s') 是否正确
            # 若错误则会修正永久树中的 transition
            check_pass, transitions = self.lang_tree.check([self.state, self.action, state_desp])
            if not check_pass:
                # 同时添加到 memory 的 prediction 错误记录中
                self.update_memory_prediction(transitions['predicted_transition'], transitions['true_transition'])

        # 循环尝试直至找到一个 ready_to_execute 的动作
        trial = 0
        ready_to_execute, failed = False, False
        action, llm_plans = None, None  # 12/17 修复：首次尝试就终止决策时二者未赋值，原代码在返回处崩溃
        while not ready_to_execute:
            """
            --------------------------------------- 上一轮动作校验失败则尝试 LLM 想象探索 ---------------------------------------
            """
            if failed or self.get_imagine_flag(state_desp):  # 当前状态未知或之前动作失败 → 尝试 LLM 想象探索
                path_exist = self.check_path_exist(state_desp, target_state_desp=self.env.target_state_desp)

                if not path_exist:
                    self.interaction_failure += 1
                    if self.interaction_failure > 3 or len(self.temp_lang_tree.nodes) > 40:
                        self.log("-------------- The temporary imagination fails more than 3 times. The decision process is terminated. --------------", if_test=True)
                        break

                self.imagine_with_ucb(obs=obs, horizon=12, interrupt_flag=True)

            """
            --------------------------------------- 根据 value 值为当前状态选择一个动作 ---------------------------------------
            """
            # 重新检查从当前状态到目标状态的路径（无论是否触发了想象，都基于最新树状态）
            path_exist = self.check_path_exist(state_desp, target_state_desp=self.env.target_state_desp)

            if path_exist:
                # 若存在候选最优轨迹则直接选择最优动作
                lang_tree = copy.deepcopy(self.lang_tree)
                lang_tree.compute_values(target_state=self.env.target_state_desp, loop=100)
                decision_tree = lang_tree
                self._qcompare(decision_tree, owner=self.lang_tree, loop=100)
                action, _ = lang_tree.get_node(state_desp).get_best()
                self._qrec(decision_tree, state_desp, 'interact', action, owner=self.lang_tree)
            else:
                # 若不存在候选最优轨迹
                if self.get_imagine_flag(state_desp):
                    # 若仍然值得 LLM 想象探索则继续
                    self.log("After the imagination, the current state still has no available children.", if_test=True)
                    continue
                else:
                    # 若不值得 LLM 想象探索则随便选一个动作
                    state_node = self.temp_lang_tree.get_node(state_desp)
                    action = state_node.children[-1]['action']

            """
            --------------------------------------- 通过环境检测动作是否合理 ---------------------------------------
            """
            # 检查动作的格式是否满足要求
            if self.parser is not None:
                parse_succ, parsed_str, llm_plans = self.parser.parse(obs, action)  # llm_plans 指明每个机械臂在每一步需要执行什么动作
                assert type(llm_plans) == list, "llm_plans must be a list when the parser is not none"
            else:
                parse_succ, parsed_str, llm_plans = True, '', action
                assert type(llm_plans) == str, "llm_plans must be a string when the parser is none"

            error_info = {
                'task_error': False,        # 是否违反任务约束
                'dynamics_error': False,    # 是否违反动力学约束
                'IK_error': False           # 是否违反运动学约束
            }
            action_feedback = None
            if not parse_succ:
                # 若格式不满足要求
                self.log('Failed to parse action: {}'.format(action), if_test=True)
                error_info['dynamics_error'] = True
                action_feedback = (
                    f"This previous [Action] failed to parse!: '{action}'\n"
                    f"{parsed_str} Re-format to strictly follow [Action Output Instruction]!"
                )
                ready_to_execute = False
                failed = True  # 继续进行 LLM 想象探索
            else:
                # 若格式满足要求
                ready_to_execute = True
                if self.parser is not None:
                    for _, llm_plan in enumerate(llm_plans):
                        # 使用 MuJoCo 仿真器中的快速物理模拟来验证 LLM 想象的动作是否可执行
                        ready_to_execute, env_feedback, error_info = self.feedback_manager.give_feedback(obs, llm_plan)
                        if not ready_to_execute:
                            self.env_replans += 1
                            self.log('Failed to execute action: {}'.format(action), if_test=True)
                            action_feedback = env_feedback
                            if 'IK' in env_feedback:
                                error_info['IK_error'] = True
                            failed = True
                            break
                else:
                    # 使用 MuJoCo 仿真器中的快速物理模拟来验证 LLM 想象的动作是否可执行
                    ready_to_execute, env_feedback, error_info = self.feedback_manager.give_feedback(obs, llm_plans)
                    if not ready_to_execute:
                        self.env_replans += 1
                        self.log('Failed to execute action: {}'.format(action), if_test=True)
                        action_feedback = env_feedback
                        failed = True

            if not ready_to_execute:
                self.trajectory_feedback.log(
                    'execution_rejected', state=state_desp, joint_action=action, reason=action_feedback,
                )
                self.fill_temp_lang_tree(state_desp=state_desp, target_state_desp=self.env.target_state_desp)
                self.log(action_feedback, if_test=True)
                if error_info['task_error'] and error_info['dynamics_error']:
                    raise ValueError("Both task error and dynamics error occur.")

                if 'IK_error' in error_info.keys():
                    if error_info['IK_error']:
                        return None, None, None

                # 若动作 a 违反任务约束
                if error_info['task_error']:
                    self.update_memory_policy(state_desp, action, action_feedback, temporary=True)

                # 若动作 a 违反动力学约束
                if error_info['dynamics_error']:
                    self.log("Remove the current state and its children from the language tree.", if_test=True)
                    self.lang_tree.remove_node(state_desp, action)  # 从永久树中删除 (s, a)
                    self.temp_lang_tree.remove_node(state_desp, action)  # 从临时树中删除 (s, a)
                    self.update_memory_policy(state_desp, action, action_feedback, temporary=False)

            trial += 1

        self.state = self.env.get_state_prompt(obs)
        self.action = action

        return ready_to_execute, llm_plans, path_exist

    """
    --------------------------------------- LLM 想象 (始) ---------------------------------------
    """
    def imagine_with_ucb(self, obs, horizon: int = 10, interrupt_flag=False):
        """
        在临时树上做 UCB 树搜索
        遇到未知节点就调 LLM 扩展树
        多轮迭代直到找到最优轨迹或确认找不到
        """
        initial_state_desp = self.env.get_state_prompt(obs)
        target_state_desp = self.env.target_state_desp
        self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)

        stop_flag = False
        first_round = True
        while not stop_flag:
            self.set_round_dir(path.join(self.simulate_save_dir, f"round_{self.round_index}"))

            # 设置循环条件
            final, failed, restart = False, False, False
            t, llm_count = 0, 0

            # 初始化统计量
            self.temp_consumed_token = {'input_token': 0, 'output_token': 0}
            self.temp_memory_ratio = {'llm_count': 0, 'memory_count': 0}
            action_history = []

            # 打印初始状态
            self.log(f"-------------- Start {self.round_index}th round imagination --------------")
            self.log('Original state:\n' + initial_state_desp)

            if first_round:
                # 先验证执行后评审给出的修正路线；记忆中已有路线时先评审它，得到确认就结束想象，不再逐步扩展。
                first_round = False
                self.try_advised_plans(target_state_desp)
                route = self.best_route(initial_state_desp, target_state_desp)
                if self.good_enough(route, interrupt_flag) or (
                        route is not None and self.refine_in_imagination(initial_state_desp, target_state_desp, [], interrupt_flag)):
                    self.trajectory_feedback.counts['confirmed_before_execution'] += int(not interrupt_flag)
                    self.log('v7: a confirmed route is already in memory; imagination ends')
                    self.record_round(force=not self.consumed_token['input_token'])
                    self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)
                    return
                self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)

            # 每次 LLM 想象都从初始状态开始
            state_desp = initial_state_desp
            walk = []  # 本轮走过的转移（去掉回路），没有到达目标时交给评审
            self.temp_lang_tree.get_node(state_desp).visit_num += 1
            # 从初始状态开始探索直至到达目标状态 或 LLM 调用达到最大次数上限
            while not final and llm_count < horizon:
                self.log('---------- Time step {} ----------'.format(t))

                """
                --------------------------------------- 想象 transition (根据 s 预测 a 和 s') ---------------------------------------
                """
                state_node = self.temp_lang_tree.get_node(state_desp)  # 在临时树上找到当前状态节点
                assert state_node is not None, f"state_node is None, state_desp:{state_desp}"
                action, best_child = state_node.get_best(with_ucb=True)  # 通过 UCB 选择最优动作和对应的子节点
                self._qrec(self.temp_lang_tree, state_desp, 'imagine', action, ucb=True)

                # v3：该状态有尚未按其尝试过的建议时，强制在此扩展一次，使建议进入提案。
                # 同一组建议版本最多尝试两次；产生新转移后即视为已尝试。
                directed_key = None
                if action != 'action_virtual':
                    virtual_child = state_node.get_child('action_virtual')
                    versions = self.trajectory_feedback.active_versions_for_state(target_state_desp, state_desp)
                    advice_key = (preprocess_state(state_desp), tuple(sorted(versions.items())))
                    # v6：建议的联合动作在记忆中已有时不再为它扩展（Sort 主集两次实验中 69 次定向扩展有 68 次如此）
                    if (virtual_child is not None and versions and self.advice_attempts.get(advice_key, 0) < 2
                            and self.advice_is_new(state_desp, state_node)):
                        self.advice_attempts[advice_key] = self.advice_attempts.get(advice_key, 0) + 1
                        self.trajectory_feedback.counts['directed_expansions'] += 1
                        self.log(f'v3 advice-directed expansion: versions={versions}, '
                                 f'attempt={self.advice_attempts[advice_key]}')
                        action, best_child, directed_key = 'action_virtual', virtual_child, advice_key

                if action == 'action_virtual':
                    # 若选到虚拟子节点
                    self.log('----- Use LLM -----')
                    llm_count += 1
                    best_child.visit_num += 1  # 虚拟子节点访问次数 + 1

                    # 禁用已知动作：临时树和永久记忆中该状态已有的联合动作都算已知（exclude_known）
                    forbidden_actions = self.known_joint_actions(state_desp, state_node)

                    # v4：按建议定向扩展时，先直接验证建议给出的联合动作（未给建议的机器人沿用当前最优已知动作），
                    # 不通过或已知时再退回 v3 的三人对话扩展。
                    imagine_results = None
                    if directed_key is not None:
                        imagine_results = self.try_advised_action(state_desp, state_node, forbidden_actions, t)

                    # 调用 LLM 想象动作 a 和下一状态 s'
                    if imagine_results is None:
                        imagine_results = self.imagine_transition(
                            state_desp=state_desp, forbidden_actions=forbidden_actions, action_history=action_history, timestep=t
                        )

                    # imagine_results 包含 'transition' 和 'imagine_info'
                    imagine_info = imagine_results['imagine_info']
                    assert imagine_info in ('success', 'failure', 'exhausted', 'action_failed', 'prediction_failed'), \
                        f"Unexpected imagine_info: {imagine_info}"

                    if imagine_info == 'success':
                        if directed_key is not None:
                            self.advice_attempts[directed_key] = 2
                        action = imagine_results['transition'][1]  # 获取动作 a
                        next_state_desp  = imagine_results['transition'][2]  # 获取下一状态 s'
                        action_history.append(action)  # 把动作 a 加入到动作历史中
                        # 根据下一状态 s' 判断是否到达目标状态
                        final = (preprocess_state(next_state_desp) == preprocess_state(target_state_desp))
                    elif imagine_info == 'failure':
                        failed = True
                    elif (imagine_info == 'exhausted' and not self._has_known_temp_edge(state_node)
                          and not self._adopt_memory_edge(state_desp)):
                        # 修复（11/25）：排除已知动作时，已知动作可能只在永久记忆中、临时树该状态没有已知边；
                        # 此时永久记忆也无可用边，则按想象失败处理（原代码在此对空列表取 max 崩溃）。
                        restart = True
                        self.imagination_failure += 1
                    elif imagine_info == 'exhausted':
                        # 若 LLM 想象力耗尽，则根据 UCB 值从已知动作中选择最优动作 (排除掉了虚拟子节点)
                        action, best_child = state_node.get_best(with_ucb=True, without_virtual=True)
                        self._qrec(self.temp_lang_tree, state_desp, 'imagine',
                                    action, ucb=True, without_virtual=True)
                        action_history.append(action)
                        assert best_child is not None, f"child is None, action: {action}"
                        next_state_desp = best_child.state
                        # 根据下一状态 s' 判断是否到达目标状态
                        final = (preprocess_state(next_state_desp) == preprocess_state(target_state_desp))
                    elif imagine_info in ('action_failed', 'prediction_failed'):
                        # 若 LLM 想象失败则重试
                        restart = True
                        self.imagination_failure += 1
                else:
                    # 若选到普通子节点
                    self.log('----- Use memory -----')
                    action_history.append(action)
                    child = state_node.get_child(action)
                    assert child is not None, f"child is None, action: {action}"
                    next_state_desp = child.state
                    # 根据下一状态 s' 判断是否到达目标状态
                    final = (preprocess_state(next_state_desp) == preprocess_state(target_state_desp))
                    failed = (next_state_desp == preprocess_state('Failure'))

                """
                --------------------------------------- 判断内循环是终止还是继续 ---------------------------------------
                """
                if not failed and not restart:
                    walk = self.extend_walk(walk, state_desp, action, next_state_desp)
                if final:
                    # (后续) 终止内循环
                    self.log(f"Imagination step {t}:\n{action}\n{next_state_desp}")
                    self.log(f"Imagination reaches the target state:\n{target_state_desp}")
                    self.temp_lang_tree.update(transition=[next_state_desp, 'nothing', 'Success'])
                    self.temp_lang_tree.get_node(next_state_desp).visit_num += 1
                    self.temp_lang_tree.remove_node(next_state_desp, 'action_virtual', virtual=True)
                    success_node = self.temp_lang_tree.get_node('Success')
                    success_node.visit_num += 1
                    success_node.value = 1
                elif failed:
                    # (后续) 留在当前状态重试
                    self.log(f"Imagination fails at state:\n{state_desp}")
                    failure_node = self.temp_lang_tree.get_node('Failure')
                    if failure_node is not None:
                        failure_node.visit_num += 1
                        failure_node.value = -1
                elif restart:
                    # (后续) 留在当前状态重试
                    self.log('------- Reach the action failed or prediction failed terminal state -------')
                    self.log('------- Restart the imagination -------')
                else:
                    # 正常完成 LLM 想象 transition
                    # (后续) 指针移动到下一状态
                    self.log(f"Imagination step {t}:\n{action}\n{next_state_desp}")  # 打印本轮想象的动作 a 和下一状态 s'
                    state_desp = next_state_desp  # 指针移动到下一状态 s'
                    self.temp_lang_tree.get_node(next_state_desp).visit_num += 1  # 下一状态 s' 的访问次数 + 1
                    t += 1
                    self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)
                    # 若临时树的节点个数 > 40 则停止想象
                    if len(self.temp_lang_tree.nodes) > 40:
                        self.log('The temporary language tree is too large. The imagination process is terminated.')
                        break
                    continue

                # final / failed / restart 情况的共享收尾
                self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)
                self.log('-------------- End {}th round imagination --------------\n'.format(self.round_index))
                break

            # 执行之前先评审本轮得到的路线（没有路线时评审本轮走过的轨迹）
            self.refine_in_imagination(initial_state_desp, target_state_desp, walk, interrupt_flag)
            self.fill_temp_lang_tree(state_desp=initial_state_desp, target_state_desp=target_state_desp)

            # summarize the data for this round
            stop_flag = self._summarize_this_round(
                initial_state_desp=initial_state_desp, target_state_desp=target_state_desp, interrupt_flag=interrupt_flag
            )

    def _summarize_this_round(self, initial_state_desp, target_state_desp, interrupt_flag=False):
        """记录本轮统计，并决定是否结束想象、开始执行。

        临时树、失败次数与想象轮数的上限都与 MLAQ 相同，没有调用规划模型的轮次同样不计入轮数。
        不同之处：MLAQ 一找到更短的路线就去执行；这里在预算内继续，直到路线得到评审确认。
        """
        used_llm = self.record_round()
        asked = any((Path(self.round_save_dir) / 'critic_query').glob('trial_*'))
        route = self.best_route(initial_state_desp, target_state_desp)
        if route is not None and self.imagination_failure >= 3:
            self.imagination_failure = 0  # 对话连续失败，但评审已给出走得通的路线：去执行，不放弃这个 case
            return True
        if self.good_enough(route, interrupt_flag):
            self.trajectory_feedback.counts['confirmed_before_execution'] += int(not interrupt_flag)
            return True
        if len(self.temp_lang_tree.nodes) > 40 or self.imagination_failure >= 3:
            return True
        self.llm_rounds += int(used_llm)
        self.idle_rounds = 0 if used_llm else self.idle_rounds + 1
        if used_llm or asked:
            self.round_index += 1
        else:
            shutil.rmtree(self.round_save_dir)  # 全程只走记忆的一轮：不留目录，下一轮沿用同一编号
        return self.idle_rounds >= self.MAX_IDLE_ROUNDS or (route is not None and self.llm_rounds >= self.MAX_LLM_ROUNDS)

    def record_round(self, force=False):
        """把本轮的 token 与调用统计计入本 case；没有调用规划模型的轮次不计（force 时计入）。返回本轮是否调用过。"""
        used_llm = self.temp_consumed_token['input_token'] > 0
        if used_llm or force:
            for key in ('input_token', 'output_token'):
                self.consumed_token[key].append(self.temp_consumed_token[key])
            for key in ('llm_count', 'memory_count'):
                self.memory_ratio[key].append(self.temp_memory_ratio[key])
        return used_llm

    def imagine_transition(self, state_desp: str, forbidden_actions=None,
                            action_history=None, timestep=0):
        """
        想象一条转移

        1. predict_action：预测动作、检查动作及重试
        2. predict_next_state：复用记忆，或预测下一状态、检查下一状态及重试
        3. 本函数统一更新树；预测函数不写树
        """
        # 预测动作 a
        action, status = self.predict_action(
            state_desp, forbidden_actions or [], action_history or [], timestep)
        if status != 'success':
            if status == 'failure':
                # 保留原完整联合提案的 ERROR 行为。
                self.temp_lang_tree.update(transition=[state_desp, 'ERROR', 'Failure'])
            return {'transition': None, 'imagine_info': status}
        action = preprocess_action(action)

        # 预测下一状态 s'，并标明是复用记忆还是新预测的
        next_state, source = self.predict_next_state(state_desp, action, timestep)
        if next_state is None:
            return {'transition': None, 'imagine_info': 'prediction_failed'}

        # 拼接得到 transition
        transition = [state_desp, action, next_state]

        # 更新统计信息并写入永久树
        new_edge = source != 'memory' and not self.lang_tree.check_transition_existence(transition)
        if source == 'memory':
            self.temp_memory_ratio['memory_count'] += 1
        else:
            self.lang_tree.update(transition)
            self.temp_memory_ratio['llm_count'] += 1

        if self.env.if_fail(next_state):
            return {'transition': transition, 'imagine_info': 'failure'}

        # 写入临时树并挂上虚拟子节点
        self.temp_lang_tree.update(transition)
        self.temp_lang_tree.build_virtual_node(next_state)
        if new_edge:
            self.trajectory_feedback.record_new_edge(self.env.target_state_desp, state_desp, action)
        return {'transition': transition, 'imagine_info': 'success'}

    """
    --------------------------------------- 执行之前的评审 ---------------------------------------
    """
    def best_route(self, state_desp, target_state_desp):
        """永久记忆中从该状态到目标的最短路线 [(s, a, s'), ...]；没有则为 None。"""
        start, target = preprocess_state(state_desp), preprocess_state(target_state_desp)
        if self.lang_tree.get_node(start) is None or self.lang_tree.get_node(target) is None:
            return None
        self.lang_tree.compute_values(target_state=target)
        return memory_route(self.lang_tree, start, target)

    def good_enough(self, route, interrupt_flag):
        """可以结束想象、开始（或继续）执行。判断只依据评审与证书，不使用标注最优步数（v7）。

        起点已有证书且路线长度与之相等，或评审已确认找不到更短的路线；执行途中重新规划时有路线即可。
        """
        if not route or interrupt_flag:
            return route is not None
        goal = preprocess_state(self.env.target_state_desp)
        certified = self.lang_tree.certified.get(goal, {}).get(route[0][0])
        return certified == len(route) or self.trajectory_feedback.settled(goal, route)

    def refine_in_imagination(self, initial_state_desp, target_state_desp, walk, interrupt_flag):
        """让评审改进想象出的路线，修正路线逐步验证后写入永久记忆。返回是否可以开始执行。

        记忆中已有路线时评审最短的那条；还没有路线时评审本轮想象走过的轨迹（去掉回路），请评审给出通往目标的完整路线。
        路线每变短一次就继续问，直到得到确认；连续 ASKS_WITHOUT_PROGRESS 次没有变短，或这个步数的询问次数用完时停止。
        """
        feedback, stalled, known = self.trajectory_feedback, 0, None
        while True:
            route = self.best_route(initial_state_desp, target_state_desp)
            if self.good_enough(route, interrupt_flag):
                return True
            if route is not None and (known is None or len(route) < known):
                stalled, known = 0, len(route)
            evidence = route or walk
            if not evidence or stalled >= self.ASKS_WITHOUT_PROGRESS or feedback.asks_left(target_state_desp, evidence, route is not None) <= 0:
                return False
            plan = feedback.improve(target_state_desp, evidence, route is not None, self._evaluate_with_retry, self.round_save_dir)
            self.log(f"v7 review before execution: {'route' if route else 'walk'} of {len(evidence)} steps, "
                     f"{'no shorter route proposed' if plan is None else str(len(plan['joint_actions'])) + ' joint actions from step ' + str(plan['from_step'])}")
            stalled += 1
            if plan is not None:
                self.verify_plan(plan, preprocess_state(target_state_desp))

    def verify_plan(self, plan, goal):
        """逐步验证一条修正路线：记忆中已有的转移直接沿用，其余经检查器与状态预测器，通过后写入永久记忆。

        遇到第一个不通过的步骤就停止，并把原因留给下一次询问。是否采用由价值迭代决定。
        与 v5 不同，这里不写临时树：最优路线由 fill_temp_lang_tree 接入，没走通的片段不占用 40 节点的额度。
        """
        feedback, plan['tried'] = self.trajectory_feedback, True
        feedback.counts['plan_tried'] += 1
        self.query_tag = f"plan{feedback.counts['plan_tried']}_"  # 区分与对话扩展同一时间步的查询文件
        state, problem = plan['start_state'], None
        for index, action in enumerate(plan['joint_actions']):
            action = preprocess_action(action)
            memory_node = self.lang_tree.get_node(state)
            known = memory_node.get_child(action) if memory_node is not None else None
            if known is not None:
                next_state = known.state
                feedback.counts['plan_known_steps'] += 1
                self.temp_memory_ratio['memory_count'] += 1
            else:
                valid, reply = self.check_action(state, action, index + 1, 1)
                if not valid:
                    feedback.counts['plan_rejected'] += 1
                    problem = reply['feedback']
                    break
                next_state, _ = self.predict_next_state(state, action, index)
                if next_state is None:
                    problem = 'the next state could not be predicted'
                    break
                self.lang_tree.update([state, action, next_state])
                feedback.counts['plan_new_edges'] += 1
                feedback.counts['plan_steps_verified'] += 1
                self.temp_memory_ratio['llm_count'] += 1
            if self.env.if_fail(next_state):
                problem = 'this step leads to a failure state'
                break
            state = preprocess_state(next_state)
            if state == goal:
                break
        self.query_tag = ''
        reached = state == goal
        feedback.counts['plan_reached_goal'] += int(reached)
        if not reached:
            feedback.note_rejection(plan, index + 1, problem or 'the route ends before the target state')
        self.log(f"v7 plan check: {'reached the goal' if reached else 'stopped at step ' + str(index + 1) + ', ' + str(problem or 'route too short')}")
        return reached

    def try_advised_plans(self, target_state_desp):
        """执行后评审给出的修正路线，在下一次想象开始时验证。"""
        goal = preprocess_state(target_state_desp)
        for plan in self.trajectory_feedback.plans:
            if not plan['tried'] and plan['goal'] == goal:
                self.verify_plan(plan, goal)

    def try_advised_action(self, state_desp, state_node, known_actions, timestep):
        """v4: compose the advised joint action at this state and verify it with the checker and predictor.

        Returns imagine_transition-style results, or None to fall back to the dialog expansion.
        """
        feedback = self.trajectory_feedback
        action = self.advised_joint_action(state_desp, state_node)
        if action is None:
            return None
        tried_key = (preprocess_state(state_desp), preprocess_action(action))
        if tried_key in self.advised_tried:
            return None
        self.advised_tried.add(tried_key)
        feedback.counts['advised_tried'] += 1
        self.log(f'v4 advised joint action:\n{action}')
        if self.is_known_action(action, known_actions):
            feedback.counts['advised_known'] += 1
            self.log('v4 advised joint action is already known; fall back to the dialog.')
            return None
        valid, _ = self.check_action(state_desp, action, timestep + 1, 1)
        feedback.record_proposal(state_desp, action, 'advised_check_passed' if valid else 'advised_rejected')
        if not valid:
            feedback.counts['advised_rejected'] += 1
            self.log('v4 advised joint action rejected by the checker; fall back to the dialog.')
            return None
        action = preprocess_action(action)
        next_state, source = self.predict_next_state(state_desp, action, timestep)
        if next_state is None:
            return {'transition': None, 'imagine_info': 'prediction_failed'}
        transition = [state_desp, action, next_state]
        new_edge = source != 'memory' and not self.lang_tree.check_transition_existence(transition)
        if source == 'memory':
            self.temp_memory_ratio['memory_count'] += 1
        else:
            self.lang_tree.update(transition)
            self.temp_memory_ratio['llm_count'] += 1
        if self.env.if_fail(next_state):
            return {'transition': transition, 'imagine_info': 'failure'}
        self.temp_lang_tree.update(transition)
        self.temp_lang_tree.build_virtual_node(next_state)
        if new_edge:
            feedback.counts['advised_new_edges'] += 1
            feedback.dialog_versions = feedback.active_versions_for_state(self.env.target_state_desp, state_desp)
            feedback.record_new_edge(self.env.target_state_desp, state_desp, action)
            feedback.dialog_versions = {}
        return {'transition': transition, 'imagine_info': 'success'}

    def _has_known_temp_edge(self, state_node):
        return any(child['action'] != 'action_virtual' for child in state_node.children)

    def _adopt_memory_edge(self, state_desp):
        """Copy the best permanent-memory transition of this state into the temp tree (exhausted fallback)."""
        memory_node = self.lang_tree.get_node(state_desp)
        if memory_node is None:
            return False
        options = [child for child in memory_node.children
                   if child['action'] not in ('action_virtual', 'nothing')
                   and parse_joint_action(child['action'], self.robot_agent_names) is not None
                   and not self.env.if_fail(child['child'].state)]
        if not options:
            return False
        child = max(options, key=lambda c: getattr(c['child'], 'value', 0) or 0)
        transition = [state_desp, child['action'], child['child'].state]
        self.temp_lang_tree.update(transition)
        self.temp_lang_tree.build_virtual_node(child['child'].state)
        self.temp_memory_ratio['memory_count'] += 1
        self.log('Imagination exhausted; adopted a known transition from permanent memory.')
        return True

    def known_joint_actions(self, state_desp, temp_node=None):
        """不再提议的联合动作：临时树中该状态已有的，以及记忆中后继已有通往当前目标路线的。

        后者的价值已经计入整图最短路，重新提出不会带来新信息。v5 把记忆中的全部动作都禁掉，前提是所有案例
        同一目标；目标一换，旧案例走过的动作可能正是新目标的最优动作，却既不能提议、也不在临时树里
        （12/17 的 Blocks World 日志中 31 次扩展有 7 次全部最优动作被禁）。
        """
        temp_node = temp_node or self.temp_lang_tree.get_node(state_desp)
        known = list(temp_node.children) if temp_node is not None else []
        memory_node = self.lang_tree.get_node(state_desp)
        if memory_node is not None and self.lang_tree.get_node(self.env.target_state_desp) is not None:
            self.lang_tree.compute_values(target_state=self.env.target_state_desp)
            known += [child for child in memory_node.children if child['child'].value > 0]
        return list(dict.fromkeys(
            child['action'] for child in known if parse_joint_action(child['action'], self.robot_agent_names) is not None))

    def advised_joint_action(self, state_desp, state_node):
        """由该状态的有效建议拼成的联合动作（未给建议的机器人沿用当前最优已知动作）；没有建议时为 None。"""
        advised = self.trajectory_feedback.advised_actions(self.env.target_state_desp, state_desp)
        if not advised:
            return None
        try:
            anchor, _ = state_node.get_best(without_virtual=True)
        except (ValueError, KeyError):
            anchor = None
        parts = (parse_joint_action(anchor, self.robot_agent_names) or {}) if anchor not in (None, 'action_virtual') else {}
        return 'EXECUTE\n' + ''.join(f"NAME {agent} ACTION {advised.get(agent) or parts.get(agent) or 'WAIT'}\n" for agent in self.robot_agent_names)

    def advice_is_new(self, state_desp, state_node):
        """建议的联合动作在临时树和永久记忆中都还没有。没有给出具体动作的建议仍交给对话。"""
        action = self.advised_joint_action(state_desp, state_node)
        if action is None:
            return True
        nodes = [state_node, self.lang_tree.get_node(state_desp)]
        return not self.is_known_action(action, [child['action'] for node in nodes if node is not None for child in node.children
                                                 if parse_joint_action(child['action'], self.robot_agent_names) is not None])

    @staticmethod
    def extend_walk(walk, state, action, next_state):
        """在轨迹末尾加上一步；回到走过的状态时去掉中间的回路。"""
        state, next_state = preprocess_state(state), preprocess_state(next_state)
        walk = walk + [(state, action, next_state)]
        for i, (visited, _, _) in enumerate(walk):
            if visited == next_state:
                return walk[:i]
        return walk

    def is_known_action(self, action, known_actions):
        parts = parse_joint_action(preprocess_action(action), self.robot_agent_names)
        return parts is not None and any(
            parts == parse_joint_action(known, self.robot_agent_names) for known in known_actions)

    def predict_action(self, state_desp, forbidden_actions=None,
                        action_history=None, timestep=0):
        """
        预测动作 a
        """
        forbidden_actions = forbidden_actions or []
        action_history = action_history or []

        action, feedbacks = None, []
        trial, action_success = 0, False

        # 获取动作 a
        while trial < 3:  # 最多尝试 3 次
            # 调用 LLM 预测动作 a
            action, _ = self.get_llm_action(state_desp, feedbacks, forbidden_actions, action_history,
                                            timestep+1, trial+1)
            action = action.replace('Error', 'ERROR')

            if 'ERROR' not in action and self.is_known_action(action, forbidden_actions):
                # 已知动作直接退回，不调用检查器；与检查失败同样计入重试次数
                self.known_action_rejections = getattr(self, 'known_action_rejections', 0) + 1
                feedbacks.append({'action': action,
                                  'feedback': 'This joint action is already known at this state. Propose a different joint action that is not in [Forbidden Actions].'})
                trial += 2
                self.log('----- Re-plan the action (already known) -----')
                self.trajectory_feedback.record_proposal(state_desp, action, 'known_rejected')
                continue

            if 'ERROR' in action:  # 若直接预测出错
                self.trajectory_feedback.record_proposal(state_desp, action, 'proposal_error')
                trial += 2 if len(forbidden_actions) == 0 else 3  # 若有禁用动作则快速耗尽重试次数
            else:  # 若预测正常则调用 LLM 检查预测结果是否合理
                action_success, feedback = self.check_action(state_desp, action, timestep+1, trial+1)
                status = 'action_check_passed' if action_success else 'action_rejected'
                self.trajectory_feedback.record_proposal(state_desp, action, status)
                if action_success:  # 若动作合理则跳出循环
                    break
                else:  # 若动作不合理则记录错误反馈并重新尝试预测动作
                    feedbacks.append(feedback)
                    trial += 1 if len(forbidden_actions) == 0 else 2
                    self.log('----- Re-plan the action -----')

        # (兜底) 若尝试次数达到上限但动作 a 仍不合理，则直接返回
        if not action_success:
            if len(forbidden_actions) == 0:
                if 'ERROR' in action:
                    return None, 'failure'
                else:
                    return None, 'action_failed'
            else:  # 除禁用动作外 LLM 想不出任何可用动作
                return None, 'exhausted'
        return action, 'success'

    def get_llm_action(self, obs, feedbacks: list = [], forbidden_actions: list = [], action_history: list = [],
                    timestep=None, trial_id=None):
        """
        让 agent 互相讨论协商后决定最终 “联合动作”
        """
        self.trajectory_feedback.dialog_versions.clear()
        _, final_response, agent_responses = self.prompt_one_dialog_round(
            obs,
            feedbacks,
            action_history=action_history,
            forbidden_actions=forbidden_actions,
            replan_idx=trial_id,
            timestep=timestep
        )

        # action = self._extract_action(final_response, info={
        #     'role': 'policy', 'timestep': timestep, 'id': trial_id, 'property': 'extract_action'
        # })

        action = self.env.process_action(final_response)

        return action, agent_responses

    def predict_next_state(self, state: str, action: str, timestep=0):
        """
        复用已有下一状态或预测新的下一状态
        """
        # 若永久树中存在 (s, a) 则直接复用 s'
        action = preprocess_action(action)
        state_node = self.lang_tree.get_node(state)
        if state_node:
            for child in state_node.children:
                if action == child['action']:
                    self.log('Transition exists. Use the existing transition.\n')
                    return child['child'].state, 'memory'

        # 若永久树中不存在 (s, a) 则预测 s'
        self.log('----- Imagine the transition -----')

        prediction_passed = False
        trial = 0
        predictor_feedback = ''

        while trial < 3:
            predictor_prompt = self.get_role_prompt(
                'predictor', state, action, next_state=None,
                info={'feedbacks': predictor_feedback})
            predictor_response = self.new_query_once(predictor_prompt, use_stream=True, info={
                'role': 'world_model', 'timestep': timestep + 1,
                'id': trial + 1, 'property': 'main'})
            predicted_next_state = preprocess_state(self.env.process_state(predictor_response))

            if 'ERROR' in predicted_next_state:  # 若直接预测出错
                prediction_passed = False
                feedback = 'The prediction is invalid.'
            else:  # 若预测正常则调用 LLM 检查预测结果是否合理
                prediction_passed, feedback = self.check_next_state(
                    state, action, predicted_next_state, timestep + 1, trial + 1
                )

            if prediction_passed:  # 若预测合理则跳出循环
                break

            self.log('----- Re-predict the next state -----')
            trial += 1
            predictor_feedback = self._process_prediction_feedback(feedback)  # 把 LLM (检测) 的反馈包装成 prompt 片段以注入到对 LLM (预测) 的下一次请求中

        if not prediction_passed:
            return None, None

        return predicted_next_state, 'llm'

    @staticmethod
    def passed(feedback):
        """检查是否通过：以回复开头的 [VALID] / [ERROR] 为准（12/17 修正）。

        MLAQ 的读法是出现 ERROR（由 invalid 替换而来）就算不通过，会把 "[VALID] … no invalid moves" 当成拒绝：
        跨基准已保存的 4037 条动作检查里有 6 条，其余两种读法一致。开头没有结论时沿用原读法。
        """
        lead = re.match(r'\W*(VALID|INVALID|ERROR)\b', feedback, flags=re.I)
        return lead.group(1).upper() == 'VALID' if lead else 'VALID' in feedback and 'ERROR' not in feedback

    def check_action(self, state: str, action: str, timestep=None, trial_id=None):
        """
        调用 LLM 判断 LLM 预测的动作是否合理
        """
        self.log('----- Check the action -----')

        # 检查动作是否在永久树中存在
        state_node = self.lang_tree.get_node(state)  # 在永久树上寻找当前状态 s
        if state_node and not self.skip_check_memory:  # 若存在且需要复用永久树中的 transition
            children_actions = state_node.get_children_actions(without_virtual=True)  # 获取当前状态 s 的所有子节点动作
            if preprocess_action(action) in children_actions:  # 若动作 a 存在
                self.log('The action is valid because it is in the full memory.')
                return True, None  # 直接认为动作 a 合理并返回 True

        # 若动作 a 不在永久树中则调用 LLM 检查动作 a 是否合理
        # 第一次调用 LLM 检查动作 a 是否合理
        action_checker_prompt = self.get_role_prompt('action_checker', state, action)
        action_checker_response = self.new_query_once(action_checker_prompt, use_stream=True, info={
            'role': 'action_checker', 'timestep': timestep, 'id': trial_id, 'property': 'main'
        })

        # 第二次调用 LLM 对第一次的检查结果进行总结，输出 [VALID] 或 [ERROR]
        feedback_prompt = (
            f"Here is the feedback from an action checker. \n"
            f"[--- Begin ---]\n"
            f"{action_checker_response}\n"
            f"[--- End ---]\n"
            f"Please read the feedback carefully and help to summarize it. Please provide the feedback in a more concise manner. \n"
            f"If the feedback says that the action is valid, please output [VALID]; otherwise, please output [ERROR] and provide the reason. "
        )
        feedback = self.new_query_once(feedback_prompt, use_stream=True, info={
            'role': 'policy', 'timestep': timestep, 'id': trial_id, 'property': 'feedback'
        })

        # 处理第二次 LLM 的输出，统一为 [VALID] 或 [ERROR]
        feedback = feedback.replace('Invalid', 'ERROR')
        feedback = feedback.replace('invalid', 'ERROR')
        feedback = feedback.replace('Valid', 'VALID')
        feedback = feedback.replace('valid', 'VALID')

        # 根据第二次 LLM 的输出判断动作 a 是否合理
        if not self.passed(feedback):  # 若不合理则返回 False 和反馈信息
            return False, {'feedback': feedback, 'action': action}
        else:  # 若合理则返回 True 和 None
            return True, None

    def check_next_state(self, state: str, action: str, prediction: str, timestep=None, trial_id=None):
        """
        调用 LLM 判断 LLM 预测的下一状态是否合理
        """
        self.log('----- Check the prediction -----')

        # 第一次调用 LLM 检查下一状态 s' 是否合理
        checker_prompt = self.get_role_prompt('prediction_checker', state, action, next_state=prediction)
        checker_response = self.new_query_once(checker_prompt, use_stream=True, info={
            'role': 'prediction_checker', 'timestep': timestep, 'id': trial_id, 'property': 'main'
        })

        # 第二次调用 LLM 对第一次的检查结果进行总结，输出 [VALID] 或 [ERROR]
        feedback_prompt = (
            f"Here is the feedback from a prediction checker. \n"
            f"[--- Begin ---]\n"
            f"{checker_response}\n"
            f"[--- End ---]\n"
            f"Please read the feedback carefully and help to summarize it. Please provide the feedback in a more concise manner. \n"
            f"If the feedback says that the prediction is correct, please output [VALID]; otherwise, please output [ERROR] and provide the reason. "
        )
        feedback = self.new_query_once(feedback_prompt, use_stream=True, info={
            'role': 'prediction_checker', 'timestep': timestep, 'id': trial_id, 'property': 'feedback'
        })

        # 处理第二次 LLM 的输出，统一为 [VALID] 或 [ERROR]
        feedback = feedback.replace('Invalid', 'ERROR')
        feedback = feedback.replace('invalid', 'ERROR')
        feedback = feedback.replace('INVALID', 'ERROR')
        feedback = feedback.replace('Valid', 'VALID')
        feedback = feedback.replace('valid', 'VALID')

        # 根据第二次 LLM 的输出判断动作 a 是否合理
        if not self.passed(feedback):
            return False, feedback  # 若不合理则返回 False 和反馈信息
        else:
            return True, None  # 若合理则返回 True 和 None

    def _process_prediction_feedback(self, feedback: str):
        """
        当前 s' 未通过检测时供 predict_next_state 使用
        把 LLM (检测) 的反馈包装成 prompt 片段以注入到对 LLM (预测) 的下一次请求中
        """
        if feedback is not None:
            prediction_feedback = '[Prediction Feedback]\nI have send your prediction to a GPT-based checker to check whether your prediction is correct. The checker said that your prediction is incorrect: ' + feedback
            prediction_feedback += 'The action has been checked before so that you do not need to check it again. '
        else:
            prediction_feedback = ''

        return prediction_feedback
    """
    --------------------------------------- LLM 想象 (终) ---------------------------------------
    """
