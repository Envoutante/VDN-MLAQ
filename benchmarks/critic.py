"""让 C² 的评审模块（TrajectoryFeedback）适用于本目录的任务。

算法逻辑不变，只替换与 Sort 绑定的三处：任务规则说明、动作写法与解析、修正路线的长度上限。
"""


def _replace(text, old, new):
    assert old in text, f'评审提示模板已改动，找不到：{old[:60]}'
    return text.replace(old, new)


def parametric_feedback(tf, task):
    """v7 起规则说明、动作写法与检查要点是参数，问题本身对所有任务相同（不使用 review_hint）。"""
    class TaskFeedback(tf.TrajectoryFeedback):
        def reset(self, case_dir=None):
            self.set_task(task.rules(), task.action_format, task.plan_checks)  # 部分任务每个案例的目标不同
            super().reset(case_dir)

        def parse_action(self, value):
            return task.parse_command(value) if isinstance(value, str) else None

    task.goal = task.goal or task.decode(task.cases[0]['goal'])  # 首个案例载入前也能生成规则说明
    return TaskFeedback(task.agent_names)


def build_feedback(task):
    """按当前已导入的算法版本构造评审模块；该版本没有评审时返回 None。"""
    try:
        import prompting.trajectory_feedback as tf
    except ImportError:
        return None
    if hasattr(tf, 'REPLAN'):
        return parametric_feedback(tf, task)

    sort_action = 'PICK <cube> PLACE <panel> or WAIT'
    review_format = _replace(tf.REVIEW_FORMAT, sort_action, task.action_format)
    plan_format = getattr(tf, 'PLAN_FORMAT', '')
    if plan_format:
        example = '{' + ','.join(f'"{agent}":"<action>"' for agent in task.agent_names) + '}'
        plan_format = _replace(plan_format, '{"Alice":"WAIT","Bob":"PICK <cube> PLACE <panel>","Chad":"WAIT"}', example)
        plan_format = _replace(plan_format, sort_action, task.action_format)
        plan_format = _replace(plan_format, 'the\nreach ranges and the joint-move rules', task.plan_checks)

    class TaskFeedback(tf.TrajectoryFeedback):
        def reset(self, case_dir=None):
            # 部分任务每个案例的目标不同，规则说明须随案例更新
            self.review_instruction = task.review_context() + review_format.replace('{example_agent}', self.agents[0]) + plan_format
            super().reset(case_dir)

        def parse_action(self, value):
            return task.parse_command(value) if isinstance(value, str) else None

        def parse_plan(self, response, steps, goal, outcome):
            """与原实现相同，只放宽长度上限（原为 8 步，Blocks World 与 Hospital 的路线更长）。"""
            try:
                data = self._load_json(response)
            except ValueError:
                return None
            plan = data.get('plan') if isinstance(data, dict) else None
            if not plan:
                return None
            start, actions = plan.get('from_step'), plan.get('joint_actions')
            if type(start) is not int or start not in steps:
                raise ValueError('plan.from_step must reference a completed execution step')
            if not isinstance(actions, list) or not actions or len(actions) > task.max_plan_steps:
                raise ValueError(f'plan.joint_actions must be a nonempty list of at most {task.max_plan_steps} joint actions')
            if outcome == 'goal_reached' and len(actions) >= max(steps) - start + 1:
                return None
            joint_actions = []
            for entry in actions:
                if not isinstance(entry, dict):
                    raise ValueError('each plan step must give every robot an action')
                parts = {agent: self.parse_action(entry.get(agent)) for agent in self.agents}
                if any(action is None for action in parts.values()):
                    raise ValueError('plan actions must be ' + task.action_format)
                joint_actions.append(task.joint_text(parts))
            return dict(goal=goal, start_state=tf.preprocess_state(steps[start]['state']), from_step=start,
                        executed_steps=max(steps), joint_actions=joint_actions, tried=False)

    task.goal = task.goal or task.decode(task.cases[0]['goal'])  # 首个案例载入前也能生成规则说明
    return TaskFeedback(task.agent_names, review_context=task.review_context())
