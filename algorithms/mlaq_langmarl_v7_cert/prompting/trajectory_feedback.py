"""Case-local, evidence-linked advice for MLAQ's joint action proposals."""

import json
import re
from itertools import count
from pathlib import Path
from uuid import uuid4

from prompting.lang_tree import preprocess_action, preprocess_state


SORT_RULES = """Alice can pick and place on panels 1–3, Bob on 3–5, Chad on 5–7.
Each robot can move one cube or wait per step. Joint moves must pick different cubes
and use different destinations. A destination can be freed by a pick in the same step.
"""
SORT_ACTION = 'PICK <cube> PLACE <panel> or WAIT'
SORT_CHECKS = 'the reach ranges and the joint-move rules'

# 两种问法（v7）。REVIEW 看执行日志找改进，同时给逐人建议；REPLAN 不给日志，从起点重新规划。
# 同一条路线重复问 REVIEW 容易得到同样的遗漏：评审会沿着日志找局部改动，而遗漏多半需要从第一步就改。
# 规则说明、动作写法与检查要点由任务给出，问题本身对所有任务相同。
REVIEW = """Read the execution log. Could the robots reach the same goal in fewer steps?
Even if they succeeded, check whether a robot that waited or took a detour could act earlier,
act in parallel with the others, or prepare a later action one step sooner. Suggest the exact
action and any teammate action it depends on. Use completed steps as evidence and treat
alternatives as untested.

{rules}
Give one individual recommendation for each robot. If a robot acted well, say
what specific action it should keep doing and why. For a coordinated change, use
the same step for the affected robots and give each its own part of the plan.
Check that the recommendations work together, including any later step.

Return only JSON. Each robot must appear exactly once, using this format:
{"updates":[{"step":1,"agent":"{agent}","decision":"add","evidence_step":1,"reason":"why this could help","condition":"when it applies","advice":"what to do","action":"{action}"}]}
Use completed step numbers from the log. The suggestion applies before "step",
and "evidence_step" supports it. Use "add" when the robot has no existing advice
at that state. Include the full set of robots even if the route needs no change.
"action" is the exact single action this robot should take at that step, written as
{action}.

If the robots could reach the goal in fewer steps than in the log, also add a "plan" key
to the same JSON object:
"plan":{"from_step":1,"joint_actions":[{joint}]}
"from_step" is the first completed step you would change. "joint_actions" lists every joint
action, one object per step, from just before that step until the goal is reached; give each
robot's exact action as {action}, and check every step against {checks}.
Use "plan":null if you cannot find a shorter route.
"""

REPLAN = """Plan a route from the start state to the target state in as few steps as possible.

{rules}
Start state:
{start}
Target state:
{goal}

{known}
Return only JSON, using this format:
{"plan":{"joint_actions":[{joint}]}}
"joint_actions" lists every joint action, one object per step, from the start state until the
target state is reached; give each robot's exact action as {action}, and check every step
against {checks}. Use {"plan":null} if you cannot find such a route.
"""

# 日志里的路线没有到达目标时附在日志后
NOT_REACHED = """
The target state was not reached in this log. Use "plan" to give a complete route from the state before
step 1 ("from_step":1) to the target state.
"""

# 此前的修正路线没有通过逐步验证时，再次询问附上原因
REJECTED = """
These routes were proposed earlier and failed when they were checked step by step. Do not repeat them:
{routes}"""

REVISE_INSTRUCTION = """If the selected state and robot already have advice, give "previous_version".
Use "decision":"keep" with a reason to leave that advice active. To replace it,
use "decision":"revise", give the replacement condition and advice, and set
"followed":true only if the old version was shown, its condition held, and the
robot actually followed it. Use "keep" if those conditions have not been verified.
"""


def empty_usage():
    return dict(requests=0, input_tokens=0, output_tokens=0, estimated=0, failed=0)


class TrajectoryFeedback:
    CONFIRMATIONS = 2     # 累计几次找不到更短的路线就可以执行（步数变短后重新计数）
    MAX_ASKS = 6          # 同一长度的路线累计最多询问几次
    MAX_PLAN_STEPS = 16   # 修正路线的长度上限

    def __init__(self, agents, rules=SORT_RULES, action_format=SORT_ACTION, plan_checks=SORT_CHECKS):
        self.agents = tuple(agents)
        self.set_task(rules, action_format, plan_checks)
        self.reset()

    def set_task(self, rules, action_format, plan_checks):
        """任务说明；目标随案例变化的任务在每个案例开始时更新。"""
        self.task = dict(rules=rules.rstrip('\n') + '\n', action=action_format, checks=plan_checks, agent=self.agents[0],
                         joint='{' + ','.join(f'"{agent}":"<action>"' for agent in self.agents) + '}')

    def fill(self, template, **values):
        for name, value in dict(self.task, **values).items():
            template = template.replace('{' + name + '}', value)
        return template

    def reset(self, case_dir=None):
        self.log_path = Path(case_dir) / 'trajectory_feedback.jsonl' if case_dir else None
        self.session = uuid4().hex
        self.active = {}
        self.edge_versions = {}
        self.shown_versions = set()
        self.dialog_versions = {}
        self.reviewed = set()
        self.next_version = 1
        self.plans = []  # v5：评审给出的多步修正路线（本 case 内有效）
        self.asked = {}  # 路线 -> 首次看日志评审时使用的提示（重问时沿用）
        self.levels = {}  # v7：(目标, 起点, 已知最短步数) -> 询问次数、确认次数、未通过验证的修正路线
        self.not_optimal = None  # v7：环境已否定其最优性的最小步数（执行完而案例没有结束）
        self.counts = dict(added=0, revised=0, kept=0, prompt_uses=0, proposals=0,
                           new_edges=0, executed_edges=0, reviews=0, invalid_reviews=0,
                           directed_expansions=0, evaluation_retries=0,
                           advised_tried=0, advised_new_edges=0, advised_known=0, advised_rejected=0,
                           plans=0, invalid_plans=0, plan_tried=0, plan_steps_verified=0, plan_known_steps=0,
                           plan_new_edges=0, plan_rejected=0, plan_reached_goal=0,
                           imagined_reviews=0, imagined_replans=0, reviews_already_done=0, confirmed_before_execution=0)
        self.usage = {'planning': empty_usage(), 'evaluation': empty_usage()}

    def log(self, event, **data):
        if self.log_path is not None:
            row = dict(session=self.session, event=event, **data)
            with self.log_path.open('a', encoding='utf-8') as file:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')

    def record_usage(self, evaluation, requests, input_tokens, output_tokens, estimated, failed):
        usage = self.usage['evaluation' if evaluation else 'planning']
        usage['requests'] += requests
        usage['input_tokens'] += input_tokens
        usage['output_tokens'] += output_tokens
        usage['estimated'] += int(estimated)
        usage['failed'] += int(failed)

    def active_versions_for_state(self, goal, state):
        goal, state = preprocess_state(goal), preprocess_state(state)
        versions = {}
        for agent in self.agents:
            entry = self.active.get((goal, state, agent))
            if entry is not None:
                versions[agent] = entry['version']
        return versions

    def advice_for_prompt(self, goal, state, agent):
        entry = self.active.get((preprocess_state(goal), preprocess_state(state), agent))
        if entry is None:
            return ''
        version = entry['version']
        self.dialog_versions[agent] = version
        self.shown_versions.add(version)
        self.counts['prompt_uses'] += 1
        self.log('advice_shown', agent=agent, state=state, version=version)
        return (
            '\n[Advice from a previous executed episode]\n'
            'Consider this only if the condition holds. Confirm any required teammate action.\n'
            f"Condition: {entry['condition']}\nAdvice: {entry['advice']}\n"
        )

    def record_proposal(self, state, action, status):
        if self.dialog_versions:
            self.counts['proposals'] += 1
            self.log('imagined_proposal', state=state, joint_action=action,
                     status=status, feedback_versions=self.dialog_versions)

    def record_new_edge(self, goal, state, action):
        key = (preprocess_state(goal), preprocess_state(state), preprocess_action(action))
        if self.dialog_versions:
            self.edge_versions[key] = self.dialog_versions.copy()
            self.counts['new_edges'] += 1
            self.log('imagined_edge_added', state=state, joint_action=action,
                     feedback_versions=self.dialog_versions)
        else:
            self.edge_versions.pop(key, None)

    def versions_for_execution(self, goal, state, action):
        key = (preprocess_state(goal), preprocess_state(state), preprocess_action(action))
        versions = self.edge_versions.get(key, {}).copy()
        self.counts['executed_edges'] += bool(versions)
        return versions

    def review(self, goal, episode, round_log, query, round_save_dir):
        self.log('episode', goal=goal, **episode)
        steps = {step['step']: step for step in episode['steps'] if step['execution'] == 'complete'}
        if not steps:
            return

        if episode['outcome'] == 'goal_reached':
            # 只有案例还要继续时才会评审：环境没有判定这次执行最优，说明存在步数更少的路线
            self.not_optimal = min(len(episode['steps']), self.not_optimal or len(episode['steps']))

        route = [(step['state'], step['joint_action'], step['next_state']) for step in steps.values()]
        if self.route_key(route) in self.asked:
            # 这条路线在执行之前已经评审过；它不再算已确认，下一次想象会继续询问
            self.counts['reviews_already_done'] += 1
            self.log('review_skipped', episode=episode['episode'], reason='reviewed_in_imagination')
            return

        goal = preprocess_state(goal)
        prompt, previous = self.review_prompt(goal, steps, round_log)
        if prompt in self.reviewed:
            self.log('review_skipped', episode=episode['episode'], reason='duplicate_evidence')
            return

        response = self.ask(prompt, query, round_save_dir, episode['episode'], previous, question='review', known_steps=max(steps))
        self.asked[self.route_key(route)] = prompt
        self.level(goal, route, episode['outcome'] == 'goal_reached')['asks'] += 1
        plan, _ = self.plan_from(response, steps, goal, episode)
        if plan is not None:
            self.plans.append(plan)
        if self.update_advice(response, steps, goal, episode['episode']):
            self.reviewed.add(prompt)

    # ---------- 在执行之前评审想象出的路线 ----------
    @staticmethod
    def route_key(route):
        return tuple((preprocess_state(state), preprocess_action(action)) for state, action, _ in route)

    def level(self, goal, route, reached):
        """询问次数按（目标, 起点, 已知最短步数）累计；还没有路线时步数为 None。"""
        key = (preprocess_state(goal), preprocess_state(route[0][0]), len(route) if reached else None)
        return self.levels.setdefault(key, dict(asks=0, confirmations=0, rejected=[]))

    def known_not_optimal(self, steps):
        """环境已否定这个步数的最优性。只用来不再确认它，不告诉评审：12/17 的测试中，告诉评审"存在更短的路线"
        没有提高命中率，不合法的路线却从 1% 升到 19%。
        """
        return self.not_optimal is not None and steps >= self.not_optimal

    def settled(self, goal, route):
        """这条路线可以执行：评审已有 CONFIRMATIONS 次没有找到更短的路线，且环境没有否定过这个步数。

        不使用标注最优步数。
        """
        return self.level(goal, route, True)['confirmations'] >= self.CONFIRMATIONS and not self.known_not_optimal(len(route))

    def asks_left(self, goal, route, reached):
        return self.MAX_ASKS - self.level(goal, route, reached)['asks']

    def improve(self, goal, route, reached, query, round_save_dir):
        """请评审给出比 route = [(s, a, s'), ...] 更短的路线，没有时返回 None。

        两种问法轮流使用：先看日志评审（同时更新逐人建议），再不给日志、从起点重新规划。
        还没有路线时 route 是没走到目标的轨迹，请评审给出完整路线。
        """
        goal, level = preprocess_state(goal), self.level(goal, route, reached)
        steps = {i + 1: dict(step=i + 1, state=state, joint_action=action, next_state=next_state, execution='complete', feedback_versions={})
                 for i, (state, action, next_state) in enumerate(route)}
        episode = dict(episode='imagined', outcome='goal_reached' if reached else 'goal_not_reached')
        question = 'review' if level['asks'] % 2 == 0 else 'replan'
        level['asks'] += 1
        first, previous = self.route_key(route) not in self.asked, []
        if question == 'review':
            if first:
                prompt, previous = self.review_prompt(goal, steps, self.route_log(goal, route, episode['outcome']))
                self.asked[self.route_key(route)] = prompt
            prompt = self.asked[self.route_key(route)] + ('' if reached else NOT_REACHED)
        else:
            prompt = self.replan_prompt(goal, route, reached)
        if level['rejected']:
            prompt += REJECTED.format(routes='\n'.join(level['rejected']) + '\n')
        self.counts['imagined_reviews' if question == 'review' else 'imagined_replans'] += 1
        response = self.ask(prompt, query, round_save_dir, episode['episode'], previous, question=question,
                            known_steps=len(route) if reached else None)
        plan, no_shorter = self.plan_from(response, steps, goal, episode)
        if question == 'review' and first:
            self.update_advice(response, steps, goal, episode['episode'])
        if plan is not None:
            plan['level'] = level
        elif no_shorter and reached:
            level['confirmations'] += 1
        return plan

    def replan_prompt(self, goal, route, reached):
        known = 'No complete route is known yet. Give a complete route.'
        if reached:
            fewer = len(route) - 1
            known = f"The shortest route known so far takes {len(route)} steps. Give a route with at most {fewer} step{'s' if fewer != 1 else ''}."
        return self.fill(REPLAN, start=preprocess_state(route[0][0]).strip(), goal=goal.strip(), known=known + '\n')

    @staticmethod
    def note_rejection(plan, step, reason):
        """记录一条没有通过逐步验证的修正路线，供下一次询问参考。"""
        if 'level' in plan:
            actions = '; '.join(f'step {i + 1}: ' + ', '.join(line[5:].replace(' ACTION ', ' ') for line in action.split('\n') if line.startswith('NAME '))
                                for i, action in enumerate(plan['joint_actions']))
            plan['level']['rejected'].append(f"From step {plan['from_step']}: {actions}. Problem at its step {step}: {' '.join(str(reason).split())[:300]}")

    @staticmethod
    def route_log(goal, route, outcome):
        lines = ['-------------- Start testing case 0 --------------', f'Initial state: {route[0][0]}', f'Target state: {goal}']
        for i, (_, action, next_state) in enumerate(route):
            lines += [f'------ Step {i + 1} ------', f'Action: \n{action}', f'State: \n{next_state}']
        return '\n'.join(lines + [f'Run finished after {len(route)} timesteps ({outcome})\n'])

    def review_prompt(self, goal, steps, round_log):
        """看日志评审的提示：任务说明、执行日志，以及途经状态上仍然有效的建议。"""
        visited = {preprocess_state(step['state']) for step in steps.values()}
        previous = [entry for (entry_goal, state, _), entry in self.active.items()
                    if entry_goal == goal and state in visited]
        prompt = (
            self.fill(REVIEW) + '\nRequired robots: ' + ', '.join(self.agents)
            + '\n\nExecution log:\n' + round_log.strip() + '\n'
        )
        if previous:
            prompt += '\n' + REVISE_INSTRUCTION + '\nPrevious advice:\n'
            for step in steps.values():
                state = preprocess_state(step['state'])
                for entry in previous:
                    if entry['state'] != state:
                        continue
                    agent = entry['agent']
                    version = entry['version']
                    shown = step['feedback_versions'].get(agent) == version
                    prompt += (
                        f"Step {step['step']}, {agent}, version {version}, "
                        f"shown when proposing this action: {'yes' if shown else 'no'}.\n"
                        f"When: {entry['condition']}\nAdvice: {entry['advice']}\n"
                    )
        return prompt, previous

    def ask(self, prompt, query, round_save_dir, episode, previous, **details):
        """询问评审一次，并保存提示与回复。details 只写入事件日志。"""
        query_dir = None
        if self.log_path is not None:
            critic_dir = Path(round_save_dir) / 'critic_query'
            for trial in count(1):
                query_path = critic_dir / f'trial_{trial}'
                try:
                    query_path.mkdir(parents=True)
                except FileExistsError:
                    continue
                break
            query_dir = query_path.relative_to(self.log_path.parent).as_posix()
            (query_path / 'main_prompt.txt').write_bytes(prompt.encode('utf-8'))

        response = query(prompt)
        if self.log_path is not None:
            (query_path / 'main_response.txt').write_bytes(response.encode('utf-8'))
        self.counts['reviews'] += 1
        self.log('review', episode=episode, previous_advice=previous, response=response, query_dir=query_dir, **details)
        return response

    def plan_from(self, response, steps, goal, episode):
        """(修正路线, 是否明确没有更短的路线)。格式不对时为 (None, False)，不算确认。"""
        try:
            plan = self.parse_plan(response, steps, goal, episode.get('outcome'))
        except (ValueError, TypeError, AttributeError) as error:
            self.counts['invalid_plans'] += 1
            self.log('invalid_plan', episode=episode['episode'], reason=str(error))
            return None, False
        if plan is not None:
            self.counts['plans'] += 1
            self.log('plan_added', episode=episode['episode'], **plan)
        return plan, plan is None

    def update_advice(self, response, steps, goal, episode):
        """按回复更新逐人建议，返回回复是否有效。"""
        try:
            updates = self.parse(response)
            validated = [(self.validate_update(goal, steps, update), update) for update in updates]
        except ValueError as error:
            self.counts['invalid_reviews'] += 1
            self.log('invalid_review', episode=episode, reason=str(error))
            return False

        for (key, reason), update in validated:
            self.apply_update(key, reason, update, episode)
        return True

    def parse(self, response):
        response = response.strip()
        if not response:
            raise ValueError('evaluation returned no answer content')
        if response.startswith(('```json\n', '```\n')) and response.endswith('```'):
            response = response.split('\n', 1)[1][:-3].strip()
        data = json.loads(response)
        if not isinstance(data, dict) or not isinstance(data.get('updates'), list):
            raise ValueError('expected a JSON object with an updates list')
        updates = data['updates']
        agents = [update.get('agent') for update in updates if isinstance(update, dict)]
        if (len(updates) != len(self.agents) or len(agents) != len(self.agents)
                or any(agents.count(agent) != 1 for agent in self.agents)):
            raise ValueError('review must include exactly one recommendation for each agent')
        return updates

    @staticmethod
    def _load_json(response):
        response = response.strip()
        if response.startswith(('```json\n', '```\n')) and response.endswith('```'):
            response = response.split('\n', 1)[1][:-3].strip()
        return json.loads(response)

    def parse_plan(self, response, steps, goal, outcome):
        """回复中的多步修正路线；回复说没有、或给出的并不更短时为 None，格式不对时抛出 ValueError。"""
        data = self._load_json(response)
        if not isinstance(data, dict):
            raise ValueError('expected a JSON object')
        plan = data.get('plan')
        if not plan:
            return None
        start, actions = plan.get('from_step', 1), plan.get('joint_actions')  # 重新规划的回复总是从起点开始
        if type(start) is not int or start not in steps:
            raise ValueError('plan.from_step must reference a completed execution step')
        if not isinstance(actions, list) or not actions or len(actions) > self.MAX_PLAN_STEPS:
            raise ValueError(f'plan.joint_actions must be a nonempty list of at most {self.MAX_PLAN_STEPS} joint actions')
        if outcome == 'goal_reached' and len(actions) >= max(steps) - start + 1:
            return None  # 不比已知路线短
        joint_actions = []
        for entry in actions:
            if not isinstance(entry, dict):
                raise ValueError('each plan step must give every robot an action')
            parts = {agent: self.parse_action(entry.get(agent)) for agent in self.agents}
            if any(action is None for action in parts.values()):
                raise ValueError('plan actions must be ' + self.task['action'])
            joint_actions.append('EXECUTE\n' + ''.join(f'NAME {agent} ACTION {parts[agent]}\n' for agent in self.agents))
        return dict(goal=goal, start_state=preprocess_state(steps[start]['state']), from_step=start,
                    executed_steps=max(steps), joint_actions=joint_actions, tried=False)

    def validate_update(self, goal, steps, update):
        step = update.get('step')
        evidence_step = update.get('evidence_step')
        agent = update.get('agent')
        decision = update.get('decision')
        if type(step) is not int or step not in steps:
            raise ValueError('advice must reference a completed execution step')
        if type(evidence_step) is not int or evidence_step not in steps:
            raise ValueError('evidence must reference a completed execution step')
        if decision not in ('add', 'revise', 'keep'):
            raise ValueError('unknown decision')

        key = (goal, preprocess_state(steps[step]['state']), agent)
        previous = self.active.get(key)
        if decision == 'add':
            if previous is not None:
                raise ValueError('there is already active advice')
        elif (previous is None or type(update.get('previous_version')) is not int
              or update['previous_version'] != previous['version']):
            raise ValueError('previous_version must identify the active advice')
        if decision == 'revise' and (update.get('followed') is not True
                                     or steps[step]['feedback_versions'].get(agent) != previous['version']):
            raise ValueError('the active version was not shown and reported followed at this step')

        reason = self.required_text(update, 'reason')
        if decision != 'keep':
            self.required_text(update, 'condition')
            self.required_text(update, 'advice')
        return key, reason

    def apply_update(self, key, reason, update, episode):
        decision = update['decision']
        previous = self.active.get(key)
        current = previous
        if decision != 'keep':
            current = dict(
                version=self.next_version, state=key[1], agent=key[2],
                condition=update['condition'].strip(), advice=update['advice'].strip(),
                action=self.parse_action(update.get('action')),
            )
            self.next_version += 1
            self.active[key] = current

        self.counts[{'add': 'added', 'revise': 'revised', 'keep': 'kept'}[decision]] += 1
        self.log('advice_updated', goal=key[0], episode=episode, step=update['step'],
                 evidence_step=update['evidence_step'], decision=decision, reason=reason,
                 previous=previous, current=current)

    @staticmethod
    def parse_action(value):
        """v4: the robot's recommended single action, or None if missing or malformed."""
        if not isinstance(value, str):
            return None
        value = ' '.join(value.replace('ACTION', ' ').split())
        if value.upper() == 'WAIT':
            return 'WAIT'
        match = re.fullmatch(r'PICK (\w+) PLACE (panel\d+)', value, flags=re.I)
        return f'PICK {match.group(1)} PLACE {match.group(2)}' if match else None

    def advised_actions(self, goal, state):
        """{agent: action} for robots whose active advice at this state names an exact action."""
        goal, state = preprocess_state(goal), preprocess_state(state)
        out = {}
        for agent in self.agents:
            entry = self.active.get((goal, state, agent))
            if entry is not None and entry.get('action'):
                out[agent] = entry['action']
        return out

    @staticmethod
    def required_text(update, field):
        value = update.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 600:
            raise ValueError(f'{field} must be a short, nonempty string')
        return value.strip()

    def summary(self):
        return dict(self.counts, session=self.session, active=len(self.active),
                    active_unused=sum(entry['version'] not in self.shown_versions
                                      for entry in self.active.values()),
                    usage=self.usage)
