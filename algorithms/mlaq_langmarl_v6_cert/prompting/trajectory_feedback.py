"""Case-local, evidence-linked advice for MLAQ's joint action proposals."""

import json
import re
from itertools import count
from pathlib import Path
from uuid import uuid4

from prompting.lang_tree import preprocess_action, preprocess_state


SORT_REVIEW_CONTEXT = """Read the execution log. Could the robots reach the same goal in fewer steps?
Even if they succeeded, check whether a robot that waited could safely move a cube
in parallel or prepare a handoff one step earlier. Suggest the exact move and any
teammate move it depends on. Use completed moves as evidence and treat alternatives as untested.

Alice can pick and place on panels 1–3, Bob on 3–5, Chad on 5–7.
Each robot can move one cube or wait per step. Joint moves must pick different cubes
and use different destinations. A destination can be freed by a pick in the same step.

"""

REVIEW_FORMAT = """Give one individual recommendation for each robot. If a robot acted well, say
what specific action it should keep doing and why. For a coordinated change, use
the same step for the affected robots and give each its own part of the plan.
Check that the recommendations work together, including any later handoff.

Return only JSON. Each robot must appear exactly once, using this format:
{"updates":[{"step":1,"agent":"{example_agent}","decision":"add","evidence_step":1,"reason":"why this could help","condition":"when it applies","advice":"what to do","action":"PICK <cube> PLACE <panel> or WAIT"}]}
Use completed step numbers from the log. The suggestion applies before "step",
and "evidence_step" supports it. Use "add" when the robot has no existing advice
at that state. Include the full set of robots even if the route needs no change.
"action" is the exact single action this robot should take at that step, written as
PICK <cube> PLACE <panel> or WAIT.
"""

PLAN_FORMAT = """
If the robots could reach the goal in fewer steps than in the log, also add a "plan" key
to the same JSON object:
"plan":{"from_step":1,"joint_actions":[{"Alice":"WAIT","Bob":"PICK <cube> PLACE <panel>","Chad":"WAIT"}]}
"from_step" is the first completed step you would change. "joint_actions" lists every joint
action, one object per step, from just before that step until the goal is reached; give each
robot's exact action as PICK <cube> PLACE <panel> or WAIT, and check every step against the
reach ranges and the joint-move rules. Use "plan":null if you cannot find a shorter route.
"""

# v6：想象没有到达目标时附在日志后
NOT_REACHED = """
The target state was not reached in this log. Use "plan" to give a complete route from the state before
step 1 ("from_step":1) to the target state.
"""

# v6：此前的修正路线没有通过逐步验证时，再次询问附上原因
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
    def __init__(self, agents, review_context=SORT_REVIEW_CONTEXT):
        self.agents = tuple(agents)
        self.review_instruction = (review_context + REVIEW_FORMAT.replace("{example_agent}", self.agents[0])
                                   + PLAN_FORMAT)  # v5：评审同时给出多步修正路线
        self.reset()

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
        self.asked = {}  # v6：路线 -> 已询问评审的次数、首次使用的提示、未通过验证的修正路线
        self.counts = dict(added=0, revised=0, kept=0, prompt_uses=0, proposals=0,
                           new_edges=0, executed_edges=0, reviews=0, invalid_reviews=0,
                           directed_expansions=0, evaluation_retries=0,
                           advised_tried=0, advised_new_edges=0, advised_known=0, advised_rejected=0,
                           plans=0, invalid_plans=0, plan_tried=0, plan_steps_verified=0, plan_known_steps=0,
                           plan_new_edges=0, plan_rejected=0, plan_reached_goal=0,
                           imagined_reviews=0, imagined_resamples=0, reviews_already_done=0, optimal_before_execution=0)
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

        if self.samples_used([(step['state'], step['joint_action'], step['next_state']) for step in steps.values()]):
            # v6：这条路线在执行之前已经评审过，执行没有带来新证据
            self.counts['reviews_already_done'] += 1
            self.log('review_skipped', episode=episode['episode'], reason='reviewed_in_imagination')
            return

        goal = preprocess_state(goal)
        prompt, previous = self.build_prompt(goal, steps, round_log)
        if prompt in self.reviewed:
            self.log('review_skipped', episode=episode['episode'], reason='duplicate_evidence')
            return

        response = self.ask(prompt, query, round_save_dir, episode['episode'], previous)
        plan = self.plan_from(response, steps, goal, episode)
        if plan is not None:
            self.plans.append(plan)
        if self.update_advice(response, steps, goal, episode['episode']):
            self.reviewed.add(prompt)

    # ---------- v6：在执行之前评审想象出的路线 ----------
    @staticmethod
    def route_key(route):
        return tuple((preprocess_state(state), preprocess_action(action)) for state, action, _ in route)

    def samples_used(self, route):
        return self.asked.get(self.route_key(route), {}).get('samples', 0)

    def review_imagined(self, goal, route, reached, query, round_save_dir):
        """评审一条想象出的路线 [(s, a, s'), ...]，返回修正路线；没有给出更短的路线时返回 None。

        路线按执行日志的格式写出，提示词与执行后评审相同。第一次询问同时更新逐人建议；对同一条路线再次询问时
        沿用同一提示（附上没有通过验证的修正路线），只取修正路线：评审是采样的，重问常能得到此前漏掉的路线。
        """
        goal = preprocess_state(goal)
        steps = {i + 1: dict(step=i + 1, state=state, joint_action=action, next_state=next_state, execution='complete', feedback_versions={})
                 for i, (state, action, next_state) in enumerate(route)}
        episode = dict(episode='imagined', outcome='goal_reached' if reached else 'goal_not_reached')
        asked = self.asked.setdefault(self.route_key(route), dict(samples=0, prompt=None, rejected=[]))
        first = asked['samples'] == 0
        previous = []
        if first:
            asked['prompt'], previous = self.build_prompt(goal, steps, self.route_log(goal, route, episode['outcome']))
            if not reached:
                asked['prompt'] += NOT_REACHED
        prompt = asked['prompt']
        if asked['rejected']:
            prompt += REJECTED.format(routes='\n'.join(asked['rejected']) + '\n')
        asked['samples'] += 1
        self.counts['imagined_reviews' if first else 'imagined_resamples'] += 1
        response = self.ask(prompt, query, round_save_dir, episode['episode'], previous)
        plan = self.plan_from(response, steps, goal, episode)
        if first:
            self.update_advice(response, steps, goal, episode['episode'])
        if plan is not None:
            plan['route_key'] = self.route_key(route)
        return plan

    def note_rejection(self, plan, step, reason):
        """记录一条没有通过逐步验证的修正路线，供下一次询问参考。"""
        asked = self.asked.get(plan.get('route_key'))
        if asked is not None:
            actions = '; '.join(f'step {i + 1}: ' + ', '.join(line[5:].replace(' ACTION ', ' ') for line in action.split('\n') if line.startswith('NAME '))
                                for i, action in enumerate(plan['joint_actions']))
            asked['rejected'].append(f"From step {plan['from_step']}: {actions}. Problem at its step {step}: {' '.join(str(reason).split())[:300]}")

    @staticmethod
    def route_log(goal, route, outcome):
        lines = ['-------------- Start testing case 0 --------------', f'Initial state: {route[0][0]}', f'Target state: {goal}']
        for i, (_, action, next_state) in enumerate(route):
            lines += [f'------ Step {i + 1} ------', f'Action: \n{action}', f'State: \n{next_state}']
        return '\n'.join(lines + [f'Run finished after {len(route)} timesteps ({outcome})\n'])

    def build_prompt(self, goal, steps, round_log):
        """评审提示：任务说明、执行日志，以及途经状态上仍然有效的建议。"""
        visited = {preprocess_state(step['state']) for step in steps.values()}
        previous = [entry for (entry_goal, state, _), entry in self.active.items()
                    if entry_goal == goal and state in visited]
        prompt = (
            self.review_instruction + '\nRequired robots: ' + ', '.join(self.agents)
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

    def ask(self, prompt, query, round_save_dir, episode, previous):
        """询问评审一次，并保存提示与回复。"""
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
        self.log('review', episode=episode, previous_advice=previous, response=response, query_dir=query_dir)
        return response

    def plan_from(self, response, steps, goal, episode):
        """回复中的修正路线；没有、不更短或格式不对时返回 None。"""
        try:
            plan = self.parse_plan(response, steps, goal, episode.get('outcome'))
        except (ValueError, TypeError, AttributeError) as error:
            plan = None
            self.counts['invalid_plans'] += 1
            self.log('invalid_plan', episode=episode['episode'], reason=str(error))
        if plan is not None:
            self.counts['plans'] += 1
            self.log('plan_added', episode=episode['episode'], **plan)
        return plan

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
        """v5: the critic's corrected multi-step route, or None if absent or not shorter than the executed one."""
        try:
            data = self._load_json(response)
        except ValueError:
            return None  # the per-robot parser reports malformed replies
        plan = data.get('plan') if isinstance(data, dict) else None
        if not plan:
            return None
        start = plan.get('from_step')
        actions = plan.get('joint_actions')
        if type(start) is not int or start not in steps:
            raise ValueError('plan.from_step must reference a completed execution step')
        if not isinstance(actions, list) or not actions or len(actions) > 8:
            raise ValueError('plan.joint_actions must be a nonempty list of at most 8 joint actions')
        if outcome == 'goal_reached' and len(actions) >= max(steps) - start + 1:
            return None  # not shorter than what was executed from that step
        joint_actions = []
        for entry in actions:
            if not isinstance(entry, dict):
                raise ValueError('each plan step must give every robot an action')
            parts = {agent: self.parse_action(entry.get(agent)) for agent in self.agents}
            if any(action is None for action in parts.values()):
                raise ValueError('plan actions must be PICK <cube> PLACE <panel> or WAIT')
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
