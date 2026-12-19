"""轨迹诊断（离线，不调用模型）：用广度优先搜索得到的真实剩余步数，逐步标注想象与执行。

    python -m benchmarks.trajectories --batch 20261217 [--json out.json]

统计四件事：
  1. 想象首次到达目标之前走了多少步弯路（剩余步数没有减少的扩展）；
  2. 次优执行从第几步开始丧失最优性；
  3. 评审有没有给出最优路线，以及之后的执行结果；
  4. 记忆中已经有最优路线之后还发出了多少请求。
"""
import argparse
import collections
import json
import re
from pathlib import Path

from benchmarks import make_cases
from benchmarks.run import ROOT, task_class

EXPAND = re.compile(r'---------- Time step \d+ ----------\n(.*?)(?=---------- Time step |-------------- End |\Z)', re.S)


def strip_fence(text):
    return re.sub(r'^```(json)?\s*|```$', '', text.strip()).strip()


class Case:
    def __init__(self, env, folder, table):
        self.env, self.folder, self.table, self.start = env, folder, table, env.state  # env 已重置到本案例的起点

    def left(self, text):
        state = self.env.parse_state(text)
        return None if state is None else self.table.get(state)

    def rounds(self):
        return sorted(self.folder.glob('simulate/round_*'), key=lambda path: int(path.name.split('_')[1]))

    def expansions(self):
        """[(轮次, 来源, 扩展前剩余步数, 扩展后剩余步数)]，来源为 llm 或 memory。"""
        out = []
        for folder in self.rounds():
            log = (folder / 'log.txt').read_text(encoding='utf-8')
            for part in log.split('-------------- Start ')[1:]:
                start = part.find('Original state:')
                before = self.left(part[start:part.find('---------- Time step 0')]) if start >= 0 else None
                for block in EXPAND.findall(part):
                    step = re.search(r'Imagination step \d+:\n.*', block, flags=re.S)
                    after = self.left(step.group(0)[step.group(0).rfind('[State]'):]) if step and '[State]' in step.group(0) else None
                    out.append((folder.name, 'llm' if '----- Use LLM -----' in block else 'memory', before, after))
                    before = after if after is not None else before
        return out

    def executions(self):
        out = []
        for path in sorted(self.folder.glob('interact/round_*/episode.json'), key=lambda p: int(p.parent.name.split('_')[1])):
            episode = json.loads(path.read_text(encoding='utf-8'))
            lefts = [self.left(step['state']) for step in episode['steps']] + [self.left(step['next_state']) for step in episode['steps'][-1:]]
            lost = next((i + 1 for i, (a, b) in enumerate(zip(lefts, lefts[1:])) if a is not None and b is not None and b != a - 1), None)
            out.append(dict(outcome=episode['outcome'], steps=len(episode['steps']), first_lost_step=lost, lefts=lefts))
        return out

    def reviews(self):
        """每次评审的修正路线按精确规则打分：optimal / shorter / not shorter / illegal / incomplete / null / malformed。

        question 为问法：review 看执行日志，replan（v7）不给日志、从起点重新规划。executed 为当时已知路线的步数，
        还没有路线时为 None。
        """
        path, out, states = self.folder / 'trajectory_feedback.jsonl', [], None
        if not path.exists():
            return out
        episodes = {}
        for line in path.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            if event['event'] == 'episode':
                episodes[str(event['episode'])] = event
            if event['event'] != 'review':
                continue
            out.append(dict(episode=str(event['episode']), imagined=str(event['episode']) == 'imagined',
                            question=event.get('question', 'review'), query_dir=event['query_dir'], **self.score(event)))
        return out

    def score(self, event):
        if event.get('question') == 'replan':
            states, executed = [self.start], event['known_steps']
        else:
            prompt = (self.folder / event['query_dir'] / 'main_prompt.txt').read_text(encoding='utf-8')
            log = prompt[prompt.index('Execution log:'):]
            texts = [log[log.index('Initial state:'):log.index('Target state:')]] + re.findall(r'State: \n(.*?)(?=\n------ Step|\nRun finished)', log, flags=re.S)
            states = [self.env.parse_state(text) for text in texts]
            executed = event.get('known_steps', len(states) - 1)
        try:
            plan = json.loads(strip_fence(event['response'])).get('plan')
        except (ValueError, AttributeError):
            return dict(verdict='malformed', executed=executed)
        if not plan:
            return dict(verdict='null', executed=executed)
        try:
            start = int(plan.get('from_step', 1))
            state = states[start - 1]
            for count, entry in enumerate(plan['joint_actions'], 1):
                joint = {agent: self.env.parse_command(entry[agent]) for agent in self.env.agent_names}
                after, problems = self.env.transition(state, joint)
                if problems:
                    return dict(verdict='illegal', executed=executed, from_step=start, problem=' '.join(problems))
                state = after
                if state == self.env.goal:
                    total = start - 1 + count
                    best = self.table[states[0]]
                    return dict(verdict='optimal' if total == best else 'shorter' if executed is None or total < executed else 'not shorter',
                                executed=executed, from_step=start, total=total)
            return dict(verdict='incomplete', executed=executed, from_step=start)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            return dict(verdict='malformed', executed=executed)


def main(args):
    rows, tables = [], {}
    for folder in sorted(ROOT.glob(f'data/*_dialog/*/{args.batch}*')):
        task, algorithm = folder.parts[-3].replace('_dialog', ''), folder.parts[-2]
        if task in ('sort', 'sandwich') or not (folder / 'launches.jsonl').exists():
            continue
        maps = json.loads((folder / 'launches.jsonl').read_text(encoding='utf-8').splitlines()[0])['maps'].split(',')
        env = task_class(task)(maps[0])
        for run_id, map_name in enumerate(maps):
            env.load(map_name)
            for case_id in range(env.case_number):
                path = folder / f'run_{run_id}' / f'case_{case_id}'
                if not (path / 'case_result.json').exists():
                    continue
                env.reset(case_id)
                if (task, map_name if task != 'blocksworld' else '', env.goal) not in tables:
                    tables[task, map_name if task != 'blocksworld' else '', env.goal] = make_cases.distances(env, env.goal)
                case = Case(env, path, tables[task, map_name if task != 'blocksworld' else '', env.goal])
                rows.append(dict(task=task, algorithm=algorithm, batch=folder.name, map=map_name, case=case_id, optimal=env.optimal_steps,
                                 result=json.loads((path / 'case_result.json').read_text(encoding='utf-8')),
                                 expansions=case.expansions(), executions=case.executions(), reviews=case.reviews()))
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['task'], row['algorithm']].append(row)
    for (task, algorithm), items in sorted(groups.items()):
        llm = [e for row in items for e in row['expansions'] if e[1] == 'llm']
        useful = sum(a is not None and b is not None and b == a - 1 for _, _, a, b in llm)
        executions = [e for row in items for e in row['executions']]
        bad = [(row, i, e) for row in items for i, e in enumerate(row['executions']) if e['outcome'] != 'goal_reached' or e['steps'] > row['optimal']]
        verdicts = {name: collections.Counter(r['verdict'] for row in items for r in row['reviews'] if test(r['executed'], row['optimal']))
                    for name, test in (('非最优路线', lambda steps, best: steps is not None and steps > best),
                                       ('最优路线', lambda steps, best: steps == best), ('还没有路线', lambda steps, best: steps is None))}
        print(f"\n## {task} {algorithm}：{len(items)} 例")
        print(f"  想象扩展 {len(llm)} 次，其中更接近目标 {useful} 次（{100 * useful / max(1, len(llm)):.0f}%）；执行 {len(executions)} 次，非最优 {len(bad)} 次")
        print('  非最优执行首次丧失最优性的步骤:', dict(sorted(collections.Counter(e['first_lost_step'] for _, _, e in bad if e['first_lost_step']).items())),
              '结局:', dict(collections.Counter(e['outcome'] for _, _, e in bad)))
        for name, counts in verdicts.items():
            if counts:
                print(f"  {name}上的评审 {sum(counts.values())} 次:", dict(counts.most_common()))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', default='20261217')
    parser.add_argument('--json')
    main(parser.parse_args())
