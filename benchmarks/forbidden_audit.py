"""核查"已知动作不再提议"是否挡住了当前目标的最优动作（离线，读已保存的对话提示）。

    python -m benchmarks.forbidden_audit blocksworld mlaq_langmarl_v5_cert 20261217

对每次对话扩展：在该状态真实的最优动作里，被禁用且临时树里也走不到的有多少。
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

from benchmarks import make_cases
from benchmarks.run import ROOT, task_class


def forbidden_actions(env, prompt):
    if len(env.agent_names) == 1:
        mark = 'The following actions are forbidden:\n'
        block = prompt[prompt.index(mark) + len(mark):].split('Propose an action')[0] if mark in prompt else ''
        return [{env.agent_names[0]: line} for line in re.findall(r'(?m)^- (.*)$', block)]
    return [dict(re.findall(r'NAME (\w+) ACTION (.*?)(?=, \w+ chooses| simultaneously!|\.$)', line))
            for line in re.findall(r'\[Forbidden Action \d+\]\n(.*)\n', prompt)]


def main(task, algorithm, batch):
    folder = ROOT / 'data' / f'{task}_dialog' / algorithm / batch
    maps = json.loads((folder / 'launches.jsonl').read_text().splitlines()[0])['maps'].split(',')
    env, tables = task_class(task)(maps[0]), {}
    count = collections.Counter()
    for path in sorted(folder.glob('run_*/case_*/simulate/round_*/timestep_*/*_query/trial_0/main_prompt.txt')):
        if not re.fullmatch(env.agent_names[0] + r'1_query', path.parts[-3]):
            continue  # 每次扩展只看第一次提案的第一个发言者
        run_id, case = int(path.parts[-8].split('_')[1]), path.parts[-7].split('_', 1)[1]
        if not case.isdigit():
            continue
        if env.map_name != maps[run_id]:
            env.load(maps[run_id])
        env.reset(int(case))
        if env.goal not in tables:
            tables[env.goal] = make_cases.distances(env, env.goal)
        table = tables[env.goal]
        prompt = path.read_text(encoding='utf-8')
        part = prompt[prompt.index('At current round:'):]
        state = env.parse_state('[State]' + part.split('[Target State]')[0] if '[Target State]' in part else part.split('\n\n')[0])
        blocked = forbidden_actions(env, prompt)
        best = [joint for after, joint in make_cases.successors(env, state).items() if table[after] == table[state] - 1]
        hit = sum(joint in blocked for joint in best)
        count['扩展次数'] += 1
        count['有动作被禁用'] += bool(blocked)
        count['部分最优动作被禁用'] += 0 < hit < len(best)
        count['全部最优动作被禁用'] += hit == len(best)
    print(task, algorithm, dict(count))


if __name__ == '__main__':
    main(*sys.argv[1:4])
