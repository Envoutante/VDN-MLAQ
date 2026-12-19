"""汇总 benchmarks 各批次：首次最优、最终最优、到达目标、请求与费用，以及评审和证书的统计。

    python -m benchmarks.report                         # 批次名含 20261217 的全部结果
    python -m benchmarks.report --batch 20261217 --cases  # 附逐例执行步数
    python -m benchmarks.report --json out.json

两种方法只在共同完成的案例上比较（逐对计数与符号检验）。
"""
import argparse
import collections
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRICE = dict(input=2.0, output=10.0)


def sign_test(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def load(batch):
    """{(任务, 地图批次): {算法: {案例: 结果}}}"""
    table = collections.defaultdict(lambda: collections.defaultdict(dict))
    for folder in sorted(ROOT.glob(f'data/*_dialog/*/{batch}*')):
        task, algorithm = folder.parts[-3].replace('_dialog', ''), folder.parts[-2]
        launches = folder / 'launches.jsonl'
        if task == 'sort' or not launches.exists():
            continue
        maps = json.loads(launches.read_text(encoding='utf-8').splitlines()[0])['maps'].split(',')
        usage, abandoned = collections.defaultdict(lambda: [0, 0, 0, 0]), 0
        ledger = folder / 'requests.jsonl'
        for line in ledger.read_text(encoding='utf-8').splitlines() if ledger.exists() else []:
            row = json.loads(line)
            if 'event' in row:  # 案例（重新）开始：此前同一案例的请求属于被中断的那次
                abandoned += usage.pop(row['case'], [0])[0]
                continue
            cell = usage[row['case']]
            if 'error' in row:
                cell[3] += 1
            else:
                cell[0] += 1
                cell[1] += row.get('input') or 0
                cell[2] += row.get('output') or 0
        if abandoned:
            print(f'（{task} {algorithm} {folder.name}：被中断后重跑的案例另有 {abandoned} 次请求，不计入下表）')
        for path in folder.glob('run_*/case_*/case_result.json'):
            run_id, case_id = int(path.parts[-3].split('_')[1]), path.parts[-2].split('_')[1]
            result = json.loads(path.read_text(encoding='utf-8'))
            if not case_id.isdigit() or not result.get('finished'):
                continue
            calls, tokens_in, tokens_out, failed = usage[f'{run_id}/{case_id}']
            optimal = result['optimal_steps']
            table[task, folder.name][algorithm][run_id, int(case_id)] = dict(
                map=maps[run_id], optimal=optimal, first=result.get('success_end_step') == optimal, final=result.get('end_step') == optimal,
                reached=result.get('success_end_step') is not None, end=result.get('end_reason') or result.get('episode_outcome'),
                steps=[e['steps'] if e['outcome'] == 'goal_reached' else e['outcome'] for e in result.get('episodes', [])] or [result.get('success_end_step'), result.get('end_step')],
                calls=calls, input=tokens_in, output=tokens_out, failed=failed, usd=(tokens_in * PRICE['input'] + tokens_out * PRICE['output']) / 1e6,
                review=result.get('trajectory_feedback') or {}, certified=result.get('certified') or {})
    return table


def line(name, rows):
    n = len(rows)
    total = lambda key: sum(row[key] for row in rows)
    return (f'{name:26} {n:3} 例 | 首次最优 {total("first"):3} | 最终最优 {total("final"):3} | 到达目标 {total("reached"):3} | 请求 {total("calls"):5} '
            f'| token {(total("input") + total("output")) / 1e6:6.2f}M | ${total("usd"):6.2f}')


def main(args):
    table = load(args.batch)
    tasks = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (task, batch), algorithms in table.items():
        for algorithm, cases in algorithms.items():
            for key, row in cases.items():
                tasks[task][algorithm][(batch,) + key] = row
    spent = 0
    for task, algorithms in tasks.items():
        shared = set.intersection(*(set(cases) for cases in algorithms.values()))
        print(f'\n## {task}：共同完成 {len(shared)} 例')
        for algorithm, cases in algorithms.items():
            print('  ' + line(algorithm, [cases[key] for key in sorted(shared)]) + f'  （本方法已完成 {len(cases)} 例）')
            spent += sum(row['usd'] for row in cases.values())
        names = list(algorithms)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for field, title in (('final', '最终最优'), ('first', '首次最优')):
                    win = sum(algorithms[b][key][field] > algorithms[a][key][field] for key in shared)
                    loss = sum(algorithms[b][key][field] < algorithms[a][key][field] for key in shared)
                    print(f'    {b} 对 {a} {title} {win}:{loss} (p={sign_test(win, loss):.2f})')
        groups = collections.defaultdict(list)
        for key in shared:
            groups[key[0], algorithms[names[0]][key]['map'], algorithms[names[0]][key]['optimal']].append(key)
        for group, keys in sorted(groups.items(), key=lambda item: (item[0][0], item[0][2])):
            print(f'    {group[1]:>8} {group[2]:2} 步 {len(keys):2} 例: ' + '  '.join(
                f"{name.replace('mlaq_langmarl_', '')} {sum(algorithms[name][key]['first'] for key in keys)}→{sum(algorithms[name][key]['final'] for key in keys)}" for name in names))
        if args.cases:
            for key in sorted(shared):
                print(f"    {algorithms[names[0]][key]['map']:>8} {key[2]:2} 最优 {algorithms[names[0]][key]['optimal']:2} | " + ' | '.join(
                    f"{name.replace('mlaq_langmarl_', '')} {algorithms[name][key]['steps']} {algorithms[name][key]['end']} {algorithms[name][key]['calls']}次" for name in names))
        for name in names:
            counts = collections.Counter()
            for row in algorithms[name].values():
                counts.update({key: value for key, value in row['review'].items() if isinstance(value, int)})
                counts.update({'cert_' + key: value for key, value in row['certified'].items() if key != 'total'})
            kept = {key: counts[key] for key in ('reviews', 'plans', 'invalid_plans', 'invalid_reviews', 'plan_tried', 'plan_rejected', 'plan_reached_goal', 'plan_new_edges',
                                                 'directed_expansions', 'cert_added', 'cert_virtual_removed', 'cert_adopted_edges') if counts[key]}
            if kept:
                print('   ', name, kept)
    print(f'\n已完成案例的估算费用合计 ${spent:.2f}')
    if args.json:
        rows = [dict(task=task, algorithm=algorithm, batch=key[0], run=key[1], case=key[2], **row)
                for task, algorithms in tasks.items() for algorithm, cases in algorithms.items() for key, row in sorted(cases.items())]
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', default='20261217')
    parser.add_argument('--cases', action='store_true')
    parser.add_argument('--json')
    main(parser.parse_args())
