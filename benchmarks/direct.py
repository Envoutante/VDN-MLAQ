"""直接规划对照：不经对话、临时树和记忆，直接请模型写出整条路线。

提示、回复解析和询问次数规则都取自 v7 的"重新规划"（REPLAN），所以与 v7 的差别只有三处：没有对话想象，没有看日志的评审，
没有跨案例记忆。路线是否合法由精确规则判断（v7 由模型逐步检查），不花请求，这一点对本对照有利。

每个案例只产生一串提问，已知最短步数和被否定的路线都写进下一次提问。由它得到两种读法：
  immediate  写完就执行：每给出一条路线就执行一次，不合法或没走到目标也算用掉一次
  confirmed  确认后执行：与 v7 相同，累计 2 次找不到更短的路线才执行，不合法的路线在执行前就被拦下
两种读法都最多执行 3 次，同一步数最多问 6 次。immediate 用到的提问总是 confirmed 的前一段。
执行之前都不读取标注最优步数；标注只用来判断执行后案例是否结束，与 MLAQ、v7 一致。

    python -m benchmarks.direct --task mapf --maps bays --batch 20261217_bays    # 调用接口，可续跑
    python -m benchmarks.direct --task mapf --maps bays --selftest               # 模拟模型，不调用接口
    python -m benchmarks.direct --compare 20261217 [--cases]                     # 与其他方法逐例比较
"""
import argparse
import collections
import concurrent.futures as futures
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from benchmarks import endpoint, report
from benchmarks.run import ROOT, load_algorithm, task_class
from benchmarks.runner import MAX_EXECUTIONS, finished, set_aside

SOURCE = 'mlaq_langmarl_v7_cert'  # 提问方式的来源
READINGS = dict(immediate='写完就执行', confirmed='确认后执行')


def query(ledger, prompt, model, effort):
    """与 v7 评审相同的请求参数和传输重试；重试用尽时中止批次。"""
    from tools.llm_retry import stream_failed, wait_before_retry
    attempt = 0
    while True:
        reply, finish, started = '', None, time.time()
        try:
            for chunk in ledger.call(model=model, messages=[dict(role='user', content=prompt)], reasoning_effort=effort,
                                     stream=True, stream_options={'include_usage': True}, request_timeout=180):
                for choice in chunk.get('choices') or []:
                    reply += (choice.get('delta') or {}).get('content') or ''
                    finish = choice.get('finish_reason') or finish
            failure = stream_failed(reply, finish)
        except Exception as error:
            failure = f'{type(error).__name__} raised'
        if failure is None:
            return reply
        if not wait_before_retry(attempt, failure, time.time() - started):
            raise endpoint.EndpointDown(failure)
        attempt += 1


def follow(env, actions):
    """按精确规则从起点逐步走，返回 (路线, 出错说明)；走到目标时说明为 None。"""
    state, route = env.state, []
    for action in actions:
        after, problems = env.transition(state, env.parse_joint(action))
        if problems:
            return route, ' '.join(problems)
        route.append((env.render(state), action, env.render(after)))
        state = after
        if state == env.goal:
            return route, None
    return route, 'the route ends before the target state'


def ask_until_done(env, feedback, ask, record):
    """一个案例的提问序列。返回 confirmed 读法的各次执行步数和结束原因；每次提问交给 record 保存。"""
    from prompting.trajectory_feedback import REJECTED
    start, goal, best, executions = env.render(env.state), env.target_state_desp, None, []
    while True:
        route = best or [(start, '', start)]
        level = feedback.level(goal, route, best is not None)
        out_of_asks = level['asks'] >= feedback.MAX_ASKS
        if best and (feedback.settled(goal, best) or out_of_asks and not feedback.known_not_optimal(len(best))):
            executions.append(len(best))
            if len(best) <= env.optimal_steps:
                return executions, 'optimal'
            feedback.not_optimal = len(best)
            if len(executions) >= MAX_EXECUTIONS:
                return executions, 'executions_used'
        if out_of_asks:
            return executions, 'asks_used'

        prompt = feedback.replan_prompt(goal, route, best is not None)
        if level['rejected']:
            prompt += REJECTED.format(routes='\n'.join(level['rejected']) + '\n')
        level['asks'] += 1
        reply = ask(prompt)
        steps = {i + 1: dict(state=state) for i, (state, _, _) in enumerate(route)}
        plan, no_shorter = feedback.plan_from(reply, steps, goal, dict(episode='direct', outcome='goal_reached' if best else 'goal_not_reached'))
        row = dict(known_steps=len(best) if best else None, verdict='none' if no_shorter else 'malformed', steps=None, problem=None, prompt=prompt, reply=reply)
        if plan is not None:
            found, problem = follow(env, plan['joint_actions'])
            row.update(verdict='route' if problem is None else 'illegal', steps=len(found), problem=problem)
            if problem is None:
                best = found
            else:
                feedback.note_rejection(dict(plan, level=level), len(found) + 1, problem)
        elif no_shorter and best:
            level['confirmations'] += 1
        record(row)


def immediate(asks, optimal):
    """同一串提问按"写完就执行"来读：(各次执行的步数或 'illegal', 用到第几次提问)。"""
    executions = []
    for count, row in enumerate(asks, 1):
        if row['verdict'] in ('route', 'illegal'):
            executions.append(row['steps'] if row['verdict'] == 'route' else 'illegal')
            if executions[-1] == optimal or len(executions) >= MAX_EXECUTIONS:
                return executions, count
    return executions, len(asks)


def run_case(args, map_name, case_id, case_dir, ledger):
    from benchmarks.critic import build_feedback
    env = task_class(args.task)(map_name)
    env.reset(case_id)
    feedback = build_feedback(env)
    feedback.reset()
    feedback.MAX_PLAN_STEPS = args.max_plan_steps
    case_dir.mkdir(parents=True)
    asks = []

    def record(row):
        asks.append(row)
        (case_dir / 'asks.json').write_text(json.dumps(asks, ensure_ascii=False, indent=1), encoding='utf-8')

    executions, end = ask_until_done(env, feedback, lambda prompt: query(ledger, prompt, args.llm_source, args.reasoning_effort), record)
    at_once, used = immediate(asks, env.optimal_steps)
    result = dict(optimal_steps=env.optimal_steps, asks=len(asks), end_reason=end, finished=True,
                  confirmed=dict(executions=executions, asks=len(asks)), immediate=dict(executions=at_once, asks=used))
    (case_dir / 'case_result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def run(args, create=None):
    """各案例互不影响，可以并行。"""
    maps, batch_dir = args.maps.split(','), Path(args.out or ROOT / 'data') / f'{args.task}_dialog' / 'direct' / args.batch
    batch_dir.mkdir(parents=True, exist_ok=True)
    with (batch_dir / 'settings.jsonl').open('a', encoding='utf-8') as file:
        file.write(json.dumps(dict(vars(args), started=datetime.now().isoformat(timespec='seconds')), ensure_ascii=False) + '\n')
    if create is None:
        endpoint.configure(args.env_file, args.endpoint)
    endpoint.Ledger(batch_dir / 'requests.jsonl', create=create)  # 先在主线程加载分词器

    def one(job):
        run_id, map_name, case_id = job
        case_dir = batch_dir / f'run_{run_id}' / f'case_{case_id}'
        if finished(case_dir):
            return
        set_aside(case_dir)
        ledger = endpoint.Ledger(batch_dir / 'requests.jsonl', create=create, case_limit=args.case_requests)
        ledger.start_case(f'{run_id}/{case_id}')
        result = run_case(args, map_name, case_id, case_dir, ledger)
        print(f"{map_name} case {case_id}: optimal {result['optimal_steps']} | immediate {result['immediate']['executions']} "
              f"| confirmed {result['confirmed']['executions']} {result['end_reason']} | {result['asks']} asks", flush=True)

    jobs = [(run_id, name, case_id) for run_id, name in enumerate(maps)
            for case_id in range(min(task_class(args.task)(name).case_number, args.num_cases or 10 ** 9))]
    with futures.ThreadPoolExecutor(args.threads) as pool:
        waiting = [pool.submit(one, job) for job in jobs]
        try:
            for item in futures.as_completed(waiting):
                item.result()
        except endpoint.EndpointDown as error:
            for item in waiting:
                item.cancel()
            print(f'BATCH STOPPED: endpoint down ({error}); rerun the same command to resume', flush=True)
            return 3
    print('BATCH FINISHED', endpoint.totals(batch_dir / 'requests.jsonl'), flush=True)
    return 0


def selftest(args):
    """模拟模型跑完一张地图的全部案例，核对两种读法的规则。"""
    from benchmarks import make_cases
    from benchmarks.selftest import FakeModel
    out = ROOT / 'data' / '_scratch' / f'selftest_direct_{args.task}_{args.maps}_{args.seed}'
    shutil.rmtree(out, ignore_errors=True)
    args.out, args.batch, args.threads = str(out), 'selftest', 1
    import tools.llm_retry as retry
    retry.wait_before_retry = lambda attempt, reason, elapsed, **_: attempt < 5
    env = task_class(args.task)(args.maps.split(',')[0])

    class Fake(FakeModel):
        lazy = 0.7 * (args.seed % 2)  # 奇数种子：经常找不到更短的路线

        def answer(self, text):
            luck = self.rng.random()
            if luck < 0.05:
                return 'I think so.'
            if 'No complete route is known yet' not in text and self.rng.random() < self.lazy:
                return json.dumps(dict(plan=None))
            if luck < 0.5 and 'No complete route is known yet' in text:  # 绕远但合法的路线
                state, plan = self.env.parse_state(text[text.index('Start state:'):text.index('Target state:')]), json.loads(self.replan(text))['plan']
                options = make_cases.successors(self.env, state)
                after = self.rng.choice(sorted(options))
                back = make_cases.successors(self.env, after)[state]
                if plan:
                    return json.dumps(dict(plan=dict(joint_actions=[options[after], back] + plan['joint_actions'])))
            return self.replan(text)

    env.reset(0)
    fake = Fake(env, args.seed)
    assert run(args, create=fake.create) == 0
    counts = collections.Counter()
    for path in sorted(out.glob('**/case_result.json')):
        result, asks = json.loads(path.read_text()), json.loads((path.parent / 'asks.json').read_text(encoding='utf-8'))
        best, first, then = result['optimal_steps'], result['immediate'], result['confirmed']
        assert first['asks'] <= then['asks'] == len(asks) and 'No complete route is known yet' in asks[0]['prompt']
        assert len(first['executions']) <= MAX_EXECUTIONS and len(then['executions']) <= MAX_EXECUTIONS
        assert all(steps == 'illegal' or steps >= best for steps in first['executions']) and all(steps >= best for steps in then['executions'])
        assert then['executions'] == sorted(set(then['executions']), reverse=True)  # 每次重新执行的路线都更短
        assert (result['end_reason'] == 'optimal') == (best in then['executions'])
        known = None
        for row in asks:  # 提示中的已知步数与实际一致，被否定的路线出现在下一次提问中
            assert row['known_steps'] == known and (known is None or f'takes {known} steps' in row['prompt'])
            known = row['steps'] if row['verdict'] == 'route' else known
        for row, after in zip(asks, asks[1:]):
            assert row['verdict'] != 'illegal' or row['problem'][:40] in after['prompt']
        for steps in then['executions'][:1]:  # 第一次执行之前已经确认两次，或这个步数已经问满
            level = [row for row in asks if row['known_steps'] == steps]
            assert sum(row['verdict'] == 'none' for row in level) >= 2 or len(level) >= 6
        counts.update({f'immediate final {best in first["executions"]}': 1, f'confirmed final {result["end_reason"]}': 1, **{'ask ' + row['verdict']: 0 for row in asks}})
        counts.update('ask ' + row['verdict'] for row in asks)
    print('SELFTEST OK direct', args.task, args.maps, dict(counts))


def compare(args):
    """直接规划的两种读法与其他方法逐例比较。"""
    table, rows = report.load(args.compare), collections.defaultdict(dict)
    for (task, batch), algorithms in table.items():
        for name, cases in algorithms.items():
            for key, row in cases.items():
                rows[name][(task, batch) + key] = dict(row, executions=row['steps'])
    for folder in sorted(ROOT.glob(f'data/*_dialog/direct/{args.compare}*')):
        task, maps = folder.parts[-3].replace('_dialog', ''), json.loads((folder / 'settings.jsonl').read_text(encoding='utf-8').splitlines()[0])['maps'].split(',')
        spent = collections.defaultdict(list)  # 案例 -> 各次成功请求的费用；中断重跑的案例只计最后一次
        for line in (folder / 'requests.jsonl').read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            if 'event' in item:
                spent.pop(item['case'], None)
            elif 'error' not in item:
                spent[item['case']].append(sum((item.get(key) or 0) * endpoint.PRICE[key] for key in ('input', 'output')) / 1e6)
        for path in folder.glob('run_*/case_*/case_result.json'):
            run_id, case_id = int(path.parts[-3].split('_')[1]), path.parts[-2].split('_')[1]
            result = json.loads(path.read_text(encoding='utf-8'))
            if not case_id.isdigit() or not result.get('finished'):
                continue
            for reading in READINGS:
                executions, used = result[reading]['executions'], result[reading]['asks']
                rows[f'direct_{reading}'][task, folder.name, run_id, int(case_id)] = dict(
                    map=maps[run_id], optimal=result['optimal_steps'], first=executions[:1] == [result['optimal_steps']], final=executions[-1:] == [result['optimal_steps']],
                    executions=executions, calls=used, usd=sum(spent[f'{run_id}/{case_id}'][:used]))
    names = [name for name in ('mlaq', SOURCE, 'direct_immediate', 'direct_confirmed') if name in rows]
    shared = sorted(set.intersection(*(set(rows[name]) for name in names)))
    short = lambda name: name.replace('mlaq_langmarl_', '').replace('_cert', '')
    for task in sorted({key[0] for key in shared}) + [None]:
        keys = [key for key in shared if task in (None, key[0])]
        print(f"\n## {task or '合计'}：{len(keys)} 例")
        for name in names:
            cell = [rows[name][key] for key in keys]
            print(f"  {short(name):17} 首次最优 {sum(r['first'] for r in cell):3} | 最终最优 {sum(r['final'] for r in cell):3} | 请求 {sum(r['calls'] for r in cell):5} | ${sum(r['usd'] for r in cell):6.2f}")
        for other in names:
            if other != SOURCE and SOURCE in names:
                tests = []
                for field, title in (('final', '最终最优'), ('first', '首次最优')):
                    win, loss = (sum(rows[a][key][field] > rows[b][key][field] for key in keys) for a, b in ((SOURCE, other), (other, SOURCE)))
                    tests.append(f'{title} {win}:{loss} (p={report.sign_test(win, loss):.2g})')
                print(f'    v7 对 {short(other)}：' + '，'.join(tests))
        if task:
            groups = collections.defaultdict(list)
            for key in keys:
                groups[rows[names[0]][key]['map'], rows[names[0]][key]['optimal']].append(key)
            for (name, steps), items in sorted(groups.items()):
                print(f'      {name:>8} {steps:2} 步 {len(items):2} 例: ' + '  '.join(
                    f"{short(n)} {sum(rows[n][k]['first'] for k in items)}→{sum(rows[n][k]['final'] for k in items)}" for n in names))
    if args.cases:
        for key in shared:
            if not all(rows[name][key]['final'] for name in names):
                print(f"  {key[0]} {rows[names[0]][key]['map']} {key[3]} 最优 {rows[names[0]][key]['optimal']}: " + ' | '.join(f"{short(n)} {rows[n][key]['executions']}" for n in names))
    if args.json:
        Path(args.json).write_text(json.dumps([dict(method=name, key=list(key), **{k: v for k, v in rows[name][key].items() if k in ('map', 'optimal', 'first', 'final', 'executions', 'calls', 'usd')})
                                               for name in names for key in shared], ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('mapf', 'boxnet2', 'hospital', 'blocksworld', 'sort'))
    parser.add_argument('--maps', help='逗号分隔')
    parser.add_argument('--batch', help='批次名；与其他方法相同时才能逐例比较')
    parser.add_argument('--num_cases', type=int, help='每张地图最多跑几例（从第 0 例起）')
    parser.add_argument('--max_plan_steps', type=int, default=16, help='路线长度上限，超过时按格式错误处理；默认与 v7 相同')
    parser.add_argument('--threads', type=int, default=4, help='同时进行的案例数')
    parser.add_argument('--case_requests', type=int, default=100)
    parser.add_argument('--endpoint', default='GPT61_NEW', help='.env 中的字段前缀')
    parser.add_argument('--env_file', default=str(ROOT / '.env'))
    parser.add_argument('--llm_source', default='gpt-6.1-sol')
    parser.add_argument('--reasoning_effort', default='low')
    parser.add_argument('--out', help='输出根目录，默认 data/')
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--compare', help='批次名前缀')
    parser.add_argument('--cases', action='store_true', help='列出没有全部最优的案例')
    parser.add_argument('--json')
    arguments = parser.parse_args()
    if arguments.compare:
        sys.exit(compare(arguments))
    load_algorithm(SOURCE)
    os.environ['no_proxy'] = os.environ['NO_PROXY'] = '*'
    sys.exit(selftest(arguments) if arguments.selftest else run(arguments))
