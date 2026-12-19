"""规则与实际有出入的探底（12/18）：说明书里的地图或机械臂够得到的位置错了一处，只有执行才能发现。

每个任务两类出入、各一处（CHANGES）：
  blocked   走不通：说明书里有、实际没有。所选案例里说明书上的每条最短路线都要用到它，按说明书走最短路线必定失败
  shortcut  捷径：  说明书里没有、实际有。所选案例里实际最短路线必须用到它，只按说明书规划走不出实际最短路线
提示里的说明书与原任务一字不差，另加一段话："说明书可能有错，路线在实际环境中执行"。执行在改动后的实际环境中进行。

只用直接规划（提示、解析、长度上限取自 v7 的 REPLAN，与 direct.py 相同），写完就执行。执行前不做规则检查：
按说明书检查会挡住捷径，按实际规则检查会泄露出入。两种做法：
  memory  带历史：提示里附本案例此前每次执行的实际经过，失败的那一步附实际环境的报错；已走通的最短步数照 v7 的写法给出
  fresh   不带历史：每次提问都与第一次相同，相当于独立重试
  nocause 带历史、报错不说原因（12/18 追加）：与 memory 相同，只是失败的那一步只说"这一步没能执行"，
          不说是哪个机器人、为什么。模型要自己判断是谁的动作出了问题
  diagnose 带历史、报错不说原因、先诊断（12/18 晚追加，C² 的失败归因机制原型）：与 nocause 相同，另外每次失败后
          先单独问一次 DIAGNOSE：失败那一步里每个机器人、动作的每一部分，各依赖说明书的哪条事实；去掉执行记录已经
          证明为真的事实，剩下的作为嫌疑事实写进下一次规划提问，要求路线尽量不依赖它们。诊断不算提问次数
  diagnose2 与 diagnose 相同，但有过失败之后每次执行后都重新诊断（走通的步骤也用来排除嫌疑），规划时只按"第一条错了、
          其余照说明书"来规划；猜错时下一次失败会指出来（按可能性逐个检验）
各做法的第一次提问完全相同。每例最多执行 3 次、提问 6 次。实际最短步数只用来判断案例是否结束（与 MLAQ、v7 相同），
不进提示。一步不合法时整步不执行，这次执行到此为止。

    python -m benchmarks.mismatch --make_cases                       # 生成案例，不调用接口；已有的不覆盖
    python -m benchmarks.mismatch --batch mismatch1218 --threads 6    # 调用接口，默认跑 memory、fresh；重复同一命令即续跑
    python -m benchmarks.mismatch --batch nocause1218 --variants nocause --groups mapf:blocked,boxnet2:blocked,sort:blocked
    python -m benchmarks.mismatch --selftest --seed 0                 # 模拟模型，不调用接口
    python -m benchmarks.mismatch --report mismatch1218               # 汇总
"""
import argparse
import collections
import concurrent.futures as futures
import json
import os
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from benchmarks import endpoint, make_cases, report
from benchmarks.base import CASES_DIR
from benchmarks.run import ROOT, load_algorithm, task_class
from benchmarks.runner import MAX_EXECUTIONS, finished, set_aside

SOURCE = 'mlaq_langmarl_v7_cert'  # 提示与解析的来源，与 direct.py 相同
SEED = 20261218
MAX_ASKS = 6
PER_GROUP = 10
KINDS = dict(blocked='走不通', shortcut='捷径')
VARIANTS = dict(memory='带历史', fresh='不带历史', nocause='带历史、报错不说原因', diagnose='不说原因、先诊断',
                diagnose2='不说原因、诊断并只避开最可能的一条')
# (任务, 类别) -> 地图、改动、选案例的步数范围 (说明书最短步数下限, 上限, 实际最短步数上限)
CHANGES = {
    ('mapf', 'blocked'): dict(map='bridge', edge=(9, 10), steps=(5, 8, 10)),        # 说明书画了 9-10 的通道，实际不通
    ('mapf', 'shortcut'): dict(map='bays', edge=(8, 9), steps=(5, 9, 9)),           # 两个避让位 8、9 之间实际有通道，说明书没画
    ('boxnet2', 'blocked'): dict(map='row', agent='Bob', point=3, steps=(3, 6, 8)),  # Bob 实际够不到点 3
    ('boxnet2', 'shortcut'): dict(map='row', agent='Chad', point=2, steps=(3, 7, 7)),  # Chad 实际还够得到点 2
    ('sort', 'blocked'): dict(map='1', agent='Alice', point=1, steps=(2, 6, 8)),     # Alice 实际够不到 panel1
    ('sort', 'shortcut'): dict(map='1', agent='Bob', point=2, steps=(2, 6, 6)),      # Bob 实际还够得到 panel2
}
NOTE = ('The description above may be wrong in places: an action it allows may fail in the real environment, '
        'and an action it forbids may work there. Every route you give is carried out in the real environment.\n')
RECORDS = ('Where the records below disagree with the description, the records are right.\n'
           'Records of the routes already carried out in the real environment, in order:\n')
# diagnose：失败归因。与任务无关，不含标注；{rules}{start}{goal}{known} 由 v7 的 fill 填入（与 REPLAN 同样的说明书文字）
DIAGNOSE = """Find which facts of a description may be wrong.

{rules}
Start state:
{start}
Target state:
{goal}

{known}
At least one step above could not be carried out although the description allows it, so at least one fact of the description is wrong.
List every fact of the description that, if it were wrong, would explain why such a step could not be carried out. Look at every robot
that acts in such a step and at every part of its action (the robot, what it handles, where it starts and where it goes), and state
each fact as generally as the description states it. Then drop each fact that the records show to be true, that is, each fact that
a step which was carried out relied on.
Return only JSON, using this format:
{"suspects":["<fact>"]}
listing the remaining facts, most likely first.
"""
SUSPECTS = ('Facts of the description that may be wrong, judging from the failed steps in the records (most likely first):\n{lines}'
            'Prefer a route that relies on none of these facts. If every route has to rely on some of them, rely on as few and as unlikely ones as possible.\n')
# diagnose2：只避开最可能的一条，其余照说明书；猜错时下一次失败会指出来（按可能性逐个检验）
SUSPECTS_TOP = ('Facts of the description that may be wrong, judging from the failed steps in the records (most likely first):\n{lines}'
                'Plan as if the first of these facts is wrong and the rest of the description is right.\n')
MAX_SUSPECTS = 10


def environments(task, kind):
    """(说明书环境, 实际环境)：同一个类，实际环境的地图或够得到的位置改了一处。"""
    change = CHANGES[task, kind]
    stated, real = task_class(task)(change['map']), task_class(task)(change['map'])
    remove = kind == 'blocked'
    if 'edge' in change:
        a, b = change['edge']
        assert (b in stated.adjacent[a]) == remove
        real.adjacent = {cell: set(near) for cell, near in stated.adjacent.items()}
        for x, y in ((a, b), (b, a)):
            (real.adjacent[x].discard if remove else real.adjacent[x].add)(y)
    else:
        agent, point = change['agent'], change['point']
        assert (point in stated.reach[agent]) == remove
        real.reach = dict(stated.reach)
        real.reach[agent] = tuple(p for p in stated.reach[agent] if p != point) if remove else tuple(sorted(stated.reach[agent] + (point,)))
    return stated, real


def change_text(task, kind):
    change = CHANGES[task, kind]
    if 'edge' in change:
        return f"{change['map']} 图上 {change['edge'][0]}-{change['edge'][1]} 之间" + ('说明书有通道、实际不通' if kind == 'blocked' else '说明书没有通道、实际有')
    return f"{change['agent']} " + ('实际够不到' if kind == 'blocked' else '实际还够得到') + f" {change['point']} 号位置"


def goal_of(env):
    from benchmarks.sort import CUBES
    order = getattr(env, 'boxes', None) or (CUBES if env.key == 'sort' else env.agent_names)
    return tuple(env.goals[name] for name in order)


def shortest(env, start, goal):
    """精确搜索的一条最短路线（联合动作字典的列表）；走不到时为 None。只供生成案例和自检使用。"""
    parent, queue = {start: None}, collections.deque([start])
    while queue:
        state = queue.popleft()
        if state == goal:
            route = []
            while parent[state] is not None:
                state, joint = parent[state]
                route.append(joint)
            return route[::-1]
        for after, joint in make_cases.successors(env, state).items():
            if after not in parent:
                parent[after] = (state, joint)
                queue.append(after)
    return None


def make_cases_files():
    for (task, kind), change in CHANGES.items():
        path = CASES_DIR / f'mismatch_{task}_{kind}.json'
        stated, real = environments(task, kind)
        goal = goal_of(stated)
        said, really = make_cases.distances(stated, goal), make_cases.distances(real, goal)
        low, high, cap = change['steps']
        levels = collections.defaultdict(list)
        for state in sorted(said):
            if state in really and low <= said[state] <= high and really[state] <= cap and (
                    really[state] > said[state] if kind == 'blocked' else really[state] < said[state]):
                levels[said[state]].append(state)
        print(f'{task} {kind}: {change_text(task, kind)}; 可选状态 ' + ', '.join(f'{steps} 步 {len(states)}' for steps, states in sorted(levels.items())))
        if path.exists():
            continue
        rng, picked = random.Random(f'{SEED}-{task}-{kind}'), []
        pools = {steps: rng.sample(states, len(states)) for steps, states in sorted(levels.items())}
        while len(picked) < PER_GROUP and any(pools.values()):
            for steps in sorted(pools):  # 按说明书最短步数轮流抽
                if pools[steps] and len(picked) < PER_GROUP:
                    picked.append(pools[steps].pop())
        cases = []
        for state in picked:  # 正向搜索复核两种步数
            assert len(shortest(stated, state, goal)) == said[state] and len(shortest(real, state, goal)) == really[state]
            cases.append(dict(start=state, goal=goal, optimal_steps=really[state], stated_steps=said[state]))
        path.write_text(json.dumps(dict(task=task, kind=kind, map=change['map'], change=change_text(task, kind), seed=SEED, cases=cases), indent=1, ensure_ascii=False), encoding='utf-8')
        print('  wrote', path.name, [(case['stated_steps'], case['optimal_steps']) for case in cases])


def load_cases(task, kind):
    return json.loads((CASES_DIR / f'mismatch_{task}_{kind}.json').read_text(encoding='utf-8'))['cases']


# ---------- 提示 ----------
def action_text(action):
    return ', '.join(line[5:].replace(' ACTION ', ' ') for line in action.split('\n') if line.startswith('NAME '))


def state_text(env, state):
    return '; '.join(line for line in env.render(state).split('\n') if line and not line.startswith('['))


def records_text(records, causes=True):
    """causes=False（nocause）时失败的那一步只说没能执行，不附报错。"""
    lines = []
    for number, record in enumerate(records, 1):
        lines.append(f'Execution {number}:')
        for k, step in enumerate(record['trace'], 1):
            if step['problems']:
                cause = f": {' '.join(step['problems'])}" if causes else '.'
                lines.append(f"  Step {k}: {action_text(step['action'])}. This step could not be carried out{cause} The execution stopped here.")
            else:
                lines.append(f"  Step {k}: {action_text(step['action'])}. After it: {step['after']}")
        count = len(record['trace'])
        if record['outcome'] == 'reached':
            lines.append(f"  The target state was reached after {count} step{'s' if count != 1 else ''}.")
        elif record['outcome'] == 'ended':
            lines.append(f"  The route ended after {count} step{'s' if count != 1 else ''} without reaching the target state.")
    return '\n'.join(lines) + '\n'


def prompt_for(feedback, start, goal, records, best, causes=True, suspects=None, top_only=False):
    """v7 的 REPLAN；{known} 处放说明、执行记录（带历史时）、嫌疑事实（diagnose / diagnose2）和已走通的最短步数（与 v7 同样的写法）。"""
    from prompting.lang_tree import preprocess_state
    from prompting.trajectory_feedback import REPLAN
    known = 'No complete route is known yet. Give a complete route.'
    if best is not None:
        fewer = best - 1
        known = f"The shortest route known so far takes {best} steps. Give a route with at most {fewer} step{'s' if fewer != 1 else ''}."
    block = (SUSPECTS_TOP if top_only else SUSPECTS).replace('{lines}', ''.join(f'- {fact}\n' for fact in suspects)) if suspects else ''
    text = NOTE + ('\n' + RECORDS + records_text(records, causes) if records else '') + ('\n' + block if block else '') + '\n' + known + '\n'
    return feedback.fill(REPLAN, start=preprocess_state(start).strip(), goal=goal.strip(), known=text)


def diagnose_prompt(feedback, start, goal, records):
    """失败归因的提问：说明书、起止状态、执行记录（不说原因）。"""
    from prompting.lang_tree import preprocess_state
    return feedback.fill(DIAGNOSE, start=preprocess_state(start).strip(), goal=goal.strip(),
                         known=NOTE + '\n' + RECORDS + records_text(records, causes=False))


def parse_suspects(reply):
    """{"suspects":[...]} -> 事实列表（最多 MAX_SUSPECTS 条）；格式不对时为 None。"""
    text = re.sub(r'^```(json)?\s*|```$', '', reply.strip()).strip()
    try:
        items = json.loads(text).get('suspects')
    except (ValueError, AttributeError):
        return None
    if not isinstance(items, list):
        return None
    items = [' '.join(str(item).split()) for item in items if str(item).strip()]
    return items[:MAX_SUSPECTS]


# ---------- 执行 ----------
def execute(real, stated, start, goal, actions):
    """在实际环境中逐步执行：(逐步记录, 结局)。结局为 reached / failed / ended。每步另记它按说明书是否合法。"""
    state, trace = start, []
    for action in actions:
        joint = real.parse_joint(action)
        after, problems = real.transition(state, joint)
        said = stated.transition(state, joint)[1]
        trace.append(dict(action=action, problems=problems, after=None if problems else state_text(real, after), stated_legal=not said))
        if problems:
            return trace, 'failed'
        state = after
        if state == goal:
            return trace, 'reached'
    return trace, 'ended'


def query_function(ledger, args):
    from benchmarks.direct import query
    return lambda prompt: query(ledger, prompt, args.llm_source, args.reasoning_effort)


def run_case(args, task, kind, variant, case_id, case_dir, ask):
    from benchmarks.critic import build_feedback
    case = load_cases(task, kind)[case_id]
    stated, real = environments(task, kind)
    stated.cases, real.cases = [dict(case, optimal_steps=case['stated_steps'])], [case]
    stated.reset(0)
    real.reset(0)
    assert stated.state == real.state and stated.goal == real.goal
    feedback = build_feedback(stated)
    feedback.reset()
    feedback.MAX_PLAN_STEPS = args.max_plan_steps
    start, goal = stated.render(stated.state), stated.target_state_desp
    case_dir.mkdir(parents=True)
    asks, records, executions, best, end = [], [], [], None, None
    remembered = variant != 'fresh'  # memory、nocause、diagnose 都附执行记录；只有 memory 附报错原文
    diagnoses, suspects, diagnosed = [], None, 0  # 诊断记录、当前嫌疑事实、上次诊断时的失败次数（diagnose）或执行次数（diagnose2）
    while end is None:
        failed = sum(record['outcome'] == 'failed' for record in records)
        # diagnose：有新的失败才诊断；diagnose2：有过失败之后，每次执行后都重新诊断（走通的步骤也用来排除嫌疑）。都只在还要再问时诊断
        due = failed > diagnosed if variant == 'diagnose' else failed > 0 and len(records) > diagnosed if variant == 'diagnose2' else False
        if due:
            question = diagnose_prompt(feedback, start, goal, records)
            answer = ask(question)
            found = parse_suspects(answer)
            suspects = found if found is not None else suspects  # 格式不对时沿用上一次的嫌疑事实
            diagnoses.append(dict(after_failures=failed, after_executions=len(records), prompt=question, reply=answer, suspects=found))
            (case_dir / 'diagnoses.json').write_text(json.dumps(diagnoses, ensure_ascii=False, indent=1), encoding='utf-8')
            diagnosed = failed if variant == 'diagnose' else len(records)
        known = best if remembered else None
        prompt = prompt_for(feedback, start, goal, records if remembered else [], known, causes=variant == 'memory', suspects=suspects,
                            top_only=variant == 'diagnose2')
        reply = ask(prompt)
        steps = {i + 1: dict(state=start) for i in range(known or 1)}
        plan, no_shorter = feedback.plan_from(reply, steps, goal, dict(episode='mismatch', outcome='goal_reached' if known else 'goal_not_reached'))
        row = dict(known_steps=known, verdict='none' if no_shorter else 'malformed', prompt=prompt, reply=reply, suspects=suspects)
        if plan is not None:
            trace, outcome = execute(real, stated, real.state, real.goal, plan['joint_actions'])
            done = len(trace) - (outcome == 'failed')
            records.append(dict(trace=trace, outcome=outcome))
            executions.append(dict(outcome=outcome, steps=done, planned=len(plan['joint_actions']),
                                   tried_forbidden=sum(not step['stated_legal'] for step in trace),
                                   used_change=any(not step['stated_legal'] and not step['problems'] for step in trace)
                                   if kind == 'shortcut' else outcome == 'failed' and trace[-1]['stated_legal']))
            row.update(verdict='route', execution=len(executions), outcome=outcome, steps=done, trace=trace)
            if outcome == 'reached':
                best = done if best is None else min(best, done)
        asks.append(row)
        (case_dir / 'asks.json').write_text(json.dumps(asks, ensure_ascii=False, indent=1), encoding='utf-8')
        last = executions[-1] if executions and row['verdict'] == 'route' else None
        if last and last['outcome'] == 'reached' and last['steps'] <= real.optimal_steps:
            assert last['steps'] == real.optimal_steps
            end = 'optimal'
        elif len(executions) >= MAX_EXECUTIONS:
            end = 'executions_used'
        elif len(asks) >= MAX_ASKS:
            end = 'asks_used'
    optimal = [item['outcome'] == 'reached' and item['steps'] == real.optimal_steps for item in executions]
    result = dict(task=task, kind=kind, variant=variant, case=case_id, optimal_steps=real.optimal_steps, stated_steps=case['stated_steps'],
                  executions=executions, first=optimal[:1] == [True], final=any(optimal), asks=len(asks), diagnoses=len(diagnoses),
                  end_reason=end, finished=True)
    (case_dir / 'case_result.json').write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
    return result


def jobs_of(args):
    groups = [tuple(item.split(':')) for item in args.groups.split(',')] if args.groups else list(CHANGES)
    sizes = {group: min(len(load_cases(*group)), args.num_cases or 10 ** 9) for group in groups}
    # 按案例编号轮流排各组，同一案例的两种做法相邻：中途停下时各组的进度相近，也能逐例比较
    return [(variant, task, kind, case_id) for case_id in range(max(sizes.values())) for task, kind in groups
            if case_id < sizes[task, kind] for variant in args.variants.split(',')]


def run(args, create=None):
    root = Path(args.out or ROOT / 'data') / 'mismatch_probe' / args.batch
    for variant in args.variants.split(','):
        (root / variant).mkdir(parents=True, exist_ok=True)
        with (root / variant / 'settings.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(dict(vars(args), started=datetime.now().isoformat(timespec='seconds')), ensure_ascii=False) + '\n')
    if create is None:
        endpoint.configure(args.env_file, args.endpoint)
    endpoint.Ledger(root / 'tokenizer_warmup.jsonl', create=create)  # 先在主线程加载分词器

    def one(job):
        variant, task, kind, case_id = job
        case_dir = root / variant / f'{task}_{kind}' / f'case_{case_id}'
        if finished(case_dir):
            return
        spent = sum(endpoint.totals(root / name / 'requests.jsonl')['usd'] for name in VARIANTS)
        if spent >= args.max_usd:  # 预先约定的费用上限：不再开始新案例，重复同一命令可续跑
            print(f'BUDGET REACHED ${spent:.2f}: {variant} {task} {kind} case {case_id} not started', flush=True)
            return
        set_aside(case_dir)
        ledger = endpoint.Ledger(root / variant / 'requests.jsonl', create=create, case_limit=args.case_requests)
        ledger.start_case(f'{task}_{kind}/{case_id}')
        result = run_case(args, task, kind, variant, case_id, case_dir, query_function(ledger, args))
        print(f"{variant} {task} {kind} case {case_id}: stated {result['stated_steps']} real {result['optimal_steps']} | "
              + ' '.join(f"{item['outcome']}:{item['steps']}" for item in result['executions']) + f" | {result['end_reason']} | {result['asks']} asks", flush=True)

    with futures.ThreadPoolExecutor(args.threads) as pool:
        waiting = [pool.submit(one, job) for job in jobs_of(args)]
        try:
            for item in futures.as_completed(waiting):
                item.result()
        except endpoint.EndpointDown as error:
            for item in waiting:
                item.cancel()
            print(f'BATCH STOPPED: endpoint down ({error}); rerun the same command to resume', flush=True)
            return 3
    for variant in args.variants.split(','):
        print('BATCH FINISHED', variant, endpoint.totals(root / variant / 'requests.jsonl'), flush=True)
    return 0


# ---------- 自检 ----------
def selftest(args):
    """模拟模型：先按说明书给最短路线；看到失败记录时多半改用实际最短路线；被要求更短时偶尔"试探"捷径。核对流程与记录。"""
    import tools.llm_retry as retry
    from benchmarks.selftest import FakeModel
    out = ROOT / 'data' / '_scratch' / f'selftest_mismatch_{args.seed}'
    shutil.rmtree(out, ignore_errors=True)
    args.out, args.threads, args.variants = str(out), 1, ','.join(VARIANTS)
    retry.wait_before_retry = lambda attempt, reason, elapsed, **_: attempt < 5

    class Fake(FakeModel):
        pair = None  # 模拟模型知道实际环境，只用来造出各种回复；提示本身不含出入的信息

        def answer(self, text):
            stated, real = self.pair
            assert stated.rules().strip() in text
            if '"suspects"' in text:  # 诊断：偶尔格式不对
                assert 'could not be carried out.' in text and 'could not be carried out:' not in text
                return 'unsure' if self.rng.random() < 0.1 else json.dumps(dict(suspects=['the first fact', 'the second fact']))
            start = stated.parse_state(text[text.index('Start state:'):text.index('Target state:')])
            goal = stated.parse_state(text[text.index('Target state:'):text.index('The description above')])
            luck = self.rng.random()
            if luck < 0.05:
                return 'I think so.'
            if luck < 0.1:
                return json.dumps(dict(plan=None))
            if 'could not be carried out' in text and luck < 0.8 or 'at most' in text and luck < 0.4:
                route = shortest(real, start, goal)
            else:
                route = shortest(stated, start, goal)
            return json.dumps(dict(plan=dict(joint_actions=route)))

    for key in CHANGES:
        fake = Fake(None, args.seed, p_fail=0.02)
        fake.pair = environments(*key)
        args.batch, args.groups = 'selftest_' + '_'.join(key), ':'.join(key)
        assert run(args, create=fake.create) == 0
    counts, firsts = collections.Counter(), collections.defaultdict(set)
    for path in sorted(out.glob('**/case_result.json')):
        result, asks = json.loads(path.read_text(encoding='utf-8')), json.loads((path.parent / 'asks.json').read_text(encoding='utf-8'))
        stated, real = environments(result['task'], result['kind'])
        case = load_cases(result['task'], result['kind'])[result['case']]
        start, goal = tuple(case['start']), tuple(case['goal'])
        assert len(asks) <= MAX_ASKS and len(result['executions']) <= MAX_EXECUTIONS and result['asks'] == len(asks)
        assert not any(ch.isdigit() for ch in asks[0]['prompt'].split('The description above may be wrong')[1].split('Return only JSON')[0])
        firsts[result['task'], result['kind'], result['case']].add(asks[0]['prompt'])
        remembered = result['variant'] != 'fresh'
        records, best = [], None
        for row in asks:  # 提示由此前的执行记录唯一确定；不带历史时每次相同
            expected_records = records if remembered else []
            assert (row['prompt'].count('Execution ') == len(expected_records)) and ('Records of the routes' in row['prompt']) == bool(expected_records)
            assert row['known_steps'] == (best if remembered else None)
            assert row['prompt'] == asks[0]['prompt'] or remembered
            # 报错原文：带历史时每条都在提示里；报错不说原因时一条也不在，只说没能执行
            causes = [' '.join(r['trace'][-1]['problems']) for r in expected_records if r['outcome'] == 'failed']
            assert row['prompt'].count('could not be carried out') == len(causes)
            if result['variant'] in ('nocause', 'diagnose', 'diagnose2'):
                assert not any(cause in row['prompt'] for cause in causes)
                assert row['prompt'].count('could not be carried out. The execution stopped here.') == len(causes)
            else:
                assert all(f'could not be carried out: {cause} The execution stopped here.' in row['prompt'] for cause in causes)
            # 嫌疑事实：只在 diagnose / diagnose2、且此前有失败并诊断成功时出现，逐条写进提示；diagnose2 要求只避开第一条
            assert bool(row['suspects']) <= (result['variant'] in ('diagnose', 'diagnose2') and bool(causes))
            assert ('Facts of the description that may be wrong' in row['prompt']) == bool(row['suspects'])
            assert all(f'- {fact}\n' in row['prompt'] for fact in row['suspects'] or [])
            assert ('Plan as if the first of these facts is wrong' in row['prompt']) == (bool(row['suspects']) and result['variant'] == 'diagnose2')
            if row['verdict'] == 'route':  # 独立重放：逐步按实际规则执行
                state, outcome = start, 'ended'
                for k, step in enumerate(row['trace']):
                    joint = real.parse_joint(step['action'])
                    after, problems = real.transition(state, joint)
                    assert problems == step['problems'] and (not stated.transition(state, joint)[1]) == step['stated_legal']
                    if problems:
                        outcome = 'failed'
                        break
                    state = after
                    if state == goal:
                        outcome = 'reached'
                        break
                assert outcome == row['outcome'] and k == len(row['trace']) - 1
                records.append(row)
                if outcome == 'reached':
                    best = row['steps'] if best is None else min(best, row['steps'])
        # 诊断：diagnose 每有新的失败、diagnose2 有过失败后每次执行后，且之后还要再问时诊断一次；记录与结果一致
        diagnosis_path = path.parent / 'diagnoses.json'
        failures_before = [sum(r.get('outcome') == 'failed' for r in asks[:j]) for j in range(len(asks))]
        executions_before = [sum(r.get('verdict') == 'route' for r in asks[:j]) for j in range(len(asks))]
        made = json.loads(diagnosis_path.read_text(encoding='utf-8')) if diagnosis_path.exists() else []
        if result['variant'] == 'diagnose2':
            expected = sorted({e for e, f in zip(executions_before, failures_before) if f > 0})
            assert [item['after_executions'] for item in made] == expected
        else:
            expected = sorted({count for count in failures_before if count > 0}) if result['variant'] == 'diagnose' else []
            assert [item['after_failures'] for item in made] == expected
        assert result.get('diagnoses', 0) == len(made)
        executions = result['executions']
        optimal = [item['outcome'] == 'reached' and item['steps'] == result['optimal_steps'] for item in executions]
        assert result['final'] == any(optimal) and result['first'] == (optimal[:1] == [True])
        assert all(item['steps'] >= result['optimal_steps'] for item in executions if item['outcome'] == 'reached')
        assert (result['end_reason'] == 'optimal') == result['final']
        if result['kind'] == 'blocked':  # 按说明书的最短路线必定在实际环境中失败
            assert all(item['outcome'] == 'failed' for item, row in zip(executions, [r for r in asks if r['verdict'] == 'route'])
                       if item['planned'] == result['stated_steps'] and all(step['stated_legal'] for step in row['trace']))
        else:  # 只用说明书允许的动作走不出实际最短路线
            assert all(item['used_change'] for item, ok in zip(executions, optimal) if ok)
        counts[result['variant'], result['kind'], result['final']] += 1
    assert all(len(prompts) == 1 for prompts in firsts.values()) and len(firsts) == len(CHANGES) * PER_GROUP  # 各做法第一次提问相同
    print('SELFTEST OK mismatch', dict(sorted(counts.items())))


# ---------- 汇总 ----------
def summary(args):
    root = ROOT / 'data' / 'mismatch_probe' / args.report
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(root.glob('*/*/case_*/case_result.json'))]
    rows = [row for row in rows if row.get('finished')]
    cost = {}
    for variant in VARIANTS:
        path = root / variant / 'requests.jsonl'
        if path.exists():
            spent = collections.defaultdict(float)
            for line in path.read_text(encoding='utf-8').splitlines():
                item = json.loads(line)
                if 'event' in item:
                    spent.pop(item['case'], None)
                elif 'error' not in item:
                    spent[item['case']] += sum((item.get(key) or 0) * endpoint.PRICE[key] for key in ('input', 'output')) / 1e6
            cost[variant] = spent
    table = collections.defaultdict(list)
    for row in rows:
        table[row['task'], row['kind'], row['variant']].append(row)
    print(f'批次 {args.report}：{len(rows)} 个案例-做法')
    for task, kind in CHANGES:
        print(f'\n## {task} {KINDS[kind]}（{change_text(task, kind)}）')
        for variant in VARIANTS:
            cell = table[task, kind, variant]
            if not cell:
                continue
            first_failed = sum(row['executions'][:1] != [] and row['executions'][0]['outcome'] == 'failed' for row in cell)
            explored = sum(any(item['tried_forbidden'] for item in row['executions']) for row in cell)
            used = sum(any(item['used_change'] for item in row['executions']) for row in cell)
            usd = sum(cost.get(variant, {}).get(f"{task}_{kind}/{row['case']}", 0) for row in cell)
            print(f"  {VARIANTS[variant]:4} {len(cell):2} 例：首次最优 {sum(row['first'] for row in cell):2} | 最终最优 {sum(row['final'] for row in cell):2} | "
                  f"第一次执行失败 {first_failed:2} | 试过说明书禁止的动作 {explored:2} | " + ('用上捷径' if kind == 'shortcut' else '撞上改动') + f" {used:2} | "
                  f"提问 {sum(row['asks'] for row in cell):3} | ${usd:.2f}")
        pairs = [(a, b) for a in table[task, kind, 'memory'] for b in table[task, kind, 'fresh'] if a['case'] == b['case']]
        if pairs:
            win, loss = sum(a['final'] and not b['final'] for a, b in pairs), sum(b['final'] and not a['final'] for a, b in pairs)
            print(f'    最终最优逐例：带历史 {win}:{loss} 不带历史 (p={report.sign_test(win, loss):.2g})')
        if args.cases:
            for row in sorted(table[task, kind, 'memory'] + table[task, kind, 'fresh'], key=lambda row: (row['case'], row['variant'])):
                print(f"      case {row['case']} {row['variant']:6} 说明书 {row['stated_steps']} 实际 {row['optimal_steps']}: "
                      + ' '.join(f"{item['outcome']}:{item['steps']}" for item in row['executions']) + f" ({row['end_reason']})")
    for variant in VARIANTS:
        path = root / variant / 'requests.jsonl'
        if path.exists():
            print(VARIANTS[variant], endpoint.totals(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--make_cases', action='store_true')
    parser.add_argument('--batch')
    parser.add_argument('--variants', default='memory,fresh')
    parser.add_argument('--groups', help='逗号分隔的 任务:类别，默认全部六组')
    parser.add_argument('--num_cases', type=int, help='每组最多跑几例（从第 0 例起）')
    parser.add_argument('--max_plan_steps', type=int, default=16, help='路线长度上限，超过时按格式错误处理；默认与 v7 相同')
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--case_requests', type=int, default=20)
    parser.add_argument('--max_usd', type=float, default=6.0, help='两种做法合计的费用上限，超过后不再开始新案例')
    parser.add_argument('--endpoint', default='GPT61_NEW', help='.env 中的字段前缀')
    parser.add_argument('--env_file', default=str(ROOT / '.env'))
    parser.add_argument('--llm_source', default='gpt-6.1-sol')
    parser.add_argument('--reasoning_effort', default='low')
    parser.add_argument('--out', help='输出根目录，默认 data/')
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--report', help='批次名')
    parser.add_argument('--cases', action='store_true', help='汇总时列出逐例结果')
    arguments = parser.parse_args()
    load_algorithm(SOURCE)
    if arguments.make_cases:
        sys.exit(make_cases_files())
    if arguments.report:
        sys.exit(summary(arguments))
    os.environ['no_proxy'] = os.environ['NO_PROXY'] = '*'
    sys.exit(selftest(arguments) if arguments.selftest else run(arguments))
