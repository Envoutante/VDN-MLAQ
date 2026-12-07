"""Compare full Sort runs (162 cases, empty memory) case by case: baseline, LangMARL v3/v4, VDN v7, v5, v5+cert (two runs),
v4+cert.

Per batch: first-try and final optimal counts per difficulty; cases split by how many same-step handoffs (vacate-and-fill)
an optimal plan needs at least (0, 1, >=2, from exact BFS); LLM calls and 40-node tree-cap hits from the run logs;
certificate and critic-plan counters. Pairwise: cases only one side solved, with a two-sided sign test.

Usage: python3 compare_full_20261128.py [--json OUT]
"""
import glob
import json
import re
import sys
from collections import defaultdict
from math import comb

D = '/path/to/MARL_RSIHarness_data'
DATA = f'{D}/data/sort_dialog'
LOGS = f'{D}/logs'
sys.path.insert(0, f'{D}/analysis/diagnostics_20261127')
from sort_bfs import neighbors, vacate_fill, CUBES, GOAL  # noqa: E402

SIZES = [20, 28, 30, 30, 30, 24]
BATCHES = {
    'base': ('mlaq/20261124_1639_gpt61sol', 'baseline_gpt61sol_20261124_1639.log'),
    'L3': ('mlaq_langmarl_v3/20261125_1500_gpt61sol_full', 'full_mlaq_langmarl_v3_20261125_1500.log'),
    'L4': ('mlaq_langmarl_v4/20261126_0858_gpt61sol_full', 'full_mlaq_langmarl_v4_20261126_0858.log'),
    'v7': ('vdn_mlaq_v7/20261126_1348_gpt61sol_full', 'full_vdn_mlaq_v7_20261126_1348.log'),
    'v5': ('mlaq_langmarl_v5/20261128_1358_gpt61sol_full', 'full_mlaq_langmarl_v5_20261128_1358.log'),
    'v5c': ('mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full', 'full_mlaq_langmarl_v5_cert_20261128_1358.log'),
    'L4c': ('mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full', 'full_mlaq_langmarl_v4_cert_full_20261129_1214.log'),
    'v5c2': ('mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2',
             'full_mlaq_langmarl_v5_cert_full_rep2_20261129_1214.log'),
}
PAIRS = [('v5', 'L4'), ('v5c', 'L4'), ('v5c', 'v5'), ('v5', 'base'), ('v5c', 'base'), ('L4', 'base'),
         ('L4c', 'L4'), ('v5c', 'L4c'), ('v5c2', 'L4'), ('v5c2', 'v5'), ('v5c2', 'L4c'), ('v5c2', 'v5c'), ('L4c', 'base'),
         ('v5c2', 'base')]
GOALST = tuple(GOAL[c] for c in CUBES)


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def min_handoffs(start):
    """(optimal steps, fewest handoffs over all optimal plans) by layered BFS."""
    dist, vf, frontier = {start: 0}, {start: 0}, [start]
    while frontier and GOALST not in dist:
        nxt = []
        for s in frontier:
            for joint, n in neighbors(s):
                cost = vf[s] + int(bool(vacate_fill(s, joint)))
                if n not in dist:
                    dist[n], vf[n] = dist[s] + 1, cost
                    nxt.append(n)
                elif dist[n] == dist[s] + 1:
                    vf[n] = min(vf[n], cost)
        frontier = nxt
    return dist.get(GOALST), vf.get(GOALST)


def task_start(path):
    txt = open(path).read().split('Original state:')[1].split('Target state:')[0]
    return tuple(int(txt.split(c + ' is on panel')[1][0]) for c in CUBES)


def calls_from_log(log):
    """(difficulty, case) -> [LLM calls, hit the tree cap]; cases are numbered within each difficulty."""
    per, idx, cur = {}, -1, None
    for line in open(log, errors='ignore'):
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            idx += 1
            acc = 0
            for d, n in enumerate(SIZES, 1):
                if idx < acc + n:
                    break
                acc += n
            cur = (d, int(m.group(1)))
            per[cur] = [0, False]
        elif cur is None:
            continue
        elif line.startswith('Time elapsed:'):
            per[cur][0] += 1
        elif 'temporary language tree is too large' in line:
            per[cur][1] = True
    return per


def load(batch):
    out = {}
    for p in glob.glob(f'{DATA}/{batch}/run_*/case_*/case_result.json'):
        r = json.load(open(p))
        if r.get('finished') is True:
            out[(r['optimal_steps'], int(p.split('case_')[1].split('/')[0]))] = (r, p.rsplit('/', 1)[0])
    return out


R = {k: load(b) for k, (b, _) in BATCHES.items()}
C = {k: calls_from_log(f'{LOGS}/{log}') for k, (_, log) in BATCHES.items()}
cases = sorted(set.intersection(*(set(v) for v in R.values())))
hand = {}
for key in cases:
    opt, h = min_handoffs(task_start(R['base'][key][1] + '/Task.txt'))
    assert opt == key[0], (key, opt)
    hand[key] = min(h, 2)
first = {k: {c: R[k][c][0]['success_end_step'] == c[0] for c in cases} for k in R}
final = {k: {c: R[k][c][0]['end_step'] == c[0] for c in cases} for k in R}

out = {'cases': len(cases), 'batches': {}, 'pairs': {}}
print(f'paired cases: {len(cases)}  | handoff groups (fewest handoffs in an optimal plan):',
      {g: sum(hand[c] == g for c in cases) for g in (0, 1, 2)})
hdr = 'batch  first final | final by difficulty d1..d6     | handoffs 0 / 1 / >=2 final | LLM calls  cap  steps'
print(hdr)
for k in R:
    per_d = [sum(final[k][c] for c in cases if c[0] == d) for d in range(1, 7)]
    per_h = [sum(final[k][c] for c in cases if hand[c] == g) for g in (0, 1, 2)]
    calls = sum(C[k].get(c, [0])[0] for c in cases)
    calls_d = [sum(C[k].get(c, [0])[0] for c in cases if c[0] == d) for d in range(1, 7)]
    cap = sum(C[k].get(c, [0, False])[1] for c in cases)
    steps = sum(R[k][c][0]['end_step'] or 0 for c in cases)
    agg = defaultdict(int)
    for c in cases:
        r = R[k][c][0]
        for kk, v in (r.get('certified') or {}).items():
            if kk != 'total':
                agg['cert_' + kk] += v
        tf = r.get('trajectory_feedback') or {}
        for kk in ('plans', 'invalid_plans', 'plan_tried', 'plan_steps_verified', 'plan_new_edges', 'plan_reached_goal'):
            agg[kk] += tf.get(kk, 0)
    out['batches'][k] = dict(first=sum(first[k].values()), final=sum(final[k].values()), final_by_d=per_d,
                             final_by_handoff=per_h, calls=calls, calls_by_d=calls_d, cap=cap, steps=steps,
                             counters={a: b for a, b in agg.items() if b})
    print(f'{k:5} {sum(first[k].values()):5} {sum(final[k].values()):5} | {per_d} | {per_h} | {calls:6} {cap:4} {steps:5}')
    print(f'        calls by difficulty {calls_d}  counters {out["batches"][k]["counters"]}')
print(f'handoff group sizes: {[sum(hand[c] == g for c in cases) for g in (0, 1, 2)]}')
for a, b in PAIRS:
    row = {}
    for name, M in (('first', first), ('final', final)):
        w = [c for c in cases if M[a][c] and not M[b][c]]
        l = [c for c in cases if M[b][c] and not M[a][c]]
        row[name] = dict(wins=w, losses=l, p=sign_p(len(w), len(l)))
    out['pairs'][f'{a}_vs_{b}'] = row
    print(f'{a} vs {b}: final {len(row["final"]["wins"])}:{len(row["final"]["losses"])} p={row["final"]["p"]:.3f} '
          f'wins {row["final"]["wins"]} losses {row["final"]["losses"]} | first {len(row["first"]["wins"])}:'
          f'{len(row["first"]["losses"])} p={row["first"]["p"]:.3f}')
if '--json' in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1, default=list)
