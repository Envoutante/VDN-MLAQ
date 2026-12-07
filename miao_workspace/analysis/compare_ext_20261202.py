"""Fair baseline and the 47-case completion (started 2026-12-02), compared case by case.

Configs
  base  original-prompt MLAQ baseline           mlaq/20261124_1639_gpt61sol
  fb    fair baseline: MLAQ with the dialog prompt's panel rule corrected (same-step handoffs allowed)
                                                mlaq_tipfix/20261203_1757_gpt61sol_full
        (the 12/02 run mlaq_tipfix/20261202_0819_gpt61sol_full stopped at 77/162 and is contaminated; not used)
  v5c   C², run 1                               mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full
  v5c2  C², run 2                               mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2
  L3, L4, v7, v5, L4c                           the other full runs, on the 162 tested cases only

A full run tests the first 30 cases of each difficulty (162). The untested cases 30.. of difficulties 3-5 (8 + 24 + 15 = 47)
run in <source batch>_ext_d<d>, each starting from the source batch's own run_<d-1>/case_29 snapshot.
The 12/02 d4 and d5 extensions of base / v5c / v5c2 were contaminated by endpoint empty replies; their reruns
(client empty-reply retry, tools/llm_retry.py) are <source batch>_ext_d<d>_rerun1203. d3 extensions of 12/02 are clean.

Three case sets: the 162 tested, the 47 new, and all 209. Unfinished cases are skipped; pairs use cases finished on both sides.
Handoff groups come from exact BFS (fewest same-step vacate-and-fill handoffs over all optimal plans: 0, 1, >=2).

Usage: python3 compare_ext_20261202.py [--json OUT]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict
from math import comb

D = '/path/to/MARL_RSIHarness_data'
DATA = f'{D}/data/sort_dialog'
LOGS = f'{D}/logs'
sys.path.insert(0, f'{D}/analysis/diagnostics_20261127')
from sort_bfs import neighbors, vacate_fill, CUBES, GOAL  # noqa: E402

SIZES = [20, 28, 30, 30, 30, 24]          # cases per difficulty in a full run, in log order
EXT_D = (3, 4, 5)
FULL = {
    'base': ('mlaq/20261124_1639_gpt61sol', 'baseline_gpt61sol_20261124_1639.log'),
    'fb': ('mlaq_tipfix/20261203_1757_gpt61sol_full', 'full_mlaq_tipfix_20261203_1757.log'),
    'v5c': ('mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full', 'full_mlaq_langmarl_v5_cert_20261128_1358.log'),
    'v5c2': ('mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2',
             'full_mlaq_langmarl_v5_cert_full_rep2_20261129_1214.log'),
    'L3': ('mlaq_langmarl_v3/20261125_1500_gpt61sol_full', 'full_mlaq_langmarl_v3_20261125_1500.log'),
    'L4': ('mlaq_langmarl_v4/20261126_0858_gpt61sol_full', 'full_mlaq_langmarl_v4_20261126_0858.log'),
    'v7': ('vdn_mlaq_v7/20261126_1348_gpt61sol_full', 'full_vdn_mlaq_v7_20261126_1348.log'),
    'v5': ('mlaq_langmarl_v5/20261128_1358_gpt61sol_full', 'full_mlaq_langmarl_v5_20261128_1358.log'),
    'L4c': ('mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full', 'full_mlaq_langmarl_v4_cert_full_20261129_1214.log'),
}
EXTENDED = ('base', 'fb', 'v5c', 'v5c2')
EXT_SUFFIX = {(k, d): '_rerun1203' for k in ('base', 'v5c', 'v5c2') for d in (4, 5)}  # contaminated 12/02 runs replaced
PAIRS_162 = [('fb', 'base'), ('v5c', 'fb'), ('v5c2', 'fb'), ('L3', 'fb'), ('L4', 'fb'), ('v5', 'fb'), ('L4c', 'fb'),
             ('v7', 'fb')]
PAIRS_EXT = [('fb', 'base'), ('v5c', 'base'), ('v5c2', 'base'), ('v5c', 'fb'), ('v5c2', 'fb'), ('v5c2', 'v5c')]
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


def calls_from_full_log(log):
    """(difficulty, case) -> [LLM calls, hit the tree cap] for a full run (difficulties in order, SIZES cases each)."""
    per, idx, cur = {}, -1, None
    if not os.path.isfile(log):
        return per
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


def calls_from_ext_log(log, d):
    """Same for an extension log, which holds one difficulty."""
    per, cur = {}, None
    if not os.path.isfile(log):
        return per
    for line in open(log, errors='ignore'):
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            cur = (d, int(m.group(1)))
            per[cur] = [0, False]
        elif cur is None:
            continue
        elif line.startswith('Time elapsed:'):
            per[cur][0] += 1
        elif 'temporary language tree is too large' in line:
            per[cur][1] = True
    return per


def load(batch, min_case=0):
    out = {}
    for p in glob.glob(f'{DATA}/{batch}/run_*/case_*/case_result.json'):
        cid = int(p.split('case_')[1].split('/')[0])
        if cid < min_case:
            continue
        r = json.load(open(p))
        if r.get('finished') is True:
            out[(r['optimal_steps'], cid)] = (r, p.rsplit('/', 1)[0])
    return out


R, C = {}, {}
for k, (batch, log) in FULL.items():
    R[k] = {c: v for c, v in load(batch).items() if c[1] < 30}
    C[k] = calls_from_full_log(f'{LOGS}/{log}')
    if k in EXTENDED:
        for d in EXT_D:
            suf = EXT_SUFFIX.get((k, d), '')
            eb = f'{batch}_ext_d{d}{suf}'
            R[k].update({c: v for c, v in load(eb, 30).items() if c[0] == d})
            C[k].update(calls_from_ext_log(f'{LOGS}/ext_{batch.replace("/", "_")}_d{d}{suf}.log', d))

lib = json.load(open('/path/to/MARL_RSIHarness/VDN-MLAQ/algorithms/mlaq/environments/rocobench/envs/'
                     'task_sort_cases.json'))
n_by_d = {d: sum(c['optimal_steps'] == d for c in lib) for d in range(1, 7)}
ALL = [(d, i) for d in range(1, 7) for i in range(n_by_d[d])]
TESTED = [c for c in ALL if c[1] < 30]
NEW = [c for c in ALL if c[1] >= 30]
assert len(ALL) == 209 and len(TESTED) == 162 and len(NEW) == 47

hand = {}
for c in ALL:
    src = next((R[k][c][1] for k in R if c in R[k]), None)
    if src:
        opt, h = min_handoffs(task_start(src + '/Task.txt'))
        assert opt == c[0], (c, opt)
        hand[c] = min(h, 2)


def ok(k, c, field):
    return R[k][c][0][field] == c[0]


def table(title, keys, cases):
    print(f'\n## {title}')
    print('config  done  first final | final by d1..d6            | handoffs 0/1/>=2 final (of)  | LLM calls  cap')
    res = {}
    for k in keys:
        done = [c for c in cases if c in R[k]]
        if not done:
            print(f'{k:6}     0')
            continue
        fi = sum(ok(k, c, 'success_end_step') for c in done)
        fn = sum(ok(k, c, 'end_step') for c in done)
        per_d = [sum(ok(k, c, 'end_step') for c in done if c[0] == d) for d in range(1, 7)]
        per_h = [sum(ok(k, c, 'end_step') for c in done if hand.get(c) == g) for g in (0, 1, 2)]
        of_h = [sum(hand.get(c) == g for c in done) for g in (0, 1, 2)]
        calls = sum(C[k].get(c, [0])[0] for c in done)
        cap = sum(C[k].get(c, [0, False])[1] for c in done)
        agg = defaultdict(int)
        for c in done:
            r = R[k][c][0]
            for kk, v in (r.get('certified') or {}).items():
                if kk != 'total':
                    agg['cert_' + kk] += v
            tf = r.get('trajectory_feedback') or {}
            for kk in ('plans', 'plan_tried', 'plan_reached_goal'):
                agg[kk] += tf.get(kk, 0)
        res[k] = dict(done=len(done), first=fi, final=fn, final_by_d=per_d, final_by_handoff=per_h, handoff_sizes=of_h,
                      calls=calls, cap=cap, counters={a: b for a, b in agg.items() if b})
        print(f'{k:6} {len(done):5} {fi:6} {fn:5} | {per_d} | {per_h} of {of_h} | {calls:7} {cap:4}')
    return res


def pairs(title, plist, cases):
    print(f'-- pairs on {title} (cases finished on both sides): final a:b (p) | first a:b (p)')
    res = {}
    for a, b in plist:
        both = [c for c in cases if c in R[a] and c in R[b]]
        if not both:
            continue
        row = {'n': len(both)}
        for name, field in (('first', 'success_end_step'), ('final', 'end_step')):
            w = [c for c in both if ok(a, c, field) and not ok(b, c, field)]
            l = [c for c in both if ok(b, c, field) and not ok(a, c, field)]
            row[name] = dict(wins=w, losses=l, p=sign_p(len(w), len(l)))
        res[f'{a}_vs_{b}'] = row
        f, s = row['final'], row['first']
        print(f'{a:5} vs {b:5} n={len(both):3}: final {len(f["wins"])}:{len(f["losses"])} (p={f["p"]:.3f}) '
              f'| first {len(s["wins"])}:{len(s["losses"])} (p={s["p"]:.3f})  final wins {f["wins"]} losses {f["losses"]}')
    return res


out = {'n_by_d': n_by_d, 'handoff_sizes_new': [sum(hand.get(c) == g for c in NEW) for g in (0, 1, 2)]}
out['tested'] = table('162 tested cases (first 30 per difficulty)', list(FULL), TESTED)
out['pairs_tested'] = pairs('162', PAIRS_162, TESTED)
out['new'] = table('47 new cases (case 30.. of difficulties 3-5)', EXTENDED, NEW)
out['pairs_new'] = pairs('47', PAIRS_EXT, NEW)
out['all'] = table('all 209 cases', EXTENDED, ALL)
out['pairs_all'] = pairs('209', PAIRS_EXT, ALL)
print(f'\nhandoff groups among the 47 new cases (0/1/>=2): {out["handoff_sizes_new"]}')
if '--json' in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1, default=list)
