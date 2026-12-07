#!/usr/bin/env python3
"""Data-driven figures and numbers for the C² method page (reports/c2mlaq_method_20261130.html).

Rebuilds every data chart, the data-dependent diagrams (Sort task, bounds, worked example), the paired-test table and
the numbers quoted in the prose (<span data-n="key">…</span>) from batch results, run logs and memory snapshots, then
splices them into the page between <!--viz:NAME--> … <!--/viz:NAME--> markers. Safe to re-run.

Needs torch to read memory snapshots, so run it with the mlaq environment:
    $D/envs/mlaq/bin/python method_page_20261130.py [--report PATH] [--dump OUT.json]
Data loaders (BATCHES, load, calls_from_log, min_handoffs, sign_p) come from compare_full_20261128.py.
"""
import glob
import html
import json
import re
import subprocess
import sys
from collections import defaultdict

ROOT = '/path/to/MARL_RSIHarness_data'
REPORT = '/path/to/MARL_RSIHarness/reports/c2mlaq_method_20261130.html'
ALG = '/path/to/MARL_RSIHarness/VDN-MLAQ/algorithms/mlaq_langmarl_v5_cert'
if '--report' in sys.argv:
    REPORT = sys.argv[sys.argv.index('--report') + 1]
DUMP = sys.argv[sys.argv.index('--dump') + 1] if '--dump' in sys.argv else None

# ---------------------------------------------------------------- shared loaders (compare_full_20261128.py)
_argv, sys.argv = sys.argv, sys.argv[:1]
_src = open(f'{ROOT}/analysis/compare_full_20261128.py', encoding='utf-8').read()
exec(_src.split('R = {k: load(b)')[0])  # BATCHES, SIZES, DATA, LOGS, load, calls_from_log, min_handoffs, sign_p, ...
sys.argv = _argv
BATCHES['vdn4'] = ('vdn_mlaq_v4/20261125_1500_gpt61sol_full', 'full_vdn_mlaq_v4_20261125_1500.log')
from sort_bfs import REACH, step, bfs  # noqa: E402  (path set by the exec above)

sys.path[:0] = [ALG + '/environments', ALG]  # classes needed to unpickle memory snapshots
import torch  # noqa: E402

# Display names used in the main text (version codes appear only in the appendix mapping table).
NAMES = {
    'base': '基线 MLAQ',
    'vdn4': 'VDN 分解（直接移植）',
    'v7': 'VDN 分解（修复版）',
    'L3': '建议写进提示',
    'L4': '逐人修正',
    'v5': '+ 多步修正',
    'L4c': '+ 认证',
    'v5c': 'C²',
    'v5c2': 'C² 第二次',
}
LONG = {
    'base': '基线 MLAQ（数值路线）',
    'vdn4': 'VDN 分解，直接移植',
    'v7': 'VDN 分解，修复版',
    'L3': '评审建议写进提示（语言路线）',
    'L4': '逐人修正：编译为验证过的联合动作',
    'v5': '逐人修正 + 多步修正计划（无认证）',
    'L4c': '逐人修正 + 认证（无多步修正）',
    'v5c': 'C²（第一次运行）',
    'v5c2': 'C²（第二次运行）',
}
SHOW = ['base', 'L4', 'v5', 'L4c', 'v5c', 'v5c2']  # configurations shown in the per-group bar charts
ROLE = {'base': 'ctx', 'vdn4': 'ctx', 'L3': 'ctx', 'v7': 'ctx', 'L4': 'abl', 'v5': 'abl', 'L4c': 'abl', 'v5c': 'ours', 'v5c2': 'ours2'}
CN_CUBE = {'blue_square': '蓝', 'pink_polygon': '粉', 'yellow_trapezoid': '黄'}
CUBE_CLS = {'blue_square': 'cb', 'pink_polygon': 'cp', 'yellow_trapezoid': 'cy'}
DCN = {1: '1 步', 2: '2 步', 3: '3 步', 4: '4 步', 5: '5 步', 6: '6 步'}


def esc(s):
    return html.escape(str(s), quote=True).replace('\n', '&#10;')


def n(v):
    """Integer with thousands separators."""
    return f'{v:,}'


def pfmt(p):
    if p < 0.001:
        return 'p &lt; 0.001'
    return f'p = {p:.3f}' if p < 0.1 else f'p = {p:.2f}'


def pct(a, b):
    return f'{round(100 * a / b)}%'


# ---------------------------------------------------------------- results per batch
R = {k: load(b) for k, (b, _) in BATCHES.items()}
CALLS = {k: calls_from_log(f'{LOGS}/{log}') for k, (_, log) in BATCHES.items()}
CASES = sorted(set.intersection(*(set(v) for v in R.values())))
assert len(CASES) == 162, len(CASES)
HAND, LABEL_OK = {}, 0
for key in CASES:
    opt, h = min_handoffs(task_start(R['base'][key][1] + '/Task.txt'))
    LABEL_OK += opt == key[0]
    HAND[key] = min(h, 2)
FIRST = {k: {c: R[k][c][0]['success_end_step'] == c[0] for c in CASES} for k in R}
FINAL = {k: {c: R[k][c][0]['end_step'] == c[0] for c in CASES} for k in R}
GROUPS = {g: [c for c in CASES if HAND[c] == g] for g in (0, 1, 2)}


def tf_of(r):
    tf = r.get('trajectory_feedback') or {}
    if isinstance(tf, str):
        import ast
        tf = ast.literal_eval(tf)
    return tf


S = {}
for k in R:
    usage = {'requests': 0, 'in': 0, 'out': 0, 'has': False}
    plan = defaultdict(int)
    cert = defaultdict(int)
    for c in CASES:
        r = R[k][c][0]
        tf = tf_of(r)
        for part in (tf.get('usage') or {}).values():
            usage['has'] = True
            usage['requests'] += part.get('requests', 0)
            usage['in'] += part.get('input_tokens', 0)
            usage['out'] += part.get('output_tokens', 0)
        for kk in ('plans', 'plan_tried', 'plan_steps_verified', 'plan_known_steps', 'plan_new_edges',
                   'plan_rejected', 'plan_reached_goal', 'reviews', 'advised_tried', 'advised_rejected', 'directed_expansions'):
            plan[kk] += tf.get(kk, 0) or 0
        for kk, v in (r.get('certified') or {}).items():
            if kk != 'total':
                cert[kk] += v
    S[k] = dict(
        first=sum(FIRST[k].values()), final=sum(FINAL[k].values()),
        by_d=[sum(FINAL[k][c] for c in CASES if c[0] == d) for d in range(1, 7)],
        by_h=[sum(FINAL[k][c] for c in GROUPS[g]) for g in (0, 1, 2)],
        calls=sum(CALLS[k].get(c, [0])[0] for c in CASES),
        cap=sum(CALLS[k].get(c, [0, False])[1] for c in CASES),
        usage=usage, plan=dict(plan), cert=dict(cert))
    S[k]['improved'] = S[k]['final'] - S[k]['first']
    S[k]['not_first'] = 162 - S[k]['first']

PAIRS_SHOWN = [('L4', 'L3'), ('v5c', 'base'), ('v5c', 'L4'), ('v5c', 'v5'), ('v5c', 'L4c'),
               ('v5c2', 'base'), ('v5c2', 'L4'), ('v5c2', 'v5'), ('v5c2', 'L4c'), ('v5c2', 'v5c'),
               ('v5', 'L4'), ('L4c', 'L4'), ('L4', 'base')]
PAIR = {}
for a, b in PAIRS_SHOWN:
    w = [c for c in CASES if FINAL[a][c] and not FINAL[b][c]]
    l = [c for c in CASES if FINAL[b][c] and not FINAL[a][c]]
    PAIR[(a, b)] = dict(w=w, l=l, p=sign_p(len(w), len(l)))


# ---------------------------------------------------------------- per-case series in benchmark order
def cum(seq):
    out, t = [], 0
    for v in seq:
        t += v
        out.append(t)
    return out


CUM_CALLS = {k: cum([CALLS[k].get(c, [0])[0] for c in CASES]) for k in R}
CUM_FAIL = {k: cum([0 if FINAL[k][c] else 1 for c in CASES]) for k in R}


def cert_series(k):
    """Certificate table size and memory-graph size after each case (from per-case memory snapshots)."""
    certs, nodes, edges = [], [], []
    for c in CASES:
        r, case_dir = R[k][c]
        certs.append((r.get('certified') or {}).get('total', 0))
        t = torch.load(f'{case_dir}/lang_tree.pth', weights_only=False)
        nodes.append(len(t.nodes))
        edges.append(sum(len(x.children) for x in t.nodes))
    return certs, nodes, edges


CERTS = {k: cert_series(k) for k in ('v5c', 'v5c2', 'L4c')}
MEM = {k: cert_series(k)[1:] for k in ('v5',)}


# ---------------------------------------------------------------- assumption checks
def parse_state(txt):
    f = dict(re.findall(r'(\w+) is on panel(\d+)', txt))
    return tuple(int(f[c]) for c in CUBES) if all(c in f for c in CUBES) else None


def parse_joint(a, s):
    out = []
    for agent in REACH:
        m = re.search(rf'NAME {agent} ACTION (WAIT|PICK (\w+) PLACE panel(\d+))', a)
        if not m:
            return None
        if m.group(1) == 'WAIT':
            out.append(None)
            continue
        cube, q = m.group(2), int(m.group(3))
        if cube not in CUBES or s[CUBES.index(cube)] not in REACH[agent] or q not in REACH[agent]:
            return None
        out.append((cube, q))
    return tuple(out)


DSTAR = {}


def dstar(s):
    if s not in DSTAR:
        DSTAR[s] = bfs(s)[0][GOALST]
    return DSTAR[s]


def executed_route(case_dir, last=True, round_id=None):
    """States and logged joint actions of an execution round (the last one by default)."""
    rounds = sorted(glob.glob(f'{case_dir}/interact/round_*/log.txt'), key=lambda x: int(x.split('round_')[1].split('/')[0]))
    path = rounds[-1] if round_id is None else f'{case_dir}/interact/round_{round_id}/log.txt'
    text = open(path, errors='ignore').read()
    states = [parse_state(text.split('Initial state:')[1].split('Target state:')[0])]
    acts = []
    for block in text.split('------ Step ')[1:]:
        act, _, rest = block.partition('State:')
        acts.append(act)
        states.append(parse_state(rest))
        if states[-1] == GOALST:
            break
    return states, acts


CHECK = {}
for k in ('v5c', 'v5c2', 'L4c', 'v5', 'L4', 'base'):
    batch = BATCHES[k][0]
    tree = torch.load(f'{DATA}/{batch}/lang_tree.pth', weights_only=False)
    true_edges = wrong_edges = 0
    for node in tree.nodes:
        s = parse_state(node.state)
        for child in node.children:
            j = parse_joint(child['action'], s) if s else None
            if j is not None and step(s, j) == parse_state(child['child'].state):
                true_edges += 1
            else:
                wrong_edges += 1
    replay_ok = 0
    for c in CASES:
        states, acts = executed_route(R[k][c][1])
        s, ok = states[0], True
        for i, a in enumerate(acts):
            j = parse_joint(a, s)
            nxt = step(s, j) if j is not None else None
            if nxt is None or nxt != states[i + 1]:
                ok = False
                break
            s = nxt
        replay_ok += ok
    cert = getattr(tree, 'certified', {}) or {}
    cert_ok = sum(dstar(parse_state(t)) == d for t, d in cert.items())
    exe = set()
    for c in CASES:
        if FINAL[k][c]:
            states, _ = executed_route(R[k][c][1])
            exe.update((s, len(states) - 1 - i) for i, s in enumerate(states[:-1]))
    cs = {(parse_state(t), d) for t, d in cert.items()}
    CHECK[k] = dict(nodes=len(tree.nodes), edges=true_edges + wrong_edges, wrong=wrong_edges, replay_ok=replay_ok,
                    certs=len(cert), cert_ok=cert_ok, cert_eq_exec=(cs == exe) if cert else None,
                    replans=sum((R[k][c][0].get('env_replans') or 0) for c in CASES))

# Label-free lower bound (offline): parse the printed results of labelfree_pdb_20261130.py.
_pdb = subprocess.run([sys.executable, f'{ROOT}/analysis/labelfree_pdb_20261130.py',
                       BATCHES['v5c'][0], BATCHES['v5c2'][0], BATCHES['L4c'][0]],
                      capture_output=True, text=True, check=True).stdout
PDB = dict(tight=re.search(r'tight at (\d+)/(\d+)', _pdb).groups(),
           runs=[tuple(map(int, m)) for m in re.findall(r'label rule (\d+); PDB label-free rule (\d+) \(wrong (\d+)\)', _pdb)])


# ---------------------------------------------------------------- worked example: 4-step case 25
EX = (4, 25)


def example():
    out = {}
    case_dir = R['v5c'][EX][1]
    first_states, first_acts = executed_route(case_dir, round_id=0)
    final_states, final_acts = executed_route(case_dir)
    events = [json.loads(line) for line in open(f'{case_dir}/trajectory_feedback.jsonl')]
    plan = next(e for e in events if e.get('event') == 'plan_added')
    before = torch.load(f'{R["v5c"][(4, 24)][1]}/lang_tree.pth', weights_only=False).certified
    after = torch.load(f'{case_dir}/lang_tree.pth', weights_only=False).certified
    before_s = {parse_state(t): d for t, d in before.items()}
    after_s = {parse_state(t): d for t, d in after.items()}
    tf = tf_of(R['v5c'][EX][0])
    # memory before the plan: the snapshot after the first execution is not stored separately, so take the end-of-case
    # tree and drop the plan's two new edges; their tails are the plan start and the state after its first step.
    out.update(first_states=first_states, first_acts=first_acts, final_states=final_states, final_acts=final_acts,
               plan_actions=plan['joint_actions'], plan_from=plan['from_step'], plan_executed=plan['executed_steps'],
               certified_before=[before_s.get(s) for s in final_states[:-1]],
               certified_after=[after_s.get(s) for s in final_states[:-1]],
               known=tf.get('plan_known_steps', 0), new=tf.get('plan_new_edges', 0),
               reached=tf.get('plan_reached_goal', 0), dstar=[dstar(s) for s in final_states])
    for k in ('v5c', 'v5c2', 'v5', 'L4', 'base'):
        r = R[k][EX][0]
        out[f'calls_{k}'] = CALLS[k].get(EX, [0])[0]
        out[f'cap_{k}'] = CALLS[k].get(EX, [0, False])[1]
        out[f'end_{k}'] = r['end_step']
        out[f'first_{k}'] = r['success_end_step']
        out[f'plans_{k}'] = tf_of(r).get('plans')
    rep_events = [json.loads(line) for line in open(f'{R["v5c2"][EX][1]}/trajectory_feedback.jsonl')]
    rep_plan = next((e for e in rep_events if e.get('event') == 'plan_added'), None)
    out['same_plan_rep2'] = rep_plan is not None and rep_plan['joint_actions'] == plan['joint_actions']
    out['hand'] = HAND[EX]
    return out


EXD = example()

# v5's failed cases (all hit the cap) and what C² did on them
V5_FAIL = [c for c in CASES if not FINAL['v5'][c]]
MECH = [dict(case=c, v5=CALLS['v5'][c][0], v5cap=CALLS['v5'][c][1], v5c=CALLS['v5c'][c][0], v5c_ok=FINAL['v5c'][c],
             v5c2=CALLS['v5c2'][c][0], v5c2_ok=FINAL['v5c2'][c], v5c2cap=CALLS['v5c2'][c][1]) for c in V5_FAIL]

# ---------------------------------------------------------------- evidence for the dilemma (D1 credit, D2 exploration)
DIAG = f'{ROOT}/analysis/diagnostics_20261127'


def ws_counts(batches):
    keys = ('added', 'prompt_uses', 'directed_expansions', 'new_edges', 'executed_edges', 'advised_tried',
            'advised_new_edges', 'advised_rejected')
    tot = dict.fromkeys(keys, 0)
    for b in batches:
        for p in glob.glob(f'{DATA}/{b}/run_*/case_*/case_result.json'):
            r = json.load(open(p))
            if r.get('finished') is not True:
                continue
            t = tf_of(r)
            for k in keys:
                tot[k] += t.get(k, 0) or 0
    return tot


# warm starts on 4-step and 6-step cases from the same baseline snapshots: advice in prompts (v2), advice-directed
# expansions decided by the dialog (v3), advice compiled into a verified joint action (v4)
FUNNEL = {
    'v2': ws_counts(['mlaq_langmarl_v2/20261125_0620_gpt61sol_ws3', 'mlaq_langmarl_v2/20261125_0623_gpt61sol_ws5']),
    'v3': ws_counts(['mlaq_langmarl_v3/20261125_0924_gpt61sol_ws3', 'mlaq_langmarl_v3/20261125_0924_gpt61sol_ws5']),
    'v4': ws_counts(['mlaq_langmarl_v4/20261125_1358_gpt61sol_ws3', 'mlaq_langmarl_v4/20261125_1358_gpt61sol_ws5']),
}


def run_diag(script, *args):
    return subprocess.run([sys.executable, f'{DIAG}/{script}', *args], capture_output=True, text=True, check=True,
                          cwd=DIAG).stdout


# proposals at states where every optimal move is a same-step handoff (exact BFS), dialog vs advice-compiled
_vf = run_diag('vf_transfer.py', f'{LOGS}/baseline_gpt61sol_20261124_1639.log', f'{LOGS}/full_mlaq_langmarl_v4_20261126_0858.log')
MUST = {}
for block in _vf.split('== ')[1:]:
    name = 'base' if block.startswith('baseline') else 'L4'
    for line in block.splitlines()[1:]:
        mode = line.split()[0]
        pairs = re.findall(r'at must-handoff states (\d+)/(\d+)', line)
        MUST[(name, mode)] = (sum(int(a) for a, _ in pairs), sum(int(b) for _, b in pairs))
# checker rejections of advice-compiled joint actions, judged against the exact rules
_adv = run_diag('advice_cases.py')
_rej = re.findall(r"\('rejected', '([^']*)'\)", _adv.split('checker rejections:')[1])
REJ_TRUE = sum('INVALID' in q for q in _rej)
REJ_N = len(_rej)
# share of LLM expansions at states already certified by earlier solved cases; failures that ended at the cap
_specs = {'base': ('baseline_gpt61sol_20261124_1639.log', BATCHES['base'][0]),
          'L4': ('full_mlaq_langmarl_v4_20261126_0858.log', BATCHES['L4'][0]),
          'v5': ('full_mlaq_langmarl_v5_20261128_1358.log', BATCHES['v5'][0]),
          'v5c': ('full_mlaq_langmarl_v5_cert_20261128_1358.log', BATCHES['v5c'][0]),
          'v5c2': ('full_mlaq_langmarl_v5_cert_full_rep2_20261129_1214.log', BATCHES['v5c2'][0])}
_cs = run_diag('certified_share.py', *[f'{k}={a}={b}' for k, (a, b) in _specs.items()])
LEAK = {}
for m in re.finditer(r'(\w+): LLM expansions (\d+), at certified states (\d+) \((\d+)%\);.*?hit the 40-node cap (\d+), '
                     r'of which finally non-optimal (\d+) \(of (\d+) non-optimal\)', _cs):
    LEAK[m.group(1)] = dict(exp=int(m.group(2)), cert=int(m.group(3)), cap=int(m.group(5)), capfail=int(m.group(6)),
                            fail=int(m.group(7)))
assert set(LEAK) == set(_specs), _cs
for k in LEAK:
    assert LEAK[k]['fail'] == 162 - S[k]['final'], (k, LEAK[k])

# fairness controls on the 14 handoff cases at 4 and 5 steps (warm starts paired with the original batches)
H45 = [c for c in CASES if c[0] in (4, 5) and HAND[c] >= 1]


def ws_final(prefix):
    out = {}
    for suf, d in (('ws3', 4), ('ws4', 5)):
        for p in glob.glob(f'{DATA}/{prefix}_{suf}/run_{d - 1}/case_*/case_result.json'):
            r = json.load(open(p))
            if r.get('finished'):
                out[(d, int(p.split('case_')[1].split('/')[0]))] = r['end_step'] == d
    return out


FAIR = {'tipfix': ws_final('mlaq_tipfix/20261127_1241_gpt61sol'), 'nohint': ws_final('mlaq_langmarl_v4_nohint/20261127_1241_gpt61sol'),
        'v5ws': ws_final('mlaq_langmarl_v5/20261127_1211_gpt61sol')}
for k in FAIR:
    assert len(FAIR[k]) == 60, (k, len(FAIR[k]))
FAIR_H = {k: sum(v[c] for c in H45) for k, v in FAIR.items()}
FAIR_H['base'] = sum(FINAL['base'][c] for c in H45)
FAIR_H['L4'] = sum(FINAL['L4'][c] for c in H45)
FAIR_F = {k: sum(v.values()) for k, v in FAIR.items()}
FAIR_F['base'] = sum(FINAL['base'][c] for c in CASES if c[0] in (4, 5))
FAIR_F['L4'] = sum(FINAL['L4'][c] for c in CASES if c[0] in (4, 5))


# ---------------------------------------------------------------- numbers quoted in the prose
NUM = {}


def put(key, value):
    NUM[key] = value


for k in R:
    put(f'{k}_final', S[k]['final'])
    put(f'{k}_first', S[k]['first'])
    put(f'{k}_calls', n(S[k]['calls']))
    put(f'{k}_cap', S[k]['cap'])
    put(f'{k}_h2', S[k]['by_h'][2])
    put(f'{k}_h1', S[k]['by_h'][1])
    put(f'{k}_improved', S[k]['improved'])
    put(f'{k}_notfirst', S[k]['not_first'])
put('n_h0', len(GROUPS[0]))
put('n_h1', len(GROUPS[1]))
put('n_h2', len(GROUPS[2]))
put('n_hand', len(GROUPS[1]) + len(GROUPS[2]))
put('base_hand', S['base']['by_h'][1] + S['base']['by_h'][2])
put('v5_fail', len(V5_FAIL))
put('v5_fail_cap', sum(m['v5cap'] for m in MECH))
put('v5c_on_v5fail', sum(m['v5c_ok'] for m in MECH))
put('v5c2_on_v5fail', sum(m['v5c2_ok'] for m in MECH))
put('v5_fail_calls_lo', min(m['v5'] for m in MECH))
put('v5_fail_calls_hi', max(m['v5'] for m in MECH))
put('v5c_fail_calls_lo', min(m['v5c'] for m in MECH))
put('v5c_fail_calls_hi', max(m['v5c'] for m in MECH))
put('v5_fail_calls_mean', round(sum(m['v5'] for m in MECH) / len(MECH)))
put('v5c_fail_calls_mean', round(sum(m['v5c'] for m in MECH) / len(MECH)))
put('v5c2_fail_calls_mean', round(sum(m['v5c2'] for m in MECH) / len(MECH)))
for k in ('v5c', 'v5c2'):
    put(f'{k}_save_base', f"{round(100 * (1 - S[k]['calls'] / S['base']['calls']))}%")
    put(f'{k}_save_L4', f"{round(100 * (1 - S[k]['calls'] / S['L4']['calls']))}%")
put('L4c_save_L4', f"{round(100 * (1 - S['L4c']['calls'] / S['L4']['calls']))}%")
for k in ('L4', 'v5', 'v5c', 'v5c2', 'L4c'):
    u = S[k]['usage']
    put(f'{k}_tok_in', f"{u['in'] / 1e6:.2f}M")
    put(f'{k}_tok_out', f"{u['out'] / 1e6:.2f}M")
for k in ('v5c', 'v5c2'):
    put(f'{k}_tokin_save', f"{round(100 * (1 - S[k]['usage']['in'] / S['L4']['usage']['in']))}%")
    put(f'{k}_tokout_save', f"{round(100 * (1 - S[k]['usage']['out'] / S['L4']['usage']['out']))}%")
for (a, b), v in PAIR.items():
    put(f'pair_{a}_{b}', f"{len(v['w'])}:{len(v['l'])}")
    put(f'p_{a}_{b}', pfmt(v['p']))
for k in ('v5c', 'v5c2', 'L4c', 'v5', 'L4', 'base'):
    for kk, v in CHECK[k].items():
        put(f'chk_{k}_{kk}', v)
put('chk_edges_all', n(sum(CHECK[k]['edges'] for k in CHECK)))
put('chk_edges_wrong', sum(CHECK[k]['wrong'] for k in CHECK))
put('chk_replay_ok', n(sum(CHECK[k]['replay_ok'] for k in CHECK)))
put('chk_replay_total', n(162 * len(CHECK)))
put('chk_certs_all', CHECK['v5c']['certs'] + CHECK['v5c2']['certs'] + CHECK['L4c']['certs'])
put('chk_certs_ok', CHECK['v5c']['cert_ok'] + CHECK['v5c2']['cert_ok'] + CHECK['L4c']['cert_ok'])
put('label_ok', LABEL_OK)
for k in ('v5c', 'v5c2', 'L4c'):
    put(f'{k}_vremoved', S[k]['cert'].get('virtual_removed', 0))
    put(f'{k}_spliced', S[k]['cert'].get('adopted_edges', 0))
    put(f'{k}_certs', CERTS[k][0][-1])
    put(f'{k}_memnodes', CERTS[k][1][-1])
    put(f'{k}_memedges', CERTS[k][2][-1])
    put(f'{k}_certshare', pct(CERTS[k][0][-1], CERTS[k][1][-1]))
put('v5_memedges', MEM['v5'][1][-1])
put('v5_memnodes', MEM['v5'][0][-1])
for k in ('v5', 'v5c', 'v5c2'):
    for kk in ('plans', 'plan_tried', 'plan_steps_verified', 'plan_known_steps', 'plan_new_edges', 'plan_rejected',
               'plan_reached_goal', 'reviews'):
        put(f'{k}_{kk}', S[k]['plan'].get(kk, 0))
put('pdb_tight', f'{round(100 * int(PDB["tight"][0]) / int(PDB["tight"][1]))}%')
for i, k in enumerate(('v5c', 'v5c2', 'L4c')):
    lab, free, wrong = PDB['runs'][i]
    put(f'pdb_{k}_label', lab)
    put(f'pdb_{k}_free', free)
    put(f'pdb_{k}_wrong', wrong)
put('pdb_share', f"{round(100 * sum(r[1] for r in PDB['runs']) / sum(r[0] for r in PDB['runs']))}%")
for kk in ('calls_v5c', 'calls_v5c2', 'calls_v5', 'calls_L4', 'calls_base', 'known', 'new'):
    put(f'ex_{kk}', EXD[kk])
put('ex_cert_new', sum(1 for b_, a_ in zip(EXD['certified_before'], EXD['certified_after']) if b_ is None and a_ is not None))
put('ex_cert_old', sum(1 for b_ in EXD['certified_before'] if b_ is not None))

# claims checked against the data before they are printed in the prose
put('base_fail', 162 - S['base']['final'])
put('base_fail_cap', sum(1 for c in CASES if not FINAL['base'][c] and CALLS['base'].get(c, [0, False])[1]))
for k in ('base', 'L4', 'v5', 'v5c', 'v5c2'):
    put(f'{k}_f5', SIZES[4] - S[k]['by_d'][4])
put('h0_lo', min(S[k]['by_h'][0] for k in SHOW))
put('h0_hi', max(S[k]['by_h'][0] for k in SHOW))
put('chk_err_files', sum(1 for k in CHECK if glob.glob(f"{DATA}/{BATCHES[k][0]}/memory.pth")))
put('chk_replans_all', sum(CHECK[k]['replans'] for k in CHECK))
_rep_l = PAIR[('v5c2', 'v5c')]['l']
assert all(HAND[c] == 2 and c[0] == 5 for c in _rep_l), _rep_l
assert all(not CALLS['v5c2'][c][1] for c in _rep_l)
put('rep_loss_n', len(_rep_l))
OTHERS = ('base', 'L4', 'v5', 'L4c')
assert all(CUM_FAIL[k][i] <= min(CUM_FAIL[o][i] for o in OTHERS) for k in ('v5c', 'v5c2') for i in range(len(CASES)))
_pd = lambda k: [sum(CALLS[k].get(c, [0])[0] for c in CASES if c[0] == d) for d in range(1, 7)]
CALLS_FROM = next(d for d in range(1, 7) if all(_pd(k)[e - 1] < min(_pd(o)[e - 1] for o in ('base', 'L4', 'v5'))
                                              for k in ('v5c', 'v5c2') for e in range(d, 7)))
put('calls_from', CALLS_FROM)
put('v5c2_loss_v5', len(PAIR[('v5c2', 'v5')]['l']))
assert all(len(PAIR[('v5c', b)]['l']) == 0 for b in ('base', 'L4', 'v5', 'L4c'))
assert all(len(PAIR[('v5c2', b)]['l']) == 0 for b in ('base', 'L4', 'L4c'))

# storyline evidence: transplant, saying vs doing, budget leakage, fairness controls, ladder
for k in ('vdn4', 'v7', 'L3'):
    put(f'{k}_final', S[k]['final'])
    put(f'{k}_calls', n(S[k]['calls']))
_v7_dec = _v7_dis = 0
for c in CASES:
    ft = R['v7'][c][0].get('fixed_teammate') or {}
    if isinstance(ft, str):
        import ast
        ft = ast.literal_eval(ft)
    _v7_dec += ft.get('decisions', 0) or 0
    _v7_dis += ft.get('vdn_disagree', 0) or 0
put('vdn_dec', _v7_dec)
put('vdn_dis', _v7_dis)
for k, f in FUNNEL.items():
    for kk, v in f.items():
        put(f'f_{k}_{kk}', v)
put('f_v4_exec_ratio', round(FUNNEL['v4']['executed_edges'] / max(FUNNEL['v2']['executed_edges'], FUNNEL['v3']['executed_edges']), 1))
for (name, mode), (a, b) in MUST.items():
    put(f'must_{name}_{mode}', f'{a}/{b}')
put('rej_true', REJ_TRUE)
put('rej_n', REJ_N)
for k in ('L4', 'L4c'):
    put(f'{k}_adv_tried', S[k]['plan'].get('advised_tried', 0))
    put(f'{k}_adv_rej', S[k]['plan'].get('advised_rejected', 0))
    put(f'{k}_adv_rej_pct', pct(S[k]['plan'].get('advised_rejected', 0), S[k]['plan'].get('advised_tried', 1)))
for k, v in LEAK.items():
    put(f'leak_{k}', pct(v['cert'], v['exp']))
    put(f'leak_{k}_n', f"{v['cert']}/{v['exp']}")
    put(f'capfail_{k}', f"{v['capfail']}/{v['fail']}")
for k, v in FAIR_H.items():
    put(f'fair_h_{k}', v)
for k, v in FAIR_F.items():
    put(f'fair_f_{k}', v)
put('n_h45', len(H45))
put('d_cert', S['L4c']['final'] - S['L4']['final'])
put('d_plan', S['v5']['final'] - S['L4']['final'])
put('d_both_lo', S['v5c2']['final'] - S['L4']['final'])
put('d_both_hi', S['v5c']['final'] - S['L4']['final'])
put('base_first_pct', pct(S['base']['first'], 162))
put('vdn4_calls_more', f"{round(100 * (S['vdn4']['calls'] / S['base']['calls'] - 1))}%")
put('v7_calls_more', f"{round(100 * (S['v7']['calls'] / S['base']['calls'] - 1))}%")

if DUMP:
    json.dump(dict(S=S, NUM=NUM, CHECK=CHECK, PDB=PDB, EX={k: (v if not isinstance(v, (list, tuple)) else [str(x) for x in v]) for k, v in EXD.items()},
                   MECH=[{**m, 'case': list(m['case'])} for m in MECH],
                   PAIR={f'{a}|{b}': dict(w=[list(c) for c in v['w']], l=[list(c) for c in v['l']], p=v['p']) for (a, b), v in PAIR.items()}),
              open(DUMP, 'w'), ensure_ascii=False, indent=1, default=str)


# ================================================================ figure helpers
KCLS = {'base': 'n1', 'vdn4': 'n1', 'L3': 'n1', 'v7': 'n1', 'L4': 'n2', 'L4c': 'n2', 'v5': 'n3', 'v5c': 'ours', 'v5c2': 'ours2'}


def ticks(lo, hi, step_):
    out, v = [], lo
    while v <= hi + 1e-9:
        out.append(v)
        v += step_
    return out


def svg(w, h, label, cls=''):
    return f'<svg class="chart {cls}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}">'


FIGNO = dict(ladder=1, task=2, funnel=3, leak=4, pipeline=5, bounds=6, example=7, pareto=8, ablation=9, handoff=10,
             difficulty=11, improve=12, mechanism=13, cumulative=14, certs=15)


def figure(fid, no, title, body, cap, table='', legend=''):
    tv = f'<details class="tv"><summary>表格视图</summary><div class="tbl-wrap">{table}</div></details>' if table else ''
    return (f'<figure class="fig" id="{fid}">\n<figcaption class="fig-head"><span class="fig-no">图 {no}</span>'
            f'<span class="fig-title">{title}</span></figcaption>\n{legend}{body}\n<p class="fig-cap">{cap}</p>\n{tv}\n</figure>')


def table(head, rows, num_cols=()):
    th = ''.join(f'<th{" class=num" if i in num_cols else ""}>{h}</th>' for i, h in enumerate(head))
    tr = ''.join('<tr>' + ''.join(f'<td{" class=num" if i in num_cols else ""}>{v}</td>' for i, v in enumerate(r)) + '</tr>'
                 for r in rows)
    return f'<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def legend(items):
    """items: (label, kind, cls) with kind 'dot' | 'line' | 'bar'."""
    out = []
    for label, kind, cls in items:
        out.append(f'<span class="lg"><i class="lg-{kind} k-{cls}"></i>{label}</span>')
    return f'<div class="legend">{"".join(out)}</div>'


def case_name(c):
    return f'{c[0]} 步 · case {c[1]}'


# ================================================================ 图 1: calls vs final optimal
def fig_pareto():
    keys = ['base', 'vdn4', 'v7', 'L3', 'L4', 'v5', 'L4c', 'v5c', 'v5c2']
    W, H, L, Rr, T, B = 760, 440, 64, 28, 26, 382
    X = lambda v: L + (W - L - Rr) * v / 9000
    Y = lambda v: B - (B - T) * (v - 116) / (164 - 116)
    p = [svg(W, H, '每个配置的 LLM 调用数与最终最优 case 数')]
    for v in ticks(120, 160, 5):
        p.append(f'<line class="gr" x1="{L}" x2="{W - Rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tk" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    for v in ticks(0, 9000, 1500):
        p.append(f'<text class="tk" x="{X(v):.1f}" y="{B + 20}" text-anchor="middle">{n(v)}</text>')
    p.append(f'<line class="ax" x1="{L}" x2="{W - Rr}" y1="{B}" y2="{B}"/>')
    p.append(f'<line class="ref" x1="{L}" x2="{W - Rr}" y1="{Y(162):.1f}" y2="{Y(162):.1f}"/>'
             f'<text class="tk" x="{W - Rr}" y="{Y(162) - 6:.1f}" text-anchor="end">全部 162 个 case</text>')
    p.append(f'<text class="al" x="{(L + W - Rr) / 2}" y="{H - 14}" text-anchor="middle">LLM 调用次数（全部请求，越少越好）</text>')
    p.append(f'<text class="al" x="16" y="{(T + B) / 2}" text-anchor="middle" transform="rotate(-90 16 {(T + B) / 2})">最终最优 case 数</text>')
    place = {'v5c': (12, -8, 'start'), 'v5c2': (12, 5, 'start'), 'L4c': (12, 5, 'start'), 'v5': (12, 4, 'start'),
             'L4': (12, 9, 'start'), 'L3': (12, 4, 'start'), 'base': (-12, 4, 'end'), 'v7': (12, 4, 'start'), 'vdn4': (-12, 4, 'end')}
    for k in keys:
        x, y = X(S[k]['calls']), Y(S[k]['final'])
        r = 7 if k.startswith('v5c') else 5.5
        dx, dy, anchor = place[k]
        tip = f"{LONG[k]}\n最终最优 {S[k]['final']} / 162\nLLM 调用 {n(S[k]['calls'])}\n撞上限 {S[k]['cap']} 次"
        p.append(f'<g class="hit" tabindex="0" data-tip="{esc(tip)}"><circle class="hz" cx="{x:.1f}" cy="{y:.1f}" r="14"/>'
                 f'<circle class="dot k-{KCLS[k]}" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/></g>')
        cls = 'lbs' if k.startswith('v5c') else 'lb'
        p.append(f'<text class="{cls}" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{esc(NAMES[k])} · {S[k]["final"]}</text>')
    p.append('</svg>')
    rows = [[LONG[k], S[k]['final'], S[k]['first'], n(S[k]['calls']), S[k]['cap']] for k in keys]
    tbl = table(['配置', '最终最优', '首次最优', 'LLM 调用', '撞上限'], rows, num_cols=(1, 2, 3, 4))
    lg = legend([('C²（第一次运行）', 'dot', 'ours'), ('C²（第二次运行）', 'dot', 'ours2'),
                 ('消融：只含一部分组件', 'dot', 'n2'), ('基线与直接移植', 'dot', 'n1')])
    save = round(100 * S['v5c']['calls'] / S['base']['calls']), round(100 * S['v5c2']['calls'] / S['base']['calls'])
    title = f'C² 只用基线 MLAQ {save[0]}%–{save[1]}% 的 LLM 调用，解出的 case 最多'
    cap = ('每个点是一次完整实验：RoCoBench Sort 的 162 个 case，从空记忆开始按难度顺序运行。横轴统计全部 LLM 请求（提议、检查、'
           '预测和评审），纵轴是最终达到标注最优步数的 case 数，左上方更好。')
    return figure('fig-pareto', FIGNO['pareto'], title, f'<div class="chart-scroll">{"".join(p)}</div>', cap, tbl, lg)


# ================================================================ worked example details (4-step case 25)
def joint_text(a):
    out = []
    for agent, x in re.findall(r'NAME (\w+) ACTION ([^\n]+)', a):
        m = re.match(r'PICK (\w+) PLACE panel(\d)', x.strip())
        if m:
            out.append((agent, CN_CUBE[m.group(1)], m.group(2)))
    return out


def example_details():
    prev = torch.load(f'{R["v5c"][(4, 24)][1]}/lang_tree.pth', weights_only=False)
    graph = defaultdict(set)
    for node in prev.nodes:
        s = parse_state(node.state)
        for child in node.children:
            graph[s].add(parse_state(child['child'].state))
    for a, b in zip(EXD['first_states'], EXD['first_states'][1:]):
        graph[a].add(b)
    known_edges = {(s, t) for s in graph for t in graph[s]}
    # plan route replayed with the exact simulator
    s = EXD['first_states'][EXD['plan_from'] - 1]
    plan_states, plan_known = [s], []
    for a in EXD['plan_actions']:
        nxt = step(s, parse_joint(a, s))
        plan_known.append((s, nxt) in known_edges)
        plan_states.append(nxt)
        s = nxt
    assert plan_states == EXD['final_states'], (plan_states, EXD['final_states'])
    assert sum(plan_known) == EXD['known'] and len(plan_known) - sum(plan_known) == EXD['new']

    def dist_to_goal(g):
        rev = defaultdict(set)
        for a_ in g:
            for b_ in g[a_]:
                rev[b_].add(a_)
        d, frontier = {GOALST: 0}, [GOALST]
        while frontier:
            nf = []
            for x in frontier:
                for y in rev[x]:
                    if y not in d:
                        d[y] = d[x] + 1
                        nf.append(y)
            frontier = nf
        return d
    u_before = dist_to_goal(graph)
    EXD.update(plan_states=plan_states, plan_known=plan_known,
               u_before=[u_before.get(x) for x in plan_states[:-1]],
               in_memory_before=[x in graph or any(x in v for v in graph.values()) for x in plan_states[:-1]])


example_details()


def handoff_panels(prev, cur):
    """Panels where one cube leaves and another arrives in the same step."""
    left = {prev[i] for i in range(3) if cur[i] != prev[i]}
    arrived = {cur[i] for i in range(3) if cur[i] != prev[i]}
    return left & arrived


def chip(cube_idx):
    cube = CUBES[cube_idx]
    return f'<span class="cube {CUBE_CLS[cube]}">{CN_CUBE[cube]}</span>'


def board(title, states, acts, step_tags=None, state_tags=None, note=''):
    head = ('<div class="bd-lab">面板</div>' + ''.join(f'<div class="bd-hd">{i}</div>' for i in range(1, 8)) + '<div class="bd-st"></div>' +
            '<div class="bd-lab">够得着</div>' + ''.join(f'<div class="bd-rc">{r}</div>' for r in ('A', 'A', 'A·B', 'B', 'B·C', 'C', 'C')) +
            '<div class="bd-st"></div>')
    rows = []
    for i, s in enumerate(states):
        if i:
            moves = '　'.join(f'{agent}：{cube} → {panel} 号' for agent, cube, panel in joint_text(acts[i - 1]))
            tag = f'<span class="bd-tag {step_tags[i - 1][1]}">{step_tags[i - 1][0]}</span>' if step_tags else ''
            rows.append(f'<div class="bd-act"><b>第 {i} 步</b>　{moves}{tag}</div>')
        ho = handoff_panels(states[i - 1], s) if i else set()
        lab = '起点' if i == 0 else ('目标' if s == GOALST else f's<sub>{i}</sub>')
        cells = []
        for p_ in range(1, 8):
            here = [j for j in range(3) if s[j] == p_]
            cls = 'bd-cell ho' if p_ in ho else 'bd-cell'
            cells.append(f'<div class="{cls}">{chip(here[0]) if here else ""}</div>')
        st = f'<div class="bd-st">{state_tags[i]}</div>' if state_tags and state_tags[i] else '<div class="bd-st"></div>'
        rows.append(f'<div class="bd-lab">{lab}</div>{"".join(cells)}{st}')
    return f'<div class="board"><p class="bd-title">{title}</p><div class="bd-grid">{head}{"".join(rows)}</div>{note}</div>'


def fig_example():
    first = board(f'(a) 第一次执行：{len(EXD["first_states"]) - 1} 步，没有用到同一步交接', EXD['first_states'], EXD['first_acts'])
    tags = [('记忆已有', 'known') if k else ('新转移 · 已逐步验证', 'new') for k in EXD['plan_known']]
    st_tags = []
    for i, x in enumerate(EXD['plan_states']):
        if x == GOALST:
            st_tags.append('')
            continue
        before, after = EXD['certified_before'][i], EXD['certified_after'][i]
        if before is not None:
            st_tags.append(f'<span class="cert old">d* = {after} · 已有证书</span>')
        elif after is not None:
            st_tags.append(f'<span class="cert">d* = {after} · 新证书</span>')
        else:
            st_tags.append('')
    plan = board(f'(b) 评审给出的修正计划：{len(EXD["plan_actions"])} 步，两次同一步交接（描边的面板）',
                 EXD['plan_states'], EXD['plan_actions'], tags, st_tags)
    rows = []
    for k in ('base', 'L4', 'v5', 'v5c', 'v5c2'):
        r = R[k][EX][0]
        steps = f"首次 {r['success_end_step']} 步 → 最终 {r['end_step']} 步"
        cap_ = '撞上限，提前结束' if CALLS[k][EX][1] else '—'
        plan_n = tf_of(r).get('plans')
        planinfo = '—' if plan_n is None else ('给出 1 条，验证通过' if plan_n and tf_of(r).get('plan_reached_goal') else
                                               ('未给出' if not plan_n else f'{plan_n} 条'))
        rows.append([LONG[k], steps, n(CALLS[k][EX][0]), cap_, planinfo])
    tbl = table(['方法', '执行步数', 'LLM 调用', '临时树上限', '评审修正计划'], rows, num_cols=(2,))
    body = f'<div class="boards">{first}{plan}</div><div class="tbl-wrap ex-tbl">{tbl}</div>'
    title = '评审把两次同一步交接合进一条 4 步路线，验证后执行并认证'
    cap = (f'4 步难度 case 25，C² 第一次运行。修正计划的 {EXD["known"]} 步已在记忆中，'
           f'另外 {EXD["new"]} 步由检查器和状态预测器逐步验证后写入记忆；第二次执行按 4 步走完，起点和第 1 步后的状态随即获得证书。'
           f'第二次运行在这个 case 上得到了{"完全相同" if EXD["same_plan_rep2"] else "不同"}的计划。')
    return figure('fig-example', FIGNO['example'], title, body, cap)


# ================================================================ 图 2: the Sort task
def fig_task():
    W, H = 720, 268
    px = lambda i: 52 + (i - 1) * 90
    pw = 76
    p = [svg(W, H, 'Sort 任务：七块面板、三台机械臂的可达范围与一次同一步交接')]
    p.append('<defs><marker id="ar-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             '<path d="M0,0 L10,5 L0,10 z" class="dg-head"/></marker></defs>')
    for name, lo, hi, y in (('Alice', 1, 3, 26), ('Bob', 3, 5, 52), ('Chad', 5, 7, 26)):
        x0, x1 = px(lo) + 4, px(hi) + pw - 4
        p.append(f'<line class="dg-zone" x1="{x0}" x2="{x1}" y1="{y}" y2="{y}"/>'
                 f'<line class="dg-zone" x1="{x0}" x2="{x0}" y1="{y - 5}" y2="{y + 5}"/><line class="dg-zone" x1="{x1}" x2="{x1}" y1="{y - 5}" y2="{y + 5}"/>'
                 f'<text class="dg-t" x="{(x0 + x1) / 2}" y="{y - 8}" text-anchor="middle">{name} 够得着 {lo}–{hi} 号</text>')
    start = EXD['first_states'][0]
    for i in range(1, 8):
        hl = ' dg-hl' if i == 3 else ''
        p.append(f'<rect class="dg-panel{hl}" x="{px(i)}" y="112" width="{pw}" height="62" rx="3"/>'
                 f'<text class="dg-s" x="{px(i) + 6}" y="126">{i}</text>')
        here = [j for j in range(3) if start[j] == i]
        if here:
            cube = CUBES[here[0]]
            p.append(f'<rect class="dg-cube {CUBE_CLS[cube]}" x="{px(i) + 20}" y="132" width="36" height="30" rx="3"/>'
                     f'<text class="dg-ct {CUBE_CLS[cube]}" x="{px(i) + 38}" y="152" text-anchor="middle">{CN_CUBE[cube]}</text>')
    for cube, target in GOAL.items():
        x = px(target) + pw / 2
        p.append(f'<rect class="dg-goal" x="{x - 30}" y="184" width="60" height="22" rx="3"/>'
                 f'<text class="dg-s" x="{x}" y="199" text-anchor="middle">{CN_CUBE[cube]}的目标</text>')
    # first step of the optimal route: Bob takes yellow 3 -> 5 while Alice places pink 2 -> 3
    c = lambda i: px(i) + pw / 2
    p.append(f'<path class="dg-arrow" d="M{c(3) + 6},110 C{c(3) + 30},76 {c(5) - 30},76 {c(5) - 6},110" marker-end="url(#ar-t)"/>'
             f'<text class="dg-s" x="{c(4)}" y="84" text-anchor="middle">Bob：黄 3 → 5</text>')
    p.append(f'<path class="dg-arrow" d="M{c(2)},110 C{c(2) + 10},94 {c(3) - 22},94 {c(3) - 14},110" marker-end="url(#ar-t)"/>'
             f'<text class="dg-s" x="{c(2) - 10}" y="96" text-anchor="middle">Alice：粉 2 → 3</text>')
    p.append(f'<text class="dg-t" x="{W / 2}" y="238" text-anchor="middle">同一步交接：Bob 拿走 3 号上的黄块，同一步里 Alice 把粉块放到 3 号</text>')
    p.append('</svg>')
    title = 'Sort 任务中，方块只能在 3 号和 5 号面板上转手'
    cap = ('三台机械臂各自只够得着三块面板，相邻机械臂只在 3 号和 5 号面板上重叠。图中是 4 步难度 case 25 的起点和它最优路线的第一步：'
           '一台机械臂腾出面板的同一步，另一台就把方块放上去，这样的“同一步交接”能省下一步。')
    return figure('fig-task', FIGNO['task'], title, f'<div class="chart-scroll dg">{"".join(p)}</div>', cap)


# ================================================================ 图 3: interval bounds on the example route
def fig_bounds():
    W, H = 720, 330
    X = lambda v: 236 + v * 72
    states = EXD['plan_states'][:-1]
    p = [svg(W, H, '修正计划验证前后，路线上各状态的上下界')]
    top = 46
    for v in range(0, 7):
        p.append(f'<line class="gr" x1="{X(v)}" x2="{X(v)}" y1="{top - 8}" y2="{H - 34}"/>'
                 f'<text class="tk" x="{X(v)}" y="{top - 14}" text-anchor="middle">{v}</text>')
    p.append(f'<text class="al" x="{X(3)}" y="{top - 30}" text-anchor="middle">到目标的剩余步数</text>')
    labels = ['起点 s₀', 's₁', 's₂', 's₃']
    rowh = 66
    label_l = EXD['certified_before']
    for i, s in enumerate(states):
        y0 = top + 18 + i * rowh
        pos = '·'.join(f'{CN_CUBE[CUBES[j]]}{s[j]}' for j in range(3))
        p.append(f'<text class="lbs" x="16" y="{y0 + 6}">{labels[i]}</text><text class="tk" x="16" y="{y0 + 24}">{pos}</text>')
        # before the plan: lower bound from the label (start) or an existing certificate; upper bound from memory
        lo = EX[0] if i == 0 else label_l[i]
        up = EXD['u_before'][i]
        yb, ya = y0, y0 + 24
        p.append(f'<text class="tk" x="{X(0) - 12}" y="{yb + 4}" text-anchor="end">验证前</text>'
                 f'<text class="tk" x="{X(0) - 12}" y="{ya + 4}" text-anchor="end">执行后</text>')
        if lo is None and up is None:
            p.append(f'<text class="tk" x="{X(0)}" y="{yb + 4}">不在记忆中：既没有上界，也没有下界</text>')
        elif lo is None:
            p.append(f'<circle class="ivd n" cx="{X(up)}" cy="{yb}" r="4.5"/>'
                     f'<text class="tk" x="{X(up) + 10}" y="{yb + 4}">U = {up}，还没有下界</text>')
        elif up is None:
            p.append(f'<line class="iv n" x1="{X(lo)}" x2="{X(6.6)}" y1="{yb}" y2="{yb}"/><circle class="ivd n" cx="{X(lo)}" cy="{yb}" r="4.5"/>'
                     f'<text class="tk" x="{X(6.6) + 4}" y="{yb + 4}">U = ∞</text>')
        else:
            p.append(f'<line class="iv n" x1="{X(lo)}" x2="{X(up)}" y1="{yb}" y2="{yb}"/>'
                     f'<circle class="ivd n" cx="{X(lo)}" cy="{yb}" r="4.5"/><circle class="ivd n" cx="{X(up)}" cy="{yb}" r="4.5"/>')
            p.append(f'<text class="tk" x="{X(up) + 10}" y="{yb + 4}">{"L = U = " + str(up) + "，此前已认证" if lo == up else f"L = {lo}，U = {up}"}</text>')
        d_ = EXD['dstar'][i]
        p.append(f'<circle class="ivd o" cx="{X(d_)}" cy="{ya}" r="6"/>'
                 f'<text class="lb" x="{X(d_) + 12}" y="{ya + 4}">L = U = {d_}{"，本 case 认证" if label_l[i] is None else ""}</text>')
    p.append('</svg>')
    lg = legend([('验证前的区间 [L, U]', 'line', 'n2'), ('执行并认证后（区间收成一点）', 'dot', 'ours')])
    title = '评审修正压低上界，标注给出下界，两者相等的状态不必再搜索'
    cap = (f'以 4 步难度 case 25 的最优路线为例。验证前，起点的上界是第一次执行走出的 {EXD["u_before"][0]} 步，下界是标注的 4 步；'
           '修正计划写入记忆后上界降到 4，执行确认后路线上的状态全部有了证书，之后的搜索不再在这些状态上调用 LLM。')
    return figure('fig-bounds', FIGNO['bounds'], title, f'<div class="chart-scroll dg">{"".join(p)}</div>', cap, legend=lg)


# ================================================================ 图 4: the method loop
def fig_pipeline():
    W, H = 1120, 380
    p = [svg(W, H, 'C² 的循环：LLM 提出修正，Bellman 价值决定取舍，证书停止探索')]
    p.append('<defs><marker id="ar-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
             '<path d="M0,0 L10,5 L0,10 z" class="dg-head"/></marker></defs>')
    bw, bh = 200, 74

    def box(x, y, title, sub, kind, tag=''):
        t = f'<text class="dg-tag" x="{x + bw - 10}" y="{y + 18}" text-anchor="end">{tag}</text>' if tag else ''
        return (f'<rect class="dg-box {kind}" x="{x}" y="{y}" width="{bw}" height="{bh}" rx="6"/>{t}'
                f'<text class="dg-bt" x="{x + 14}" y="{y + 30}">{title}</text><text class="dg-s" x="{x + 14}" y="{y + 54}">{sub}</text>')

    c0, c1, c2, c3 = 20, 320, 620, 900
    r1, r2 = 76, 220
    p.append(box(c0, r1, 'LLM 提议与想象', '冻结的 LLM 提出联合动作', 'm'))
    p.append(box(c1, r1, '在环境中执行', '沿价值最高的路线', 'm'))
    p.append(box(c2, r1, '评审：反事实修正', '逐人修正 + 多步修正计划', 'a', '组件 A'))
    p.append(box(c2, r2, '编译并逐步验证', '检查器 + 状态预测器', 'a', '组件 A'))
    p.append(box(c1, r2, 'Bellman 联合价值', '记忆图上的价值迭代 V = γ<tspan baseline-shift="super" font-size="9">U</tspan>', 'm'))
    p.append(box(c3, r1, '认证', '执行达到下界时写证书', 'b', '组件 B'))
    p.append(box(c3, r2, '证书表', '状态 → 最优剩余步数 d*', 'b', '组件 B'))

    def arrow(d, label, lx, ly, anchor='middle', both=False):
        start = ' marker-start="url(#ar-p)"' if both else ''
        return (f'<path class="dg-arrow" d="{d}" marker-end="url(#ar-p)"{start}/>'
                f'<text class="dg-s" x="{lx}" y="{ly}" text-anchor="{anchor}">{label}</text>')
    mid = lambda a, b: (a + bw + b) / 2
    p.append(arrow(f'M{c0 + bw + 4},{r1 + 37} L{c1 - 4},{r1 + 37}', '选出的路线', mid(c0, c1), r1 + 28))
    p.append(arrow(f'M{c1 + bw + 4},{r1 + 37} L{c2 - 4},{r1 + 37}', '执行日志', mid(c1, c2), r1 + 28))
    p.append(arrow(f'M{c2 + bw / 2},{r1 + bh + 4} L{c2 + bw / 2},{r2 - 4}', '计划与建议', c2 + bw / 2 + 10, (r1 + bh + r2) / 2 + 4, 'start'))
    p.append(arrow(f'M{c2 - 4},{r2 + 37} L{c1 + bw + 4},{r2 + 37}', '通过验证的转移', mid(c1, c2), r2 + 28))
    p.append(arrow(f'M{c1 - 4},{r2 + 37} L{c0 + bw / 2},{r2 + 37} L{c0 + bw / 2},{r1 + bh + 4}',
                   '写入新转移；复制最优路线', c0 + bw / 2 + 10, r2 + 28, 'start', both=True))
    p.append(arrow(f'M{c1 + bw / 2},{r1 - 4} C{c1 + bw / 2},{r1 - 50} {c3 + bw / 2},{r1 - 50} {c3 + bw / 2},{r1 - 4}',
                   '以标注最优步数完成时', (c1 + c3 + bw) / 2, r1 - 44))
    p.append(arrow(f'M{c3 + bw / 2},{r1 + bh + 4} L{c3 + bw / 2},{r2 - 4}', 'd*(s<tspan baseline-shift="sub">k</tspan>) = ℓ − k',
                   c3 + bw / 2 + 10, (r1 + bh + r2) / 2 + 4, 'start'))
    p.append(arrow(f'M{c3 + bw / 2},{r2 + bh + 4} L{c3 + bw / 2},{H - 24} L{c0 + bw / 2 - 30},{H - 24} L{c0 + bw / 2 - 30},{r1 + bh + 4}',
                   '停止探索：已认证状态不挂虚拟子节点，不再调用 LLM', (c0 + c3 + bw) / 2, H - 32))
    p.append('</svg>')
    title = 'LLM 提出修正，Bellman 价值决定取舍，证书停止探索'
    cap = ('灰框是实现框架（MLAQ）提供的部分，蓝框是 C² 的两个组件。组件 A 把执行日志里的反事实修正编译成经过验证的联合转移，'
           '由 Bellman 价值决定是否采用；组件 B 把以最优步数完成的路线写成证书，让后续探索跳过这些状态。')
    return figure('fig-pipeline', FIGNO['pipeline'], title, f'<div class="chart-scroll dg wide">{"".join(p)}</div>', cap)



# ================================================================ 图 6: 2 x 2 ablation (small multiples)
def place_labels(items, top, bottom, gap=14):
    """items: [(y, text, cls)] -> [(y_point, y_label, text, cls)] stacked without overlap and kept inside [top, bottom]."""
    items = sorted(items)
    out, last = [], None
    for y, text, cls in items:
        ly = y + 4
        if last is not None and ly - last < gap:
            ly = last + gap
        out.append([y, ly, text, cls])
        last = ly
    overflow = out[-1][1] - bottom if out else 0
    if overflow > 0:
        for row in out:
            row[1] -= overflow
    if out and out[0][1] < top:
        shift = top - out[0][1]
        for row in out:
            row[1] += shift
    return out


def fig_ablation():
    metrics = [('最终最优 case 数', 'final', 140, 165, 5, '{}'),
               (f'需两次以上交接的 {len(GROUPS[2])} 个 case 中解出', 'h2', 0, 14, 2, '{}'),
               ('LLM 调用次数', 'calls', 0, 5000, 1000, '{:,}'),
               ('撞上临时树上限而提前结束的 case', 'cap', 0, 14, 2, '{}')]
    val = lambda k, m: S[k]['by_h'][2] if m == 'h2' else S[k][m]
    panels = []
    for title, m, lo, hi, st, f in metrics:
        W, H, L, T, B = 360, 236, 46, 18, 190
        X = {0: L + 58, 1: 222}
        Y = lambda v: B - (B - T) * (v - lo) / (hi - lo)
        p = [svg(W, H, f'2×2 消融：{title}', 'sm')]
        for v in ticks(lo, hi, st):
            p.append(f'<line class="gr" x1="{L}" x2="{X[1] + 8}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                     f'<text class="tk" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{f.format(v)}</text>')
        p.append(f'<text class="tk" x="{X[0]}" y="{B + 20}" text-anchor="middle">无认证</text>'
                 f'<text class="tk" x="{X[1]}" y="{B + 20}" text-anchor="middle">有认证</text>')
        rows = [('L4', 'L4c', 'n2', 's-n2', 'n2'), ('v5', 'v5c', 'n3', 's-ours', 'ours'), ('v5', 'v5c2', 'n3', 's-ours2', 'ours2')]
        for a, b, ca, sline, cb in rows:
            p.append(f'<line class="ln {sline}" x1="{X[0]}" y1="{Y(val(a, m)):.1f}" x2="{X[1]}" y2="{Y(val(b, m)):.1f}"/>')
        starts = {}
        for a, b, ca, sline, cb in rows[:2]:
            ya = Y(val(a, m))
            tip = f'{LONG[a]}\n{title}：{f.format(val(a, m))}'
            p.append(f'<g class="hit" tabindex="0" data-tip="{esc(tip)}"><circle class="hz" cx="{X[0]}" cy="{ya:.1f}" r="12"/>'
                     f'<circle class="dot k-{ca}" cx="{X[0]}" cy="{ya:.1f}" r="5"/></g>')
            starts.setdefault(val(a, m), []).append({'L4': '逐人修正', 'v5': '+ 多步修正'}[a])
        for v, names in starts.items():
            p.append(f'<text class="tk" x="{X[0] - 10}" y="{Y(v) + 4:.1f}" text-anchor="end">{f.format(v)}</text>')
        ends = {}
        for a, b, ca, sline, cb in rows:
            yb = Y(val(b, m))
            tip = f'{LONG[b]}\n{title}：{f.format(val(b, m))}'
            p.append(f'<g class="hit" tabindex="0" data-tip="{esc(tip)}"><circle class="hz" cx="{X[1]}" cy="{yb:.1f}" r="12"/>'
                     f'<circle class="dot k-{cb}" cx="{X[1]}" cy="{yb:.1f}" r="5.5"/></g>')
            ends.setdefault(val(b, m), []).append(b)
        items = []
        short = {'L4c': '逐人修正', 'v5c': 'C²', 'v5c2': 'C² 第二次'}
        for v, ks in ends.items():
            if set(ks) == {'v5c', 'v5c2'}:
                text = f'C² 两次 {f.format(v)}'
            elif len(ks) == 3:
                text = f'三种配置均为 {f.format(v)}'
            else:
                text = '、'.join(short[k] for k in ks) + f' {f.format(v)}'
            items.append((Y(v), text, 'lbs' if any(k != 'L4c' for k in ks) else 'lb'))
        for y, ly, text, cls in place_labels(items, T + 4, B - 2):
            if abs(ly - 4 - y) > 2:
                p.append(f'<line class="leader" x1="{X[1] + 7}" y1="{y:.1f}" x2="{X[1] + 14}" y2="{ly - 4:.1f}"/>')
            p.append(f'<text class="{cls}" x="{X[1] + 16}" y="{ly:.1f}">{text}</text>')
        p.append('</svg>')
        panels.append(f'<div class="sm-panel"><p class="sm-t">{title}</p>{"".join(p)}</div>')
    lg = legend([('逐人修正：无认证 → 有认证', 'line', 'n2'), ('逐人修正 + 多步修正：无认证 → 有认证（第一次运行）', 'line', 'ours'),
                 ('同上，第二次运行', 'line', 'ours2')])
    rows = []
    for k in ('L4', 'L4c', 'v5', 'v5c', 'v5c2'):
        rows.append([LONG[k], S[k]['final'], f"{S[k]['by_h'][2]}/{len(GROUPS[2])}", n(S[k]['calls']), S[k]['cap']])
    tbl = table(['配置', '最终最优', '需两次以上交接', 'LLM 调用', '撞上限'], rows, num_cols=(1, 2, 3, 4))
    title = '两个组件单独加入时提升都很小，合在一起才大幅提升'
    cap = (f'第一格：只加认证时最终最优从 {S["L4"]["final"]} 到 {S["L4c"]["final"]}，只加多步修正时到 {S["v5"]["final"]}，'
           f'两者都加时两次运行为 {S["v5c"]["final"]} 和 {S["v5c2"]["final"]}。两条线不平行，说明两个组件的作用相互依赖；'
           f'认证单独使用时主要节省调用（{n(S["L4"]["calls"])} → {n(S["L4c"]["calls"])}）。')
    return figure('fig-ablation', FIGNO['ablation'], title, f'<div class="sm-grid">{"".join(panels)}</div>', cap, tbl, lg)


# ================================================================ HTML bar rows
def bar_rows(rows, maxv, unit_fmt):
    """rows: (label, key, value, total) -> HTML meter rows; key picks the color role."""
    out = []
    for label, k, v, tot in rows:
        w = 100 * v / maxv if maxv else 0
        tip = f'{LONG[k]}\n{unit_fmt(v, tot)}'
        out.append(f'<div class="hb" tabindex="0" data-tip="{esc(tip)}"><span class="hb-l">{label}</span>'
                   f'<span class="hb-track"><span class="hb-bar k-{KCLS[k]}" style="width:{w:.1f}%"></span></span>'
                   f'<span class="hb-v">{unit_fmt(v, tot)}</span></div>')
    return ''.join(out)



# ================================================================ 图 7: by handoff group
def fig_handoff():
    names = {0: '最优路线无需同一步交接', 1: '至少需要一次同一步交接', 2: '至少需要两次同一步交接'}
    groups = []
    for g in (2, 1, 0):
        tot = len(GROUPS[g])
        rows = [(NAMES[k], k, S[k]['by_h'][g], tot) for k in SHOW]
        groups.append(f'<div class="hb-group"><p class="hb-gt">{names[g]}<span>（{tot} 个 case）</span></p>'
                      f'{bar_rows(rows, tot, lambda v, t: f"{v} / {t}")}</div>')
    rows = [[LONG[k]] + [f"{S[k]['by_h'][g]}/{len(GROUPS[g])}" for g in (0, 1, 2)] for k in SHOW]
    tbl = table(['方法', '无需交接', '需一次', '需两次以上'], rows, num_cols=(1, 2, 3))
    title = f'差距集中在需要两次以上同一步交接的 {len(GROUPS[2])} 个 case'
    cap = (f'按最优路线至少需要几次同一步交接分组，次数由精确 BFS 计算。需要两次以上交接时，基线 MLAQ 一个也没有解出，'
           f'逐人修正解出 {S["L4"]["by_h"][2]} 个，加入多步修正后 {S["v5"]["by_h"][2]} 个，C² 两次运行为 {S["v5c"]["by_h"][2]} 和 {S["v5c2"]["by_h"][2]} 个。')
    return figure('fig-handoff', FIGNO['handoff'], title, f'<div class="hb-wrap">{"".join(groups)}</div>', cap, tbl)


# ================================================================ 图 8: failures per difficulty
def fig_difficulty():
    keys = ['base', 'L4', 'v5', 'v5c', 'v5c2']
    fails = {k: [SIZES[d] - S[k]['by_d'][d] for d in range(6)] for k in keys}
    W, H, L, Rr, T, B = 760, 300, 44, 16, 22, 240
    hi = 16
    Y = lambda v: B - (B - T) * v / hi
    gw = (W - L - Rr) / 6
    bw = 14
    p = [svg(W, H, '各难度上未达最优的 case 数')]
    for v in ticks(0, hi, 4):
        p.append(f'<line class="gr" x1="{L}" x2="{W - Rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tk" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v}</text>')
    p.append(f'<line class="ax" x1="{L}" x2="{W - Rr}" y1="{B}" y2="{B}"/>')
    for d in range(6):
        gx = L + gw * d + gw / 2
        x0 = gx - (len(keys) * (bw + 4) - 4) / 2
        p.append(f'<text class="tk" x="{gx:.1f}" y="{B + 20}" text-anchor="middle">{d + 1} 步（{SIZES[d]} 个）</text>')
        lines = [f'{d + 1} 步难度，未达最优的 case']
        for i, k in enumerate(keys):
            v = fails[k][d]
            x = x0 + i * (bw + 4)
            lines.append(f'{NAMES[k]}：{v}')
            if v:
                h = B - Y(v)
                p.append(f'<path class="bar k-{KCLS[k]}" d="M{x:.1f},{B} v{-(h - 3):.1f} q0,-3 3,-3 h{bw - 6} q3,0 3,3 v{h - 3:.1f} z"/>')
            elif k.startswith('v5c'):
                p.append(f'<text class="tk zero" x="{x + bw / 2:.1f}" y="{B - 4}" text-anchor="middle">0</text>')
        p.append(f'<rect class="hit-band" tabindex="0" data-tip="{esc(chr(10).join(lines))}" x="{L + gw * d + 2:.1f}" y="{T}" width="{gw - 4:.1f}" height="{B - T}"/>')
    p.append('</svg>')
    lg = legend([(NAMES[k], 'bar', KCLS[k]) for k in keys])
    rows = [[LONG[k]] + fails[k] + [sum(fails[k])] for k in keys]
    tbl = table(['方法'] + [f'{d} 步' for d in range(1, 7)] + ['合计'], rows, num_cols=tuple(range(1, 8)))
    f5 = {k: fails[k][4] for k in keys}
    title = '失败集中在 5 步难度；C² 第一次运行在所有难度上都没有失败'
    cap = (f'每组柱子是一个难度上未达最优的 case 数，越低越好，没有柱子表示 0 个。5 步难度最难：基线 MLAQ 失败 {f5["base"]} 个，逐人修正 {f5["L4"]} 个，'
           f'加入多步修正后 {f5["v5"]} 个，C² 两次运行为 {f5["v5c"]} 和 {f5["v5c2"]} 个。')
    return figure('fig-difficulty', FIGNO['difficulty'], title, f'<div class="chart-scroll">{"".join(p)}</div>', cap, tbl, lg)


# ================================================================ 图 9: success after the first execution
def fig_improve():
    rows = [(NAMES[k], k, S[k]['improved'], S[k]['not_first']) for k in SHOW]
    rows_html = []
    for label, k, v, tot in rows:
        tip = f'{LONG[k]}\n首次执行达到最优 {S[k]["first"]} 个；其余 {tot} 个中改进到最优 {v} 个'
        rows_html.append(f'<div class="hb" tabindex="0" data-tip="{esc(tip)}"><span class="hb-l">{label}</span>'
                         f'<span class="hb-track"><span class="hb-bar k-{KCLS[k]}" style="width:{100 * v / tot:.1f}%"></span></span>'
                         f'<span class="hb-v">{v} / {tot}（{pct(v, tot)}）</span></div>')
    body = f'<div class="hb-wrap single">{"".join(rows_html)}</div>'
    rows_t = [[LONG[k], S[k]['first'], S[k]['not_first'], S[k]['improved'], pct(S[k]['improved'], S[k]['not_first'])] for k in SHOW]
    tbl = table(['方法', '首次执行即最优', '首次未达最优', '其中最终改进到最优', '改进成功率'], rows_t, num_cols=(1, 2, 3, 4))
    title = 'C² 几乎把首次没有走到最优的 case 全部改进到了最优'
    lo, hi = min(S[k]['first'] for k in SHOW), max(S[k]['first'] for k in SHOW)
    cap = (f'首次执行就达到最优的 case 数在各配置之间相差不大（{lo}–{hi} 个），所以只看改进阶段：每个 case 最多再执行两次。'
           f'C² 两次运行分别改进成功 {S["v5c"]["improved"]}/{S["v5c"]["not_first"]} 和 {S["v5c2"]["improved"]}/{S["v5c2"]["not_first"]}，'
           f'基线 MLAQ 为 {S["base"]["improved"]}/{S["base"]["not_first"]}。')
    return figure('fig-improve', FIGNO['improve'], title, body, cap, tbl)


# ================================================================ 图 10: v5's failed cases
def fig_mechanism():
    W, L, Rr, T = 760, 150, 120, 30
    rowh = 30
    H = T + rowh * len(MECH) + 50
    B = T + rowh * len(MECH)
    X = lambda v: L + (W - L - Rr) * v / 250
    p = [svg(W, H, '+多步修正失败的 case 上，各配置的 LLM 调用次数')]
    for v in ticks(0, 250, 50):
        p.append(f'<line class="gr" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T - 6}" y2="{B}"/>'
                 f'<text class="tk" x="{X(v):.1f}" y="{B + 18}" text-anchor="middle">{v}</text>')
    p.append(f'<text class="al" x="{(L + W - Rr) / 2}" y="{B + 40}" text-anchor="middle">该 case 的 LLM 调用次数</text>')
    for i, m in enumerate(MECH):
        y = T + rowh * i + rowh / 2
        p.append(f'<text class="lb" x="{L - 12}" y="{y + 4:.1f}" text-anchor="end">{case_name(m["case"])}</text>')
        p.append(f'<line class="dumb" x1="{X(min(m["v5c"], m["v5c2"])):.1f}" x2="{X(m["v5"]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        for key, cls in (('v5', 'n3'), ('v5c2', 'ours2'), ('v5c', 'ours')):
            ok = {'v5': False, 'v5c': m['v5c_ok'], 'v5c2': m['v5c2_ok']}[key]
            tip = f'{case_name(m["case"])}\n{LONG[key]}：{m[key]} 次调用，{"达到最优" if ok else "未达最优"}' + \
                  ('，撞上 40 节点上限' if key == 'v5' and m['v5cap'] else '')
            p.append(f'<g class="hit" tabindex="0" data-tip="{esc(tip)}"><circle class="hz" cx="{X(m[key]):.1f}" cy="{y:.1f}" r="11"/>'
                     f'<circle class="dot k-{cls}" cx="{X(m[key]):.1f}" cy="{y:.1f}" r="{5.5 if key != "v5" else 5}"/></g>')
        note = '撞上限' if m['v5cap'] else ''
        miss = '' if m['v5c2_ok'] else '；第二次运行未解出'
        p.append(f'<text class="tk" x="{X(m["v5"]) + 10:.1f}" y="{y + 4:.1f}">{note}{miss}</text>')
    p.append('</svg>')
    lg = legend([('+ 多步修正（无认证）：失败', 'dot', 'n3'), ('C² 第一次运行', 'dot', 'ours'), ('C² 第二次运行', 'dot', 'ours2')])
    rows = [[case_name(m['case']), f"{m['v5']}{'（撞上限）' if m['v5cap'] else ''}",
             f"{m['v5c']}（{'最优' if m['v5c_ok'] else '未达最优'}）", f"{m['v5c2']}（{'最优' if m['v5c2_ok'] else '未达最优'}）"] for m in MECH]
    tbl = table(['case', '+ 多步修正', 'C² 第一次', 'C² 第二次'], rows)
    title = (f'+ 多步修正的 {len(MECH)} 个失败全部撞上了临时树上限；加入认证后，同样的 case 平均只用约 '
             f'{round(sum(m["v5c"] for m in MECH) / len(MECH))} 次调用')
    cap = (f'每行是一个在“逐人修正 + 多步修正”下失败的 case。它们都因临时树超过 40 个节点而提前结束，单个 case 用了 '
           f'{min(m["v5"] for m in MECH)}–{max(m["v5"] for m in MECH)} 次调用；C² 第一次运行全部解出，第二次运行解出 '
           f'{sum(m["v5c2_ok"] for m in MECH)} 个，且都没有撞上限。')
    return figure('fig-mechanism', FIGNO['mechanism'], title, f'<div class="chart-scroll">{"".join(p)}</div>', cap, tbl, lg)


# ================================================================ 图 11 and 图 12: cumulative series
def difficulty_bands(p, X, T, B):
    bounds = [0]
    for s_ in SIZES:
        bounds.append(bounds[-1] + s_)
    for d in range(6):
        x0, x1 = X(bounds[d]), X(bounds[d + 1] - 1)
        if d % 2:
            p.append(f'<rect class="band" x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{B - T}"/>')
        p.append(f'<text class="tk" x="{(x0 + x1) / 2:.1f}" y="{T - 8}" text-anchor="middle">{d + 1} 步</text>')
    return bounds


def line_chart(series, ymax, ystep, label, fmt=n, H=270):
    """series: (name, values over the 162 cases, color role). Full-width line chart with end labels and hover bands."""
    W, L, Rr, T = 760, 56, 170, 30
    B = H - 34
    N = len(CASES)
    X = lambda i: L + (W - L - Rr) * i / (N - 1)
    Y = lambda v: B - (B - T) * v / ymax
    p = [svg(W, H, label)]
    difficulty_bands(p, X, T, B)
    for v in ticks(0, ymax, ystep):
        p.append(f'<line class="gr" x1="{L}" x2="{W - Rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tk" x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>')
    p.append(f'<line class="ax" x1="{L}" x2="{W - Rr}" y1="{B}" y2="{B}"/>'
             f'<text class="tk" x="{L}" y="{B + 18}">第 1 个 case</text><text class="tk" x="{W - Rr}" y="{B + 18}" text-anchor="end">第 {N} 个</text>')
    items = []
    for name, vals, cls in series:
        pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(vals))
        p.append(f'<polyline class="ln s-{cls}" points="{pts}"/>')
        items.append((Y(vals[-1]), f'{name} {fmt(vals[-1])}', 'lbs' if cls.startswith('ours') else 'lb'))
    for y, ly, text, cls in place_labels(items, T, B + 8):
        p.append(f'<line class="leader" x1="{X(N - 1) + 3:.1f}" y1="{y:.1f}" x2="{X(N - 1) + 12:.1f}" y2="{ly - 4:.1f}"/>'
                 f'<text class="{cls}" x="{X(N - 1) + 15:.1f}" y="{ly:.1f}">{text}</text>')
    step_ = 2
    for i in range(0, N, step_):
        lines = [f'第 {i + 1} 个 case（{case_name(CASES[i])}）'] + [f'{name}：{fmt(vals[i])}' for name, vals, _ in series]
        x0 = X(i) - (X(1) - X(0)) * 0.5
        p.append(f'<rect class="hit-band" data-tip="{esc(chr(10).join(lines))}" x="{x0:.1f}" y="{T}" '
                 f'width="{(X(1) - X(0)) * step_:.1f}" height="{B - T}"/>')
    p.append('</svg>')
    return ''.join(p)


def fig_cumulative():
    keys = [('base', 'n1'), ('L4', 'n2'), ('v5', 'n3'), ('v5c2', 'ours2'), ('v5c', 'ours')]
    calls = line_chart([(NAMES[k], CUM_CALLS[k], c) for k, c in keys], 5000, 1000, '累计 LLM 调用随 case 的增长')
    fails = line_chart([(NAMES[k], CUM_FAIL[k], c) for k, c in keys], 30, 5, '累计未达最优的 case 随 case 的增长', fmt=str)
    body = (f'<p class="sm-t">累计 LLM 调用</p><div class="chart-scroll">{calls}</div>'
            f'<p class="sm-t">累计未达最优的 case</p><div class="chart-scroll">{fails}</div>')
    lg = legend([(NAMES[k], 'line', c) for k, c in keys[::-1]])
    per_d = lambda k: [CUM_CALLS[k][sum(SIZES[:d + 1]) - 1] - (CUM_CALLS[k][sum(SIZES[:d]) - 1] if d else 0) for d in range(6)]
    rows = [[LONG[k]] + [n(v) for v in per_d(k)] + [n(CUM_CALLS[k][-1])] for k, _ in keys]
    tbl = table(['方法'] + [f'{d} 步' for d in range(1, 7)] + ['合计'], rows, num_cols=tuple(range(1, 8)))
    d5 = {k: per_d(k)[4] for k, _ in keys}
    title = f'从 {CALLS_FROM} 步难度起，C² 每个难度的调用都少于其他配置，累计失败也始终不多于其他配置'
    cap = (f'横轴是 162 个 case 的运行顺序（按难度从易到难，记忆跨 case 累积）。5 步难度上，基线 MLAQ 用了 {n(d5["base"])} 次调用，'
           f'逐人修正 {n(d5["L4"])} 次，C² 两次运行为 {n(d5["v5c"])} 和 {n(d5["v5c2"])} 次；表格视图给出每个难度的调用数。')
    return figure('fig-cumulative', FIGNO['cumulative'], title, body, cap, tbl, lg)


def fig_certs():
    series = [('记忆中的状态', CERTS['v5c'][1], 'n2'), ('已认证', CERTS['v5c'][0], 'ours'),
              ('已认证（第二次）', CERTS['v5c2'][0], 'ours2')]
    chart = line_chart(series, 200, 50, '证书表与记忆图状态数随 case 的增长', fmt=str, H=290)
    lg = legend([('记忆图中的状态（第一次运行）', 'line', 'n2'), ('已认证的状态（第一次运行）', 'line', 'ours'),
                 ('已认证的状态（第二次运行）', 'line', 'ours2')])
    bounds = [0]
    for s_ in SIZES:
        bounds.append(bounds[-1] + s_)
    rows = []
    for d in range(6):
        i = bounds[d + 1] - 1
        rows.append([f'{d + 1} 步结束时', CERTS['v5c'][1][i], CERTS['v5c'][0][i], CERTS['v5c2'][1][i], CERTS['v5c2'][0][i]])
    tbl = table(['时刻', '记忆状态（第一次）', '已认证（第一次）', '记忆状态（第二次）', '已认证（第二次）'], rows, num_cols=(1, 2, 3, 4))
    share = (pct(CERTS['v5c'][0][-1], CERTS['v5c'][1][-1]), pct(CERTS['v5c2'][0][-1], CERTS['v5c2'][1][-1]))
    title = f'证书随 case 累积，最后覆盖记忆中 {share[1]}–{share[0]} 的状态'
    cap = (f'证书只在 case 以标注最优步数完成时写入，之后临时树遇到这些状态就不再调用 LLM。第一次运行累计去掉了 '
           f'{S["v5c"]["cert"].get("virtual_removed", 0)} 个虚拟子节点，并从记忆接入了 {S["v5c"]["cert"].get("adopted_edges", 0)} 条最短路线上的边。')
    return figure('fig-certs', FIGNO['certs'], title, f'<div class="chart-scroll">{chart}</div>', cap, tbl, lg)


# ================================================================ 图 1: from direct transplant to redesign
def fig_ladder():
    groups = [('实现框架与基线', [('base', '基线 MLAQ', '数值联合价值，没有评审')]),
              ('直接移植 MARL 算法', [('vdn4', 'VDN 值分解', '联合价值拆成个体价值之和'),
                                     ('v7', 'VDN 值分解（修复版）', '个体探索，联合价值选路')]),
              ('语言路线：评审建议写进提示', [('L3', 'LangMARL 式评审', '建议写进提示并触发定向展开，由对话决定是否采纳')]),
              ('保留原则，重新设计形式（C²）', [('L4', '逐人修正', '建议编译为验证过的联合动作'),
                                     ('v5', '+ 多步修正计划', '一次给出整条修正路线'),
                                     ('v5c', '+ 价值认证 = C²', '证书停止已解决状态上的探索')])]
    lo, hi, cmax = 110, 165, 9000
    xf = lambda v: 100 * (v - lo) / (hi - lo)
    xc = lambda v: 100 * v / cmax
    base_x = xf(S['base']['final'])
    ticks_f = ''.join(f'<span style="left:{xf(v):.2f}%">{v}</span>' for v in range(110, 170, 10))
    ticks_c = ''.join(f'<span style="left:{xc(v):.2f}%">{n(v)}</span>' for v in (0, 3000, 6000, 9000))
    out = [f'<div class="lad-row lad-axis" aria-hidden="true"><span class="lad-l"></span><span class="lad-tk">{ticks_f}</span>'
           f'<span></span><span class="lad-tk">{ticks_c}</span><span></span></div>']
    for gname, rows in groups:
        out.append(f'<p class="lad-g">{gname}</p>')
        for k, name, sub in rows:
            ours = k == 'v5c'
            keys = ('v5c', 'v5c2') if ours else (k,)
            dots = ''.join(f'<i class="lad-dot k-{KCLS[x]}" style="left:{xf(S[x]["final"]):.2f}%"></i>' for x in keys)
            bars = ''.join(f'<i class="lad-bar k-{KCLS[x]}{" two" if ours else ""}{" second" if x == "v5c2" else ""}" '
                           f'style="width:{xc(S[x]["calls"]):.2f}%"></i>' for x in keys)
            fv = ' / '.join(str(S[x]['final']) for x in keys)
            cv = ' / '.join(n(S[x]['calls']) for x in keys)
            tip = '\n'.join([name] + [f'{LONG[x]}：最终最优 {S[x]["final"]}，LLM 调用 {n(S[x]["calls"])}' for x in keys])
            out.append(f'<div class="lad-row{" ours" if ours else ""}" tabindex="0" data-tip="{esc(tip)}">'
                       f'<span class="lad-l"><b>{name}</b><small>{sub}</small></span>'
                       f'<span class="lad-tr"><i class="lad-ref" style="left:{base_x:.2f}%"></i>{dots}</span>'
                       f'<span class="lad-v">{fv}</span>'
                       f'<span class="lad-tr calls">{bars}</span><span class="lad-v">{cv}</span></div>')
    head = ('<div class="lad-row lad-head" aria-hidden="true"><span class="lad-l"></span><span>最终最优的 case 数（共 162）</span><span></span>'
            '<span>LLM 调用次数</span><span></span></div>')
    rows_t = [[LONG[k], S[k]['final'], n(S[k]['calls']), S[k]['cap']] for k in ('base', 'vdn4', 'v7', 'L3', 'L4', 'v5', 'v5c', 'v5c2')]
    tbl = table(['配置', '最终最优', 'LLM 调用', '撞上限'], rows_t, num_cols=(1, 2, 3))
    lg = legend([('C²（实心：第一次运行，空心：第二次）', 'dot', 'ours'), ('其他配置', 'dot', 'n2')])
    title = '直接移植 MARL 算法没有带来提升；把评审编译成验证过的动作、再加上认证后，每一步都更好'
    cap = (f'每行是一次 162 个 case 的完整实验，竖线标出基线 MLAQ 的 {S["base"]["final"]}。VDN 值分解把联合价值拆成各机械臂的个体价值之和，'
           f'最终最优为 {S["vdn4"]["final"]} 和 {S["v7"]["final"]}；LangMARL 式评审只把建议写进提示，为 {S["L3"]["final"]}。'
           f'C² 的重新设计从把建议编译成验证过的联合动作开始，依次为 {S["L4"]["final"]}、{S["v5"]["final"]}，'
           f'加上价值认证后为 {S["v5c"]["final"]} 和 {S["v5c2"]["final"]}，调用也最少。')
    return figure('fig-ladder', FIGNO['ladder'], title, f'<div class="lad">{head}{"".join(out)}</div>', cap, tbl, lg)


# ================================================================ 图 3: saying is not doing
def fig_funnel():
    rows = [('v2', '建议只写进提示', '提示中出现', 'prompt_uses'),
            ('v3', '建议触发定向展开，由对话决定', '定向展开', 'directed_expansions'),
            ('v4', '建议编译为联合动作并验证', '编译后直接验证', 'advised_tried')]
    head = ('<thead><tr><th>建议怎样进入搜索</th><th class="num">写下的建议</th><th class="num">进入提议</th>'
            '<th class="num">产生的新转移</th><th class="num">被执行的转移</th></tr></thead>')
    body = []
    mx = max(FUNNEL[k]['executed_edges'] for k, *_ in rows)
    for k, name, how, key in rows:
        f = FUNNEL[k]
        ex = f['executed_edges']
        hl = ' class="num hl"' if k == 'v4' else ' class="num"'
        body.append(f'<tr><td>{name}</td><td class="num" data-label="写下的建议">{f["added"]}</td>'
                    f'<td class="num" data-label="进入提议">{f[key]}<small>（{how}）</small></td>'
                    f'<td class="num" data-label="产生的新转移">{f["new_edges"]}</td>'
                    f'<td{hl} data-label="被执行的转移"><span class="fn-bar"><i style="width:{100 * ex / mx:.0f}%"></i></span>{ex}</td></tr>')
    tbl = f'<div class="tbl-wrap"><table class="funnel">{head}<tbody>{"".join(body)}</tbody></table></div>'
    a, b, c = (FUNNEL[k]['executed_edges'] for k in ('v2', 'v3', 'v4'))
    title = f'建议只写进提示时只被执行 {a} 次，编译成验证过的联合动作后增加到 {c} 次'
    cap = (f'4 步和 6 步难度的热启动对照，三个版本从同一份基线记忆出发。“被执行的转移”是由建议产生、后来在环境中真正走过的转移，'
           f'也就是被价值迭代采纳的修正；中间一版让建议触发定向展开，但最终动作仍由对话决定，{FUNNEL["v3"]["new_edges"]} 条新转移只执行了 {b} 次。')
    return figure('fig-funnel', FIGNO['funnel'], title, tbl, cap)


# ================================================================ 图 4: the budget leaks into solved states
def fig_leak():
    keys = ['base', 'L4', 'v5', 'v5c', 'v5c2']
    a_rows, b_rows = [], []
    for k in keys:
        v = LEAK[k]
        share = v['cert'] / v['exp']
        tip = f'{LONG[k]}\nLLM 展开 {v["exp"]} 次，其中 {v["cert"]} 次落在已认证状态'
        a_rows.append(f'<div class="hb" tabindex="0" data-tip="{esc(tip)}"><span class="hb-l">{NAMES[k]}</span>'
                      f'<span class="hb-track"><span class="hb-bar k-{KCLS[k]}" style="width:{100 * share:.1f}%"></span></span>'
                      f'<span class="hb-v">{pct(v["cert"], v["exp"])}（{"按设计" if k in ("v5c", "v5c2") else str(v["cert"]) + "/" + str(v["exp"])}）</span></div>')
        if v['fail']:
            share_b = v['capfail'] / v['fail']
            txt = f'{v["capfail"]}/{v["fail"]}'
        else:
            share_b, txt = 0, '没有失败'
        tip = f'{LONG[k]}\n未达最优 {v["fail"]} 个，其中 {v["capfail"]} 个因临时树超限结束'
        b_rows.append(f'<div class="hb" tabindex="0" data-tip="{esc(tip)}"><span class="hb-l">{NAMES[k]}</span>'
                      f'<span class="hb-track"><span class="hb-bar k-{KCLS[k]}" style="width:{100 * share_b:.1f}%"></span></span>'
                      f'<span class="hb-v">{txt}</span></div>')
    body = (f'<div class="hb-wrap"><div class="hb-group"><p class="hb-gt">LLM 展开中，落在前面 case 已经以最优步数走过的状态上的比例</p>{"".join(a_rows)}</div>'
            f'<div class="hb-group"><p class="hb-gt">未达最优的 case 中，因临时树超限而提前结束的比例</p>{"".join(b_rows)}</div></div>')
    title = '探索预算漏进已经解决的状态，困难 case 大多因为预算耗尽而失败'
    cap = (f'上半部分：基线 MLAQ 有 {pct(LEAK["base"]["cert"], LEAK["base"]["exp"])} 的 LLM 展开、逐人修正有 {pct(LEAK["L4"]["cert"], LEAK["L4"]["exp"])} '
           f'落在已经确认最优的状态上；C² 按设计跳过这些状态，比例为 0，这里只用来核对组件 B 确实生效，不算实验结果。下半部分：基线 {LEAK["base"]["fail"]} 个失败中 {LEAK["base"]["capfail"]} 个、'
           f'只加多步修正时 {LEAK["v5"]["fail"]} 个失败全部是因临时树超限而结束的。')
    return figure('fig-leak', FIGNO['leak'], title, body, cap)


# ================================================================ paired table
def tbl_pairs():
    rows = []
    for a, b in PAIRS_SHOWN:
        v = PAIR[(a, b)]
        rows.append([f'{LONG[a]} 对 {LONG[b]}', len(v['w']), len(v['l']), pfmt(v['p'])])
    return table(['比较（前者 对 后者）', '只有前者达到最优', '只有后者达到最优', '双侧符号检验'], rows, num_cols=(1, 2, 3))


BUILDERS = dict(ladder=fig_ladder, funnel=fig_funnel, leak=fig_leak, pareto=fig_pareto, task=fig_task, bounds=fig_bounds, pipeline=fig_pipeline, example=fig_example,
                ablation=fig_ablation, handoff=fig_handoff, difficulty=fig_difficulty, improve=fig_improve,
                mechanism=fig_mechanism, cumulative=fig_cumulative, certs=fig_certs, pairs=tbl_pairs)


def splice(page):
    for name, build in BUILDERS.items():
        marker = f'<!--viz:{name}-->'
        if marker not in page:
            raise SystemExit(f'marker {marker} missing from the page')
        block = f'{marker}\n{build()}\n<!--/viz:{name}-->'
        page = re.sub(rf'<!--viz:{name}-->.*?<!--/viz:{name}-->', lambda m: block, page, flags=re.S)
    missing = []

    def num(m):
        key = m.group(1)
        if key not in NUM:
            missing.append(key)
            return m.group(0)
        return f'<span data-n="{key}">{NUM[key]}</span>'
    page = re.sub(r'<span data-n="([\w]+)">[^<]*</span>', num, page)
    if missing:
        raise SystemExit(f'unknown number keys in the page: {sorted(set(missing))}')
    return page


if __name__ == '__main__':
    page = open(REPORT, encoding='utf-8').read()
    new = splice(page)
    open(REPORT, 'w', encoding='utf-8').write(new)
    print(f'wrote {REPORT}: {len(page)} -> {len(new)} chars; blocks: {", ".join(BUILDERS)}; numbers: {len(NUM)}')
