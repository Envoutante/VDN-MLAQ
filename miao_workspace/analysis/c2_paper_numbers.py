#!/usr/bin/env python3
"""Generate numbers.tex for the C² LaTeX paper (reports/c2_paper/) from batch data.

Every experimental number in the paper is read through \\Nb{key}; this script writes one \\NumDef{key}{value} line per
number. Sources:
  * method_page_20261130.py --dump: batch results, run logs, memory snapshots, assumption checks, paired sign tests,
    the advice funnel, budget leakage, the worked example and the pattern-database check (the generator also asserts
    the method page's prose claims against the data). It runs on a scratch copy of the page, so the page is untouched.
  * the 11/27 warm-start fairness controls (prompt-rule fix, critic hint removed) and the multi-step-plan warm start,
    paired case by case with the full runs they were warm-started from.

Usage: $D/envs/mlaq/bin/python c2_paper_numbers.py [--out PATH]
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

D = '/path/to/MARL_RSIHarness_data'
DATA = f'{D}/data/sort_dialog'
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = '/path/to/MARL_RSIHarness/reports/c2mlaq_method_20261130.html'
OUT = '/path/to/MARL_RSIHarness/reports/c2_paper/numbers.tex'
if '--out' in sys.argv:
    OUT = sys.argv[sys.argv.index('--out') + 1]
sys.path.insert(0, f'{D}/analysis/diagnostics_20261127')
from sort_bfs import neighbors, vacate_fill, CUBES, GOAL  # noqa: E402

GOALST = tuple(GOAL[c] for c in CUBES)

# ---------------------------------------------------------------- 1. numbers from the method-page generator
tmp = tempfile.mkdtemp(prefix='c2paper_')
try:
    shutil.copy(PAGE, f'{tmp}/page.html')
    subprocess.run([sys.executable, 'method_page_20261130.py', '--report', f'{tmp}/page.html', '--dump', f'{tmp}/dump.json'],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    DUMP = json.load(open(f'{tmp}/dump.json'))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
NUM, S, PAIR, PDB, EX, MECH = DUMP['NUM'], DUMP['S'], DUMP['PAIR'], DUMP['PDB'], DUMP['EX'], DUMP['MECH']

out = {}


def put(key, value):
    assert re.fullmatch(r'[A-Za-z0-9_]+', key), key
    assert key not in out or out[key] == value, (key, out[key], value)
    out[key] = value


def tex(value):
    if isinstance(value, bool):
        return '是' if value else '否'
    s = str(value)
    s = s.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    return s.replace('%', '\\%').replace('&', '\\&').replace('#', '\\#')


def thousands(n):
    return f'{int(n):,}'


def pfmt(p):
    return '$p<0.001$' if p < 0.001 else f'$p={p:.3f}$'.rstrip('0').rstrip('.').replace('=0.$', '=0$') \
        if False else ('$p<0.001$' if p < 0.001 else '$p=' + (f'{p:.3f}' if p < 0.1 else f'{p:.2f}') + '$')


for k, v in NUM.items():
    if v is None or k.startswith('p_'):
        continue
    put(k, tex(v))

# raw per-configuration statistics (also used by the pgfplots figures)
for cfg, v in S.items():
    put(f'{cfg}_finalraw', str(v['final']))
    put(f'{cfg}_firstraw', str(v['first']))
    put(f'{cfg}_callsraw', str(v['calls']))
    put(f'{cfg}_callsfmt', thousands(v['calls']))
    put(f'{cfg}_capraw', str(v['cap']))
    for i, x in enumerate(v['by_d'], 1):
        put(f'{cfg}_d{i}', str(x))
    for i, x in enumerate(v['by_h']):
        put(f'{cfg}_hg{i}', str(x))
    u = v['usage']
    if u.get('has'):
        put(f'{cfg}_tokin', f"{u['in'] / 1e6:.2f}M")
        put(f'{cfg}_tokout', f"{u['out'] / 1e6:.2f}M")
    else:
        put(f'{cfg}_tokin', '---')
        put(f'{cfg}_tokout', '---')

# paired sign tests (cases only one side solved, exact two-sided binomial p)
for key, v in PAIR.items():
    a, b = key.split('|')
    put(f'pw_{a}_{b}', str(len(v['w'])))
    put(f'pl_{a}_{b}', str(len(v['l'])))
    put(f'pp_{a}_{b}', pfmt(v['p']))

# pattern database tightness
put('pdb_tight_n', PDB['tight'][0])
put('pdb_tight_total', PDB['tight'][1])

# worked example (4-step case 25)
put('ex_first_len', str(len(EX['first_acts'])))
put('ex_final_len', str(len(EX['final_acts'])))

# mechanism: the multi-step-plan configuration's failures
put('mech_n', str(len(MECH)))
put('mech_v5c_ok', str(sum(m['v5c_ok'] for m in MECH)))
put('mech_v5c2_ok', str(sum(m['v5c2_ok'] for m in MECH)))

put('rej_false', str(NUM['rej_n'] - NUM['rej_true']))

# 2x2 interaction (over per-agent correction)
fin = {k: S[k]['final'] for k in S}
gA, gB = fin['v5'] - fin['L4'], fin['L4c'] - fin['L4']
for tag, k in (('1', 'v5c'), ('2', 'v5c2')):
    gAB = fin[k] - fin['L4']
    put(f'gain_AB{tag}', str(gAB))
    put(f'inter{tag}', str(gAB - gA - gB))
put('gain_A', str(gA))
put('gain_B', str(gB))
put('L4_failraw', str(162 - fin['L4']))


# ---------------------------------------------------------------- 2. warm-start fairness controls (11/27)
def min_handoffs(start):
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
    return vf.get(GOALST)


def task_start(path):
    txt = open(path).read().split('Original state:')[1].split('Target state:')[0]
    return tuple(int(txt.split(c + ' is on panel')[1][0]) for c in CUBES)


def results(batch, d):
    res = {}
    for p in glob.glob(f'{DATA}/{batch}/run_{d - 1}/case_*/case_result.json'):
        r = json.load(open(p))
        if r.get('finished') is True:
            res[int(p.split('case_')[1].split('/')[0])] = (r['end_step'] == d, p.rsplit('/', 1)[0])
    return res


BASE_FULL, L4_FULL = 'mlaq/20261124_1639_gpt61sol', 'mlaq_langmarl_v4/20261126_0858_gpt61sol_full'
CONTROLS = {  # name: (batch prefix, reference full run)
    'tipfix': ('mlaq_tipfix/20261127_1241_gpt61sol', BASE_FULL),
    'nohint': ('mlaq_langmarl_v4_nohint/20261127_1241_gpt61sol', L4_FULL),
    'v5ws': ('mlaq_langmarl_v5/20261127_1211_gpt61sol', L4_FULL),
}
hand_cache = {}
for name, (prefix, ref) in CONTROLS.items():
    fin_new = fin_old = w = l = h_new = h_old = n = nh = 0
    for d, ws in ((4, 'ws3'), (5, 'ws4')):
        new, old = results(f'{prefix}_{ws}', d), results(ref, d)
        assert len(new) == len(old) == 30, (name, d, len(new), len(old))
        for c in new:
            a, b = new[c][0], old[c][0]
            key = (d, c)
            if key not in hand_cache:
                hand_cache[key] = min_handoffs(task_start(old[c][1] + '/Task.txt')) >= 1
            n += 1
            fin_new += a
            fin_old += b
            w += a and not b
            l += b and not a
            if hand_cache[key]:
                nh += 1
                h_new += a
                h_old += b
    put(f'fc_{name}_n', str(n))
    put(f'fc_{name}_final', str(fin_new))
    put(f'fc_{name}_reffinal', str(fin_old))
    put(f'fc_{name}_w', str(w))
    put(f'fc_{name}_l', str(l))
    put(f'fc_{name}_h', str(h_new))
    put(f'fc_{name}_refh', str(h_old))
    put(f'fc_{name}_nh', str(nh))
# consistency with the method page's numbers
assert out['fc_tipfix_h'] == str(NUM['fair_h_tipfix']) and out['fc_nohint_h'] == str(NUM['fair_h_nohint'])
assert out['fc_v5ws_h'] == str(NUM['fair_h_v5ws']) and out['fc_tipfix_final'] == str(NUM['fair_f_tipfix'])

# ---------------------------------------------------------------- 3. experiment inventory (all gpt-6.1-sol batches)
def batch_summary(batch):
    """difficulty -> (finished cases, first-optimal, final-optimal) over finished cases."""
    res = {}
    for r in sorted(glob.glob(f'{DATA}/{batch}/run_*')):
        d = int(r.rsplit('_', 1)[1]) + 1
        n = f1 = f2 = 0
        for p in glob.glob(f'{r}/case_*/case_result.json'):
            x = json.load(open(p))
            if x.get('finished') is not True:
                continue
            n += 1
            f1 += x.get('success_end_step') == d
            f2 += x.get('end_step') == d
        res[d] = (n, f1, f2)
    return res


def first_final(batch, d):
    res = {}
    for p in glob.glob(f'{DATA}/{batch}/run_{d - 1}/case_*/case_result.json'):
        x = json.load(open(p))
        if x.get('finished') is True:
            res[int(p.split('case_')[1].split('/')[0])] = (x.get('success_end_step') == d, x.get('end_step') == d)
    return res


def calls_by_case(log, full_run=False):
    """case -> LLM calls ('Time elapsed:' lines); full-run logs are keyed by (difficulty, case)."""
    sizes, per, idx, cur = [20, 28, 30, 30, 30, 24], {}, -1, None
    if not os.path.isfile(log):
        return per
    for line in open(log, errors='ignore'):
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            idx += 1
            if full_run:
                acc, dd = 0, 6
                for k, n in enumerate(sizes, 1):
                    if idx < acc + n:
                        dd = k
                        break
                    acc += n
                cur = (dd, int(m.group(1)))
            else:
                cur = int(m.group(1))
            per[cur] = 0
        elif cur is not None and line.startswith('Time elapsed:'):
            per[cur] += 1
    return per


LOGS = f'{D}/logs'
FULL_LOG = {BASE_FULL: f'{LOGS}/baseline_gpt61sol_20261124_1639.log',
            L4_FULL: f'{LOGS}/full_mlaq_langmarl_v4_20261126_0858.log'}
FULL_CALLS = {b: calls_by_case(l, full_run=True) for b, l in FULL_LOG.items()}
WS = [  # slug, batch, reference full run, difficulty, run log (for LLM calls; optional)
    ('rep', 'mlaq/20261125_0924_gpt61sol_rep_ws3', BASE_FULL, 4, None),
    ('rep', 'mlaq/20261125_0924_gpt61sol_rep_ws5', BASE_FULL, 6, None),
    ('exk', 'mlaq_exclude_known/20261125_0924_gpt61sol_ws3', BASE_FULL, 4, None),
    ('exk', 'mlaq_exclude_known/20261125_0924_gpt61sol_ws5', BASE_FULL, 6, None),
    ('lmtwo', 'mlaq_langmarl_v2/20261125_0620_gpt61sol_ws3', BASE_FULL, 4, None),
    ('lmtwo', 'mlaq_langmarl_v2/20261125_0623_gpt61sol_ws5', BASE_FULL, 6, None),
    ('lmthree', 'mlaq_langmarl_v3/20261125_0924_gpt61sol_ws3', BASE_FULL, 4, None),
    ('lmthree', 'mlaq_langmarl_v3/20261125_0924_gpt61sol_ws5', BASE_FULL, 6, None),
    ('lmfour', 'mlaq_langmarl_v4/20261125_1358_gpt61sol_ws3', BASE_FULL, 4, None),
    ('lmfour', 'mlaq_langmarl_v4/20261125_1358_gpt61sol_ws4', BASE_FULL, 5, None),
    ('lmfour', 'mlaq_langmarl_v4/20261125_1358_gpt61sol_ws5', BASE_FULL, 6, None),
    ('vdnfour', 'vdn_mlaq_v4/20261125_0620_gpt61sol_ws3', BASE_FULL, 4, None),
    ('vdnfour', 'vdn_mlaq_v4/20261125_0623_gpt61sol_ws5', BASE_FULL, 6, None),
    ('vdnfive', 'vdn_mlaq_v5/20261125_0924_gpt61sol_ws3', BASE_FULL, 4, None),
    ('vdnfive', 'vdn_mlaq_v5/20261125_0924_gpt61sol_ws5', BASE_FULL, 6, None),
    ('vdnsix', 'vdn_mlaq_v6/20261125_1358_gpt61sol_ws3', BASE_FULL, 4, None),
    ('vdnsix', 'vdn_mlaq_v6/20261125_1358_gpt61sol_ws4', BASE_FULL, 5, None),
    ('vdnsix', 'vdn_mlaq_v6/20261125_1358_gpt61sol_ws5', BASE_FULL, 6, None),
    ('mcert', 'mlaq_cert/20261127_1206_gpt61sol_ws3', BASE_FULL, 4, 'val_mlaq_cert_d4_20261127_1206.log'),
    ('mcert', 'mlaq_cert/20261127_1206_gpt61sol_ws4', BASE_FULL, 5, 'val_mlaq_cert_d5_20261127_1206.log'),
    ('lmfourcert', 'mlaq_langmarl_v4_cert/20261127_1206_gpt61sol_ws3', L4_FULL, 4,
     'val_mlaq_langmarl_v4_cert_d4_20261127_1206.log'),
    ('lmfourcert', 'mlaq_langmarl_v4_cert/20261127_1206_gpt61sol_ws4', L4_FULL, 5,
     'val_mlaq_langmarl_v4_cert_d5_20261127_1206.log'),
    ('lmfive', 'mlaq_langmarl_v5/20261127_1211_gpt61sol_ws3', L4_FULL, 4, 'val_mlaq_langmarl_v5_d4_20261127_1211.log'),
    ('lmfive', 'mlaq_langmarl_v5/20261127_1211_gpt61sol_ws4', L4_FULL, 5, 'val_mlaq_langmarl_v5_d5_20261127_1211.log'),
    ('tipfix', 'mlaq_tipfix/20261127_1241_gpt61sol_ws3', BASE_FULL, 4, 'val_mlaq_tipfix_d4_20261127_1241.log'),
    ('tipfix', 'mlaq_tipfix/20261127_1241_gpt61sol_ws4', BASE_FULL, 5, 'val_mlaq_tipfix_d5_20261127_1241.log'),
    ('nohint', 'mlaq_langmarl_v4_nohint/20261127_1241_gpt61sol_ws3', L4_FULL, 4,
     'val_mlaq_langmarl_v4_nohint_d4_20261127_1241.log'),
    ('nohint', 'mlaq_langmarl_v4_nohint/20261127_1241_gpt61sol_ws4', L4_FULL, 5,
     'val_mlaq_langmarl_v4_nohint_d5_20261127_1241.log'),
]
agg = {}
for slug, batch, ref, d, log in WS:
    new, old = first_final(batch, d), first_final(ref, d)
    cases = sorted(c for c in new if c in old)
    row = dict(n=len(cases), f=sum(new[c][1] for c in cases), rf=sum(old[c][1] for c in cases),
               w=sum(new[c][1] and not old[c][1] for c in cases), l=sum(old[c][1] and not new[c][1] for c in cases),
               first=sum(new[c][0] for c in cases), rfirst=sum(old[c][0] for c in cases))
    if log:
        nc = calls_by_case(f'{LOGS}/{log}')
        oc = FULL_CALLS[ref]
        row['calls'] = sum(nc.get(c, 0) for c in cases)
        row['rcalls'] = sum(oc.get((d, c), 0) for c in cases)
    for k, v in row.items():
        put(f'ws_{slug}_d{d}_{k}', str(v))
        agg.setdefault(slug, {}).setdefault(k, 0)
        agg[slug][k] += v
    agg[slug].setdefault('ds', []).append(str(d))
for slug, v in agg.items():
    for k, x in v.items():
        if k == 'ds':
            put(f'ws_{slug}_ds', '、'.join(x))
        else:
            put(f'ws_{slug}_{k}', str(x))
    if 'calls' in v:
        put(f'ws_{slug}_callchg', f"{100 * (v['calls'] - v['rcalls']) / v['rcalls']:+.0f}\\%")
for slug in ('mcert', 'lmfourcert'):
    for d in (4, 5):
        c, rc = int(out[f'ws_{slug}_d{d}_calls']), int(out[f'ws_{slug}_d{d}_rcalls'])
        put(f'ws_{slug}_d{d}_callchg', f'{100 * (c - rc) / rc:+.0f}\\%')

# tree-cap hits in the 11/27 warm starts (log lines) vs the reference full runs
def caps_by_case(log, full_run=False):
    sizes, per, idx, cur = [20, 28, 30, 30, 30, 24], {}, -1, None
    if not os.path.isfile(log):
        return per
    for line in open(log, errors='ignore'):
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            idx += 1
            if full_run:
                acc, dd = 0, 6
                for k, n in enumerate(sizes, 1):
                    if idx < acc + n:
                        dd = k
                        break
                    acc += n
                cur = (dd, int(m.group(1)))
            else:
                cur = int(m.group(1))
            per[cur] = False
        elif cur is not None and 'temporary language tree is too large' in line:
            per[cur] = True
    return per


FULL_CAPS = {b: caps_by_case(l, full_run=True) for b, l in FULL_LOG.items()}
for slug in ('mcert', 'lmfourcert', 'lmfive'):
    tot_new = tot_old = 0
    for _, batch, ref, d, log in [w for w in WS if w[0] == slug]:
        nc = caps_by_case(f'{LOGS}/{log}')
        cases = sorted(c for c in first_final(batch, d) if c in first_final(ref, d))
        tot_new += sum(nc.get(c, False) for c in cases)
        tot_old += sum(FULL_CAPS[ref].get((d, c), False) for c in cases)
    put(f'ws_{slug}_cap', str(tot_new))
    put(f'ws_{slug}_rcap', str(tot_old))

# paired comparisons between full runs (all six difficulties)
FULLB = {'base': BASE_FULL, 'vdn4': 'vdn_mlaq_v4/20261125_1500_gpt61sol_full', 'v7': 'vdn_mlaq_v7/20261126_1348_gpt61sol_full',
         'L3': 'mlaq_langmarl_v3/20261125_1500_gpt61sol_full', 'L4': L4_FULL,
         'v5': 'mlaq_langmarl_v5/20261128_1358_gpt61sol_full', 'L4c': 'mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full'}
FF = {k: {(d, c): v for d in range(1, 7) for c, v in first_final(b, d).items()} for k, b in FULLB.items()}
from math import comb
for a, b in (('vdn4', 'base'), ('v7', 'base'), ('L3', 'base'), ('v5', 'base'), ('L4c', 'base'), ('v7', 'vdn4')):
    keys = sorted(set(FF[a]) & set(FF[b]))
    w = sum(FF[a][k][1] and not FF[b][k][1] for k in keys)
    l = sum(FF[b][k][1] and not FF[a][k][1] for k in keys)
    n, kk = w + l, min(w, l)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(kk + 1)) / 2 ** n) if n else 1.0
    put(f'pw_{a}_{b}', str(w))
    put(f'pl_{a}_{b}', str(l))
    put(f'pp_{a}_{b}', pfmt(p))

# smoke and pilot runs, and the stopped VDN v1 full run
SMOKE = [('smokebase', 'mlaq/20261124_smoke_gpt61sol'), ('pilot', 'mlaq/20261124_gpt61sol_pilot'),
         ('vdnone', 'vdn_mlaq_v1/20261126_0854_gpt61sol_full'), ('vfivesmoke', 'mlaq_langmarl_v5/20261127_smoke_d4c25')]
for slug, batch in SMOKE:
    s = batch_summary(batch)
    put(f'sm_{slug}_n', str(sum(v[0] for v in s.values())))
    put(f'sm_{slug}_first', str(sum(v[1] for v in s.values())))
    put(f'sm_{slug}_final', str(sum(v[2] for v in s.values())))
    for d, v in s.items():
        put(f'sm_{slug}_d{d}_n', str(v[0]))
        put(f'sm_{slug}_d{d}_final', str(v[2]))
smoke_batches = [b for b in glob.glob(f'{DATA}/*/*smoke*') if os.path.isdir(b)]
put('n_smoke_batches', str(len(smoke_batches)))

# probes (11/27, offline single calls; scored with exact rules)
PROBE = f'{D}/analysis/probe_20261127'
pa = json.load(open(f'{PROBE}/a_scored.json'))
by_case = {}
for r in pa:
    by_case.setdefault(r['case'], []).append(r)
failed = [v for v in by_case.values() if not v[0]['finally_solved']]
put('prA_samples', str(len(pa)))
put('prA_cases', str(len(by_case)))
put('prA_failed', str(len(failed)))
put('prA_failed_optplan', str(sum(any(x['optimal'] for x in v) for v in failed)))
put('prA_cases_optplan', str(sum(any(x['optimal'] for x in v) for v in by_case.values())))
put('prA_legal', str(sum(r['legal'] for r in pa)))
put('prA_optimal', str(sum(r['optimal'] for r in pa)))
pb = json.load(open(f'{PROBE}/b_scored.json'))
for cond, cn in (('A', 'nolesson'), ('B', 'lesson')):
    for grp, gn in (('must_handoff', 'must'), ('control', 'ctrl')):
        rows = [r for r in pb if r['cond'] == cond and r['group'] == grp]
        put(f'prB_{cn}_{gn}_n', str(len(rows)))
        put(f'prB_{cn}_{gn}_opt', str(sum(r['optimal'] for r in rows)))
        put(f'prB_{cn}_{gn}_hand', str(sum(r['handoff'] for r in rows)))
        put(f'prB_{cn}_{gn}_optpct', f"{100 * sum(r['optimal'] for r in rows) / len(rows):.0f}\\%")
for c in ('c1', 'c2', 'c3'):
    rows = json.load(open(f'{PROBE}/{c}_scored.json'))
    put(f'pr{c.upper()}_n', str(len(rows)))
    put(f'pr{c.upper()}_opt', str(sum(r['optimal'] for r in rows)))
    put(f'pr{c.upper()}_hand', str(sum(r['handoff'] for r in rows)))

# offline diagnostics recorded on 11/30 (proposal_quality.py on the VDN v7 full-run log, advice_quality.py on the
# LangMARL v4 full-run log; the scripts need the session's helper modules, so their outputs are recorded here)
VDN7_SINGLE = [  # group/kind: (requests, failed, states with room to improve, room -> optimal move, tokens per request)
    (61, 8, 8, 0, 10608), (67, 25, 3, 2, 20968), (91, 13, 26, 7, 11961), (83, 42, 9, 4, 29905)]
VDN7_JOINT = [(20, 7821), (193, 6041), (32, 7666), (273, 5660), (43, 6032)]  # (requests, tokens per request)
n_s = sum(x[0] for x in VDN7_SINGLE)
put('pq_single_n', str(n_s))
put('pq_single_fail', str(sum(x[1] for x in VDN7_SINGLE)))
put('pq_single_room', str(sum(x[2] for x in VDN7_SINGLE)))
put('pq_single_roompct', f"{100 * sum(x[2] for x in VDN7_SINGLE) / n_s:.0f}\\%")
put('pq_single_roomopt', str(sum(x[3] for x in VDN7_SINGLE)))
tok_s = sum(x[0] * x[4] for x in VDN7_SINGLE) / n_s
tok_j = sum(a * b for a, b in VDN7_JOINT) / sum(a for a, _ in VDN7_JOINT)
put('pq_tok_ratio', f'{tok_s / tok_j:.1f}')
for k, v in dict(n=57, room=42, roomopt=29, roomoptvf=20, invalid=7).items():  # advice_quality.py, LangMARL v4 full
    put(f'aq_{k}', str(v))
put('aq_roompct', f'{100 * 42 / 57:.0f}\\%')
put('aq_roomoptpct', f'{100 * 29 / 42:.0f}\\%')

# simple label-free bound (offline)
lf = subprocess.run([sys.executable, 'labelfree_bound_20261130.py', 'mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full',
                     'mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2',
                     'mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full'], cwd=HERE, capture_output=True, text=True,
                    check=True).stdout
m = re.search(r'tight \(h == d\*\) at (\d+) \((\d+)%\)', lf)
put('simple_tight', m.group(1))
put('simple_tightpct', m.group(2) + '\\%')
free = re.findall(r'label-free rule (\d+) \(wrong (\d+)\)', lf)
for tag, (n, w) in zip(('one', 'two', 'four'), free):
    put(f'simple_free_{tag}', n)
    put(f'simple_wrong_{tag}', w)

# ---------------------------------------------------------------- 4. records of earlier runs (deepseek-v4-flash)
# The raw data of the July-November deepseek runs is not on this machine; the per-batch counts are parsed from the
# workspace record MLAQ实验数据_逐案例与批次口径_20261124.md (section 1 summary table and section 2 kitchen table).
REC = '/path/to/MARL_RSIHarness/MLAQ实验数据_逐案例与批次口径_20261124.md'
rec = open(REC, encoding='utf-8').read()
DS = {'mlaq/20260729_1906': 'dsmlaqone', 'mlaq/20260917_1615': 'dsmlaqtwo', 'vdn-mlaq/20260903_2052': 'dsvdnzero',
      'vdn-mlaq/20260917_1555': 'dsvdnone', 'vdn-mlaq/20261103_1133': 'dsvdntwo', 'vdn_mlaq_v3/20261109_1741': 'dsvdnthree',
      'vdn_mlaq_v4/20261109_2048': 'dsvdnfour', 'vdn_mlaq_v1_1/20261110_1551': 'dsvdnoneone',
      'mlaq_langmarl_v1/20261112_1851': 'dslmone', 'mlaq_langmarl_v2/20261116_1921': 'dslmtwo',
      'mlaq/20260910_2018': 'mmmlaq', 'vdn-mlaq/20260910_2019': 'mmvdn'}
sec1 = rec.split('## 1. Sort 在线实验')[1].split('### 中断')[0]
for line in sec1.splitlines():
    cells = [c.strip() for c in line.strip().strip('|').split('|')]
    if len(cells) == 10 and cells[0] in DS:
        slug = DS[cells[0]]
        put(f'{slug}_n', cells[5])
        put(f'{slug}_first', cells[6])
        put(f'{slug}_final', cells[7])
assert all(f'{s}_final' in out for s in DS.values()), [s for s in DS.values() if f'{s}_final' not in out]
sec2 = rec.split('## 2. 厨房实验')[1].split('### 独立 LangMARL')[0]
kitchen = {}
for line in sec2.splitlines():
    cells = [c.strip() for c in line.strip().strip('|').split('|')]
    if len(cells) == 8 and cells[1].isdigit() is False and cells[2].isdigit():
        kitchen.setdefault((cells[0], cells[1]), []).append((cells[3], int(cells[6]), int(cells[7])))
KIT = {('mlaq_langmarl_v2', '20261118_100653'): 'kitlmfirst', ('mlaq_langmarl_v2', '20261119_194429'): 'kitlmone',
       ('mlaq_langmarl_v2', '20261120_110232'): 'kitlmtwo', ('mlaq', '20261123_111115'): 'kitmlaq',
       ('act_only', '20261123_155350'): 'kitact'}
for key, slug in KIT.items():
    eps = kitchen[key]
    put(f'{slug}_score', '/'.join(str(e[2]) for e in eps))
    put(f'{slug}_soups', '/'.join(str(e[1]) for e in eps))
m = re.search(r'(\d+) 个高层联合动作、(\d+) 个网格步送达 (\d+) 份汤、(\d+) 分', rec)
put('kit_ref_soups', m.group(3))
put('kit_ref_score', m.group(4))
sec3 = rec.split('### 独立 LangMARL 对照')[1].split('### 同图可行路线参照')[0]
ind = {}
for line in sec3.splitlines():
    cells = [c.strip() for c in line.strip().strip('|').split('|')]
    if len(cells) == 4 and cells[1].startswith('iter_'):
        ind.setdefault(cells[0], []).append(cells[3].replace('.0', ''))
IND = {'forced_coordination_deepseek_flash_2x400_20261123_105321': 'indflash',
       'forced_coordination_deepseek_flash_thinking_2x400_20261123_113326': 'indthink',
       'forced_coordination_deepseek_flash_thinking_policyfix_2x400_20261123_154028': 'indpolicy',
       'forced_coordination_deepseek_flash_thinking_replyfix_2x400_20261123_201732': 'indreply'}
for k, slug in IND.items():
    put(f'{slug}_score', '/'.join(ind[k]))

# cumulative API spend (quota log)
q = [l for l in open(f'{LOGS}/quota_readings.txt') if 'total_used' in l][-1]
put('spend_total', re.search(r'\(\$([\d.]+)\)', q).group(1))
put('spend_asof', q.split(' total_used')[0][:10])
readings = [(l, float(re.search(r'\(\$([\d.]+)\)', l).group(1))) for l in open(f'{LOGS}/quota_readings.txt') if 'total_used' in l]
for tag, marker in (('pairone', 'v5 + v5_cert full runs finished'), ('pairtwo', 'v4_cert full + v5_cert rep2 full finished')):
    i = next(k for k, (l, _) in enumerate(readings) if marker in l)
    put(f'spend_{tag}', f'{readings[i][1] - readings[i - 1][1]:.1f}')

# ---------------------------------------------------------------- 4b. case library and test-set caliber
# Sort has 3 cubes on 7 panels: 7*6*5 = 210 states; task_sort_cases.json lists every state once as a start state.
# run_MLAQ.py --num_cases defaults to 30: each difficulty runs its first 30 cases in file order -> 162 tested.
LIB = '/path/to/MARL_RSIHarness/VDN-MLAQ/algorithms/mlaq/environments/rocobench/envs/task_sort_cases.json'
lib = json.load(open(LIB))
lib_by_d = {d: sum(c['optimal_steps'] == d for c in lib) for d in range(7)}
LIB_CAP = 30
lib_tested = {d: min(lib_by_d[d], LIB_CAP) for d in range(1, 7)}
assert len({json.dumps(c['state'], sort_keys=True) for c in lib}) == len(lib) == 210
assert sum(lib_tested.values()) == 162
put('lib_states', str(len(lib)))
put('lib_nongoal', str(len(lib) - lib_by_d[0]))
put('lib_per_d', '、'.join(str(lib_by_d[d]) for d in range(1, 7)))
put('lib_cap', str(LIB_CAP))
put('lib_untested', str(sum(lib_by_d[d] - lib_tested[d] for d in range(1, 7))))
put('lib_untested_per_d', '、'.join(f'{d} 步 {lib_by_d[d] - lib_tested[d]} 个' for d in range(1, 7) if lib_by_d[d] > lib_tested[d]))
_nodes = [int(out[f'chk_{r}_nodes']) for r in ('base', 'L4', 'v5', 'L4c', 'v5c', 'v5c2')]
put('mem_nodes_lo', str(min(_nodes)))
put('mem_nodes_hi', str(max(_nodes)))
put('mem_cover_lo', f'{round(100 * min(_nodes) / len(lib))}\\%')
put('mem_cover_hi', f'{round(100 * max(_nodes) / len(lib))}\\%')

# ---------------------------------------------------------------- 4c. fair baseline full run and the 47-case completion (12/03-12/04)
# Fair baseline (fb) = MLAQ with the dialog prompt's panel rule corrected (mlaq_tipfix/20261203_1757_gpt61sol_full).
# The 47 untested cases (case 30.. of difficulties 3-5) were run for base, fb and both C² runs, each difficulty starting from
# the source run's own case-29 snapshot. compare_ext_20261202.py loads all of it; its globals are reused here.
import contextlib  # noqa: E402
import io  # noqa: E402
import runpy  # noqa: E402
from collections import Counter  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    EXT = runpy.run_path(f'{D}/analysis/compare_ext_20261202.py')
XR, XC, XH, XOK = EXT['R'], EXT['C'], EXT['hand'], EXT['ok']
SETS = {'': EXT['TESTED'], 'n47': EXT['NEW'], 'all': EXT['ALL']}
assert len(SETS['']) == 162 and len(SETS['n47']) == 47 and len(SETS['all']) == 209


def xstats(k, cases):
    done = [c for c in cases if c in XR[k]]
    assert len(done) == len(cases), (k, len(done), len(cases))
    fin = [c for c in done if XOK(k, c, 'end_step')]
    first = [c for c in done if XOK(k, c, 'success_end_step')]
    return dict(final=len(fin), first=len(first), improved=len(set(fin) - set(first)),
                calls=sum(XC[k].get(c, [0])[0] for c in done), cap=sum(XC[k].get(c, [0, False])[1] for c in done),
                hg=[sum(XH[c] == g for c in fin) for g in (0, 1, 2)],
                by_d=[sum(c[0] == d for c in fin) for d in range(1, 7)])


def xpair(a, b, cases, field='end_step'):
    w = [c for c in cases if XOK(a, c, field) and not XOK(b, c, field)]
    l = [c for c in cases if XOK(b, c, field) and not XOK(a, c, field)]
    return w, l


def sign_p(a, b):
    from math import comb
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


XS = {}
for tag, cases in SETS.items():
    pre = f'{tag}_' if tag else ''
    for g in (0, 1, 2):
        put(f'{tag or "t162"}_hsize{g}', str(sum(XH[c] == g for c in cases)))
    for k in (('base', 'fb', 'v5c', 'v5c2') if tag else ('fb',)):
        st = xstats(k, cases)
        XS[(tag, k)] = st
        put(f'{pre}{k}_final' if tag else f'{k}_final', str(st['final']))
        put(f'{pre}{k}_first' if tag else f'{k}_first', str(st['first']))
        put(f'{pre}{k}_finalraw' if tag else f'{k}_finalraw', str(st['final']))
        put(f'{pre}{k}_improved' if tag else f'{k}_improved', str(st['improved']))
        put(f'{pre}{k}_callsraw' if tag else f'{k}_callsraw', str(st['calls']))
        put(f'{pre}{k}_callsfmt' if tag else f'{k}_callsfmt', thousands(st['calls']))
        put(f'{pre}{k}_capraw' if tag else f'{k}_capraw', str(st['cap']))
        for g in (0, 1, 2):
            put(f'{pre}{k}_hg{g}' if tag else f'{k}_hg{g}', str(st['hg'][g]))
        for d in range(1, 7):
            put(f'{pre}{k}_d{d}' if tag else f'{k}_d{d}', str(st['by_d'][d - 1]))
put('fb_h2', out['fb_hg2'])
put('fb_tokin', '---')
put('fb_tokout', '---')
put('fb_save_base', f"{round(100 * (1 - XS[('', 'fb')]['calls'] / 4052))}\\%")
assert int(out['base_callsraw']) == 4052
for k in ('v5c', 'v5c2'):
    put(f'{k}_save_fb', f"{round(100 * (1 - int(out[f'{k}_callsraw']) / XS[('', 'fb')]['calls']))}\\%")
    put(f'all_{k}_save_fb', f"{round(100 * (1 - XS[('all', k)]['calls'] / XS[('all', 'fb')]['calls']))}\\%")
    put(f'all_{k}_save_base', f"{round(100 * (1 - XS[('all', k)]['calls'] / XS[('all', 'base')]['calls']))}\\%")
put('all_fb_save_base', f"{round(100 * (1 - XS[('all', 'fb')]['calls'] / XS[('all', 'base')]['calls']))}\\%")
for d in (3, 4, 5):
    put(f'n47_size_d{d}', str(sum(c[0] == d for c in SETS['n47'])))

# paired sign tests: on the 162 tested cases (fb against every configuration) and on the 47 / 209 sets
PAIRS = {'': [('fb', 'base'), ('v5c', 'fb'), ('v5c2', 'fb'), ('L3', 'fb'), ('L4', 'fb'), ('v5', 'fb'), ('L4c', 'fb'),
              ('v7', 'fb')],
         'n47': [('fb', 'base'), ('v5c', 'base'), ('v5c2', 'base'), ('v5c', 'fb'), ('v5c2', 'fb'), ('v5c2', 'v5c')],
         'all': [('fb', 'base'), ('v5c', 'base'), ('v5c2', 'base'), ('v5c', 'fb'), ('v5c2', 'fb'), ('v5c2', 'v5c')]}
for tag, plist in PAIRS.items():
    for a, b in plist:
        for fld, fp in (('end_step', ''), ('success_end_step', 'f')):
            w, l = xpair(a, b, SETS[tag], fld)
            pre = f'{tag}' if tag else ''
            put(f'p{fp}w{pre}_{a}_{b}', str(len(w)))
            put(f'p{fp}l{pre}_{a}_{b}', str(len(l)))
            put(f'p{fp}p{pre}_{a}_{b}', pfmt(sign_p(len(w), len(l))))

# where the fair baseline differs from the baseline and from C² (162 tested cases)
T = SETS['']
fbw, fbl = xpair('fb', 'base', T)
assert len(fbl) == int(out['pl_fb_base'])
put('fbreg_h0', str(sum(XH[c] == 0 for c in fbl)))
put('fbreg_over1', str(sum(XR['fb'][c][0]['end_step'] == c[0] + 1 for c in fbl)))
put('fbreg_calls_lo', str(min(XC['fb'][c][0] for c in fbl)))
put('fbreg_calls_hi', str(max(XC['fb'][c][0] for c in fbl)))
put('fbreg_basecalls_lo', str(min(XC['base'][c][0] for c in fbl)))
put('fbreg_basecalls_hi', str(max(XC['base'][c][0] for c in fbl)))
put('fbreg_cap', str(sum(XC['fb'][c][1] for c in fbl)))
put('fbreg_d', '、'.join(f'{d} 步 {n} 个' for d, n in sorted(Counter(c[0] for c in fbl).items())))
for g in (0, 1, 2):
    put(f'fbwin_h{g}', str(sum(XH[c] == g for c in fbw)))
for k in ('v5c', 'v5c2'):
    w, l = xpair(k, 'fb', T)
    for g in (0, 1, 2):
        put(f'{k}fb_win_h{g}', str(sum(XH[c] == g for c in w)))
    put(f'{k}fb_win_fbreg', str(len(set(w) & set(fbl))))
# 47 new cases: the multi-handoff group and the cases the fair baseline won over C²
N = SETS['n47']
for k in ('v5c', 'v5c2'):
    w, l = xpair('fb', k, N)
    put(f'n47_fbover_{k}', str(len(w)))
    put(f'n47_fbover_{k}_h2', str(sum(XH[c] == 2 for c in w)))

# run facts of the 12/03 reruns (client retries empty streamed replies; tools/llm_retry.py)
RERUN = ['mlaq_tipfix/20261203_1757_gpt61sol_full'] + [f'mlaq_tipfix/20261203_1757_gpt61sol_full_ext_d{d}' for d in (3, 4, 5)] + \
    [f'{b}_ext_d{d}_rerun1203' for b in ('mlaq/20261124_1639_gpt61sol', 'mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full',
                                         'mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2') for d in (4, 5)]
resp = [p for b in RERUN for p in glob.glob(f'{DATA}/{b}/run_*/case_*/**/*_response.txt', recursive=True)]
put('rerun_resp', thousands(len(resp)))
put('rerun_empty', str(sum(os.path.getsize(p) == 0 for p in resp)))
rlogs = [f'{LOGS}/full_mlaq_tipfix_20261203_1757.log'] + glob.glob(f'{LOGS}/ext_mlaq_tipfix_20261203_1757_gpt61sol_full_d*.log') + \
    glob.glob(f'{LOGS}/ext_*_rerun1203.log')
put('rerun_retries', str(sum(open(l, errors='ignore').read().count('[llm-retry] attempt') for l in rlogs)))
put('rerun_gaveup', str(sum(open(l, errors='ignore').read().count('GAVE UP') for l in rlogs)))
bad = 'mlaq_tipfix/20261202_0819_gpt61sol_full'
resp02 = glob.glob(f'{DATA}/{bad}/run_*/case_*/**/*_response.txt', recursive=True)
e02 = sum(os.path.getsize(p) == 0 for p in resp02)
put('c02_empty', str(e02))
put('c02_resp', thousands(len(resp02)))
put('c02_share', f'{round(100 * e02 / len(resp02))}\\%')
i0 = next(k for k, (l, _) in enumerate(readings) if 'before 12/03 reruns' in l)
i1 = next(k for k, (l, _) in enumerate(readings) if '12/03 reruns all finished' in l)
put('spend_rerun', f'{readings[i1][1] - readings[i0][1]:.1f}')

# ---------------------------------------------------------------- 5. protocol constants
for k, v in dict(n_cases=162, budget_nodes=40, budget_rounds=8, budget_expand=12, budget_execs=3, gamma='0.995',
                 n_runs_c2=2, n_diff=6, cases_per_d='20、28、30、30、30、24', virt_q='-0.1', virt_n=2,
                 llm='gpt-6.1-sol').items():
    put(k, str(v))

# ---------------------------------------------------------------- write
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = ['% Generated by c2_paper_numbers.py from batch data; do not edit by hand.',
         f'% {len(out)} numbers.']
for k in sorted(out):
    v = out[k]
    if re.fullmatch(r'-[0-9.]+(\\%)?', v):  # negative numbers: typographic minus sign
        v = '\u2212' + v[1:]
    lines.append(f'\\NumDef{{{k}}}{{{v}}}')
open(OUT, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print(f'wrote {OUT}: {len(out)} numbers')
