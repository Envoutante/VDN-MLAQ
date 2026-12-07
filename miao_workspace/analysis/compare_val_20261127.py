"""Pair 11/27 validation batches with the full run they were warm-started from (same snapshot, same cases).

For each (validation batch, reference batch, difficulty): first-optimal and final-optimal counts, cases only one side
solved, LLM calls (counted from the run logs, 'Time elapsed:' lines between 'Case N starts' markers), cases that hit the
40-node temporary-tree cap, and the new counters (certificates, critic plans) where present.

Usage: python3 compare_val_20261127.py [--partial]   (--partial also compares cases finished so far)
"""
import glob
import json
import re
import sys
from collections import defaultdict

D = '/path/to/MARL_RSIHarness_data'
DATA = f'{D}/data/sort_dialog'
LOGS = f'{D}/logs'
BASE = ('mlaq/20261124_1639_gpt61sol', f'{LOGS}/baseline_gpt61sol_20261124_1639.log')
L4 = ('mlaq_langmarl_v4/20261126_0858_gpt61sol_full', f'{LOGS}/full_mlaq_langmarl_v4_20261126_0858.log')
SIZES = [20, 28, 30, 30, 30, 24]
# (label, batch, log glob, reference, difficulty)
PAIRS = [
    ('MLAQ+cert d4', 'mlaq_cert/20261127_1206_gpt61sol_ws3', 'val_mlaq_cert_d4_20261127_1206.log', BASE, 4),
    ('MLAQ+cert d5', 'mlaq_cert/20261127_1206_gpt61sol_ws4', 'val_mlaq_cert_d5_20261127_1206.log', BASE, 5),
    ('L4+cert d4', 'mlaq_langmarl_v4_cert/20261127_1206_gpt61sol_ws3', 'val_mlaq_langmarl_v4_cert_d4_20261127_1206.log', L4, 4),
    ('L4+cert d5', 'mlaq_langmarl_v4_cert/20261127_1206_gpt61sol_ws4', 'val_mlaq_langmarl_v4_cert_d5_20261127_1206.log', L4, 5),
]
extra = [line.split('\t') for line in open(f'{D}/analysis/val_20261127_extra.tsv')] if glob.glob(
    f'{D}/analysis/val_20261127_extra.tsv') else []
for label, batch, log, ref, d in extra:
    PAIRS.append((label, batch, log.strip(), BASE if ref == 'base' else L4, int(d)))


def results(batch, d):
    out = {}
    for p in glob.glob(f'{DATA}/{batch}/run_{d-1}/case_*/case_result.json'):
        r = json.load(open(p))
        if r.get('finished') is True:
            out[int(p.split('case_')[1].split('/')[0])] = r
    return out


def calls_from_log(log, d=None, full_run=False):
    """case -> (LLM calls, hit the tree cap). For a full-run log, cases are numbered within each difficulty."""
    per, idx, cur = {}, -1, None
    try:
        lines = open(log, errors='ignore')
    except FileNotFoundError:
        return per
    for line in lines:
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            idx += 1
            if full_run:
                acc, dd = 0, None
                for k, n in enumerate(SIZES, 1):
                    if idx < acc + n:
                        dd = k
                        break
                    acc += n
                cur = (dd, int(m.group(1)))
            else:
                cur = (d, int(m.group(1)))
            per[cur] = [0, False]
            continue
        if cur is None:
            continue
        if line.startswith('Time elapsed:'):
            per[cur][0] += 1
        elif 'temporary language tree is too large' in line:
            per[cur][1] = True
    return per


partial = '--partial' in sys.argv
ref_calls = {BASE[0]: calls_from_log(BASE[1], full_run=True), L4[0]: calls_from_log(L4[1], full_run=True)}
for label, batch, log, (ref_batch, _), d in PAIRS:
    new, old = results(batch, d), results(ref_batch, d)
    if not new:
        continue
    cases = sorted(c for c in new if c in old)
    if not partial and len(cases) < len(old):
        print(f'{label}: {len(cases)}/{len(old)} cases finished (use --partial to compare so far)')
        continue
    nc = calls_from_log(f'{LOGS}/{log}', d)
    oc = ref_calls[ref_batch]
    fo = lambda R, c, key: R[c][key] == d
    win = [c for c in cases if fo(new, c, 'end_step') and not fo(old, c, 'end_step')]
    lose = [c for c in cases if fo(old, c, 'end_step') and not fo(new, c, 'end_step')]
    fwin = sum(fo(new, c, 'success_end_step') and not fo(old, c, 'success_end_step') for c in cases)
    flose = sum(fo(old, c, 'success_end_step') and not fo(new, c, 'success_end_step') for c in cases)
    calls_new = sum(nc.get((d, c), [0])[0] for c in cases)
    calls_old = sum(oc.get((d, c), [0])[0] for c in cases)
    cap_new = sum(nc.get((d, c), [0, False])[1] for c in cases)
    cap_old = sum(oc.get((d, c), [0, False])[1] for c in cases)
    agg = defaultdict(int)
    for c in cases:
        for key in ('certified',):
            for k, v in (new[c].get(key) or {}).items():
                if k in ('virtual_removed', 'adopted_edges', 'added'):
                    agg[f'cert_{k}'] += v
        tf = new[c].get('trajectory_feedback') or {}
        for k in ('plans', 'invalid_plans', 'plan_tried', 'plan_steps_verified', 'plan_new_edges', 'plan_reached_goal'):
            if k in tf:
                agg[k] += tf[k]
    print(f'{label}: n={len(cases)}  final {sum(fo(new, c, "end_step") for c in cases)} vs {sum(fo(old, c, "end_step") for c in cases)} '
          f'(wins {win} losses {lose})  first {sum(fo(new, c, "success_end_step") for c in cases)} vs '
          f'{sum(fo(old, c, "success_end_step") for c in cases)} ({fwin}:{flose})  LLM calls {calls_new} vs {calls_old} '
          f'({(calls_new - calls_old) / max(calls_old, 1):+.0%})  cap hits {cap_new} vs {cap_old}  {dict(agg)}')
