"""Per case (LangMARL v4 full run): advised expansions, their ground-truth quality, checker rejections; focus on VF cases."""
import os
import sys, re, ast, json, glob
from collections import defaultdict
sys.argv = sys.argv[:1]  # keep proposal_quality's main loop silent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proposal_quality import DIST, nxt, CUBES, AG
from sort_bfs import vacate_fill
def parse_ind(x, s):
    m = re.match(r'PICK (\w+) PLACE panel(\d+)', (x or '').strip())
    if not m: return None
    c, p = m.group(1), int(m.group(2))
    return None if dict(zip(CUBES, s)).get(c) == p else (c, p)
def diff_of(i):
    acc = 0
    for d, n in enumerate([20, 28, 30, 30, 30, 24], 1):
        acc += n
        if i < acc: return d
LOG = '/path/to/MARL_RSIHarness_data/logs/full_mlaq_langmarl_v4_20261126_0858.log'
lines = open(LOG, errors='ignore').read().splitlines()
per = defaultdict(list); case_idx = -1; cur = None; caseno = {}
SIZES = [20, 28, 30, 30, 30, 24]
for i, line in enumerate(lines):
    m = re.match(r'=+ Case (\d+) starts =+', line)
    if m: case_idx += 1; caseno[case_idx] = int(m.group(1)); continue
    if line.startswith('[Cube States]'):
        f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
        if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
        continue
    if line.startswith('v4 advised joint action:'):
        m = re.match(r'v4 advised joint action: advised=(\{.*?\}); anchor=(\{.*?\})', line)
        adv, anc = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2)); s = cur
        ja = tuple(parse_ind(anc.get(a), s) for a in AG); jv = tuple(parse_ind(adv.get(a, anc.get(a)), s) for a in AG)
        na, nv = nxt(s, ja), nxt(s, jv)
        # outcome: look ahead a few lines for rejection / known
        nxt_txt = '\n'.join(lines[i+1:i+60])
        outcome = 'rejected' if 'advised joint action rejected' in nxt_txt.split('v3 advice-directed')[0] else \
                  'known' if 'advised joint action is already known' in nxt_txt.split('v3 advice-directed')[0] else 'tried'
        tag = []
        if na is not None and DIST[na] != DIST[s] - 1: tag.append('room')
        if nv is None: tag.append('INVALID')
        else:
            if DIST[nv] == DIST[s] - 1: tag.append('OPT')
            if vacate_fill(s, jv): tag.append('VF')
        per[(diff_of(case_idx), caseno[case_idx])].append((outcome, '+'.join(tag)))
VF = {2: [7, 15, 21, 22], 3: [16, 17, 26, 27], 4: [17, 23, 25, 27], 5: [0, 1, 4, 5, 12, 19, 20, 22, 26, 27]}
res = {}
for p in glob.glob('/path/to/MARL_RSIHarness_data/data/sort_dialog/mlaq_langmarl_v4/20261126_0858_gpt61sol_full/run_*/case_*/case_result.json'):
    x = json.load(open(p)); res[(x['optimal_steps'], int(p.split('case_')[1].split('/')[0]))] = x['end_step'] == x['optimal_steps']
for d, cs in VF.items():
    for c in cs:
        print(f'd{d} case {c:>2} {"OPT " if res[(d,c)] else "FAIL"}  advice: {per.get((d,c), [])}')
rej = [o for v in per.values() for o in v if o[0] == 'rejected']
print('\nchecker rejections:', len(rej), rej)
