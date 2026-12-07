"""Why are ordinary (dialog) LLM proposals non-optimal? For each valid proposal whose next state is not one step closer:
'needs handoff' = every optimal move at that state is a same-step handoff; 'idle robot' = some optimal non-handoff move uses
more robots than the proposal; otherwise 'other'. Also the share of proposals at all that are optimal."""
import os
import sys, re
from collections import Counter
sys.argv, logs = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vf_transfer import DIST, NEED, opt_moves, joint, diff_of, GOALST
from sort_bfs import step, vacate_fill, CUBES
for log in logs:
    lines = open(log, errors='ignore').read().splitlines()
    C = Counter(); case_idx = -1; cur = None; mode = None; exp_state = None
    for i, line in enumerate(lines):
        if re.match(r'=+ Case \d+ starts =+', line): case_idx += 1; continue
        if line.startswith('[Cube States]'):
            f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
            if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
            continue
        if line.startswith('v3 advice-directed expansion'): mode = 'advice'; continue
        if line.startswith('----- Use LLM'): exp_state = cur; mode = mode if mode == 'advice' else 'dialog'; continue
        if line.startswith('----- Use memory'): mode = None; exp_state = None; continue
        if line.startswith('Imagination step') and exp_state is not None and mode == 'dialog':
            s = exp_state; j = joint('\n'.join(lines[i+1:i+5]), s); g = 'd2-4' if diff_of(case_idx) <= 4 else 'd5-6'
            mode = None; exp_state = None
            if j is None or s not in DIST or s == GOALST: continue
            n = s if not any(j) else step(s, j)
            if n is None: continue
            C[g, 'valid'] += 1
            if DIST[n] == DIST[s] - 1: C[g, 'opt'] += 1; continue
            om = opt_moves(s)
            if s in NEED: C[g, 'needs handoff'] += 1
            elif max(sum(x is not None for x in jj) for jj, _ in om if not vacate_fill(s, jj)) > sum(x is not None for x in j): C[g, 'idle robot'] += 1
            else: C[g, 'other'] += 1
    print('==', log.rsplit('/', 1)[-1])
    for g in ('d2-4', 'd5-6'):
        miss = C[g, 'valid'] - C[g, 'opt']
        print(f"  {g}: valid proposals {C[g,'valid']}, optimal {C[g,'opt']} ({C[g,'opt']/max(C[g,'valid'],1):.0%}); non-optimal {miss}: "
              f"needs handoff {C[g,'needs handoff']}, idle robot {C[g,'idle robot']}, other {C[g,'other']}")
