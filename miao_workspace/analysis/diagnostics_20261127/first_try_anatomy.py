"""Anatomy of first-execution mistakes. For each case whose FIRST executed route is longer than optimal, find the first
executed step that is not an optimal move (exact BFS) and classify the state there:
  must-handoff  = every optimal move at that state is a same-step handoff
  idle-robot    = an optimal non-handoff move exists that keeps more robots busy than the executed move
  detour        = otherwise (a non-optimal move although an optimal move with no more robots exists)"""
import os
import sys, re, glob, json
from collections import Counter
sys.argv, specs = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vf_transfer import DIST, NEED, opt_moves, joint
from sort_bfs import step, vacate_fill, CUBES
D = '/path/to/MARL_RSIHarness_data/data/sort_dialog/'
def route(path):
    txt = open(path, errors='ignore').read()
    blocks = re.findall(r'\[Cube States\]\n((?:[a-z_]+ is on panel\d\n){3})', txt)
    sts = []
    for b in blocks:
        f = dict(re.findall(r'(\w+) is on panel(\d)', b)); sts.append(tuple(int(f[c]) for c in CUBES))
    acts = re.findall(r'------ Step \d+ ------\n(?:[^\n]*\n)*?Action: *\n((?:NAME \w+ ACTION [^\n]+\n)+)', txt)
    seq = [sts[0]] + sts[2:]          # initial, (target), after step 0, after step 1, ...
    return seq, acts
for spec in specs:
    label, b = spec.split('=')
    C = Counter(); ex = []
    for p in sorted(glob.glob(f'{D}{b}/run_*/case_*/case_result.json')):
        r = json.load(open(p)); opt = r['optimal_steps']
        if r.get('success_end_step') in (None, opt): continue
        cdir = p.rsplit('/', 1)[0]; c = int(cdir.rsplit('_', 1)[1])
        logs = sorted(glob.glob(f'{cdir}/interact/round_0/log.txt'))
        if not logs: C['no_log'] += 1; continue
        seq, acts = route(logs[0])
        kind = 'unparsed'
        for i, a in enumerate(acts):
            if i >= len(seq): break
            s = seq[i]; j = joint(a, s)
            if j is None or s not in DIST: break
            n = s if not any(j) else step(s, j)
            if n is None: kind = 'invalid?'; break
            if DIST[n] == DIST[s] - 1: continue
            om = opt_moves(s)
            if s in NEED: kind = 'must-handoff'
            else:
                busy = max(sum(x is not None for x in jj) for jj, _ in om if not vacate_fill(s, jj))
                kind = 'idle-robot' if busy > sum(x is not None for x in j) else 'detour'
            break
        C[opt, kind] += 1; C['all', kind] += 1; C['all', 'n'] += 1
    print(f'== {label}: first-try non-optimal cases {C["all","n"]}')
    for k in ('must-handoff', 'idle-robot', 'detour', 'invalid?', 'unparsed'):
        if C['all', k]: print(f'   {k:<13} {C["all",k]:>3}   by difficulty: ' + ' '.join(f'd{d}:{C[d,k]}' for d in range(2, 7) if C[d, k]))
