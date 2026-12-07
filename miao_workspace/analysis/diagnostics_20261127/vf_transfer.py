"""Does handoff (VF) knowledge transfer across cases? For every LLM expansion in a run log, take the state and the proposed
joint action; at states where the best move needs a same-step handoff (every optimal move is VF) or where some optimal move
is VF, count how often the proposer itself proposed a VF move. Split dialog proposals from LangMARL advice; by difficulty."""
import os
import sys, re, itertools
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sort_bfs import neighbors, vacate_fill, step, CUBES, REACH, GOAL
AG = list(REACH); GOALST = tuple(GOAL[c] for c in CUBES)
states = list(itertools.permutations(range(1, 8), 3)); rev = defaultdict(set)
for s in states:
    for _, n in neighbors(s): rev[n].add(s)
DIST = {GOALST: 0}; fr = [GOALST]
while fr:
    nf = []
    for n in fr:
        for s in rev[n]:
            if s not in DIST: DIST[s] = DIST[n] + 1; nf.append(s)
    fr = nf
def opt_moves(s): return [(j, n) for j, n in neighbors(s) if DIST[n] == DIST[s] - 1]
NEED, CAN = set(), set()
for s in states:
    if s == GOALST or s not in DIST: continue
    om = opt_moves(s); vf = [vacate_fill(s, j) for j, _ in om]
    if om and all(vf): NEED.add(s)
    if any(vf): CAN.add(s)
def joint(txt, s):
    out = {}
    for a, x in re.findall(r'NAME (\w+) ACTION ([^\n]*)', txt):
        m = re.match(r'PICK (\w+) PLACE panel(\d+)', x.strip())
        out[a] = None if not m or dict(zip(CUBES, s)).get(m.group(1)) == int(m.group(2)) else (m.group(1), int(m.group(2)))
    return tuple(out.get(a) for a in AG) if len(out) == 3 else None
SIZES = [20, 28, 30, 30, 30, 24]
def diff_of(i):
    acc = 0
    for d, n in enumerate(SIZES, 1):
        acc += n
        if i < acc: return d
for log in sys.argv[1:]:
    lines = open(log, errors='ignore').read().splitlines()
    C = Counter(); case_idx = -1; cur = None; mode = None; exp_state = None
    for i, line in enumerate(lines):
        if re.match(r'=+ Case \d+ starts =+', line): case_idx += 1; continue
        if line.startswith('[Cube States]'):
            f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
            if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
            continue
        if line.startswith('v3 advice-directed expansion'): mode = 'advice'; continue
        if line.startswith('----- Use LLM'):
            exp_state = cur; mode = mode if mode == 'advice' else 'dialog'; continue
        if line.startswith('----- Use memory') or line.startswith('---------- Time step'):
            if line.startswith('----- Use memory'): mode = None; exp_state = None
            continue
        if line.startswith('Imagination step') and exp_state is not None and mode:
            act = '\n'.join(lines[i+1:i+5]); s = exp_state; j = joint(act, s)
            d = diff_of(case_idx); g = f'd{d}'
            if j is not None and s in DIST and s != GOALST:
                C[mode, g, 'n'] += 1
                isvf = vacate_fill(s, j) and step(s, j) is not None
                C[mode, g, 'vf'] += isvf
                if s in NEED: C[mode, g, 'need'] += 1; C[mode, g, 'need_vf'] += isvf
            mode = None; exp_state = None
    print('==', log.rsplit('/', 1)[-1])
    for m in ('dialog', 'advice'):
        row = []
        for d in range(1, 7):
            g = f'd{d}'
            if C[m, g, 'n']: row.append(f"{g}: VF {C[m,g,'vf']}/{C[m,g,'n']}, at must-handoff states {C[m,g,'need_vf']}/{C[m,g,'need']}")
        if row: print(f'  {m:<7}', ' | '.join(row))
