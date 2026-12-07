"""Offline check: how much of value-certified exploration survives without the optimal-step label?

Label-free admissible lower bound for Sort: each cube needs hops(c) single-robot moves along the reach zones
(Alice 1-3, Bob 3-5, Chad 5-7); cubes move at most once per step and robots move at most one cube per step, so
d*(s) >= h(s) = max(max_c hops_c, ceil(sum_c hops_c / 3)). Lower bounds propagate forward along real transitions:
L(s_k) = max(h(s_k), L(s_{k-1}) - 1). A state on an executed route with r steps left is certified when r == L(s_k).
Compares with the label rule (route length == labelled optimum) on the executed trajectories of the given batches.
"""
import glob, itertools, json, math, sys
sys.path.insert(0, '/path/to/MARL_RSIHarness_data/analysis/diagnostics_20261127')
from sort_bfs import REACH, CUBES, GOAL, bfs
DATA = '/path/to/MARL_RSIHarness_data/data/sort_dialog'
GOALST = tuple(GOAL[c] for c in CUBES)
zones = list(REACH.values())
def hops(p, t):
    dist, fr = {p: 0}, [p]
    while fr:
        nf = []
        for x in fr:
            for z in zones:
                if x in z:
                    for y in z:
                        if y not in dist: dist[y] = dist[x] + 1; nf.append(y)
        fr = nf
    return dist[t]
def h(s):
    hs = [hops(p, GOAL[c]) for c, p in zip(CUBES, s)]
    return max(max(hs), math.ceil(sum(hs) / 3))
states = [s for s in itertools.permutations(range(1, 8), 3)]
dstar = {}
for s in states:
    dist, _ = bfs(s); dstar[s] = dist.get(GOALST)
assert all(h(s) <= dstar[s] for s in states), 'bound not admissible'
tight = sum(h(s) == dstar[s] for s in states)
print(f'all {len(states)} states: h admissible everywhere; tight (h == d*) at {tight} ({tight/len(states):.0%})')
by_d = {}
for s in states: by_d.setdefault(dstar[s], []).append(h(s) == dstar[s])
print('tight share by d*:', {d: f'{sum(v)}/{len(v)}' for d, v in sorted(by_d.items())})
def parse(txt):
    import re
    f = dict(re.findall(r'(\w+) is on panel(\d+)', txt)); return tuple(int(f[c]) for c in CUBES)
def executed(case):
    rounds = sorted(glob.glob(f'{case}/interact/round_*/log.txt'), key=lambda x: int(x.split('round_')[1].split('/')[0]))
    text = open(rounds[-1], errors='ignore').read()
    out = [parse(text.split('Initial state:')[1].split('Target state:')[0])]
    for block in text.split('------ Step ')[1:]:
        out.append(parse(block.partition('State:')[2]))
        if out[-1] == GOALST: break
    return out
for b in sys.argv[1:]:
    lab, free, starts_tight, n = set(), set(), 0, 0
    for p in glob.glob(f'{DATA}/{b}/run_*/case_*/case_result.json'):
        r = json.load(open(p)); route = executed(p.rsplit('/', 1)[0]); n += 1
        if route[-1] != GOALST: continue
        L_len = len(route) - 1
        starts_tight += h(route[0]) == r['optimal_steps']
        if L_len == r['optimal_steps']:
            lab.update((s, L_len - k) for k, s in enumerate(route[:-1]))
        lb = -1
        for k, s in enumerate(route[:-1]):
            lb = max(h(s), lb - 1)
            if L_len - k == lb: free.add((s, L_len - k))
    wrong = sum(dstar[s] != d for s, d in free)
    print(f'{b}: label rule certifies {len(lab)} states; label-free rule {len(free)} (wrong {wrong}); '
          f'both {len(lab & free)}; case starts with h == opt: {starts_tight}/{n}')
