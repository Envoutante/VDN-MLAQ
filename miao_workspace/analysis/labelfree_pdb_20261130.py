"""Offline check of a stronger label-free admissible bound for Sort: pairwise pattern databases.

Dropping one cube only relaxes the problem (fewer occupied panels, fewer robot conflicts), so the exact 2-cube distance
d2(pair) is a lower bound on d*. h_pdb(s) = max over the 3 cube pairs of d2, also maxed with the 1-cube distances.
Prints tightness over all states and the label-free certification count on executed trajectories (same rule as
labelfree_bound_20261130.py).
"""
import glob, itertools, json, re, sys
sys.path.insert(0, '/path/to/MARL_RSIHarness_data/analysis/diagnostics_20261127')
from sort_bfs import REACH, CUBES, GOAL, bfs
DATA = '/path/to/MARL_RSIHarness_data/data/sort_dialog'
GOALST = tuple(GOAL[c] for c in CUBES)

def sub_neighbors(cubes, st):
    opts = []
    for agent, zone in REACH.items():
        acts = [None] + [(i, q) for i, p in enumerate(st) if p in zone for q in zone if q != p]
        opts.append(acts)
    for joint in itertools.product(*opts):
        moves = [a for a in joint if a]
        if not moves: continue
        picked = [i for i, _ in moves]; targets = [q for _, q in moves]
        if len(set(picked)) < len(picked) or len(set(targets)) < len(targets): continue
        vacated = {st[i] for i in picked}
        if any(q in st and q not in vacated for _, q in moves): continue
        nxt = list(st)
        for i, q in moves: nxt[i] = q
        if len(set(nxt)) < len(nxt): continue
        yield tuple(nxt)

def table(cubes):
    goal = tuple(GOAL[c] for c in cubes)
    out = {}
    for st in itertools.permutations(range(1, 8), len(cubes)):
        dist, fr = {st: 0}, [st]
        while fr and goal not in dist:
            nf = []
            for x in fr:
                for n in sub_neighbors(cubes, x):
                    if n not in dist: dist[n] = dist[x] + 1; nf.append(n)
            fr = nf
        out[st] = dist[goal]
    return out

subs = [c for k in (1, 2) for c in itertools.combinations(range(3), k)]
T = {c: table([CUBES[i] for i in c]) for c in subs}
def h(s): return max(T[c][tuple(s[i] for i in c)] for c in subs)
states = list(itertools.permutations(range(1, 8), 3))
dstar = {s: bfs(s)[0][GOALST] for s in states}
assert all(h(s) <= dstar[s] for s in states)
tight = sum(h(s) == dstar[s] for s in states)
print(f'pairwise PDB: tight at {tight}/{len(states)} states ({tight/len(states):.0%})')
by_d = {}
for s in states: by_d.setdefault(dstar[s], []).append(h(s) == dstar[s])
print('tight share by d*:', {d: f'{sum(v)}/{len(v)}' for d, v in sorted(by_d.items())})
def parse(txt):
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
    lab, free, n, st_t = set(), set(), 0, 0
    for p in glob.glob(f'{DATA}/{b}/run_*/case_*/case_result.json'):
        r = json.load(open(p)); route = executed(p.rsplit('/', 1)[0]); n += 1
        st_t += h(route[0]) == r['optimal_steps']
        if route[-1] != GOALST: continue
        L = len(route) - 1
        if L == r['optimal_steps']: lab.update((s, L - k) for k, s in enumerate(route[:-1]))
        lb = -1
        for k, s in enumerate(route[:-1]):
            lb = max(h(s), lb - 1)
            if L - k == lb: free.add((s, L - k))
    print(f'{b}: label rule {len(lab)}; PDB label-free rule {len(free)} (wrong {sum(dstar[s] != d for s, d in free)}); '
          f'overlap {len(lab & free)}; starts with h == opt {st_t}/{n}')
