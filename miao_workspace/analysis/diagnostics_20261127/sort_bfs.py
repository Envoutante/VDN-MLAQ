"""Exact BFS for RoCo Sort under the prompt's rules; lists optimal plans and tags 'simultaneous vacate-and-fill' steps."""
import itertools, json, re, sys
REACH = {'Alice': (1, 2, 3), 'Bob': (3, 4, 5), 'Chad': (5, 6, 7)}
GOAL = {'blue_square': 2, 'pink_polygon': 4, 'yellow_trapezoid': 6}
CUBES = tuple(GOAL)
def actions(agent, st):
    yield None
    for c, p in zip(CUBES, st):
        if p in REACH[agent]:
            for q in REACH[agent]:
                if q != p: yield (c, q)
def step(st, joint):
    pos = dict(zip(CUBES, st)); picked = [a[0] for a in joint if a]; targets = [a[1] for a in joint if a]
    if len(set(picked)) < len(picked) or len(set(targets)) < len(targets): return None
    vacated = {pos[c] for c in picked}
    for c, q in (a for a in joint if a):
        if q in pos.values() and q not in vacated: return None
    for c, q in (a for a in joint if a): pos[c] = q
    if len(set(pos.values())) < 3: return None
    return tuple(pos[c] for c in CUBES)
def neighbors(st):
    for joint in itertools.product(*(list(actions(a, st)) for a in REACH)):
        if not any(joint): continue
        nxt = step(st, joint)
        if nxt: yield joint, nxt
def bfs(start):
    goal = tuple(GOAL[c] for c in CUBES); dist = {start: 0}; frontier = [start]
    while frontier and goal not in dist:
        nf = []
        for s in frontier:
            for _, n in neighbors(s):
                if n not in dist: dist[n] = dist[s] + 1; nf.append(n)
        frontier = nf
    return dist, goal
def optimal_plans(start, limit=50):
    dist, goal = bfs(start); D = dist[goal]
    back = {}  # reverse BFS distances to goal
    rd = {goal: 0}; frontier = [goal]
    allstates = list(dist)
    # compute distance-to-goal by forward search from each state (small space: brute force)
    def plans(s, k):
        if k == 0: return [[]] if s == goal else []
        out = []
        for j, n in neighbors(s):
            if dist.get(n, 99) == dist[s] + 1:
                for rest in plans(n, k - 1):
                    out.append([(s, j)] + rest)
                    if len(out) >= limit: return out
        return out
    return D, plans(start, D)
def fmt(joint):
    return ', '.join(f"{a}:{'WAIT' if x is None else x[0].split('_')[0]+'->'+str(x[1])}" for a, x in zip(REACH, joint))
def vacate_fill(st, joint):
    pos = dict(zip(CUBES, st)); src = {pos[a[0]] for a in joint if a}; return any(a and a[1] in src for a in joint)
if __name__ == '__main__':
    for arg in sys.argv[1:]:
        label, s = arg.split('=')
        start = tuple(int(x) for x in s.split(','))
        D, ps = optimal_plans(start)
        vf = sum(any(vacate_fill(st, j) for st, j in p) for p in ps)
        par3 = sum(any(sum(x is not None for x in j) == 3 for st, j in p) for p in ps)
        print(f'{label}: start(blue,pink,yellow)={start} optimal={D} plans={len(ps)}{"+" if len(ps)>=50 else ""} '
              f'with vacate-and-fill step={vf} with 3-robot step={par3}')
        for p in ps[:3]:
            print('    ' + ' | '.join(fmt(j) + (' [VF]' if vacate_fill(st, j) else '') for st, j in p))
