"""Ground-truth quality of LangMARL v4 advice-directed expansions: is the state's anchor already optimal (no room),
is the advised joint action an optimal move, is it a same-step vacate-and-fill (VF) move."""
import os
import sys, re, ast
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proposal_quality import DIST, nxt, CUBES, AG
from sort_bfs import vacate_fill
def parse_ind(x, s):
    m = re.match(r'PICK (\w+) PLACE panel(\d+)', (x or '').strip())
    if not m: return None
    c, p = m.group(1), int(m.group(2))
    return None if dict(zip(CUBES, s)).get(c) == p else (c, p)
SIZES = [20, 28, 30, 30, 30, 24]
def diff_of(i):
    acc = 0
    for d, n in enumerate(SIZES, 1):
        acc += n
        if i < acc: return d
log = sys.argv[1]
C = Counter(); case_idx = -1; cur = None; buf = []; pend = None
lines = open(log, errors='ignore').read().splitlines()
for i, line in enumerate(lines):
    if re.match(r'=+ Case \d+ starts =+', line): case_idx += 1; continue
    if line.startswith('[Cube States]'):
        f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
        if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
        continue
    if line.startswith('v4 advised joint action:'):
        m = re.match(r'v4 advised joint action: advised=(\{.*?\}); anchor=(\{.*?\})', line)
        if not m or cur is None: C['unparsed'] += 1; continue
        adv, anc = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))
        s = cur; d = diff_of(case_idx); g = 'd2-4' if d <= 4 else 'd5-6'
        ja = tuple(parse_ind(anc.get(a), s) for a in AG)
        jv = tuple(parse_ind(adv.get(a, anc.get(a)), s) for a in AG)
        na, nv = nxt(s, ja), nxt(s, jv)
        C[g, 'n'] += 1
        if na is None: C[g, 'anchor_invalid?'] += 1; continue
        ds, da = DIST[s], DIST[na]
        room = da != ds - 1
        C[g, 'room'] += room
        if nv is None: C[g, 'advice_invalid'] += 1; continue
        dv = DIST[nv]
        C[g, 'adv_opt'] += (dv == ds - 1); C[g, 'room_adv_opt'] += room and (dv == ds - 1)
        C[g, 'adv_vf'] += vacate_fill(s, jv); C[g, 'room_adv_vf_opt'] += room and vacate_fill(s, jv) and dv == ds - 1
print(dict(C))
for g in ('d2-4', 'd5-6'):
    n = C[g, 'n']; r = C[g, 'room']
    print(f"{g}: advised expansions {n}; anchor already optimal {n - r - C[g,'anchor_invalid?']} | room {r} ({r/max(n,1):.0%}); "
          f"advice optimal when room {C[g,'room_adv_opt']}/{r} ({C[g,'room_adv_opt']/max(r,1):.0%}); of which VF {C[g,'room_adv_vf_opt']}; advice invalid {C[g,'advice_invalid']}")
