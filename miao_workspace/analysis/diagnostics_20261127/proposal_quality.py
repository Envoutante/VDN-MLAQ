"""Ground-truth quality of every LLM expansion in a VDN-line run log (v4/v7 'exploration result' events).
For each event: is the proposed joint action valid under Sort rules, is it an optimal move (BFS distance drops by 1),
and - for anchored contexts - is the anchor already optimal, and is the candidate strictly better than the anchor."""
import os
import sys, re, json, itertools
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sort_bfs import step, neighbors, CUBES, REACH, GOAL
AG = list(REACH); GOALST = tuple(GOAL[c] for c in CUBES)
# exact distance-to-goal for all states (reverse BFS over the forward graph)
states = [s for s in itertools.permutations(range(1, 8), 3)]
rev = defaultdict(set)
for s in states:
    for _, n in neighbors(s): rev[n].add(s)
DIST = {GOALST: 0}; fr = [GOALST]
while fr:
    nf = []
    for n in fr:
        for s in rev[n]:
            if s not in DIST: DIST[s] = DIST[n] + 1; nf.append(s)
    fr = nf
def st(txt):
    f = dict(re.findall(r'(\w+) is on panel(\d+)', txt or ''))
    return tuple(int(f[c]) for c in CUBES) if all(c in f for c in CUBES) else None
def joint(txt, s):
    out = {}
    for a, x in re.findall(r'NAME (\w+) ACTION ([^\n]*)', txt or ''):
        m = re.match(r'PICK (\w+) PLACE panel(\d+)', x.strip())
        if m:
            c, p = m.group(1), int(m.group(2))
            out[a] = None if s and dict(zip(CUBES, s)).get(c) == p else (c, p)
        else: out[a] = None
    return tuple(out.get(a) for a in AG) if len(out) == 3 else None
def nxt(s, j):
    if s is None or j is None: return None
    if not any(j): return s  # all WAIT
    return step(s, j)
SIZES = [20, 28, 30, 30, 30, 24]
def diff_of(case_idx):
    acc = 0
    for d, n in enumerate(SIZES, 1):
        acc += n
        if case_idx < acc: return d
for log in sys.argv[1:]:
    C = Counter(); case_idx = -1; execs = 0
    for line in open(log, errors='ignore'):
        if re.match(r'=+ Case \d+ starts =+', line): case_idx += 1; execs = 0; continue
        if 'Start testing case' in line: execs += 1; continue
        if 'exploration result:' not in line: continue
        ev = json.loads(line.split('exploration result:', 1)[1])
        d = diff_of(case_idx); grp = 'd2-4' if d <= 4 else 'd5-6'
        if d == 1: grp = 'd1'
        mode = ev['mode']
        ctx = ev['context']; s = st(ctx[1]); anchor = ctx[2]
        if mode.startswith('joint'): kind = mode
        else:
            ja = joint(anchor, s); i = AG.index(ev['agent'])
            kind = 'single_idle' if ja and ja[i] is None else 'single_active'
        k = (grp, kind)
        C[k, 'n'] += 1
        tok = ev.get('proposal_tokens') or {}
        C[k, 'in_tok'] += tok.get('input_token', 0); C[k, 'out_tok'] += tok.get('output_token', 0)
        if ev['status'] != 'success': C[k, 'failed'] += 1; continue
        jc = joint(ev['candidate'], s); nc = nxt(s, jc)
        if nc is None: C[k, 'invalid_by_rules'] += 1; continue
        dc = DIST.get(nc); ds = DIST.get(s)
        C[k, 'valid'] += 1
        C[k, 'opt_move'] += (dc == ds - 1)
        if anchor:
            na = nxt(s, joint(anchor, s)); da = DIST.get(na) if na else None
            if da is not None:
                anchor_opt = (da == ds - 1)
                C[k, 'anchor_opt'] += anchor_opt
                if not anchor_opt:
                    C[k, 'room'] += 1; C[k, 'room_cand_opt'] += (dc == ds - 1); C[k, 'room_cand_better'] += (dc < da)
    print('==', log.rsplit('/', 1)[-1])
    print(f"  {'group':<6} {'kind':<16} {'n':>4} {'fail':>5} {'valid':>5} {'optMove':>8} {'anchOpt':>8} {'room':>5} {'room->opt':>10} {'room->better':>12} {'tok/req(in+out)':>16}")
    for k in sorted({k[0] for k in C}):
        n = C[k, 'n']; v = C[k, 'valid']
        print(f"  {k[0]:<6} {k[1]:<16} {n:>4} {C[k,'failed']:>5} {v:>5} {C[k,'opt_move']:>4} ({C[k,'opt_move']/max(v,1):>3.0%})"
              f" {C[k,'anchor_opt']:>8} {C[k,'room']:>5} {C[k,'room_cand_opt']:>4} ({C[k,'room_cand_opt']/max(C[k,'room'],1):>3.0%})"
              f" {C[k,'room_cand_better']:>6} ({C[k,'room_cand_better']/max(C[k,'room'],1):>3.0%}) {(C[k,'in_tok']+C[k,'out_tok'])/max(n,1):>12.0f}")
