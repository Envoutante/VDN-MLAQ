"""Label-free signal for 'stop expanding here': k = number of earlier LLM expansions at the same state (any case)
since the last expansion there that produced a strictly better move than the anchor. Does room ever exist when k>=2?"""
import os
import sys, re, json
from collections import Counter, defaultdict
sys.argv, logs = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proposal_quality import DIST, nxt, joint, st
for log in logs:
    since = defaultdict(int); C = Counter()
    for line in open(log, errors='ignore'):
        if 'exploration result:' not in line: continue
        ev = json.loads(line.split('exploration result:', 1)[1])
        s = st(ev['context'][1]); anchor = ev['context'][2]
        k = since[s]; b = min(k, 3)
        ds = DIST[s]
        if anchor:
            na = nxt(s, joint(anchor, s)); room = na is not None and DIST[na] != ds - 1
        else:
            room = True  # no known move here yet: expansion is necessary
        C[b, 'n'] += 1; C[b, 'room'] += room
        tok = sum((ev.get('proposal_tokens') or {}).values()); C[b, 'tok'] += tok
        improved = False
        if ev['status'] == 'success':
            nc = nxt(s, joint(ev['candidate'], s))
            if nc is not None:
                if anchor:
                    na = nxt(s, joint(anchor, s)); improved = na is not None and DIST[nc] < DIST[na]
                else: improved = True
        since[s] = 0 if improved else since[s] + 1
    tot = sum(C[b, 'n'] for b in range(4)); ttok = sum(C[b, 'tok'] for b in range(4))
    print(log.rsplit('/', 1)[1])
    for b in range(4):
        print(f"  earlier non-improving expansions here = {b if b < 3 else '3+'}: expansions {C[b,'n']:>4} ({C[b,'n']/tot:.0%}, tokens {C[b,'tok']/ttok:.0%}); "
              f"with room to improve {C[b,'room']:>3} ({C[b,'room']/max(C[b,'n'],1):.0%})")
