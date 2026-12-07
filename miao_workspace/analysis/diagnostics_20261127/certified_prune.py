"""How many re-expansions happen at states whose optimal remaining distance is already CERTIFIED by memory?
A state is certified once it lies on the executed route of an earlier case that finished at its labelled optimum
(states on an optimal route have d* = opt - k). Uses the VDN-line logs, whose expansion events carry state + anchor."""
import os
import sys, re, glob, json
from collections import Counter
sys.argv, args = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proposal_quality import DIST, nxt, joint, st
from first_try_anatomy import route
D = '/path/to/MARL_RSIHarness_data/data/sort_dialog/'
SIZES = [20, 28, 30, 30, 30, 24]
log, batch = args
# certified states contributed by each case (in run order), from its final executed round if it ended optimal
order = [(d, c) for d, n in enumerate(SIZES, 1) for c in range(n)]
contrib = {}
for d, c in order:
    cdir = f'{D}{batch}/run_{d-1}/case_{c}'
    try: r = json.load(open(f'{cdir}/case_result.json'))
    except Exception: continue
    if r.get('end_step') != r['optimal_steps']: continue
    rounds = sorted(glob.glob(f'{cdir}/interact/round_*/log.txt'), key=lambda p: int(p.split('round_')[1].split('/')[0]))
    seq, acts = route(rounds[-1]); contrib[(d, c)] = set(seq[:-1])
C = Counter(); certified = set(); idx = -1
for line in open(log, errors='ignore'):
    if re.match(r'=+ Case \d+ starts =+', line):
        if idx >= 0: certified |= contrib.get(order[idx], set())
        idx += 1; continue
    if 'exploration result:' not in line: continue
    ev = json.loads(line.split('exploration result:', 1)[1])
    s = st(ev['context'][1]); anchor = ev['context'][2]
    kind = 'anchored' if anchor else 'new-state'
    room = None
    if anchor:
        na = nxt(s, joint(anchor, s)); room = DIST[na] != DIST[s] - 1 if na else None
    cert = s in certified
    C[kind, 'n'] += 1; C[kind, 'cert'] += cert
    if room is not None:
        C[kind, 'room' if room else 'noroom'] += 1
        C[kind, ('room' if room else 'noroom') + '_cert'] += cert
    tok = sum((ev.get('proposal_tokens') or {}).values()); C[kind, 'tok'] += tok; C[kind, 'tok_cert'] += tok if cert else 0
print(log.rsplit('/', 1)[1])
for k in ('anchored', 'new-state'):
    print(f"  {k:<9} expansions {C[k,'n']:>4}; at certified states {C[k,'cert']:>4} ({C[k,'cert']/max(C[k,'n'],1):.0%}), "
          f"tokens there {C[k,'tok_cert']/max(C[k,'tok'],1):.0%}" +
          (f"; no-room {C[k,'noroom']} of which certified {C[k,'noroom_cert']}; room {C[k,'room']} of which certified {C[k,'room_cert']}" if k == 'anchored' else ''))
