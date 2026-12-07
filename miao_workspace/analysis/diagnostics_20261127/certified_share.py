"""For the baseline and LangMARL v4 full runs: share of LLM expansion blocks ('----- Use LLM' up to the next
'Imagination step'/round end) that happen at states already certified optimal by earlier solved cases, and the LLM calls
spent there; plus how many cases hit the 40-node temporary-tree cap."""
import os
import sys, re, glob, json
from collections import Counter
sys.argv, specs = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from first_try_anatomy import route
from sort_bfs import CUBES
D = '/path/to/MARL_RSIHarness_data/data/sort_dialog/'
SIZES = [20, 28, 30, 30, 30, 24]
order = [(d, c) for d, n in enumerate(SIZES, 1) for c in range(n)]
for spec in specs:
    label, log, batch = spec.split('=')
    contrib, final_opt = {}, {}
    for d, c in order:
        cdir = f'{D}{batch}/run_{d-1}/case_{c}'
        r = json.load(open(f'{cdir}/case_result.json')); final_opt[(d, c)] = r['end_step'] == r['optimal_steps']
        if not final_opt[(d, c)]: continue
        rounds = sorted(glob.glob(f'{cdir}/interact/round_*/log.txt'), key=lambda p: int(p.split('round_')[1].split('/')[0]))
        seq, _ = route(rounds[-1]); contrib[(d, c)] = set(seq[:-1])
    lines = open(f'/path/to/MARL_RSIHarness_data/logs/{log}', errors='ignore').read().splitlines()
    C = Counter(); certified = set(); idx = -1; cur = None; blk = None; capped = set()
    def close():
        global blk
        if blk is not None:
            C['blocks'] += 1; C['calls'] += blk['calls']
            if blk['cert']: C['blocks_cert'] += 1; C['calls_cert'] += blk['calls']
        blk = None
    for i, line in enumerate(lines):
        if re.match(r'=+ Case \d+ starts =+', line):
            close()
            if idx >= 0: certified |= contrib.get(order[idx], set())
            idx += 1; continue
        if line.startswith('[Cube States]'):
            f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
            if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
            continue
        if 'temporary language tree is too large' in line: capped.add(order[idx])
        if line.startswith('----- Use LLM'):
            close(); blk = dict(calls=0, cert=cur in certified); continue
        if blk is None: continue
        if line.startswith('Time elapsed:'): blk['calls'] += 1
        elif line.startswith('Imagination step') or line.startswith('-------------- End') or line.startswith('-------------- Start'): close()
    close()
    nonopt_capped = sum(1 for k in capped if not final_opt[k])
    print(f"{label}: LLM expansions {C['blocks']}, at certified states {C['blocks_cert']} ({C['blocks_cert']/C['blocks']:.0%}); "
          f"LLM calls inside expansions {C['calls']}, at certified states {C['calls_cert']} ({C['calls_cert']/max(C['calls'],1):.0%}); "
          f"cases that hit the 40-node cap {len(capped)}, of which finally non-optimal {nonopt_capped} (of {sum(not v for v in final_opt.values())} non-optimal)")
