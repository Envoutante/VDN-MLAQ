import os
import sys, re, glob, json
from collections import Counter
seeds = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vf_transfer import DIST, CUBES
A = '/path/to/MARL_RSIHarness/VDN-MLAQ/algorithms/mlaq_cert'
for p in (A + '/environments', A): sys.path.insert(0, p)
import torch
def st(txt):
    f = dict(re.findall(r'(\w+) is on panel(\d+)', txt)); return tuple(int(f[c]) for c in CUBES) if all(c in f for c in CUBES) else None
for path in seeds:
    t = torch.load(path, weights_only=False)
    ok = bad = 0; hist = Counter(); badl = []
    for s, d in t.certified.items():
        x = st(s); hist[d] += 1
        if x is not None and DIST.get(x) == d: ok += 1
        else: bad += 1; badl.append((x, d, DIST.get(x)))
    print(path.rsplit('/', 1)[1], f'certified {len(t.certified)}: correct {ok}, wrong {bad}', dict(sorted(hist.items())), badl[:3])
