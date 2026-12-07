"""Seed value certificates into a memory snapshot for warm-start runs of the *_cert algorithms.

A full run certifies states online (case solved at its labelled optimum -> the memory's shortest route from the case
start has that length, so every state on it has a known optimal remaining distance). A warm start begins from a
snapshot of another batch, so the certificates that batch would have accumulated are rebuilt here from its solved
cases, using the snapshot's own memory. The source snapshot is never modified.

Usage (env python):
  python seed_certificates.py --alg <algorithms/<name>> --snapshot <batch>/run_<k>/lang_tree.pth \
      --batch <batch dir> --max_opt <largest difficulty to include> --out <new .pth>
"""
import argparse
import glob
import json
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--alg', required=True)
ap.add_argument('--snapshot', required=True)
ap.add_argument('--batch', required=True)
ap.add_argument('--max_opt', type=int, required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()

alg = os.path.abspath(args.alg)
for p in (os.path.dirname(os.path.dirname(alg)), os.path.join(alg, 'environments'), alg):
    sys.path.insert(0, p)
import torch  # noqa: E402
from prompting.lang_tree import preprocess_state  # noqa: E402
from prompting.certified import memory_route  # noqa: E402

if os.path.abspath(args.out) == os.path.abspath(args.snapshot):
    sys.exit('refusing to overwrite the source snapshot')
tree = torch.load(args.snapshot, weights_only=False)   # unpickled directly: LangTree(load=True) would re-save the source
tree.certified = dict(getattr(tree, 'certified', None) or {})


def task_states(path):
    txt = open(path).read()
    start = txt.split('Original state:\n', 1)[1].split('\nTarget state:', 1)[0]
    target = txt.split('Target state:\n', 1)[1].split('\nInitial Information:', 1)[0]
    return preprocess_state(start), preprocess_state(target)


solved, certified_cases, mismatches = 0, 0, []
values_for = None
for p in sorted(glob.glob(os.path.join(args.batch, 'run_*', 'case_*', 'case_result.json'))):
    r = json.load(open(p))
    opt = r.get('optimal_steps')
    if r.get('finished') is not True or opt is None or opt > args.max_opt or r.get('end_step') != opt:
        continue
    solved += 1
    start, target = task_states(os.path.join(os.path.dirname(p), 'Task.txt'))
    if tree.get_node(start) is None or tree.get_node(target) is None:
        mismatches.append((p, 'state not in memory'))
        continue
    if values_for != target:
        tree.compute_values(target_state=target, loop=40)
        values_for = target
    route = memory_route(tree, start, target)
    if route is None or len(route) != opt:
        mismatches.append((p, None if route is None else len(route)))
        continue
    certified_cases += 1
    for k, (s, _, _) in enumerate(route):
        if tree.certified.get(s, 10 ** 9) > opt - k:
            tree.certified[s] = opt - k

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save(tree, args.out)
print(json.dumps(dict(snapshot=args.snapshot, batch=args.batch, max_opt=args.max_opt, solved_cases=solved,
                      certified_cases=certified_cases, certified_states=len(tree.certified),
                      mismatches=mismatches[:5], out=args.out), indent=1))
