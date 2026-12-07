"""Independent check of full Sort runs: replay each case's last executed trajectory with the exact simulator, and check
every certificate in the final memory tree against exact BFS distances.

For each case: the actions logged in the last interact round are applied with sort_bfs.step (reach, one robot per cube,
one cube per panel, same-step handoff allowed). The check passes when every logged state matches the replay and the
replay reaches the goal in exactly end_step steps.

Usage: python3 verify_full_20261128.py <alg/batch> [...]
"""
import glob
import json
import re
import sys

D = '/path/to/MARL_RSIHarness_data'
DATA = f'{D}/data/sort_dialog'
sys.path.insert(0, f'{D}/analysis/diagnostics_20261127')
from sort_bfs import REACH, CUBES, GOAL, step, bfs  # noqa: E402

GOALST = tuple(GOAL[c] for c in CUBES)


def parse_state(txt):
    found = dict(re.findall(r'(\w+) is on panel(\d+)', txt))
    return tuple(int(found[c]) for c in CUBES) if all(c in found for c in CUBES) else None


def replay(log):
    text = open(log, errors='ignore').read()
    start = parse_state(text.split('Initial state:')[1].split('Target state:')[0])
    s, n, problems = start, 0, []
    for block in text.split('------ Step ')[1:]:
        n += 1
        act, _, rest = block.partition('State:')
        joint = []
        for agent in REACH:
            m = re.search(rf'NAME {agent} ACTION (WAIT|PICK (\w+) PLACE panel(\d+))', act)
            if not m or m.group(1) == 'WAIT':
                joint.append(None)
                continue
            cube, q = m.group(2), int(m.group(3))
            if s[CUBES.index(cube)] not in REACH[agent] or q not in REACH[agent]:
                problems.append(f'step {n}: {agent} out of reach')
            joint.append((cube, q))
        nxt = step(s, joint)
        if nxt is None:
            problems.append(f'step {n}: illegal joint action')
            break
        logged = parse_state(rest)
        if logged != nxt:
            problems.append(f'step {n}: logged state {logged} != replay {nxt}')
        s = nxt
        if s == GOALST:
            break
    return start, n, s == GOALST, problems


DIST = {}
for batch in sys.argv[1:]:
    bad, checked, opt_ok = [], 0, 0
    for p in sorted(glob.glob(f'{DATA}/{batch}/run_*/case_*/case_result.json')):
        r = json.load(open(p))
        case = p.rsplit('/', 1)[0]
        rounds = sorted(glob.glob(f'{case}/interact/round_*/log.txt'), key=lambda x: int(x.split('round_')[1].split('/')[0]))
        start, n, reached, problems = replay(rounds[-1])
        checked += 1
        if start not in DIST:
            dist, _ = bfs(start)
            DIST[start] = dist[GOALST]
        ok = reached and n == r['end_step'] and not problems and r.get('episode_outcome') == 'goal_reached'
        opt_ok += ok and n == DIST[start] == r['optimal_steps']
        if not ok:
            bad.append((case.split(batch + '/')[1], n, r['end_step'], reached, problems[:2]))
    print(f'{batch}: {checked} cases replayed, {checked - len(bad)} consistent, '
          f'{opt_ok} reach the goal in the exact optimum (BFS) | problems {bad[:5]}')
    trees = glob.glob(f'{DATA}/{batch}/lang_tree.pth')
    if trees:
        alg = '/path/to/MARL_RSIHarness/VDN-MLAQ/algorithms/mlaq_langmarl_v5_cert'
        for path in (alg + '/environments', alg):  # classes needed to unpickle the tree
            sys.path.insert(0, path)
        import torch
        tree = torch.load(trees[0], weights_only=False)
        cert = getattr(tree, 'certified', {}) or {}
        wrong = []
        for s_txt, d in cert.items():
            x = parse_state(s_txt)
            if x not in DIST:
                dist, _ = bfs(x)
                DIST[x] = dist[GOALST]
            if DIST[x] != d:
                wrong.append((x, d, DIST[x]))
        if cert:
            print(f'  certificates in final tree: {len(cert)}, wrong {len(wrong)} {wrong[:3]}')
