"""Score the C1/C2/C3 ablation exactly like Probe B condition A; print a comparison with condition A."""
import json, re
from collections import Counter
from common import PROBE, AGENTS, DIST, check_joint, parse_agent_action, is_handoff, fmt_joint, load_jsonl


def parse_proposal(text, s):
    blocks = text.split('EXECUTE')
    body = blocks[-1] if len(blocks) > 1 else text
    acts = {a: x.strip() for a, x in re.findall(r'NAME\s+(\w+)\s+ACTION\s+([^\n]*)', body)}
    return check_joint(s, {a: parse_agent_action(acts.get(a)) for a in AGENTS})


def category(x):
    if x['optimal']:
        return 'optimal'
    if not x['legal']:
        return 'illegal: ' + x['why']
    return 'legal, handoff but not optimal' if x['handoff'] else 'legal, no handoff (wait/park instead of the vacated panel)'


def score(path):
    rows = []
    for key, r in sorted(load_jsonl(path).items()):
        s = tuple(r['meta']['state'])
        nxt, why, joint, flags = parse_proposal(r.get('content', ''), s)
        x = dict(key=key, cond=r['meta']['cond'], state=s, sample=r['meta']['sample'], dist=DIST[s], legal=nxt is not None,
                 why=why, flags=flags, joint=fmt_joint(joint) if joint else None,
                 optimal=nxt is not None and DIST[nxt] == DIST[s] - 1, handoff=nxt is not None and is_handoff(s, joint),
                 prompt_tokens=r.get('prompt_tokens'), completion_tokens=r.get('completion_tokens'),
                 reasoning_tokens=r.get('reasoning_tokens'), attempts=r.get('attempts'), errors=r.get('errors'))
        x['category'] = category(x)
        rows.append(x)
    return rows


A = [dict(x, state=tuple(x['state'])) for x in json.load(open(f'{PROBE}/b_scored.json'))
     if x['cond'] == 'A' and x['group'] == 'must_handoff']
for x in A:
    x['category'] = category(x)
conds = {'A': A}
for c in ('c1', 'c2', 'c3'):
    rows = score(f'{PROBE}/{c}_raw.jsonl')
    json.dump(rows, open(f'{PROBE}/{c}_scored.json', 'w'), indent=1, default=str)
    conds[c.upper()] = rows

print(f"{'cond':<5}{'n':>4} {'optimal':>9} {'handoff':>9} {'illegal':>8}  most common failure")
for c, rows in conds.items():
    n = len(rows)
    fails = Counter(x['category'] for x in rows if not x['optimal'])
    top = fails.most_common(1)[0] if fails else ('-', 0)
    print(f"{c:<5}{n:>4} {sum(x['optimal'] for x in rows):>4}/{n:<4} {sum(x['handoff'] for x in rows):>4}/{n:<4} "
          f"{sum(not x['legal'] for x in rows):>7}  {top[0]} ({top[1]}); all failures: {dict(fails)}")
    if c in ('A', 'C3'):
        s1 = [x for x in rows if x['sample'] == 1]
        print(f"      sample 1 only: optimal {sum(x['optimal'] for x in s1)}/{len(s1)}, handoff {sum(x['handoff'] for x in s1)}/{len(s1)}")
    for d in ((2, 3), (4, 5)):
        sub = [x for x in rows if x['dist'] in d]
        print(f"      dist {d[0]}-{d[1]}: optimal {sum(x['optimal'] for x in sub)}/{len(sub)}")

print('\nPer state, optimal count (A | C1 | C2 | C3):')
states = sorted({x['state'] for x in A}, key=lambda s: (DIST[s], s))
for s in states:
    cells = []
    for c, rows in conds.items():
        xs = [x for x in rows if x['state'] == s]
        cells.append(f"{c} {sum(x['optimal'] for x in xs)}/{len(xs)}")
    bad = [f"{c}{x['sample']}: {x['joint'] or x['why']}" for c, rows in conds.items() if c != 'A'
           for x in rows if x['state'] == s and not x['optimal']]
    print(f"  {s} d={DIST[s]} | " + ' | '.join(cells) + (f"   non-optimal: {'; '.join(bad)}" if bad else ''))

for c, rows in conds.items():
    if c == 'A':
        continue
    print(f"{c}: tokens in {sum(x['prompt_tokens'] or 0 for x in rows)} out {sum(x['completion_tokens'] or 0 for x in rows)} "
          f"(reasoning {sum(x['reasoning_tokens'] or 0 for x in rows)}), attempts {sum(x['attempts'] or 0 for x in rows)}, "
          f"errors {sum(bool(x['errors']) for x in rows)}")
