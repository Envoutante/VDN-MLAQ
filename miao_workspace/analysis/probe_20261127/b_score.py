"""Score Probe B proposals with exact rules: legal? optimal (DIST drops by 1)? handoff?"""
import glob, json, re
from collections import Counter, defaultdict
from common import (SCR, PROBE, BATCH, AGENTS, DIST, NEED, GOALST, check_joint, is_handoff, fmt_joint, load_jsonl,
                    parse_round_log)

inputs = json.load(open(f'{SCR}/probe_inputs.json'))
lessons = json.load(open(f'{PROBE}/b_lessons.json'))
EXAMPLE_STATES = {tuple(e['state']) for e in lessons['validation']['examples']}

# states the lesson source cases visited or got advice for (run_1 = d2, run_2 = d3)
SOURCE = [(1, 7), (1, 15), (1, 21), (1, 22), (2, 16), (2, 17), (2, 26), (2, 27)]
seen = set()
for run, case in SOURCE:
    cdir = f'{BATCH}/run_{run}/case_{case}'
    for log in glob.glob(f'{cdir}/interact/round_*/log.txt'):
        init, steps, _ = parse_round_log(open(log).read().split('\n', 1)[1])
        seen.add(init)
        seen.update(st for _, _, st in steps if st)


def parse_proposal(text, s):
    blocks = text.split('EXECUTE')
    body = blocks[-1] if len(blocks) > 1 else text
    acts = {a: x.strip() for a, x in re.findall(r'NAME\s+(\w+)\s+ACTION\s+([^\n]*)', body)}
    from common import parse_agent_action
    return check_joint(s, {a: parse_agent_action(acts.get(a, None)) for a in AGENTS}), acts


raw = load_jsonl(f'{PROBE}/b_raw.jsonl')
rows = []
for key, r in sorted(raw.items()):
    m = r['meta']
    s = tuple(m['state'])
    (nxt, why, joint, flags), acts = parse_proposal(r.get('content', ''), s)
    legal = nxt is not None
    rows.append(dict(key=key, cond=m['cond'], group=m['group'], state=s, sample=m['sample'], dist=DIST[s],
                     legal=legal, why=why, flags=flags, joint=fmt_joint(joint) if joint else None,
                     optimal=legal and DIST[nxt] == DIST[s] - 1, handoff=legal and is_handoff(s, joint),
                     example_state=s in EXAMPLE_STATES, seen_in_source=s in seen,
                     prompt_tokens=r.get('prompt_tokens'), completion_tokens=r.get('completion_tokens'),
                     reasoning_tokens=r.get('reasoning_tokens'), content=r.get('content', '')))
json.dump(rows, open(f'{PROBE}/b_scored.json', 'w'), indent=1, default=str)


def summary(sel, label):
    n = len(sel)
    if not n:
        return
    c = Counter()
    for x in sel:
        c['legal'] += x['legal']; c['optimal'] += x['optimal']; c['handoff'] += x['handoff']
        c['illegal'] += not x['legal']; c['legal_nonopt'] += x['legal'] and not x['optimal']
        c['legal_nonopt_nohandoff'] += x['legal'] and not x['optimal'] and not x['handoff']
    print(f"  {label:<44} n={n:>3} | optimal {c['optimal']:>2} ({c['optimal']/n:.0%}) | handoff {c['handoff']:>2} | "
          f"illegal {c['illegal']:>2} | legal non-optimal {c['legal_nonopt']:>2} (of which no handoff {c['legal_nonopt_nohandoff']})")


print(f'states seen in the 8 lesson-source cases: {len(seen)}; example states {sorted(EXAMPLE_STATES)}')
must = [tuple(x['state']) for x in inputs['must_handoff']]
ctrl = [tuple(x['state']) for x in inputs['control']]
print('must-handoff test states that are example states:', [s for s in must if s in EXAMPLE_STATES])
print('must-handoff test states seen in source cases:', [s for s in must if s in seen])
print('control test states seen in source cases:', [s for s in ctrl if s in seen])
for cond in 'AB':
    print(f'Condition {cond}:')
    R = [x for x in rows if x['cond'] == cond]
    summary([x for x in R if x['group'] == 'must_handoff'], 'must-handoff, all 19 states')
    summary([x for x in R if x['group'] == 'must_handoff' and not x['seen_in_source']], 'must-handoff, not seen in source cases')
    summary([x for x in R if x['group'] == 'must_handoff' and not x['example_state']], 'must-handoff, excluding the 2 example states')
    summary([x for x in R if x['group'] == 'must_handoff' and x['dist'] <= 3], 'must-handoff, dist 2-3')
    summary([x for x in R if x['group'] == 'must_handoff' and x['dist'] >= 4], 'must-handoff, dist 4-5')
    summary([x for x in R if x['group'] == 'control'], 'control, all 19 states')
    summary([x for x in R if x['group'] == 'control' and x['sample'] == 1], 'control, sample 1 only')
    summary([x for x in R if x['group'] == 'must_handoff' and x['sample'] == 1], 'must-handoff, sample 1 only')
    print('   illegal reasons:', Counter(x['why'] for x in R if not x['legal']))
    print('   flags:', Counter(f for x in R for f in x['flags']))

# per-state paired view for must-handoff
print('\nPer must-handoff state (optimal count of 2 samples): A vs B')
per = defaultdict(lambda: {'A': [], 'B': []})
for x in rows:
    if x['group'] == 'must_handoff':
        per[x['state']][x['cond']].append(x)
for s in must:
    a, b = per[s]['A'], per[s]['B']
    tag = ('EX ' if s in EXAMPLE_STATES else '   ') + ('seen' if s in seen else '    ')
    print(f"  {s} d={DIST[s]} {tag} | A {sum(x['optimal'] for x in a)}/{len(a)} "
          f"[{'; '.join(x['joint'] or x['why'] for x in a)}] | B {sum(x['optimal'] for x in b)}/{len(b)} "
          f"[{'; '.join(x['joint'] or x['why'] for x in b)}]")
print('\nControl states with any non-optimal answer:')
for s in ctrl:
    xs = [x for x in rows if x['group'] == 'control' and x['state'] == s]
    bad = [x for x in xs if not x['optimal']]
    if bad:
        print(f"  {s} d={DIST[s]}: " + '; '.join(f"{x['cond']}{x['sample']} {x['joint'] or x['why']}"
                                                 f"{' ILLEGAL ' + x['why'] if not x['legal'] else ''}" for x in bad))
tok = Counter()
for x in rows:
    tok[x['cond'] + '_in'] += x['prompt_tokens'] or 0
    tok[x['cond'] + '_out'] += x['completion_tokens'] or 0
    tok[x['cond'] + '_n'] += 1
print('\ntokens:', dict(tok))
