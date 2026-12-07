"""Probe B step 1: distill <=3 general rules + 2 concrete examples from verified handoff advice (1 LLM call).
Usage: python b_distill.py [--dry]"""
import json, re, sys
from collections import OrderedDict
from common import (SCR, PROBE, AGENTS, CUBES, DIST, llm_call, extract_json, parse_agent_action, check_joint,
                    is_handoff, fmt_joint)

SOURCE_CASES = ['d2/7', 'd2/15', 'd2/21', 'd2/22', 'd3/16', 'd3/17', 'd3/26', 'd3/27']   # run_1 7,15,21,22; run_2 16,17,26,27
inputs = json.load(open(f'{SCR}/probe_inputs.json'))
advice = [x for x in inputs['raw_lessons'] if x['case'] in SOURCE_CASES]
groups = OrderedDict((c, [x for x in advice if x['case'] == c]) for c in SOURCE_CASES)

lines = []
for i, (case, items) in enumerate(groups.items(), 1):
    lines.append(f'Task {i}:')
    for x in items:
        lines.append(f"- {x['agent']}, action {x['action']}. Condition: {x['condition']} Advice: {x['advice']}")
ADVICE_TEXT = '\n'.join(lines)

PROMPT = f"""Robots sort cubes on a table. 7 panels form a line, panel1 to panel7.
Alice can pick and place on panels 1-3, Bob on 3-5, Chad on 5-7.
The goal is blue_square on panel2, pink_polygon on panel4, yellow_trapezoid on panel6.
Each robot can move one cube or wait per step, and all robots act at the same time.
Joint moves must pick different cubes and use different destinations. A panel holds at most one cube.
A destination can be freed by a pick in the same step.

Below is advice a reviewer wrote after reading executed episodes of earlier tasks. In each of these tasks the
robots later reached the goal in the fewest possible steps by using a same-step handoff: one robot places a cube
onto a panel that another robot empties in that same step.

[Advice from earlier tasks]
{ADVICE_TEXT}

[Request]
1. Distill at most 3 general coordination rules that would help a planner choose the next joint action in new
tasks with different cube positions. The rules must not mention any specific cube name or panel number.
2. Keep 2 concrete examples taken from the advice above. Each example gives the full state (the panel of every
cube) and the joint action of all three robots at that state.

Return only JSON in this format:
{{"rules":["..."],"examples":[{{"state":{{"blue_square":"panel<n>","pink_polygon":"panel<n>","yellow_trapezoid":"panel<n>"}},"joint_action":{{"Alice":"PICK <cube> PLACE <panel> or WAIT","Bob":"...","Chad":"..."}},"note":"one sentence on why this joint action helps"}}]}}
"""

SPECIFIC = re.compile(r'(blue|pink|yellow|square|polygon|trapezoid|panel\s*\d|panels?\s+\d|\b[1-7]\b)', re.I)


def render(lessons):
    out = ['[Lessons from previous tasks]', 'Rules:']
    out += [f'{i}. {r}' for i, r in enumerate(lessons['rules'], 1)]
    out.append('Examples:')
    for i, ex in enumerate(lessons['examples'], 1):
        st = ', '.join(f"{c} on {ex['state'][c]}" for c in CUBES)
        ja = '; '.join(f"{a}: {ex['joint_action'][a]}" for a in AGENTS)
        out.append(f'{i}. State: {st}. Joint action: {ja}.' + (f" {ex['note']}" if ex.get('note') else ''))
    return '\n'.join(out) + '\n'


def validate(lessons):
    report = dict(n_rules=len(lessons['rules']),
                  rules_with_specifics=[r for r in lessons['rules'] if SPECIFIC.search(r)], examples=[])
    for ex in lessons['examples']:
        s = tuple(int(re.search(r'\d+', str(ex['state'][c])).group()) for c in CUBES)
        nxt, why, joint, flags = check_joint(s, {a: parse_agent_action(ex['joint_action'].get(a)) for a in AGENTS})
        report['examples'].append(dict(state=s, joint=fmt_joint(joint) if joint else None, legal=nxt is not None,
                                       why=why, handoff=bool(nxt) and is_handoff(s, joint),
                                       optimal=bool(nxt) and DIST.get(nxt, 99) == DIST.get(s, 99) - 1,
                                       dist=DIST.get(s)))
    return report


if __name__ == '__main__':
    open(f'{PROBE}/b_distill_prompt.txt', 'w').write(PROMPT)
    print(f'{len(advice)} advice items from {len(groups)} cases; prompt {len(PROMPT)} chars')
    if '--dry' in sys.argv:
        sys.exit()
    rec = llm_call(PROMPT, 'distill')
    with open(f'{PROBE}/b_distill_raw.jsonl', 'a') as f:
        f.write(json.dumps(dict(rec, key='distill'), ensure_ascii=False) + '\n')
    data, strict = extract_json(rec['content'])
    print('attempts', rec['attempts'], 'errors', rec['errors'], 'tokens', rec.get('prompt_tokens'), rec.get('completion_tokens'))
    if not data:
        print('UNPARSEABLE:', rec['content'][:500])
        sys.exit(1)
    lessons = dict(rules=data['rules'][:3], examples=data['examples'][:2])
    rep = validate(lessons)
    text = render(lessons)
    json.dump(dict(lessons=lessons, validation=rep, strict_json=strict), open(f'{PROBE}/b_lessons.json', 'w'), indent=1, default=str)
    open(f'{PROBE}/b_lessons.txt', 'w').write(text)
    print(text)
    print(json.dumps(rep, indent=1, default=str))
