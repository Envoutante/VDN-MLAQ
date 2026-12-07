"""Probe B step 2: single-call proposer, condition A (no lessons) and B (+ distilled lessons), 2 samples per state.
Usage: python b_run.py [A|B|AB] [limit] [--dry]"""
import json, sys
from common import SCR, PROBE, GOALST, TASK_PROMPT, sort_rules_text, state_text, run_jobs

REQUEST = """[Request]
Give the single next joint action that reaches the goal in the fewest total steps.
Reply with only the action, in this format:
EXECUTE
NAME Alice ACTION <action>
NAME Bob ACTION <action>
NAME Chad ACTION <action>
"""


def proposer_prompt(s, lessons_text=None):
    p = (TASK_PROMPT.strip() + '\n\n' + sort_rules_text() + '\n[Current State]\n' + state_text(s)
         + '\n[Target State]\n' + state_text(GOALST) + '\n')
    if lessons_text:
        p += lessons_text + '\n'
    return p + REQUEST


if __name__ == '__main__':
    conds = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    limit = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None
    inputs = json.load(open(f'{SCR}/probe_inputs.json'))
    lessons = open(f'{PROBE}/b_lessons.txt').read() if 'B' in conds else None
    jobs = []
    for sample in (1, 2):
        for group in ('must_handoff', 'control'):
            for item in inputs[group]:
                s = tuple(item['state'])
                for c in conds:
                    key = f"{c}_{group}_{''.join(map(str, s))}_s{sample}"
                    jobs.append(dict(key=key, prompt=proposer_prompt(s, lessons if c == 'B' else None),
                                     meta=dict(cond=c, group=group, state=list(s), sample=sample,
                                               difficulty=item['difficulty'], dist=item['dist'])))
    if limit:
        jobs = jobs[:limit]
    open(f'{PROBE}/b_prompt_example_A.txt', 'w').write(proposer_prompt(tuple(inputs['must_handoff'][0]['state'])))
    if lessons:
        open(f'{PROBE}/b_prompt_example_B.txt', 'w').write(proposer_prompt(tuple(inputs['must_handoff'][0]['state']), lessons))
    print(len(jobs), 'jobs; prompt chars', len(jobs[0]['prompt']))
    if '--dry' not in sys.argv:
        run_jobs(jobs, f'{PROBE}/b_raw.jsonl')
