"""Ablation of the single-call proposer at the 19 must-handoff states (scored like Probe B condition A).
C1 = condition A with the rules block replaced by the complete envs/task_sort.py SORTING_ACTION_SPACE, i.e. A's
     lines 57-82 plus the omitted step-by-step template (lines 83-130: [Occupied Panels] / [Available Targets] /
     "Repeat [Available Targets] by removing the panels in [Occupied Panels]", [Detailed Constraints for Action]);
     still one call, still asks for the fewest total steps; the model must write out steps a-c with the
     blanks filled (a first pilot without this line answered with the action only), then the action.
C2 = condition A with the request phrased like the dialog's own task wording (no fewest-steps objective).
C3 = condition A without the one [Occupied Panels] exception line (the run's dialog prompt has no such exception).
Own ledger, hard cap 100 attempts. Usage: python c_run.py C1,C2,C3 [limit] [--dry]"""
import json, sys
import common
from common import SCR, PROBE, GOALST, TASK_PROMPT, SORTING_ACTION_SPACE, sort_rules_text, state_text, run_jobs

common.LEDGER = PROBE + '/c_call_ledger.jsonl'
common.MAX_ATTEMPTS = 100
common.STREAM_GUARD = 300

FORMAT = """EXECUTE
NAME Alice ACTION <action>
NAME Bob ACTION <action>
NAME Chad ACTION <action>
"""
REQ_A = ('[Request]\nGive the single next joint action that reaches the goal in the fewest total steps.\n'
         'Reply with only the action, in this format:\n' + FORMAT)
REQ_C1 = ('[Request]\nGive the single next joint action that reaches the goal in the fewest total steps.\n'
          'Write out the step-by-step instructions above ([a. Recall], [b. Action Plan], [c. Pre Action Conclude]) '
          'with every blank filled, then end your reply with the action, in this format:\n' + FORMAT)
REQ_C2 = ('[Request]\nAt the current round, plan **exactly** one ACTION per robot to collaboratively place the cubes '
          'on their target panels.\nReply with only the action, in this format:\n' + FORMAT)
OCC_LINE = next(l for l in sort_rules_text().split('\n') if '[Occupied Panels]' in l)


def prompt(cond, s):
    rules = sort_rules_text()
    request = REQ_A
    if cond == 'C1':
        rules = SORTING_ACTION_SPACE
    elif cond == 'C2':
        request = REQ_C2
    elif cond == 'C3':
        rules = rules.replace(OCC_LINE + '\n', '')
        assert '[Occupied Panels]' not in rules
    if cond == 'C1':
        request = REQ_C1
    return (TASK_PROMPT.strip() + '\n\n' + rules + '\n[Current State]\n' + state_text(s)
            + '\n[Target State]\n' + state_text(GOALST) + '\n' + request)


if __name__ == '__main__':
    conds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['C1', 'C2', 'C3']
    limit = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None
    samples = {'C1': (1, 2), 'C2': (1, 2), 'C3': (1,)}
    states = [tuple(x['state']) for x in json.load(open(f'{SCR}/probe_inputs.json'))['must_handoff']]
    # sanity: A's prompt is reproduced exactly by this builder's base path
    from b_run import proposer_prompt
    assert proposer_prompt(states[0]) == (TASK_PROMPT.strip() + '\n\n' + sort_rules_text() + '\n[Current State]\n'
                                          + state_text(states[0]) + '\n[Target State]\n' + state_text(GOALST) + '\n' + REQ_A)
    for c in conds:
        open(f'{PROBE}/{c.lower()}_prompt_example.txt', 'w').write(prompt(c, states[0]))
        jobs = [dict(key=f"{c}_{''.join(map(str, s))}_s{k}", prompt=prompt(c, s),
                     meta=dict(cond=c, group='must_handoff', state=list(s), sample=k))
                for k in samples[c] for s in states]
        if limit:
            jobs = jobs[:limit]
        print(c, len(jobs), 'jobs; prompt chars', len(jobs[0]['prompt']))
        if '--dry' not in sys.argv:
            run_jobs(jobs, f'{PROBE}/{c.lower()}_raw.jsonl')
