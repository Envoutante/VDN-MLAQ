"""Probe A inputs (no LLM calls): first-review critic prompt for 13 cases needing >=2 handoffs, plus a plan request.
Verifies the rebuilt prompt against the critic prompt the run saved for its first review."""
import json, os
from common import (BATCH, PROBE, DIST, GOALST, review_prompt, parse_round_log, check_joint, parse_agent_action,
                    is_handoff, AGENTS)

CASES = [(3, 17), (3, 25), (3, 27)] + [(4, c) for c in (0, 1, 4, 5, 12, 19, 20, 22, 26, 27)]
FINALLY_SOLVED = {(3, 17), (4, 0), (4, 12)}

PLAN_INSTRUCTION = """
Also add a top-level key "plan" to the same JSON object, giving a complete corrected plan for this task:
"plan":{"from_step":k,"joint_actions":[{"Alice":"<action>","Bob":"<action>","Chad":"<action>"}, ...]}
The robots keep the logged actions of completed steps 1 to k-1 and then follow "joint_actions" from the state
just before step k. List every joint action, in order, until all cubes are on their target panels, using as few
total steps as possible. Write each robot's action as PICK <cube> PLACE <panel> or WAIT.
"""

rows = []
for run, case in CASES:
    cdir = f'{BATCH}/run_{run}/case_{case}'
    log = open(f'{cdir}/interact/round_0/log.txt', encoding='utf-8').read()
    # roco_runner.test_one_episode measures log_start after writing the 'Start testing case' line,
    # so the critic's round_log starts at 'Initial state:'
    round_log = log.split('\n', 1)[1] if log.startswith('-------------- Start testing case') else log
    base = review_prompt(round_log)
    # the saved first-review prompt (episode 0) for verification
    saved, qdir = None, None
    for line in open(f'{cdir}/trajectory_feedback.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if r.get('event') == 'review' and str(r.get('episode')) == '0':
            qdir = r.get('query_dir')
            break
    if qdir and os.path.exists(f'{cdir}/{qdir}/main_prompt.txt'):
        saved = open(f'{cdir}/{qdir}/main_prompt.txt', 'rb').read().decode('utf-8')
    res = json.load(open(f'{cdir}/case_result.json'))
    init, steps, fin = parse_round_log(log)
    # sanity: logged transitions under exact rules
    s, legal_log = init, True
    for no, acts, after in steps:
        nxt, why, joint, _ = check_joint(s, {a: parse_agent_action(acts.get(a)) for a in AGENTS})
        if nxt != after:
            legal_log = False
        s = after
    rows.append(dict(run=run, case=case, key=f'r{run}c{case}', init=list(init), optimal=DIST[init],
                     case_optimal_steps=res.get('optimal_steps'), final_end_step=res.get('end_step'),
                     finally_solved=(run, case) in FINALLY_SOLVED,
                     solved_by_result=res.get('end_step') == res.get('optimal_steps'),
                     round0_steps=len(steps), round0_outcome=fin[1] if fin else None,
                     round0_handoffs=sum(1 for i, (no, acts, after) in enumerate(steps)
                                         if is_handoff(steps[i - 1][2] if i else init,
                                                       check_joint(steps[i - 1][2] if i else init,
                                                                   {a: parse_agent_action(acts.get(a)) for a in AGENTS})[2])),
                     log_legal=legal_log, prompt_matches_saved=(saved == base), saved_query_dir=qdir,
                     prompt=base + PLAN_INSTRUCTION))
    print(f"run_{run}/case_{case}: init={init} opt={DIST[init]} (case file {res.get('optimal_steps')}) "
          f"round0 {len(steps)} steps {fin} | final end_step {res.get('end_step')} | "
          f"prompt==saved: {saved == base} ({qdir}) | log legal: {legal_log}")
json.dump(dict(plan_instruction=PLAN_INSTRUCTION, cases=rows), open(f'{PROBE}/a_inputs.json', 'w'), indent=1)
print('prompt chars:', [len(r['prompt']) for r in rows])
