"""Score Probe A plans with exact rules: replay logged steps 1..k-1, then the plan; legality, goal, length, handoffs.
Also checks whether the 'updates' part would still pass review()'s parse/validate for a first review."""
import json
from collections import Counter
from common import (PROBE, AGENTS, DIST, GOALST, parse_round_log, parse_agent_action, check_joint, is_handoff,
                    fmt_joint, load_jsonl, extract_json, BATCH)

cases = {r['key']: r for r in json.load(open(f'{PROBE}/a_inputs.json'))['cases']}
raw = load_jsonl(f'{PROBE}/a_raw.jsonl')


def updates_valid(data, n_steps):
    try:
        ups = data['updates']
        agents = [u.get('agent') for u in ups if isinstance(u, dict)]
        if len(ups) != 3 or len(agents) != 3 or any(agents.count(a) != 1 for a in AGENTS):
            return 'not exactly one update per robot'
        for u in ups:
            if type(u.get('step')) is not int or not 1 <= u['step'] <= n_steps:
                return 'step not a completed step'
            if type(u.get('evidence_step')) is not int or not 1 <= u['evidence_step'] <= n_steps:
                return 'evidence_step not a completed step'
            if u.get('decision') != 'add':
                return 'decision not add'
            for f in ('reason', 'condition', 'advice'):
                v = u.get(f)
                if not isinstance(v, str) or not v.strip() or len(v) > 600:
                    return f'{f} missing/too long'
        return 'ok'
    except Exception as e:      # noqa: BLE001
        return f'malformed: {type(e).__name__}'


def score_plan(case, data):
    log = open(f"{BATCH}/run_{case['run']}/case_{case['case']}/interact/round_0/log.txt").read().split('\n', 1)[1]
    init, steps, _ = parse_round_log(log)
    out = dict(k=None, legal=False, goal=False, total=None, plan_len=None, handoffs=0, why='', optimal=False,
               plan_opt_from_k=False, prefix_allows_opt=None, joints=[])
    plan = data.get('plan') if isinstance(data, dict) else None
    if not isinstance(plan, dict) or not isinstance(plan.get('joint_actions'), list):
        out['why'] = 'no plan'
        return out
    k = plan.get('from_step')
    if isinstance(k, str) and k.strip().isdigit():
        k = int(k)
    if type(k) is not int or not 1 <= k <= len(steps) + 1:
        out['why'] = f'bad from_step {k!r}'
        return out
    out['k'] = k
    s = init if k == 1 else steps[k - 2][2]
    out['start_state'] = s
    out['prefix_allows_opt'] = (k - 1) + DIST[s] == DIST[init]
    first_goal = 0 if s == GOALST else None
    for i, ja in enumerate(plan['joint_actions'], 1):
        if not isinstance(ja, dict):
            out['why'] = f'plan step {i}: not an object'
            return out
        nxt, why, joint, flags = check_joint(s, {a: parse_agent_action(ja.get(a)) for a in AGENTS})
        if nxt is None and why == 'all robots WAIT' and first_goal is not None:
            out['joints'].append('(all WAIT after goal, ignored)')
            continue
        if nxt is None:
            out['why'] = f'plan step {i} (exec step {k + i - 1}): {why}'
            out['joints'].append(f'ILLEGAL[{fmt_joint(joint) if joint else ja}]')
            return out
        out['handoffs'] += is_handoff(s, joint)
        out['joints'].append(fmt_joint(joint) + (' [VF]' if is_handoff(s, joint) else ''))
        s = nxt
        if s == GOALST and first_goal is None:
            first_goal = i
    out['legal'] = True
    out['plan_len'] = len(plan['joint_actions'])
    out['goal'] = s == GOALST
    if first_goal is not None and first_goal < out['plan_len']:
        out['why'] = f'goal reached at plan step {first_goal}, {out["plan_len"] - first_goal} extra step(s)'
    if out['goal']:
        L = first_goal
        out['total'] = (k - 1) + L
        out['optimal'] = out['total'] == DIST[init]
        out['plan_opt_from_k'] = L == DIST[out['start_state']]
    else:
        out['why'] = out['why'] or f'ends at {s}, not the goal'
    return out


rows = []
for key in sorted(raw):
    r = raw[key]
    case = cases[key.rsplit('_s', 1)[0]]
    data, strict = extract_json(r.get('content', ''))
    log = open(f"{BATCH}/run_{case['run']}/case_{case['case']}/interact/round_0/log.txt").read()
    n_steps = len(parse_round_log(log.split('\n', 1)[1])[1])
    sc = score_plan(case, data) if data else dict(why='unparseable JSON', legal=False, goal=False, optimal=False,
                                                    k=None, total=None, handoffs=0, joints=[], plan_opt_from_k=False,
                                                    prefix_allows_opt=None)
    rows.append(dict(key=key, sample=r['meta']['sample'], case=case['key'], opt=case['optimal'],
                     finally_solved=case['finally_solved'], strict_json=strict,
                     updates=updates_valid(data, n_steps) if data else 'unparseable',
                     prompt_tokens=r.get('prompt_tokens'), completion_tokens=r.get('completion_tokens'),
                     reasoning_tokens=r.get('reasoning_tokens'), **sc))
json.dump(rows, open(f'{PROBE}/a_scored.json', 'w'), indent=1, default=str)

print(f"{'case':<9}{'opt':>4}{'v4':>4} | {'sample':<8}{'k':>3} {'legal':>5} {'goal':>4} {'total':>5} {'VF':>3}  verdict / note")
for c in cases.values():
    for x in sorted((x for x in rows if x['case'] == c['key']), key=lambda x: x['sample']):
        verdict = 'OPTIMAL' if x['optimal'] else ('legal, longer' if x['goal'] else ('illegal' if not x['legal'] else 'no goal'))
        print(f"{c['key']:<9}{c['optimal']:>4}{'Y' if c['finally_solved'] else 'n':>4} | s{x['sample']:<7}{str(x['k']):>3} "
              f"{str(x['legal']):>5} {str(x['goal']):>4} {str(x['total']):>5} {x['handoffs']:>3}  {verdict}"
              f"{' | ' + x['why'] if x['why'] else ''}{' | prefix forbids opt' if x.get('prefix_allows_opt') is False else ''}"
              f" | updates {x['updates']}")
        print(' ' * 18 + ' -> '.join(x['joints']))

failed = [c for c in cases.values() if not c['finally_solved']]
any_opt = [c['key'] for c in failed if any(x['optimal'] for x in rows if x['case'] == c['key'])]
s1_opt = [c['key'] for c in failed if any(x['optimal'] for x in rows if x['case'] == c['key'] and x['sample'] == 1)]
s2_opt = [c['key'] for c in failed if any(x['optimal'] for x in rows if x['case'] == c['key'] and x['sample'] == 2)]
solved = [c for c in cases.values() if c['finally_solved']]
print(f"\n10 failed cases: >=1 optimal legal plan in {len(any_opt)} {any_opt}; sample 1 optimal in {len(s1_opt)} {s1_opt}; "
      f"sample 2 optimal in {len(s2_opt)}")
print(f"3 solved cases: >=1 optimal in {sum(any(x['optimal'] for x in rows if x['case'] == c['key']) for c in solved)}; "
      f"sample 1 optimal in {sum(any(x['optimal'] for x in rows if x['case'] == c['key'] and x['sample'] == 1) for c in solved)}")
print('all 26 samples: optimal', sum(x['optimal'] for x in rows), '| legal+goal', sum(x['goal'] for x in rows),
      '| illegal', sum(not x['legal'] for x in rows), '| strict JSON', sum(x['strict_json'] for x in rows),
      '| updates valid', sum(x['updates'] == 'ok' for x in rows), '| k values', Counter(x['k'] for x in rows))
print('handoffs per optimal plan:', Counter(x['handoffs'] for x in rows if x['optimal']),
      '| per legal non-optimal goal plan:', Counter(x['handoffs'] for x in rows if x['goal'] and not x['optimal']))
print('plan optimal from its own start state (ignoring prefix):', sum(x['plan_opt_from_k'] for x in rows))
print('tokens in/out:', sum(x['prompt_tokens'] or 0 for x in rows), sum(x['completion_tokens'] or 0 for x in rows),
      'reasoning', sum(x['reasoning_tokens'] or 0 for x in rows))
