"""Build inputs for the step-0 probe (no API calls): states from the LangMARL v4 full run where the ordinary dialog
proposal was made, split into must-handoff states (every optimal move is a same-step handoff) and control states
(an optimal non-handoff move exists); plus verified handoff advice from difficulties 2-3 as raw lesson material."""
import os
import sys, re, json, glob, random
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vf_transfer import DIST, NEED, CAN, joint, diff_of, GOALST
from sort_bfs import CUBES
LOG = '/path/to/MARL_RSIHarness_data/logs/full_mlaq_langmarl_v4_20261126_0858.log'
lines = open(LOG, errors='ignore').read().splitlines()
need, ctrl = {}, {}; idx = -1; cur = None; mode = None; exp_state = None
for i, line in enumerate(lines):
    if re.match(r'=+ Case \d+ starts =+', line): idx += 1; continue
    if line.startswith('[Cube States]'):
        f = dict(re.findall(r'(\w+) is on panel(\d+)', '\n'.join(lines[i+1:i+4])))
        if all(c in f for c in CUBES): cur = tuple(int(f[c]) for c in CUBES)
        continue
    if line.startswith('v3 advice-directed expansion'): mode = 'advice'; continue
    if line.startswith('----- Use LLM'): exp_state = cur; mode = mode if mode == 'advice' else 'dialog'; continue
    if line.startswith('----- Use memory'): mode = None; exp_state = None; continue
    if line.startswith('Imagination step') and exp_state is not None and mode == 'dialog':
        s = exp_state; d = diff_of(idx)
        if s in DIST and s != GOALST and d >= 2:
            (need if s in NEED else ctrl if s not in CAN else {}).setdefault(s, d)
        mode = None; exp_state = None
random.seed(0)
ctrl_sample = dict(random.sample(sorted(ctrl.items()), min(len(need), len(ctrl))))
D = '/path/to/MARL_RSIHarness_data/data/sort_dialog/mlaq_langmarl_v4/20261126_0858_gpt61sol_full'
lessons = []
for run in (1, 2):
    for p in sorted(glob.glob(f'{D}/run_{run}/case_*/trajectory_feedback.jsonl')):
        for l in open(p):
            r = json.loads(l)
            if r.get('event') != 'review': continue
            try: ups = json.loads(r['response'])['updates']
            except Exception: continue
            for u in ups:
                txt = (u.get('condition', '') + ' ' + u.get('advice', '')).lower()
                if (u.get('action') or 'WAIT').strip() != 'WAIT' and ('free' in txt or 'same step' in txt or 'clears' in txt):
                    lessons.append(dict(case=f"d{run+1}/{p.split('case_')[1].split('/')[0]}", agent=u['agent'], action=u['action'],
                                        condition=u.get('condition'), advice=u.get('advice')))
out = dict(must_handoff=[dict(state=s, difficulty=d, dist=DIST[s]) for s, d in need.items()],
           control=[dict(state=s, difficulty=d, dist=DIST[s]) for s, d in ctrl_sample.items()], raw_lessons=lessons)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe_inputs.json'), 'w'), indent=1)
print(f"distinct must-handoff states {len(need)}, control states {len(ctrl_sample)} (of {len(ctrl)}), raw handoff lessons from d2-d3: {len(lessons)} "
      f"from {len({x['case'] for x in lessons})} cases")
