"""Probe A: first-review critic prompt + plan request, 2 samples per case. Usage: python a_run.py [limit] [--dry]"""
import json, sys
from common import PROBE, run_jobs

rows = json.load(open(f'{PROBE}/a_inputs.json'))['cases']
jobs = [dict(key=f"{r['key']}_s{sample}", prompt=r['prompt'], meta=dict(run=r['run'], case=r['case'], sample=sample))
        for sample in (1, 2) for r in rows]
limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
if limit:
    jobs = jobs[:limit]
open(f'{PROBE}/a_prompt_example.txt', 'w').write(rows[0]['prompt'])
print(len(jobs), 'jobs')
if '--dry' not in sys.argv:
    run_jobs(jobs, f'{PROBE}/a_raw.jsonl')
