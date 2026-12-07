"""Compare warm-start batches on Sort difficulties 4-6, case by case.

Usage: python compare_warmstart.py <config.json>
config: {"data": <data/sort_dialog dir>, "reference": "<label>",
         "batches": {"<label>": {"4": "<alg/batch>", "6": "<alg/batch>", "log4": "<log>", "log6": "<log>"}}}
All batches of one difficulty start from the same baseline memory snapshot, so cases are paired.
"""
import glob
import json
import os
import sys
from math import comb

NCASES = {4: 30, 5: 30, 6: 24}


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(data, batch, opt):
    out = {}
    for p in glob.glob(f'{data}/{batch}/run_{opt - 1}/case_*/case_result.json'):
        r = json.load(open(p))
        if r.get('finished') is True:
            out[int(p.split('case_')[1].split('/')[0])] = r
    return out


def llm_calls(log):
    if not log or not os.path.isfile(log):
        return None, None
    n, secs = 0, 0.0
    for line in open(log, errors='ignore'):
        if line.startswith('Time elapsed:'):
            n += 1
            secs += float(line.split()[2])
    return n, secs


def main(cfg):
    data, ref = cfg['data'], cfg['reference']
    for opt in (4, 5, 6):
        if not any(str(opt) in b for b in cfg['batches'].values()):
            continue
        print(f'\n===== difficulty {opt} ({NCASES[opt]} cases) =====')
        res = {label: load(data, b[str(opt)], opt) for label, b in cfg['batches'].items() if str(opt) in b}
        base = res[ref]
        print(f"{'batch':<22}{'done':>6}{'first':>7}{'final':>7}{'steps':>7}  paired final vs ref (new:ref, p)   paired first   LLM calls")
        for label, r in res.items():
            common = sorted(set(r) & set(base))
            first = sum(r[c]['success_end_step'] == opt for c in r)
            final = sum(r[c]['end_step'] == opt for c in r)
            steps = sum(r[c]['end_step'] for c in r)
            w = [c for c in common if r[c]['end_step'] == opt and base[c]['end_step'] != opt]
            l = [c for c in common if base[c]['end_step'] == opt and r[c]['end_step'] != opt]
            w1 = sum(r[c]['success_end_step'] == opt and base[c]['success_end_step'] != opt for c in common)
            l1 = sum(base[c]['success_end_step'] == opt and r[c]['success_end_step'] != opt for c in common)
            calls, secs = llm_calls(cfg['batches'][label].get(f'log{opt}'))
            calls_txt = '' if calls is None else f'{calls} ({secs / 3600:.1f} h API)'
            print(f'{label:<22}{len(r):>6}{first:>7}{final:>7}{steps:>7}  {len(w)}:{len(l)} p={sign_p(len(w), len(l)):.2f} '
                  f'win{w} loss{l}   {w1}:{l1}   {calls_txt}')
        # mechanism counters
        for label, r in res.items():
            rej = sum(x.get('known_action_rejections', 0) or 0 for x in r.values())
            ft, tf = {}, {}
            for x in r.values():
                for k, v in (x.get('fixed_teammate') or {}).items():
                    ft[k] = ft.get(k, 0) + v
                for k, v in (x.get('trajectory_feedback') or {}).items():
                    if isinstance(v, (int, float)) and k not in ('active', 'active_unused'):
                        tf[k] = tf.get(k, 0) + v
            extra = []
            if rej:
                extra.append(f'known_rejections={rej}')
            if ft:
                extra.append('fixed_teammate=' + json.dumps(ft))
            if tf:
                keys = ('reviews', 'invalid_reviews', 'evaluation_retries', 'prompt_uses', 'directed_expansions',
                        'advised_tried', 'advised_new_edges', 'advised_known', 'advised_rejected',
                        'proposals', 'new_edges', 'executed_edges')
                extra.append('feedback=' + json.dumps({k: tf[k] for k in keys if k in tf}))
            if extra:
                print(f'   {label}: ' + '; '.join(extra))


if __name__ == '__main__':
    main(json.load(open(sys.argv[1])))
