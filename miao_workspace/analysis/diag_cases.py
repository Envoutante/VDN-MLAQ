"""Per-case diagnosis of a Sort batch: why a case ended non-optimal.

For each finished case: optimal / first / final steps, executions, imagination rounds,
LLM expansions, proposals that only re-found a transition already in permanent memory,
stop reasons, and the shortest route in the permanent graph at case start and case end.
Run with the algorithm dir on sys.path (needs prompting.lang_tree for torch.load).
"""
import collections, glob, json, os, re, sys
import torch

def load_graph(path):
    if not os.path.isfile(path):
        return None
    t = torch.load(path, weights_only=False)
    g = collections.defaultdict(set)
    for n in t.nodes:
        for ch in n.children:
            if ch['action'] in ('action_virtual', 'nothing'):
                continue
            g[n.state].add(ch['child'].state)
    return g

def shortest(g, s, target):
    if g is None:
        return None
    if s == target:
        return 0
    seen, frontier, d = {s}, [s], 0
    while frontier:
        d += 1; nxt = []
        for u in frontier:
            for v in g.get(u, ()):
                if v == target:
                    return d
                if v not in seen:
                    seen.add(v); nxt.append(v)
        frontier = nxt
    return None

def norm(s):
    s = '\n'.join(l.rstrip() for l in s.strip('\n').split('\n'))
    return s + '\n'

def task_states(case_dir):
    txt = open(os.path.join(case_dir, 'Task.txt')).read()
    o = txt.split('Original state:\n', 1)[1].split('Target state:\n', 1)
    init = o[0]; target = o[1].split('Initial Information:', 1)[0]
    return norm(init), norm(target)

def count(pattern, files):
    return sum(open(f, errors='ignore').read().count(pattern) for f in files)

def diag(batch, runs=range(6)):
    rows = []
    for run in runs:
        cases = sorted(glob.glob(f'{batch}/run_{run}/case_*'), key=lambda p: int(p.rsplit('_', 1)[1]))
        for k, cdir in enumerate(cases):
            rf = os.path.join(cdir, 'case_result.json')
            if not os.path.isfile(rf):
                continue
            r = json.load(open(rf))
            if r.get('finished') is not True:
                continue
            cid = int(cdir.rsplit('_', 1)[1]); opt = r['optimal_steps']
            sim = glob.glob(f'{cdir}/simulate/round_*/log.txt')
            init, target = task_states(cdir)
            prev = os.path.join(batch, f'run_{run}', f'case_{cid-1}', 'lang_tree.pth') if cid > 0 else os.path.join(batch, f'run_{run-1}', 'lang_tree.pth')
            rows.append(dict(
                opt=opt, case=cid, first=r.get('success_end_step'), final=r.get('end_step'),
                executions=len(glob.glob(f'{cdir}/interact/round_*')), rounds=len(sim),
                llm=count('Use LLM', sim), mem=count('Use memory', sim), refound=count('Transition exists', sim),
                exhausted=count('LLM 想象力耗尽', sim), too_large=count('too large', sim),
                failed=count('Imagination fails', sim),
                graph_start=shortest(load_graph(prev), init, target),
                graph_end=shortest(load_graph(os.path.join(cdir, 'lang_tree.pth')), init, target)))
    return rows

if __name__ == '__main__':
    batch = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
    rows = diag(batch)
    if out:
        json.dump(rows, open(out, 'w'), indent=1)
    bad = [r for r in rows if r['final'] != r['opt']]
    print(f'{len(rows)} finished cases, {len(bad)} final non-optimal')
    hdr = ['opt', 'case', 'first', 'final', 'executions', 'rounds', 'llm', 'mem', 'refound', 'too_large', 'graph_start', 'graph_end']
    print(' '.join(f'{h:>10}' for h in hdr))
    for r in bad:
        print(' '.join(f'{str(r[h]):>10}' for h in hdr))
    agg = collections.Counter()
    for r in rows:
        key = 'bad' if r['final'] != r['opt'] else 'good'
        agg[key, 'n'] += 1; agg[key, 'llm'] += r['llm']; agg[key, 'refound'] += r['refound']; agg[key, 'too_large'] += r['too_large'] > 0
        agg[key, 'end_eq_final'] += r['graph_end'] == r['final']
    for key in ('good', 'bad'):
        n = agg[key, 'n'] or 1
        print(f'{key}: n={agg[key,"n"]}, LLM expansions {agg[key,"llm"]} (re-found known transition {agg[key,"refound"]}, {agg[key,"refound"]/max(1,agg[key,"llm"]):.0%}), '
              f'cases ended by temp-tree cap {agg[key,"too_large"]}, final steps == shortest in end graph {agg[key,"end_eq_final"]}')
