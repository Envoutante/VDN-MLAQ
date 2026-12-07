"""For every Sort case: optimal steps with all moves vs. without 'vacate-and-fill' moves (placing onto a panel that another
robot empties in the same step). Cross-tab with batch results."""
import glob, json, sys
sys.path.insert(0, sys.argv[1]); from sort_bfs import neighbors, vacate_fill, CUBES, GOAL
GOALST = tuple(GOAL[c] for c in CUBES)
def dist(start, allow_vf):
    d = {start: 0}; fr = [start]
    while fr:
        nf = []
        for s in fr:
            for j, n in neighbors(s):
                if not allow_vf and vacate_fill(s, j): continue
                if n not in d: d[n] = d[s] + 1; nf.append(n)
        fr = nf
        if GOALST in d: return d[GOALST]
    return d.get(GOALST)
D = '/path/to/MARL_RSIHarness/VDN-MLAQ/data/sort_dialog'
def task_start(path):
    txt = open(path).read().split('Original state:')[1].split('Target state:')[0]
    pos = {}
    for c in CUBES:
        pos[c] = int(txt.split(c + ' is on panel')[1][0])
    return tuple(pos[c] for c in CUBES)
batches = dict(x.split('=') for x in sys.argv[2:])
rows = {}
for label, b in batches.items():
    for cdir in glob.glob(f'{D}/{b}/run_*/case_*'):
        rf = f'{cdir}/case_result.json'
        try: r = json.load(open(rf))
        except Exception: continue
        if r.get('finished') is not True: continue
        opt = r['optimal_steps']; c = int(cdir.rsplit('_', 1)[1]); start = task_start(f'{cdir}/Task.txt')
        key = (opt, c)
        if key not in rows:
            da, dn = dist(start, True), dist(start, False)
            rows[key] = dict(start=start, d_all=da, d_novf=dn, label_ok=(da == opt))
        rows[key][label] = (r.get('success_end_step') == opt, r.get('end_step') == opt)
bad_label = [k for k, v in rows.items() if not v['label_ok']]
print('cases', len(rows), '| optimal label == BFS optimum:', len(rows) - len(bad_label), '| mismatches:', bad_label[:10])
for label in batches:
    print(f'\n== {label}')
    print('  difficulty | needs VF: n, first-opt, final-opt | no VF needed: n, first-opt, final-opt')
    for opt in range(1, 7):
        ks = [k for k in rows if k[0] == opt and label in rows[k]]
        if not ks: continue
        vf = [k for k in ks if rows[k]['d_novf'] is None or rows[k]['d_novf'] > rows[k]['d_all']]
        nv = [k for k in ks if k not in vf]
        f = lambda kk, i: sum(rows[k][label][i] for k in kk)
        print(f'  d{opt}: {len(vf):>3} {f(vf,0):>4} {f(vf,1):>4}   | {len(nv):>3} {f(nv,0):>4} {f(nv,1):>4}   '
              f'(VF-required cases: {sorted(k[1] for k in vf)})')
