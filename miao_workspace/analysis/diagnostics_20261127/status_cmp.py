import glob, json, sys
D='/path/to/MARL_RSIHarness_data/data/sort_dialog/'
B={'base':'mlaq/20261124_1639_gpt61sol','v4':'vdn_mlaq_v4/20261125_1500_gpt61sol_full','v7':'vdn_mlaq_v7/20261126_1348_gpt61sol_full',
   'L3':'mlaq_langmarl_v3/20261125_1500_gpt61sol_full','L4':'mlaq_langmarl_v4/20261126_0858_gpt61sol_full'}
def load(b):
    r={}
    for p in glob.glob(f'{D}{b}/run_*/case_*/case_result.json'):
        x=json.load(open(p))
        if x.get('finished') is not True: continue
        run=int(p.split('run_')[1].split('/')[0]); c=int(p.split('case_')[1].split('/')[0])
        r[(run+1,c)]=(x['success_end_step'],x['end_step'],x.get('fixed_teammate',{}))
    return r
R={k:load(v) for k,v in B.items()}
for k in ('v7','L4'):
    print(k,'done',len(R[k]))
def cmp(a,b,keys=None):
    A,Bb=R[a],R[b]
    for d in range(1,7):
        ks=[k for k in A if k[0]==d and k in Bb]
        if not ks: continue
        fa=sum(A[k][1]==d for k in ks); fb=sum(Bb[k][1]==d for k in ks)
        ffa=sum(A[k][0]==d for k in ks); ffb=sum(Bb[k][0]==d for k in ks)
        w=[k[1] for k in ks if A[k][1]==d and Bb[k][1]!=d]; l=[k[1] for k in ks if Bb[k][1]==d and A[k][1]!=d]
        print(f'  {a} vs {b} d{d} n={len(ks)}: final {fa} vs {fb}  first {ffa} vs {ffb}  win {sorted(w)} lose {sorted(l)}')
for a,b in [('v7','base'),('v7','v4'),('L4','base'),('L4','L3')]:
    cmp(a,b)
for k in ('v7','L4'):
    for d in range(1,7):
        ks=sorted(c for (dd,c) in R[k] if dd==d)
        non=[(c,R[k][(d,c)][0],R[k][(d,c)][1]) for c in ks if R[k][(d,c)][1]!=d]
        if ks: print(k,f'd{d}',len(ks),'non-opt',non)
from collections import Counter
for d in range(1,7):
    cnt=Counter()
    for (dd,c),v in R['v7'].items():
        if dd==d: cnt.update({kk:vv for kk,vv in v[2].items() if isinstance(vv,(int,float))})
    if cnt: print('v7 counters d',d,dict(cnt))
