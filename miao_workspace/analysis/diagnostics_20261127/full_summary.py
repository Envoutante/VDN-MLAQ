import glob, json
from math import comb
D='/path/to/MARL_RSIHarness_data/data/sort_dialog/'
B={'base':'mlaq/20261124_1639_gpt61sol','v4':'vdn_mlaq_v4/20261125_1500_gpt61sol_full','v7':'vdn_mlaq_v7/20261126_1348_gpt61sol_full',
   'L3':'mlaq_langmarl_v3/20261125_1500_gpt61sol_full','L4':'mlaq_langmarl_v4/20261126_0858_gpt61sol_full'}
R={}
for k,b in B.items():
    r={}
    for p in glob.glob(f'{D}{b}/run_*/case_*/case_result.json'):
        x=json.load(open(p)); c=int(p.split('case_')[1].split('/')[0]); d=x['optimal_steps']
        r[(d,c)]=(x['success_end_step']==d, x['end_step']==d, x['end_step'] if x['end_step'] and x['end_step']>0 else None)
    R[k]=r
def sp(a,b):
    n=a+b;k=min(a,b); return min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1
for k in R: print(k,len(R[k]),'first',sum(v[0] for v in R[k].values()),'final',sum(v[1] for v in R[k].values()),
                  'improved',sum((not v[0]) and v[1] for v in R[k].values()))
for a,b in [('v7','base'),('v7','v4'),('L4','base'),('L4','L3'),('L3','base'),('v4','base'),('L4','v7')]:
    A,Bb=R[a],R[b]
    for i,name in ((0,'first'),(1,'final')):
        w=sum(A[k][i] and not Bb[k][i] for k in A); l=sum(Bb[k][i] and not A[k][i] for k in A)
        print(f'{a} vs {b} {name}: {w}:{l} p={sp(w,l):.4f}', end='   ')
    print()
