import glob, json, os
D='/path/to/MARL_RSIHarness_data/data/sort_dialog/'
B={'base':'mlaq/20261124_1639_gpt61sol','v4':'vdn_mlaq_v4/20261125_1500_gpt61sol_full','v7':'vdn_mlaq_v7/20261126_1348_gpt61sol_full',
   'L3':'mlaq_langmarl_v3/20261125_1500_gpt61sol_full','L4':'mlaq_langmarl_v4/20261126_0858_gpt61sol_full'}
for k,b in B.items():
    out={}
    for p in sorted(glob.glob(f'{D}{b}/run_*/case_*/case_result.json')):
        x=json.load(open(p)); d=x['optimal_steps']
        if x['end_step']==d: continue
        cd=os.path.dirname(p); n=len(glob.glob(cd+'/interact/round_*'))
        out.setdefault(d,[]).append((int(cd.rsplit('_',1)[1]),n,x['success_end_step'],x['end_step']))
    early={d:[c for c in v if c[1]<3] for d,v in out.items()}
    print(k,'non-opt',sum(len(v) for v in out.values()),'| ended with <3 executions:',sum(len(v) for v in early.values()),{d:[(c[0],c[1]) for c in v] for d,v in sorted(early.items()) if v})
