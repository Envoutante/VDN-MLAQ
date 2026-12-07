import re, sys
from collections import Counter
for log in sys.argv[1:]:
    seq=[]; cur=None
    for line in open(log, errors='ignore'):
        if re.match(r'=+ Case \d+ starts =+', line):
            cur={'ex':0,'c':Counter()}; seq.append(cur); continue
        if cur is None: continue
        if 'Start testing case' in line: cur['ex']+=1; continue
        ph='pre' if cur['ex']==0 else 'post'
        if line.startswith('Time elapsed:'): cur['c'][ph+'_calls']+=1
        m=re.match(r'^v4 (joint_no_anchor|single_cold_start|single_value|joint_periodic|single_pending)', line)
        if m: cur['c'][ph+'_'+m.group(1)]+=1
    # difficulty blocks: 20,28,30,30,30,24
    sizes=[20,28,30,30,30,24]; i=0
    print(log.rsplit('/',1)[1], 'cases', len(seq))
    for d,n in enumerate(sizes,1):
        blk=seq[i:i+n]; i+=n; t=Counter()
        for s in blk: t.update(s['c'])
        post_cases=sum(1 for s in blk if s['ex']>1)
        print(f'  d{d}: cases with >1 exec {post_cases}', dict(sorted(t.items())))
