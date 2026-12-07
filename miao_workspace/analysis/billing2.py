import json, sys, urllib.request, time
env = dict(l.strip().split('=', 1) for l in open(sys.argv[1]) if '=' in l)
base, key = env['GPT61_API_BASE'].rstrip('/'), env['GPT61_API_KEY']; root = base[:-3]
H = {'Authorization': 'Bearer ' + key}
get = lambda u: json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=H), timeout=30).read())
p = get(root + '/api/pricing')
for x in p['data']:
    if x['model_name'].startswith('gpt-6'):
        print({k: x[k] for k in ('model_name', 'quota_type', 'model_ratio', 'model_price', 'completion_ratio', 'cache_ratio', 'enable_groups')})
print('group_ratio:', p.get('group_ratio'), '| usable_group:', p.get('usable_group'))
u = get(root + '/api/usage/token/')['data']
print(time.strftime('%F %T'), 'total_used quota units:', u['total_used'])
