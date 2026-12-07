"""Run compare_val_20261127.py --partial (read-only) and write its numbers into the report's in-progress table."""
import ast, html, re, subprocess, sys, time
REPORT = '/path/to/MARL_RSIHarness/reports/mlaq_versions_report_20261127.html'
out = subprocess.run(['python3', '/path/to/MARL_RSIHarness_data/analysis/compare_val_20261127.py', '--partial'],
                     capture_output=True, text=True, timeout=600).stdout
stamp = time.strftime('%m/%d %H:%M')
print('raw output at', stamp); print(out)
PAT = re.compile(r'^(?P<label>.+?): n=(?P<n>\d+)\s+final (?P<fa>\d+) vs (?P<fb>\d+) \(wins \[(?P<w>[^\]]*)\] losses \[(?P<l>[^\]]*)\]\)\s+'
                 r'first (?P<sa>\d+) vs (?P<sb>\d+) \((?P<sw>\d+):(?P<sl>\d+)\)\s+LLM calls (?P<ca>\d+) vs (?P<cb>\d+) \((?P<pct>[^)]*)\)\s+'
                 r'cap hits (?P<ha>\d+) vs (?P<hb>\d+)\s+(?P<agg>\{.*\})\s*$')
rows = {}
for line in out.splitlines():
    m = PAT.match(line.strip())
    if m:
        rows[m.group('label')] = m.groupdict()
ORDER = [
    ('L4+cert d4', 'W1 LangMARL v4 + 认证', 'LangMARL v4', 4, 'cert'),
    ('L4+cert d5', 'W1 LangMARL v4 + 认证', 'LangMARL v4', 5, 'cert'),
    ('L4+plan d4', 'W2 LangMARL v5', 'LangMARL v4', 4, 'plan'),
    ('L4+plan d5', 'W2 LangMARL v5', 'LangMARL v4', 5, 'plan'),
    ('MLAQ+cert d4', 'W3 MLAQ + 认证', 'MLAQ 基线', 4, 'cert'),
    ('MLAQ+cert d5', 'W3 MLAQ + 认证', 'MLAQ 基线', 5, 'cert'),
    ('MLAQ+tipfix d4', 'F1 MLAQ 提示修正', 'MLAQ 基线', 4, ''),
    ('MLAQ+tipfix d5', 'F1 MLAQ 提示修正', 'MLAQ 基线', 5, ''),
    ('L4-nohint d4', 'F2 LangMARL v4 去评审规则', 'LangMARL v4', 4, ''),
    ('L4-nohint d5', 'F2 LangMARL v4 去评审规则', 'LangMARL v4', 5, ''),
]
def ids(s):
    s = s.strip()
    return '无' if not s else '、'.join('case ' + x.strip() for x in s.split(','))
lines = []
tot = {}
for label, name, ref, d, kind in ORDER:
    r = rows.get(label)
    if not r:
        lines.append(f'        <tr><th scope="row">{name}</th><td>{ref}</td><td class="n">{d} 步</td><td class="n">0/30</td>'
                     f'<td colspan="6">尚无完成的 case</td></tr>')
        continue
    agg = ast.literal_eval(r['agg'])
    if kind == 'cert':
        extra = f"证书 +{agg.get('cert_added', 0)}，去掉虚拟节点 {agg.get('cert_virtual_removed', 0)}，接入记忆边 {agg.get('cert_adopted_edges', 0)}"
    elif kind == 'plan':
        extra = (f"路线 {agg.get('plans', 0)} 条（不合法 {agg.get('invalid_plans', 0)}），新边 {agg.get('plan_new_edges', 0)}，"
                 f"到达目标 {agg.get('plan_reached_goal', 0)}")
    else:
        extra = '—'
    w = len([x for x in r['w'].split(',') if x.strip()]); l = len([x for x in r['l'].split(',') if x.strip()])
    pct = r['pct'].replace('-', '−')
    tip = html.escape(f"本方独有：{ids(r['w'])}&#10;对照独有：{ids(r['l'])}", quote=True).replace('&amp;#10;', '&#10;')
    lines.append(
        f'        <tr><th scope="row">{name}</th><td>{ref}</td><td class="n">{d} 步</td><td class="n">{r["n"]}/30</td>'
        f'<td class="n">{r["fa"]} / {r["fb"]}</td><td class="n" tabindex="0" data-tip="{tip}">{w}:{l}</td>'
        f'<td class="n">{r["sw"]}:{r["sl"]}</td><td class="n">{int(r["ca"]):,} / {int(r["cb"]):,}（{pct}）</td>'
        f'<td class="n">{r["ha"]} / {r["hb"]}</td><td>{extra}</td></tr>')
s = open(REPORT, encoding='utf-8').read()
start = s.index('<tbody id="val-rows">') + len('<tbody id="val-rows">')
end = s.index('</tbody>', start)
s = s[:start] + '\n' + '\n'.join(lines) + '\n      ' + s[end:]
done = len(rows) == len(ORDER) and all(r['n'] == '30' for r in rows.values())
state = '已全部完成' if done else '进行中'
s = re.sub(r'<span id="asof-top">.*?</span>', f'<span id="asof-top">截至 {stamp}（实验机器时间）</span>', s)
s = re.sub(r'<span id="asof-val">.*?</span>', f'<span id="asof-val">截至 {stamp}，{state}</span>', s)
open(REPORT, 'w', encoding='utf-8').write(s)
print('filled', len(lines), 'rows; parsed', len(rows), 'at', stamp)
