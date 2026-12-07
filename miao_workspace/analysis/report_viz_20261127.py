#!/usr/bin/env python3
"""Data-driven charts for reports/mlaq_versions_report_20261127.html ("MLAQ 版本全景").

Every chart is rebuilt from the batch data (the validation charts read compare_val_20261127.py --partial live) and
spliced into the page between <!--viz:NAME--> ... <!--/viz:NAME--> markers; the chart CSS sits between /*viz-css*/
markers. Safe to re-run. Colors were checked with the dataviz skill's validator (categorical, ordinal and diverging sets,
light and dark surfaces).

Usage: python3 report_viz_20261127.py [--report <path>]
"""
import ast
import glob
import html
import itertools
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta

ROOT = '/path/to/MARL_RSIHarness_data'
REPORT = '/path/to/MARL_RSIHarness/reports/mlaq_versions_report_20261127.html'
if '--report' in sys.argv:
    REPORT = sys.argv[sys.argv.index('--report') + 1]
DATA = f'{ROOT}/data/sort_dialog/'
sys.path.insert(0, f'{ROOT}/analysis/diagnostics_20261127')
_argv, sys.argv = sys.argv, sys.argv[:1]
from sort_bfs import neighbors, vacate_fill, optimal_plans, CUBES, GOAL  # noqa: E402
sys.argv = _argv

SIZES = [20, 28, 30, 30, 30, 24]
FULL = [('MLAQ 基线', 'mlaq/20261124_1639_gpt61sol'),
        ('VDN v4', 'vdn_mlaq_v4/20261125_1500_gpt61sol_full'),
        ('VDN v7', 'vdn_mlaq_v7/20261126_1348_gpt61sol_full'),
        ('LangMARL v3', 'mlaq_langmarl_v3/20261125_1500_gpt61sol_full'),
        ('LangMARL v4', 'mlaq_langmarl_v4/20261126_0858_gpt61sol_full'),
        ('v4 + 认证', 'mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full'),
        ('LangMARL v5', 'mlaq_langmarl_v5/20261128_1358_gpt61sol_full'),
        ('v5 + 认证', 'mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full'),
        ('v5 + 认证（重复）', 'mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2')]
BASE = 'MLAQ 基线'
FINAL, FINAL2 = 'v5 + 认证', 'v5 + 认证（重复）'
FULL_LOGS = {'MLAQ 基线': 'baseline_gpt61sol_20261124_1639.log', 'LangMARL v4': 'full_mlaq_langmarl_v4_20261126_0858.log',
             'v4 + 认证': 'full_mlaq_langmarl_v4_cert_full_20261129_1214.log',
             'LangMARL v5': 'full_mlaq_langmarl_v5_20261128_1358.log',
             'v5 + 认证': 'full_mlaq_langmarl_v5_cert_20261128_1358.log',
             'v5 + 认证（重复）': 'full_mlaq_langmarl_v5_cert_full_rep2_20261129_1214.log'}
NAMES_CN = {'blue_square': '蓝', 'pink_polygon': '粉', 'yellow_trapezoid': '黄'}
CUBE_CLS = {'blue_square': 'b', 'pink_polygon': 'p', 'yellow_trapezoid': 'y'}


def esc(s):
    return html.escape(str(s), quote=True).replace('\n', '&#10;')


def fmt(v, nd=2):
    return f'{v:.{nd}f}'


# ---------------------------------------------------------------- data
def load(batch):
    out = {}
    for p in glob.glob(f'{DATA}{batch}/run_*/case_*/case_result.json'):
        r = json.load(open(p))
        if r.get('finished') is not True:
            continue
        out[(r['optimal_steps'], int(p.split('case_')[1].split('/')[0]))] = (r.get('success_end_step'), r.get('end_step'))
    return out


RES = {name: load(batch) for name, batch in FULL}
CASES = [(d, c) for d, n in enumerate(SIZES, 1) for c in range(n)]
GOALST = tuple(GOAL[c] for c in CUBES)


def dist_map(allow_vf):
    rev = defaultdict(set)
    for s in itertools.permutations(range(1, 8), 3):
        for j, n in neighbors(s):
            if allow_vf or not vacate_fill(s, j):
                rev[n].add(s)
    dist, frontier = {GOALST: 0}, [GOALST]
    while frontier:
        nxt = []
        for n in frontier:
            for s in rev[n]:
                if s not in dist:
                    dist[s] = dist[n] + 1
                    nxt.append(s)
        frontier = nxt
    return dist


DALL, DNOVF = dist_map(True), dist_map(False)


def start_state(d, c):
    txt = open(f'{DATA}{FULL[0][1]}/run_{d-1}/case_{c}/Task.txt').read()
    seg = txt.split('Original state:', 1)[1].split('Target state:', 1)[0]
    pos = dict(re.findall(r'(\w+) is on panel(\d)', seg))
    return tuple(int(pos[c]) for c in CUBES)


HANDOFFS = {}
for k in CASES:
    s = start_state(*k)
    if DNOVF.get(s) == DALL[s]:
        HANDOFFS[k] = 0
    else:
        _, plans = optimal_plans(s, limit=5000)
        HANDOFFS[k] = min(sum(vacate_fill(st, j) for st, j in p) for p in plans)


def outcome(name, k):
    f, e = RES[name][k]
    return 'first' if f == k[0] else 'retry' if e == k[0] else 'fail'


OUT_TEXT = {'first': '第一次就最优', 'retry': '重试后最优', 'fail': '最终未达最优'}


def handoff_text(h):
    return '不需要同一步交接' if h == 0 else f'最优解需要 {h} 次同一步交接'


# ---------------------------------------------------------------- C1 outcome matrix
def chart_matrix():
    cols = [k for k in CASES if not all(RES[name][k][1] == k[0] for name, _ in FULL)]
    LX, CELL, PITCH, GG, TOP = 132, 16, 18, 16, 46
    NR = len(FULL)
    xs, x, prev_d, groups = {}, LX, None, []
    for k in cols:
        if prev_d is not None and k[0] != prev_d:
            x += GG
        if k[0] != prev_d:
            groups.append([k[0], x, x])
        xs[k] = x
        groups[-1][2] = x + CELL
        x += PITCH
        prev_d = k[0]
    width = x + 6
    rows_y = {name: TOP + i * 20 for i, (name, _) in enumerate(FULL)}
    height = TOP + NR * 20 + 26
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="mx-t mx-d" class="mx">',
             '<title id="mx-t">版本之间结果不同的 case</title>',
             f'<desc id="mx-d">{len(cols)} 个 case 不是所有版本都做到最优，每个格子是一个版本在一个 case 上的结果；'
             '格子上方的圆点表示最优解需要的同一步交接次数。表格版见图下。</desc>']
    for d, x0, x1 in groups:
        parts.append(f'<text class="tx-head" x="{(x0 + x1) / 2:.1f}" y="14" text-anchor="middle">{d} 步</text>')
    for k in cols:
        h = HANDOFFS[k]
        cx = xs[k] + CELL / 2
        if h == 1:
            parts.append(f'<circle class="mk" cx="{cx:.1f}" cy="32" r="2.6"/>')
        elif h >= 2:
            parts.append(f'<circle class="mk" cx="{cx - 3.4:.1f}" cy="32" r="2.6"/><circle class="mk" cx="{cx + 3.4:.1f}" cy="32" r="2.6"/>')
    for name, _ in FULL:
        y = rows_y[name]
        cls = 'tx-row tx-strong' if name in (FINAL, FINAL2) else 'tx-row'
        parts.append(f'<text class="{cls}" x="{LX - 10}" y="{y + 12}" text-anchor="end">{esc(name)}</text>')
        for k in cols:
            o = outcome(name, k)
            f, e = RES[name][k]
            tip = (f'{k[0]} 步 case {k[1]} · {name}\n{OUT_TEXT[o]}：第一次 {f} 步，最终 {e} 步（最优 {k[0]} 步）\n'
                   f'{handoff_text(HANDOFFS[k])}')
            parts.append(f'<rect class="oc oc-{o}" x="{xs[k]}" y="{y}" width="{CELL}" height="{CELL}" rx="3" data-tip="{esc(tip)}"/>')
    for k in cols:
        parts.append(f'<text class="tx-tick" x="{xs[k] + CELL / 2:.1f}" y="{TOP + NR * 20 + 12}" text-anchor="middle">{k[1]}</text>')
    parts.append('</svg>')
    n_all = sum(all(RES[name][k][1] == k[0] for name, _ in FULL) for k in CASES)
    n_none = sum(not any(RES[name][k][1] == k[0] for name, _ in FULL) for k in cols)
    n_vf = sum(HANDOFFS[k] > 0 for k in cols)
    one = [k for k in CASES if HANDOFFS[k] == 1]
    many = [k for k in CASES if HANDOFFS[k] >= 2]
    solved = lambda name, ks: sum(RES[name][k][1] == k[0] for k in ks)
    fails = lambda name, vf: sum(RES[name][k][1] != k[0] and (HANDOFFS[k] > 0) == vf for k in CASES)
    extra_v4 = fails('VDN v4', False) + fails('VDN v4', True) - fails(BASE, False) - fails(BASE, True)
    extra_v4_nonvf = fails('VDN v4', False) - fails(BASE, False)
    lst = lambda ks, names: '、'.join(f'{n} {solved(n, ks)}' for n in names)
    caption = (f'需要 1 次交接的 {len(one)} 个 case 终优：{lst(one, [BASE, "VDN v7", "LangMARL v3", "LangMARL v4", "LangMARL v5", FINAL])}；'
               f'需要 2–3 次交接的 {len(many)} 个：{lst(many, [BASE, "VDN v7", "LangMARL v4", "v4 + 认证", "LangMARL v5", FINAL, FINAL2])}。'
               f'VDN v4 比基线多 {extra_v4} 个未达最优的 case，其中 {extra_v4_nonvf} 个不需要交接（ΣQ_i 选路的代价）。悬停格子可看第一次与最终步数。')
    none_txt = f'，{n_none} 个没有任何一次运行做到' if n_none else '；每个 case 至少有一次运行做到最优'
    rows = []
    for k in cols:
        cells = ''.join(f'<td class="c">{RES[name][k][0]}→{RES[name][k][1]}</td>' for name, _ in FULL)
        rows.append(f'<tr><th scope="row">{k[0]} 步 case {k[1]}</th><td class="c">{HANDOFFS[k] or "—"}</td>{cells}</tr>')
    head = ''.join(f'<th scope="col" class="c">{esc(n)}</th>' for n, _ in FULL)
    return f'''<figure class="fig viz" id="fig-matrix">
  <p class="fig-t">哪些 case 拉开了版本差距</p>
  <p class="fig-s">gpt 的 {NR} 次完整实验中，{n_all} 个 case 每次都做到最优，图中只画其余 {len(cols)} 个：每列一个 case（下方数字为 case 编号），每行一次完整实验（“v5 + 认证”跑了两次）。其中 {n_vf} 个的最优解需要同一步交接{none_txt}。</p>
  <div class="legend">
    <span><i class="sw oc-sw oc-first"></i>第一次就最优</span><span><i class="sw oc-sw oc-retry"></i>重试后最优</span><span><i class="sw oc-sw oc-fail"></i>最终未达最优</span>
    <span><i class="mk-key"></i>需 1 次同一步交接</span><span><i class="mk-key"></i><i class="mk-key"></i>需 2–3 次</span>
  </div>
  <div class="scroll">{''.join(parts)}</div>
  <figcaption>{caption}</figcaption>
  <details class="tv"><summary>表格：{len(cols)} 个 case 的第一次 → 最终步数</summary>
    <div class="tw"><table class="tbl-fit"><thead><tr><th scope="col">case</th><th scope="col" class="c">需交接次数</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
  </details>
</figure>'''


# ---------------------------------------------------------------- C2 paired wins/losses by difficulty
def chart_paired():
    versions = [FINAL, 'LangMARL v5', 'v4 + 认证', 'LangMARL v4', 'VDN v7', 'VDN v4']
    data, peak = {}, 1
    for v in versions:
        rows = []
        for d in range(1, 7):
            ks = [k for k in CASES if k[0] == d]
            wins = [k[1] for k in ks if RES[v][k][1] == d and RES[BASE][k][1] != d]
            losses = [k[1] for k in ks if RES[BASE][k][1] == d and RES[v][k][1] != d]
            rows.append((d, wins, losses))
            peak = max(peak, len(wins), len(losses))
        data[v] = rows
    peak = max(4, peak)
    W, H, X0, X1, BASEY, SPAN = 300, 196, 30, 292, 96, 66
    unit = SPAN / peak
    panels, trows = [], []
    for v in versions:
        rows = data[v]
        tw, tl = sum(len(r[1]) for r in rows), sum(len(r[2]) for r in rows)
        step = (X1 - X0) / 6
        parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(v)} 对基线，按难度：只有本版本做到 {tw} 个，只有基线做到 {tl} 个">',
                 f'<line class="axisl" x1="{X0}" y1="{BASEY}" x2="{X1}" y2="{BASEY}"/>']
        for i, (d, wins, losses) in enumerate(rows):
            cx = X0 + (i + 0.5) * step
            bw = 16
            for vals, sign, cls, who in ((wins, -1, 'c-pos', '只有本版本做到'), (losses, 1, 'c-neg', '只有基线做到')):
                n = len(vals)
                if not n:
                    continue
                h = n * unit
                r = min(4, h)
                x0, x1 = cx - bw / 2, cx + bw / 2
                if sign < 0:
                    top = BASEY - h
                    path = (f'M{x0:.1f},{BASEY} L{x0:.1f},{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f} '
                            f'L{x1 - r:.1f},{top:.1f} Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f} L{x1:.1f},{BASEY} Z')
                    ly = top - 5
                else:
                    bot = BASEY + h
                    path = (f'M{x0:.1f},{BASEY} L{x0:.1f},{bot - r:.1f} Q{x0:.1f},{bot:.1f} {x0 + r:.1f},{bot:.1f} '
                            f'L{x1 - r:.1f},{bot:.1f} Q{x1:.1f},{bot:.1f} {x1:.1f},{bot - r:.1f} L{x1:.1f},{BASEY} Z')
                    ly = bot + 13
                tip = f'{n} 个 · {v} · {d} 步\n{who}：case {", ".join(map(str, vals))}'
                parts.append(f'<path class="{cls} bar-hit" d="{path}" tabindex="0" data-tip="{esc(tip)}"/>')
                parts.append(f'<text class="tx-val" x="{cx:.1f}" y="{ly:.1f}" text-anchor="middle">{n}</text>')
            parts.append(f'<text class="tx-tick" x="{cx:.1f}" y="{H - 6}" text-anchor="middle">{d} 步</text>')
            trows.append(f'<tr><th scope="row">{esc(v)}</th><td class="n">{d} 步</td><td class="n">{len(wins)}</td><td class="n">{len(losses)}</td>'
                         f'<td>{", ".join(map(str, wins)) or "—"}</td><td>{", ".join(map(str, losses)) or "—"}</td></tr>')
        parts.append('</svg>')
        panels.append(f'<div class="sm"><p class="sm-t">{esc(v)} 对基线 <span class="sm-n">{tw}:{tl}</span></p>{"".join(parts)}</div>')
    tot = {v: (sum(len(r[1]) for r in data[v]), sum(len(r[2]) for r in data[v])) for v in versions}
    d5 = {v: len(data[v][4][1]) for v in versions}
    cap = (f'{FINAL} 对基线 {tot[FINAL][0]}:{tot[FINAL][1]}，其中 5 步赢 {d5[FINAL]} 个；只加多步修正计划（LangMARL v5）'
           f'{tot["LangMARL v5"][0]}:{tot["LangMARL v5"][1]}，只加认证（v4 + 认证）{tot["v4 + 认证"][0]}:{tot["v4 + 认证"][1]}，'
           f'LangMARL v4 {tot["LangMARL v4"][0]}:{tot["LangMARL v4"][1]}。VDN v4 在 3–6 步成片输给基线（{tot["VDN v4"][0]}:{tot["VDN v4"][1]}，'
           f'ΣQ_i 选路），VDN v7 改回联合价值后输赢相抵（{tot["VDN v7"][0]}:{tot["VDN v7"][1]}）。LangMARL v3 的配对见上表。悬停柱子可看 case 编号。')
    return f'''<figure class="fig viz" id="fig-paired">
  <p class="fig-t">逐 case 配对：每个版本在哪个难度上赢、在哪个难度上输</p>
  <p class="fig-s">gpt 完整实验，与 MLAQ 基线同一批 case 配对。向上的柱是只有该版本做到最优的 case 数，向下的柱是只有基线做到的 case 数；{len(versions)} 个小图用同一刻度。“v5 + 认证”取第一次运行。</p>
  <div class="legend"><span><i class="sw sw-pos"></i>只有该版本做到</span><span><i class="sw sw-neg"></i>只有基线做到</span></div>
  <div class="smx">{''.join(panels)}</div>
  <figcaption>{cap}</figcaption>
  <details class="tv"><summary>表格：按难度的输赢与 case 编号</summary>
    <div class="tw"><table class="tbl-fit"><thead><tr><th scope="col">版本</th><th scope="col" class="n">难度</th><th scope="col" class="n">只有本版本做到</th><th scope="col" class="n">只有基线做到</th><th scope="col">本版本独有的 case</th><th scope="col">基线独有的 case</th></tr></thead><tbody>{''.join(trows)}</tbody></table></div>
  </details>
</figure>'''


# ---------------------------------------------------------------- C3 final-optimal rate by difficulty
def chart_lines():
    def rates(name):
        return [sum(RES[name][(d, c)][1] == d for c in range(n)) / n for d, n in enumerate(SIZES, 1)]

    series = [(FINAL, 'k-new', rates(FINAL), ''),
              (FINAL2, 'k-new', rates(FINAL2), 'dash'),
              ('LangMARL v4', 'k-lang', rates('LangMARL v4'), ''),
              ('VDN v7', 'k-vdn', rates('VDN v7'), ''),
              ('MLAQ 基线', 'k-base', rates('MLAQ 基线'), ''),
              ('MLAQ 原论文（GPT-4）', 'k-paper', [1.00, .86, .77, .73, .50, .75], 'dot')]
    counts = {name: [sum(RES[name][(d, c)][1] == d for c in range(n)) for d, n in enumerate(SIZES, 1)]
              for name in (FINAL, FINAL2, 'LangMARL v4', 'VDN v7', 'MLAQ 基线')}
    W, H, L, R, T, B = 1100, 340, 56, 960, 18, 292
    y0, y1 = 0.4, 1.0
    X = lambda i: L + i * (R - L) / 5
    Y = lambda v: B - (v - y0) / (y1 - y0) * (B - T)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="ln-t ln-d" class="lnc">',
             '<title id="ln-t">按难度的终优比例</title>',
             '<desc id="ln-d">横轴是最优步数 1 到 6，纵轴是终优 case 的比例。数字见下方热力表。</desc>']
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        parts.append(f'<line class="gridl" x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}"/>')
        parts.append(f'<text class="tx-tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for i in range(6):
        parts.append(f'<text class="tx-tick" x="{X(i):.1f}" y="{B + 20}" text-anchor="middle">{i + 1} 步</text>')
    for name, key, vals, style in reversed(series):
        pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(vals))
        parts.append(f'<polyline class="ln {key}{" " + style if style else ""}" points="{pts}"/>')
        for i, v in enumerate(vals):
            parts.append(f'<circle class="pt {key}" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4"/>')
    ends = {name: vals[-1] for name, _, vals, _ in series}
    if abs(ends[FINAL] - ends[FINAL2]) < 0.03:
        labels = [('v5 + 认证（两次）', ends[FINAL])]
    else:
        labels = [(FINAL, ends[FINAL]), (FINAL2, ends[FINAL2])]
    labels.append(('LangMARL v4', ends['LangMARL v4']))
    labels.sort(key=lambda t: -t[1])
    prev_y = None
    for text, v in labels:  # direct labels at the right end, nudged apart
        y = Y(v) + 4
        if prev_y is not None and y - prev_y < 15:
            y = prev_y + 15
        parts.append(f'<text class="tx-val" x="{R + 12}" y="{y:.1f}">{esc(text)}</text>')
        prev_y = y
    pv = series[5][2][4]
    parts.append(f'<text class="tx-tick" x="{X(4):.1f}" y="{Y(pv) + 20:.1f}" text-anchor="middle">原论文 5 步 0.50</text>')
    band = (R - L) / 5
    for i in range(6):
        lines = [f'{i + 1} 步 · 终优比例']
        for name, key, vals, style in series:
            extra = f'（{counts[name][i]}/{SIZES[i]}）' if name in counts else ''
            lines.append(f'{fmt(vals[i])}  {name}{extra}')
        x0 = max(L - band / 2, X(i) - band / 2)
        x1 = min(R + band / 2, X(i) + band / 2)
        parts.append(f'<g class="xg" tabindex="0" data-tip="{esc(chr(10).join(lines))}"><rect class="xband" x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{B - T}"/>'
                     f'<line class="xline" x1="{X(i):.1f}" y1="{T}" x2="{X(i):.1f}" y2="{B}"/></g>')
    parts.append('</svg>')
    keys = ''.join(f'<span><i class="sw lkey {key}{" " + style if style else ""}"></i>{esc(name)}</span>' for name, key, _, style in series)
    c5 = counts[FINAL][4], counts[FINAL2][4], counts['LangMARL v4'][4], counts['MLAQ 基线'][4]
    return f'''<figure class="fig viz" id="fig-lines">
  <p class="fig-t">终优比例随难度的变化</p>
  <p class="fig-s">gpt 完整实验的代表版本（v5 + 认证两次运行，虚线为第二次）与 MLAQ 原论文（GPT-4，论文表 3 第 1 轮）。5 步是其他方法的低谷（LangMARL v4 {c5[2]}/30，基线 {c5[3]}/30），v5 + 认证两次为 {c5[0]}/30、{c5[1]}/30。悬停某一难度可看各条线的数值。</p>
  <div class="legend">{keys}</div>
  <div class="scroll">{''.join(parts)}</div>
</figure>'''


# ---------------------------------------------------------------- C4 case 25 routes
def route(path):
    txt = open(path, errors='ignore').read()
    blocks = re.findall(r'\[Cube States\]\n((?:[a-z_]+ is on panel\d\n){3})', txt)
    states = []
    for b in blocks:
        f = dict(re.findall(r'(\w+) is on panel(\d)', b))
        states.append(tuple(int(f[c]) for c in CUBES))
    acts = re.findall(r'------ Step \d+ ------\n(?:[^\n]*\n)*?Action: *\n((?:NAME \w+ ACTION [^\n]+\n)+)', txt)
    return [states[0]] + states[2:], acts


def act_text(a):
    out = []
    for agent, x in re.findall(r'NAME (\w+) ACTION ([^\n]+)', a):
        m = re.match(r'PICK (\w+) PLACE panel(\d)', x.strip())
        out.append(f'{agent}：等待' if not m else f'{agent}：{NAMES_CN.get(m.group(1), m.group(1))} → {m.group(2)} 号')
    return '；'.join(out)


def board(title, states, acts, note):
    head = '<div class="lab">面板</div>' + ''.join(f'<div class="hd">{i}</div>' for i in range(1, 8))
    reach = '<div class="lab">够得着</div>' + ''.join(f'<div class="rc">{r}</div>' for r in ('A', 'A', 'A·B', 'B', 'B·C', 'C', 'C'))
    rows, handoffs = [], 0
    for idx, s in enumerate(states):
        prev = states[idx - 1] if idx else None
        ho = set()
        if prev is not None:
            moved = [i for i in range(3) if s[i] != prev[i]]
            for i in moved:
                if any(s[i] == prev[j] for j in moved if j != i):
                    ho.add(s[i])
        handoffs += len(ho)
        lab = '开始' if idx == 0 else f'第 {idx} 步后'
        tip = '' if idx == 0 else f' tabindex="0" data-tip="{esc(f"第 {idx} 步：" + act_text(acts[idx - 1]) + (chr(10) + "同一步交接" if ho else ""))}"'
        cells = []
        for p in range(1, 8):
            cube = [CUBES[i] for i in range(3) if s[i] == p]
            inner = f'<span class="cube {CUBE_CLS[cube[0]]}">{NAMES_CN[cube[0]]}</span>' if cube else ''
            cells.append(f'<div class="pn{" ho" if p in ho else ""}">{inner}</div>')
        rows.append(f'<div class="lab"{tip}>{lab}</div>' + ''.join(cells))
    return (f'<figure class="fig rb"><p class="fig-t">{esc(title)}</p>'
            f'<div class="board" role="img" aria-label="{esc(title)}">{head}{reach}{"".join(rows)}</div>'
            f'<figcaption>{note}</figcaption></figure>')


def chart_case25():
    l4 = sorted(glob.glob(f'{DATA}mlaq_langmarl_v4/20261126_0858_gpt61sol_full/run_3/case_25/interact/round_*/log.txt'))
    v5 = sorted(glob.glob(f'{DATA}mlaq_langmarl_v5/20261127_smoke_d4c25/run_3/case_25/interact/round_*/log.txt'))
    s4, a4 = route(l4[-1])
    s5, a5 = route(v5[-1])
    b4 = board(f'LangMARL v4：{len(a4)} 步，没有交接', s4, a4,
               f'{len(l4)} 次执行走的都是这条路线（之后临时树撞上 40 节点上限，case 结束）：黄块先绕到 5 号，粉块经 3 号、5 号接力，蓝块最后才动。'
               if len(l4) < 3 else f'{len(l4)} 次执行走的都是这条路线：黄块先绕到 5 号，粉块经 3 号、5 号接力，蓝块最后才动。')
    b5 = board(f'LangMARL v5：评审修正路线 {len(a5)} 步', s5, a5,
               '第一次执行后，评审给出整条修正路线并逐步验证。第 1 步 Bob 腾出 3 号、Alice 同一步放入；第 2 步 Chad 腾出 5 号、Bob 同一步放入（加框格子）。')
    return f'''<div class="viz-pair" id="fig-case25">
  <p class="fig-t">例子：4 步 case 25（需要 2 次同一步交接）</p>
  <p class="fig-s">开始时蓝块在 4 号、粉块在 2 号、黄块在 3 号，目标是蓝 2、粉 4、黄 6。悬停或聚焦每一行可看该步每台机械臂的动作。</p>
  <div class="pair">{b4}{b5}</div>
</div>'''


# ---------------------------------------------------------------- C5 handoff rates: probes vs runs
def chart_probe():
    groups = [('探针：单次提案，19 个必须交接的状态', [
        ('提示含“同一步被拿走的面板可作目标”', 34, 38, True, '提出交接'),
        ('同上，加对话的推理模板', 34, 38, True, '提出交接'),
        ('同上，去掉“最少总步数”要求', 32, 38, True, '提出交接'),
        ('去掉那一行规则', 0, 19, False, '提出交接')]),
        ('实际运行：同类状态上的提案与建议', [
        ('基线三人对话（Tip 1：目标面板必须为空）', 3, 60, False, '提出交接'),
        ('LangMARL v3 三人对话', 0, 28, False, '提出交接'),
        ('LangMARL v4 三人对话', 0, 33, False, '提出交接'),
        ('LangMARL v3 评审（提示含规则）', 11, 17, True, '给出正确交接'),
        ('LangMARL v4 评审（提示含规则）', 20, 24, True, '给出正确交接')])]
    out = []
    for g, rows in groups:
        out.append(f'<p class="hb-g">{esc(g)}</p>')
        for label, k, n, rule, what in rows:
            pct = k / n
            tip = f'{k}/{n}（{pct:.0%}）{what}\n{label}\n{"提示中有同一步可腾空目标的规则" if rule else "提示中没有该规则（对话提示写着目标面板必须为空）"}'
            out.append(f'<div class="hb" tabindex="0" data-tip="{esc(tip)}"><div class="hb-l">{esc(label)}</div>'
                       f'<div class="hb-trk"><i class="hb-bar {"acc" if rule else "mute"}" style="--p:{pct:.4f}"></i></div>'
                       f'<div class="hb-v">{k}/{n} · {pct:.0%}</div></div>')
    axis = ''.join(f'<span style="--p:{p}">{int(p * 100)}%</span>' for p in (0, .25, .5, .75, 1))
    return f'''<figure class="fig viz" id="fig-probe">
  <p class="fig-t">提示里有没有那一行规则，决定了交接</p>
  <p class="fig-s">每行是“提出同一步交接”（探针与三人对话）或“给出正确交接”（评审）的比例。蓝色表示提示里有“同一步被拿走的面板可作目标”这条规则，灰色表示没有。</p>
  <div class="legend"><span><i class="sw sw-acc"></i>提示中有该规则</span><span><i class="sw sw-mute"></i>没有该规则（或写着目标面板必须为空）</span></div>
  <div class="hbars">{''.join(out)}<div class="hb hb-ax" aria-hidden="true"><div></div><div class="hb-trk">{axis}</div><div></div></div></div>
</figure>'''


# ---------------------------------------------------------------- C6 targeting, C8 allocation (segmented bars)
def seg_rows(rows, legend, title, sub, fid, note=''):
    out = []
    for label, parts_, tail in rows:
        total = sum(v for _, v, _ in parts_)
        segs = []
        for key, v, desc in parts_:
            if v <= 0:
                continue
            share = v / total
            txt = f'{share:.0%}' if share >= 0.12 else ''
            segs.append(f'<span class="sg {key}" style="flex-grow:{v}" tabindex="0" data-tip="{esc(f"{v} 次（{share:.0%}）" + chr(10) + desc + chr(10) + label)}">{txt}</span>')
        out.append(f'<div class="sr"><div class="sr-l">{esc(label)}</div><div class="sr-b">{"".join(segs)}</div><div class="sr-t">{tail}</div></div>')
    keys = ''.join(f'<span><i class="sw {k}"></i>{esc(t)}</span>' for k, t in legend)
    return f'''<figure class="fig viz" id="{fid}">
  <p class="fig-t">{title}</p>
  <p class="fig-s">{sub}</p>
  <div class="legend">{keys}</div>
  <div class="srows">{''.join(out)}</div>
  {f'<figcaption>{note}</figcaption>' if note else ''}
</figure>'''


def chart_targeting():
    rows = [('VDN v7 单人请求', [('o1', 248, '落在没有改进空间的状态'), ('o2', 41, '有改进空间，但没给出最优动作'), ('o3', 13, '有改进空间，并给出最优动作')], '302 次'),
            ('VDN v7 全员重新扩展', [('o1', 57, '落在没有改进空间的状态'), ('o2', 13, '有改进空间，但没给出最优动作'), ('o3', 5, '有改进空间，并给出最优动作')], '75 次'),
            ('LangMARL v4 评审建议', [('o1', 15, '落在没有改进空间的状态'), ('o2', 13, '有改进空间，但没给出最优动作'), ('o3', 29, '有改进空间，并给出最优动作')], '57 次')]
    return seg_rows(rows, [('o1', '落在没有改进空间的状态'), ('o2', '有空间，没给出最优'), ('o3', '有空间，给出最优')],
                    '找改进点：评审瞄得准，单人请求瞄不准',
                    '每条横条是一类请求的全部次数。“有改进空间”指该状态当前最好的已知动作不是最优，以精确最短步数判断。',
                    'fig-target', 'LangMARL v4 的 57 条建议有 74% 落在有改进空间的状态、29 条给出最优动作（其中 20 条是交接）；VDN 线的单人请求 82% 落在已经最优的状态上。')


def chart_alloc():
    rows = [('MLAQ 基线', [('o3', 666, '发生在已认证状态（此前 case 已证明最优）'), ('o1', 332, '发生在其余状态')], '失败撞上限 22/29'),
            ('VDN v7', [('o3', 491, '发生在已认证状态（此前 case 已证明最优）'), ('o1', 372, '发生在其余状态')], '11/29'),
            ('LangMARL v3', [('o3', 270, '发生在已认证状态（此前 case 已证明最优）'), ('o1', 324, '发生在其余状态')], '20/20'),
            ('LangMARL v4', [('o3', 235, '发生在已认证状态（此前 case 已证明最优）'), ('o1', 290, '发生在其余状态')], '12/13')]
    return seg_rows(rows, [('o3', '发生在已认证状态'), ('o1', '发生在其余状态')],
                    'LLM 扩展有多少花在已经证明最优的状态上',
                    '每条横条是一个完整实验的全部 LLM 扩展；右侧是最终失败的 case 中撞上临时树 40 节点上限的个数。',
                    'fig-alloc', '已认证状态的最优后续已在记忆里，在那里调用 LLM 最多与已知走法持平。改进点二就是在这些状态上不再调用 LLM。')


# ---------------------------------------------------------------- C7 first-try anatomy (stacked counts)
def chart_anatomy():
    rows = [('MLAQ 基线', 26, 6, 15), ('VDN v4', 23, 9, 17), ('VDN v7', 21, 2, 16), ('LangMARL v3', 20, 6, 17), ('LangMARL v4', 20, 4, 16)]
    mx = 50
    out = []
    for name, a, b, c in rows:
        tot = a + b + c
        segs = []
        for key, v, desc in (('acc', a, '第一处错步在“必须交接”的状态'), ('g1', b, '第一处错步时有机械臂空闲'), ('g2', c, '其余绕路')):
            if v:
                segs.append(f'<span class="sg {key}" style="width:{v / mx * 100:.2f}%" tabindex="0" data-tip="{esc(f"{v} 个" + chr(10) + desc + chr(10) + name)}">{v if v >= 5 else ""}</span>')
        out.append(f'<div class="sr"><div class="sr-l">{esc(name)}</div><div class="sr-b sr-abs">{"".join(segs)}</div><div class="sr-t">共 {tot} 个</div></div>')
    axis = ''.join(f'<span style="--p:{v / mx}">{v}</span>' for v in (0, 10, 20, 30, 40, 50))
    return f'''<figure class="fig viz" id="fig-anatomy">
  <p class="fig-t">第一次执行非最优时，第一处错步在哪里</p>
  <p class="fig-s">每条横条是该版本第一次执行没达到最优的 case 数，按第一处非最优步所在状态的类型分段（单位：case）。</p>
  <div class="legend"><span><i class="sw acc"></i>必须交接的状态</span><span><i class="sw g1"></i>有机械臂空闲</span><span><i class="sw g2"></i>绕路</span></div>
  <div class="srows">{''.join(out)}<div class="sr sr-ax" aria-hidden="true"><div></div><div class="sr-b sr-abs">{axis}</div><div></div></div></div>
  <figcaption>每个版本都有约一半错在必须交接的状态。评审只在 case 内起作用，下一个 case 的第一次执行仍从三人对话开始，所以首优提升有限。</figcaption>
</figure>'''


# ---------------------------------------------------------------- C9 validation in progress
def chart_validation():
    out = subprocess.run(['python3', f'{ROOT}/analysis/compare_val_20261127.py', '--partial'], capture_output=True, text=True).stdout
    names = {'L4+cert': ('W1 LangMARL v4 + 认证', 'LangMARL v4'), 'L4+plan': ('W2 LangMARL v5', 'LangMARL v4'),
             'MLAQ+cert': ('W3 MLAQ + 认证', 'MLAQ 基线'), 'MLAQ+tipfix': ('F1 MLAQ 提示修正', 'MLAQ 基线'),
             'L4-nohint': ('F2 LangMARL v4 去评审规则', 'LangMARL v4')}
    order = ['L4+plan', 'L4+cert', 'MLAQ+cert', 'MLAQ+tipfix', 'L4-nohint']
    rows = {}
    for line in out.splitlines():
        m = re.match(r'(\S+) d(\d): n=(\d+)\s+final (\d+) vs (\d+) \(wins \[([^\]]*)\] losses \[([^\]]*)\]\)\s+first (\d+) vs (\d+) \((\d+):(\d+)\)\s+'
                     r'LLM calls (\d+) vs (\d+) \(([+-]\d+)%\)\s+cap hits (\d+) vs (\d+)', line)
        if m:
            g = m.groups()
            rows[(g[0], int(g[1]))] = dict(n=int(g[2]), fn=int(g[3]), fo=int(g[4]),
                                           wins=[x.strip() for x in g[5].split(',') if x.strip()],
                                           losses=[x.strip() for x in g[6].split(',') if x.strip()],
                                           calls_new=int(g[11]), calls_old=int(g[12]), pct=int(g[13]), cap_new=int(g[14]), cap_old=int(g[15]))
    now = datetime.now().strftime('%m/%d %H:%M')
    lines = []
    for key in order:
        for d in (4, 5):
            r = rows.get((key, d))
            label, ref = names[key]
            if r is None:
                lines.append(f'<div class="vr"><div class="vr-l">{esc(label)} · {d} 步</div><div class="vr-na">尚无完成的 case</div></div>')
                continue
            prog = r['n'] / 30
            w, l = len(r['wins']), len(r['losses'])
            dots = ''.join('<i class="dt pos"></i>' for _ in range(w)) + ''.join('<i class="dt neg"></i>' for _ in range(l))
            wl_tip = f'只有本批做到 {w} 个' + (f'（case {", ".join(r["wins"])}）' if w else '') + f'\n只有{ref}做到 {l} 个' + (f'（case {", ".join(r["losses"])}）' if l else '') + f'\n终优 {r["fn"]} 对 {r["fo"]}（同一批 {r["n"]} 个 case）'
            pct = max(-60, min(60, r['pct']))
            better = r['pct'] < 0
            calls_tip = f'{r["pct"]:+d}% LLM 调用\n{r["calls_new"]} 对 {r["calls_old"]}（同一批 {r["n"]} 个 case）\n撞上限 {r["cap_new"]} 对 {r["cap_old"]}'
            bar_style = f'--a:{min(0, pct) / 60:.4f};--b:{max(0, pct) / 60:.4f}'
            prog_tip = '已完成 %d/30 个 case' % r['n']
            lines.append(
                f'<div class="vr"><div class="vr-l">{esc(label)} · {d} 步<span class="vr-ref">对照 {esc(ref)}</span></div>'
                f'<div class="vr-prog" tabindex="0" data-tip="{esc(prog_tip)}"><i style="--p:{prog:.3f}"></i><span>{r["n"]}/30</span></div>'
                f'<div class="vr-wl" tabindex="0" data-tip="{esc(wl_tip)}">{dots}<span class="vr-wlt">{w}:{l}</span></div>'
                f'<div class="vr-calls" tabindex="0" data-tip="{esc(calls_tip)}"><div class="vr-trk"><i class="{"pos" if better else "neg"}" style="{bar_style}"></i></div><span>{r["pct"]:+d}%</span></div>'
                f'</div>')
    done = len(rows) == len(order) * 2 and all(r['n'] == 30 for r in rows.values())
    title = '热启动验证：每批与原批次逐 case 配对（已全部完成）' if done else f'进行中的验证：每批与原批次逐 case 配对（截至 {now}）'
    tail = '每批 30 个 case，全部完成。' if done else '样本还在增加，只能看方向。'
    return f'''<figure class="fig viz" id="fig-val">
  <p class="fig-t">{title}</p>
  <p class="fig-s">进度条是已完成的 case 数；圆点是终优只有一方做到的 case（蓝 = 只有本批做到，红 = 只有对照做到）；右列是同一批 case 上 LLM 调用的变化，向左（蓝）为更少，向右（红）为更多，刻度 ±60%。{tail}</p>
  <div class="legend"><span><i class="sw sw-pos dotk"></i>只有本批做到 / 调用更少</span><span><i class="sw sw-neg dotk"></i>只有对照做到 / 调用更多</span></div>
  <div class="vrows"><div class="vr vr-h" aria-hidden="true"><div>批次</div><div>已完成</div><div>终优输赢（本批:对照）</div><div>LLM 调用变化（← 更少 · 更多 →）</div></div>{''.join(lines)}</div>
</figure>'''


# ---------------------------------------------------------------- C10 spending over time
def chart_cost():
    pts = []
    for line in open(f'{ROOT}/logs/quota_readings.txt'):
        m = re.match(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) total_used (\d+)', line)
        if m:
            note = line.split(')', 1)[1].strip() if ')' in line else ''
            pts.append((datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S'), int(m.group(2)) / 500000, note))
    t0 = pts[0][0]
    hours = [(p[0] - t0).total_seconds() / 3600 for p in pts]
    W, H, L, R, T, B = 1100, 300, 64, 1040, 18, 252
    ymax = 50 * (int(max(p[1] for p in pts) / 50) + 1)
    X = lambda h: L + h / hours[-1] * (R - L)
    Y = lambda v: B - v / ymax * (B - T)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="ct-t ct-d" class="lnc">', '<title id="ct-t">累计额度</title>',
             '<desc id="ct-d">额度读数随时间累计的美元数，读数记录见附录所述日志。</desc>']
    for v in range(0, ymax + 1, 50):
        parts.append(f'<line class="gridl" x1="{L}" y1="{Y(v):.1f}" x2="{R}" y2="{Y(v):.1f}"/>')
        parts.append(f'<text class="tx-tick" x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">${v}</text>')
    day = t0.replace(hour=0, minute=0, second=0)
    while day <= pts[-1][0]:
        h = (day - t0).total_seconds() / 3600
        if 0 <= h <= hours[-1]:
            parts.append(f'<line class="axisl" x1="{X(h):.1f}" y1="{B}" x2="{X(h):.1f}" y2="{B + 5}"/>')
            parts.append(f'<text class="tx-tick" x="{X(h):.1f}" y="{B + 19}" text-anchor="middle">{day.month}/{day.day}</text>')
        day = day + timedelta(days=1)
    area = f'{X(hours[0]):.1f},{B} ' + ' '.join(f'{X(h):.1f},{Y(p[1]):.1f}' for h, p in zip(hours, pts)) + f' {X(hours[-1]):.1f},{B}'
    parts.append(f'<polygon class="area k-lang" points="{area}"/>')
    parts.append(f'<polyline class="ln k-lang" points="{" ".join(f"{X(h):.1f},{Y(p[1]):.1f}" for h, p in zip(hours, pts))}"/>')
    for h, p in zip(hours, pts):
        tip = f'${p[1]:.2f}\n{p[0].strftime("%m/%d %H:%M")}\n{p[2]}'
        parts.append(f'<g class="ptg" tabindex="0" data-tip="{esc(tip)}"><circle class="hit" cx="{X(h):.1f}" cy="{Y(p[1]):.1f}" r="12"/>'
                     f'<circle class="pt k-lang" cx="{X(h):.1f}" cy="{Y(p[1]):.1f}" r="4"/></g>')
    parts.append(f'<text class="tx-val" x="{X(hours[-1]) - 8:.1f}" y="{Y(pts[-1][1]) - 10:.1f}" text-anchor="end">${pts[-1][1]:.0f}</text>')
    parts.append('</svg>')
    rows = ''.join(f'<tr><td>{p[0].strftime("%m/%d %H:%M")}</td><td class="n">{p[1]:.2f}</td><td>{esc(p[2])}</td></tr>' for p in pts)
    return f'''<figure class="fig viz" id="fig-cost">
  <p class="fig-t">累计额度（美元）</p>
  <p class="fig-s">gpt-6.1-sol 额度读数，11/25 起；500,000 额度单位 = 1 美元。悬停圆点可看当时在跑什么。</p>
  <div class="scroll">{''.join(parts)}</div>
  <details class="tv"><summary>表格：全部额度读数</summary><div class="tw"><table class="tbl-mid"><thead><tr><th scope="col">时间</th><th scope="col" class="n">累计美元</th><th scope="col">当时状态</th></tr></thead><tbody>{rows}</tbody></table></div></details>
</figure>'''


# ---------------------------------------------------------------- C11 2x2 ablation on the full runs
AB_KEYS = {BASE: 'base', 'LangMARL v4': 'L4', 'v4 + 认证': 'L4c', 'LangMARL v5': 'v5', FINAL: 'v5c', FINAL2: 'v5c2'}
AB_NAMES = ['LangMARL v4', 'v4 + 认证', 'LangMARL v5', FINAL, FINAL2]
ZERO = '<span class="vr-zero">无差别</span>'


def full_log_cases(log):
    """(difficulty, case) -> [LLM calls, hit the 40-node cap] from a full-run log; cases are numbered within each difficulty."""
    per, idx, cur = {}, -1, None
    for line in open(f'{ROOT}/logs/{log}', errors='ignore'):
        m = re.match(r'=+ Case (\d+) starts =+', line)
        if m:
            idx += 1
            acc, d = 0, len(SIZES)
            for dd, n in enumerate(SIZES, 1):
                if idx < acc + n:
                    d = dd
                    break
                acc += n
            cur = (d, int(m.group(1)))
            per[cur] = [0, False]
        elif cur is None:
            continue
        elif line.startswith('Time elapsed:'):
            per[cur][0] += 1
        elif 'temporary language tree is too large' in line:
            per[cur][1] = True
    return per


def api_tokens(batch):
    """Real API input/output tokens summed from the per-case usage counters (None when the batch did not record them)."""
    tin = tout = 0
    seen = False
    for p in glob.glob(f'{DATA}{batch}/run_*/case_*/case_result.json'):
        tf = json.load(open(p)).get('trajectory_feedback') or {}
        if isinstance(tf, str):
            tf = ast.literal_eval(tf)
        for part in (tf.get('usage') or {}).values():
            seen = True
            tin += part.get('input_tokens', 0)
            tout += part.get('output_tokens', 0)
    return (tin, tout) if seen else None


def p_txt(p):
    return 'p<0.001' if p < 0.001 else f'p={p:.3f}'


def case_txt(ks):
    return '、'.join(f'{d} 步 case {c}' for d, c in ks) or '无'


def ab_panel(title, vals, lo, hi, ticks, full, fv, unit):
    """One small multiple: x = without / with certification; one line per base (v4, v5). vals: name -> number."""
    W, H, L, T, B_ = 420, 214, 56, 14, 172
    X0, X1 = 150, 300
    Y = lambda v: B_ - (v - lo) / (hi - lo) * (B_ - T)
    mean2 = (vals[FINAL] + vals[FINAL2]) / 2
    aria = (f'{title}：不加认证时 v4 {fv(vals["LangMARL v4"])}、v5 {fv(vals["LangMARL v5"])}；加认证时 v4 {fv(vals["v4 + 认证"])}、'
            f'v5 两次 {fv(vals[FINAL])} 和 {fv(vals[FINAL2])}')
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">']
    for t in ticks:
        parts.append(f'<line class="gridl" x1="{L}" y1="{Y(t):.1f}" x2="{W - 6}" y2="{Y(t):.1f}"/>')
        parts.append(f'<text class="tx-tick" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{fv(t)}</text>')
    if full is not None:
        parts.append(f'<line class="fullr" x1="{L}" y1="{Y(full):.1f}" x2="{W - 6}" y2="{Y(full):.1f}"/>')
        parts.append(f'<text class="tx-tick" x="{L - 8}" y="{Y(full) + 4:.1f}" text-anchor="end">{fv(full)}</text>')
    for x, t in ((X0, '不加认证'), (X1, '加认证')):
        parts.append(f'<text class="tx-tick" x="{x}" y="{B_ + 24}" text-anchor="middle">{t}</text>')
    v4a, v4b, v5a = vals['LangMARL v4'], vals['v4 + 认证'], vals['LangMARL v5']
    parts.append(f'<polyline class="ln k-lang" points="{X0 - 5},{Y(v4a):.1f} {X1 - 5},{Y(v4b):.1f}"/>')
    parts.append(f'<polyline class="ln k-new" points="{X0 + 5},{Y(v5a):.1f} {X1 + 5},{Y(mean2):.1f}"/>')
    if vals[FINAL] != vals[FINAL2]:
        parts.append(f'<line class="rng k-new" x1="{X1 + 5}" y1="{Y(vals[FINAL]):.1f}" x2="{X1 + 5}" y2="{Y(vals[FINAL2]):.1f}"/>')
    dots = [('LangMARL v4', X0 - 5, v4a, 'k-lang', '无多步修正计划、不加认证'),
            ('v4 + 认证', X1 - 5, v4b, 'k-lang', '无多步修正计划、加认证'),
            ('LangMARL v5', X0 + 5, v5a, 'k-new', '有多步修正计划、不加认证'),
            (FINAL, X1 + 5, vals[FINAL], 'k-new', '有多步修正计划、加认证（第一次运行）'),
            (FINAL2, X1 + 5, vals[FINAL2], 'k-new', '有多步修正计划、加认证（第二次运行）')]
    for name, x, v, key, desc in dots:
        tip = f'{fv(v)}{unit} · {name}\n{desc}\n{title}'
        parts.append(f'<g class="ptg" tabindex="0" data-tip="{esc(tip)}"><circle class="hit" cx="{x}" cy="{Y(v):.1f}" r="11"/>'
                     f'<circle class="pt {key}" cx="{x}" cy="{Y(v):.1f}" r="4.5"/></g>')
    left = sorted([(Y(v4a), f'v4 {fv(v4a)}'), (Y(v5a), f'v5 {fv(v5a)}')])
    pair = fv(vals[FINAL]) if vals[FINAL] == vals[FINAL2] else f'{fv(vals[FINAL])}、{fv(vals[FINAL2])}'
    right = sorted([(Y(v4b), f'v4 {fv(v4b)}'), (Y(mean2), f'v5 {pair}')])
    for side, x, anchor in ((left, X0 - 16, 'end'), (right, X1 + 16, 'start')):
        ys, prev = [], None
        for y, _ in side:  # nudge labels apart vertically, then keep them above the x-axis labels
            y = y + 4
            if prev is not None and y - prev < 15:
                y = prev + 15
            ys.append(y)
            prev = y
        shift = max(0, ys[-1] - (B_ + 4))
        for y, (_, text) in zip(ys, side):
            parts.append(f'<text class="tx-lab" x="{x}" y="{y - shift:.1f}" text-anchor="{anchor}">{esc(text)}</text>')
    parts.append('</svg>')
    return f'<div class="sm"><p class="sm-t">{esc(title)}</p>{"".join(parts)}</div>'


def chart_ablation():
    out = f'{ROOT}/analysis/compare_full_20261128.json'
    subprocess.run(['python3', f'{ROOT}/analysis/compare_full_20261128.py', '--json', out], capture_output=True, text=True, check=True)
    J = json.load(open(out))
    B, P = J['batches'], J['pairs']
    batch_of = dict(FULL)
    get = lambda n, key: B[AB_KEYS[n]][key]
    many = [k for k in CASES if HANDOFFS[k] >= 2]
    one = [k for k in CASES if HANDOFFS[k] == 1]
    logs = {n: full_log_cases(FULL_LOGS[n]) for n in AB_NAMES}
    tok = {n: api_tokens(batch_of[n]) for n in [BASE] + AB_NAMES}
    final = {n: get(n, 'final') for n in AB_NAMES}
    hand2 = {n: get(n, 'final_by_handoff')[2] for n in AB_NAMES}
    calls = {n: get(n, 'calls') for n in AB_NAMES}
    cap = {n: get(n, 'cap') for n in AB_NAMES}
    num = lambda v: f'{v:,}'
    panels = [ab_panel(f'终优（满分 {len(CASES)}）', final, 140, len(CASES), [140, 145, 150, 155], len(CASES), num, ' 个'),
              ab_panel(f'需 2–3 次交接的 {len(many)} 个 case 中做到', hand2, 0, len(many), [0, 4, 8], len(many), num, ' 个'),
              ab_panel('LLM 调用（次）', calls, 0, 5000, [0, 1000, 2000, 3000, 4000, 5000], None, num, ' 次'),
              ab_panel('撞上 40 节点上限的 case', cap, 0, 15, [0, 5, 10, 15], None, num, ' 个')]
    key2name = {v: k for k, v in AB_KEYS.items()}
    rows = []
    for a, b in [('v5c', 'L4'), ('v5c2', 'L4'), ('v5c', 'v5'), ('v5c2', 'v5'), ('v5c', 'L4c'), ('v5c2', 'L4c'),
                 ('v5', 'L4'), ('L4c', 'L4'), ('v5c2', 'v5c')]:
        r = P[f'{a}_vs_{b}']['final']
        wins, losses = [tuple(x) for x in r['wins']], [tuple(x) for x in r['losses']]
        A, Bn = key2name[a], key2name[b]
        tip = f'只有 {A} 做到 {len(wins)} 个：{case_txt(wins)}\n只有 {Bn} 做到 {len(losses)} 个：{case_txt(losses)}\n双侧符号检验 {p_txt(r["p"])}'
        dots = ''.join('<i class="dt pos"></i>' for _ in wins) + ''.join('<i class="dt neg"></i>' for _ in losses)
        rows.append(f'<div class="pr"><div class="pr-l">{esc(A)} <span class="pr-vs">对</span> {esc(Bn)}</div>'
                    f'<div class="vr-wl" tabindex="0" data-tip="{esc(tip)}">{dots or ZERO}'
                    f'<span class="vr-wlt">{len(wins)}:{len(losses)}</span></div><div class="pr-p">{p_txt(r["p"])}</div></div>')
    pr = lambda a, b: P[f'{a}_vs_{b}']['final']
    wl = lambda a, b: f'{len(pr(a, b)["wins"])}:{len(pr(a, b)["losses"])}'
    v5_fail = [k for k in CASES if RES['LangMARL v5'][k][1] != k[0]]
    v5_fail_cap = sum(logs['LangMARL v5'].get(k, [0, False])[1] for k in v5_fail)
    rep = [tuple(x) for x in pr('v5c2', 'v5c')['losses']]
    rep_cap = sum(logs[FINAL2].get(k, [0, False])[1] for k in rep)
    rep_extra = sorted(set(RES[FINAL2][k][1] - k[0] for k in rep))
    pct = lambda a, b: f'{(calls[a] - calls[b]) / calls[b] * 100:+.0f}%'.replace('-', '−')
    caption = (f'只加认证（v4 + 认证）：终优 {final["v4 + 认证"]} 对 {final["LangMARL v4"]}（{wl("L4c", "L4")}，{p_txt(pr("L4c", "L4")["p"])}），'
               f'LLM 调用 {calls["v4 + 认证"]:,} 对 {calls["LangMARL v4"]:,}（{pct("v4 + 认证", "LangMARL v4")}）。'
               f'只加多步修正计划（LangMARL v5）：终优 {final["LangMARL v5"]}（{wl("v5", "L4")}），需 2–3 次交接的 case {hand2["LangMARL v5"]} 对 {hand2["LangMARL v4"]}；'
               f'它的 {len(v5_fail)} 个失败中 {v5_fail_cap} 个撞上 40 节点上限。两者都加：两次运行终优 {final[FINAL]}、{final[FINAL2]}，'
               f'对只加计划 {wl("v5c", "v5")}、{wl("v5c2", "v5")}，对只加认证 {wl("v5c", "L4c")}、{wl("v5c2", "L4c")}；LLM 调用 {calls[FINAL]:,}、{calls[FINAL2]:,}'
               f'（对只加计划 {pct(FINAL, "LangMARL v5")}、{pct(FINAL2, "LangMARL v5")}），都没有撞上限。'
               f'两次运行相差 {len(rep)} 个 case（{case_txt(rep)}），都需要 2–3 次交接；第二次在这些 case 上撞上限 {rep_cap} 次，'
               f'最终多走 {"、".join(map(str, rep_extra))} 步。悬停圆点与配对行可看数值和 case 编号。')
    trs = []
    for n in [BASE] + AB_NAMES:
        bb = B[AB_KEYS[n]]
        plan = '有' if n in ('LangMARL v5', FINAL, FINAL2) else '—' if n == BASE else '无'
        cert = '有' if n in ('v4 + 认证', FINAL, FINAL2) else '无'
        t = tok[n]
        tin = f'{t[0] / 1e6:.2f}M' if t else '—'
        tout = f'{t[1] / 1e6:.2f}M' if t else '—'
        em = ' class="em"' if n == FINAL else ''
        trs.append(f'<tr{em}><th scope="row">{esc(n)}</th><td class="c">{plan}</td><td class="c">{cert}</td><td class="n">{bb["first"]}</td>'
                   f'<td class="n">{bb["final"]}</td><td class="n">{bb["final_by_handoff"][1]}/{len(one)}</td><td class="n">{bb["final_by_handoff"][2]}/{len(many)}</td>'
                   f'<td class="n">{bb["final_by_handoff"][0]}/{len(CASES) - len(one) - len(many)}</td><td class="n">{bb["steps"]}</td>'
                   f'<td class="n">{bb["calls"]:,}</td><td class="n">{bb["cap"]}</td><td class="n">{tin}</td><td class="n">{tout}</td></tr>')
    return f'''<figure class="fig viz" id="fig-ablation">
  <p class="fig-t">2×2 消融：多步修正计划 × 价值认证探索</p>
  <p class="fig-s">gpt 完整实验，{len(CASES)} 个 case，从空记忆开始，原提示。底座是 LangMARL v4；横轴是是否加价值认证探索，两条线分别是不加 / 加多步修正计划（v4、v5）。“v5 + 认证”跑了两次，两个点都画出、用竖线相连，折线连到两次的平均。四个小图各用自己的纵轴。</p>
  <div class="legend"><span><i class="sw lkey k-lang"></i>无多步修正计划（v4 底座）</span><span><i class="sw lkey k-new"></i>有多步修正计划（v5）</span></div>
  <div class="smx ab">{''.join(panels)}</div>
  <p class="fig-t ab-h">逐 case 配对（终优）</p>
  <p class="fig-s">蓝点 = 只有前者做到最优的 case，红点 = 只有后者做到；右列为双侧符号检验 p。</p>
  <div class="vrows">{''.join(rows)}</div>
  <figcaption>{caption}</figcaption>
  <details class="tv"><summary>表格：四格与基线的全部数字</summary>
    <div class="tw"><table class="tbl-fit"><thead><tr><th scope="col">完整实验</th><th scope="col" class="c">多步修正计划</th><th scope="col" class="c">价值认证</th><th scope="col" class="n">首优</th><th scope="col" class="n">终优</th><th scope="col" class="n">需 1 次交接</th><th scope="col" class="n">需 2–3 次</th><th scope="col" class="n">无需交接</th><th scope="col" class="n">终步数合计</th><th scope="col" class="n">LLM 调用</th><th scope="col" class="n">撞上限</th><th scope="col" class="n">输入 token</th><th scope="col" class="n">输出 token</th></tr></thead><tbody>{''.join(trs)}</tbody></table></div>
  </details>
</figure>'''


# ---------------------------------------------------------------- CSS
CSS = r'''/*viz-css*/
:root{--acc:#257de0;--pos:#257de0;--neg:#ec4647;--mute:#8f9eb9;--o1:#84b9f3;--o2:#257de0;--o3:#0f4a96;--o1-ink:#10141a;--o2-ink:#ffffff;--o3-ink:#ffffff;--g1:#c9d0db;--g2:#8f9eb9;--g-ink:#10141a;--oc-first:var(--surface-2);--oc-retry:#8f9eb9;--oc-fail:#394c70;--acc-ink:#ffffff}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--acc:#338ced;--pos:#338ced;--neg:#eb6263;--mute:#475b7d;--o1:#1757ac;--o2:#338ced;--o3:#9dc8f7;--o1-ink:#ffffff;--o2-ink:#10141a;--o3-ink:#10141a;--g1:#38404c;--g2:#5f6878;--g-ink:#e6e9ef;--oc-retry:#475b7d;--oc-fail:#a8b8d5;--acc-ink:#10141a}}
:root[data-theme="dark"]{--acc:#338ced;--pos:#338ced;--neg:#eb6263;--mute:#475b7d;--o1:#1757ac;--o2:#338ced;--o3:#9dc8f7;--o1-ink:#ffffff;--o2-ink:#10141a;--o3-ink:#10141a;--g1:#38404c;--g2:#5f6878;--g-ink:#e6e9ef;--oc-retry:#475b7d;--oc-fail:#a8b8d5;--acc-ink:#10141a}
.viz .scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.viz svg{display:block;width:100%;height:auto}
.viz svg text{font-family:var(--font-sans)}
.viz .mx{min-width:900px}
.viz .lnc{min-width:820px}
.tx-head{fill:var(--ink-2);font-size:12px;font-weight:600}
.tx-row{fill:var(--ink-2);font-size:12px}
.tx-strong{fill:var(--ink);font-weight:600}
.tx-tick{fill:var(--ink-3);font-size:12px;font-variant-numeric:tabular-nums}
.tx-val{fill:var(--ink);font-size:12.5px;font-weight:600;font-variant-numeric:tabular-nums}
.gridl{stroke:var(--rule);stroke-width:1}
.axisl{stroke:var(--rule-2);stroke-width:1}
.mk{fill:var(--ink-2)}
.mk-key{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--ink-2);margin-right:2px}
.oc{stroke:var(--surface);stroke-width:0}
.oc-first{fill:var(--oc-first)}.oc-retry{fill:var(--oc-retry)}.oc-fail{fill:var(--oc-fail)}
.oc:hover{stroke:var(--ink);stroke-width:1.5}
.sw.oc-sw{width:12px;height:12px;border-radius:3px}
.sw.oc-sw.oc-first{background:var(--oc-first);box-shadow:inset 0 0 0 1px var(--rule-2)}.sw.oc-sw.oc-retry{background:var(--oc-retry)}.sw.oc-sw.oc-fail{background:var(--oc-fail)}
.sw.sw-pos{background:var(--pos)}.sw.sw-neg{background:var(--neg)}.sw.sw-acc,.sw.acc{background:var(--acc)}.sw.sw-mute{background:var(--mute)}
.sw.o1{background:var(--o1)}.sw.o2{background:var(--o2)}.sw.o3{background:var(--o3)}.sw.g1{background:var(--g1)}.sw.g2{background:var(--g2)}
.sw.dotk{border-radius:50%}
.c-pos{fill:var(--pos)}.c-neg{fill:var(--neg)}
.bar-hit:hover,.bar-hit:focus-visible{opacity:.8;outline:none}
.smx{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,17rem),1fr));gap:.75rem 1.5rem}
.sm{min-width:0}
.sm-t{font-size:.875rem;font-weight:600;color:var(--ink);margin:0 0 .1rem}
.sm-n{font-weight:500;color:var(--ink-2);font-variant-numeric:tabular-nums;margin-left:.35rem}
.ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.ln.dot{stroke-dasharray:0.1 5}
.k-lang.ln{stroke:var(--fam-lang)}.k-vdn.ln{stroke:var(--fam-vdn)}.k-base.ln{stroke:var(--fam-base)}.k-paper.ln{stroke:var(--ink-3)}
.pt{stroke:var(--surface);stroke-width:2}
.k-lang.pt{fill:var(--fam-lang)}.k-vdn.pt{fill:var(--fam-vdn)}.k-base.pt{fill:var(--fam-base)}.k-paper.pt{fill:var(--ink-3)}
.area.k-lang{fill:var(--fam-lang);fill-opacity:.1;stroke:none}
.ptg .hit{fill:transparent}
.ptg:hover .pt,.ptg:focus-visible .pt{stroke:var(--ink);stroke-width:2}
.ptg:focus-visible{outline:none}
.xg .xband{fill:transparent}
.xg .xline{stroke:var(--edge);stroke-width:1;opacity:0}
.xg:hover .xline,.xg:focus-visible .xline{opacity:1}
.xg:focus-visible{outline:none}
.sw.lkey{width:18px;height:0;border-radius:0;background:none;border-top:2px solid var(--ink-3)}
.sw.lkey.k-lang{border-top-color:var(--fam-lang)}.sw.lkey.k-vdn{border-top-color:var(--fam-vdn)}.sw.lkey.k-base{border-top-color:var(--fam-base)}.sw.lkey.dot{border-top-style:dotted}
.viz-pair{margin:1.25rem 0}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,24rem),1fr));gap:1rem}
.pair .rb{margin:0}
.pair .board{max-width:none}
.board .lab[data-tip]{cursor:help;text-decoration:underline dotted var(--rule-2);text-underline-offset:.2em}
.hbars{display:grid;gap:.35rem}
.hb-g{font-size:.8125rem;font-weight:600;color:var(--ink-2);margin:.6rem 0 .1rem}
.hb-g:first-child{margin-top:0}
.hb{display:grid;grid-template-columns:minmax(9rem,19rem) minmax(0,1fr) 6.2rem;gap:.75rem;align-items:center;font-size:.8125rem;border-radius:3px}
.hb:hover,.hb:focus-visible{background:var(--surface-2)}
.hb-l{color:var(--ink);line-height:1.4}
.hb-trk{position:relative;height:1.5rem;background-image:linear-gradient(to right,var(--rule) 1px,transparent 1px);background-size:25% 100%}
.hb-bar{position:absolute;left:0;top:50%;transform:translateY(-50%);height:14px;width:calc(var(--p) * 100%);border-radius:0 4px 4px 0}
.hb-bar.acc{background:var(--acc)}.hb-bar.mute{background:var(--mute)}
.hb-v{text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.hb-ax .hb-trk{height:1.2rem;background:none;border-top:1px solid var(--rule-2)}
.hb-ax span,.sr-ax span{position:absolute;top:.15rem;transform:translateX(-50%);left:calc(var(--p) * 100%);font-size:.72rem;color:var(--ink-3);font-variant-numeric:tabular-nums}
.hb-ax span:first-child,.sr-ax span:first-child{transform:none}
.hb-ax span:last-child,.sr-ax span:last-child{transform:translateX(-100%)}
.srows{display:grid;gap:.55rem}
.sr{display:grid;grid-template-columns:minmax(7rem,11rem) minmax(0,1fr) 7.5rem;gap:.75rem;align-items:center;font-size:.8125rem}
.sr-l{color:var(--ink);line-height:1.4}
.sr-t{color:var(--ink-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.sr-b{display:flex;gap:2px;height:28px;min-width:0}
.sr-b.sr-abs{position:relative}
.sg{display:flex;align-items:center;padding:0 .45rem;border-radius:4px;font-size:.75rem;font-weight:600;white-space:nowrap;overflow:visible;min-width:0}
.sg:hover,.sg:focus-visible{filter:brightness(1.12);outline:none}
.sg.o1{background:var(--o1);color:var(--o1-ink)}.sg.o2{background:var(--o2);color:var(--o2-ink)}.sg.o3{background:var(--o3);color:var(--o3-ink)}
.sg.acc{background:var(--acc);color:var(--acc-ink)}.sg.g1{background:var(--g1);color:var(--g-ink)}.sg.g2{background:var(--g2);color:var(--g-ink)}
.sr-ax .sr-b{height:1.2rem;border-top:1px solid var(--rule-2)}
.vrows{display:grid;gap:.3rem}
.vr{display:grid;grid-template-columns:minmax(9rem,15rem) 7rem minmax(6rem,1fr) minmax(9rem,1.3fr);gap:.75rem;align-items:center;font-size:.8125rem;padding:.15rem 0;border-bottom:1px solid var(--rule)}
.vr-h{font-size:.75rem;color:var(--ink-3);border-bottom:1px solid var(--rule-2)}
.vr-l{color:var(--ink);line-height:1.35}
.vr-ref{display:block;font-size:.72rem;color:var(--ink-3)}
.vr-na{grid-column:2 / -1;color:var(--ink-3)}
.vr-prog{position:relative;display:flex;align-items:center;gap:.4rem}
.vr-prog i{display:block;flex:1;height:6px;border-radius:3px;background:linear-gradient(to right,var(--ink-3) calc(var(--p) * 100%),var(--surface-2) 0)}
.vr-prog span{font-variant-numeric:tabular-nums;color:var(--ink-2);font-size:.75rem}
.vr-wl{display:flex;flex-wrap:wrap;align-items:center;gap:3px}
.dt{display:inline-block;width:9px;height:9px;border-radius:50%}
.dt.pos{background:var(--pos)}.dt.neg{background:var(--neg)}
.vr-wlt{margin-left:.35rem;font-variant-numeric:tabular-nums;color:var(--ink-2);font-size:.75rem}
.vr-zero{color:var(--ink-3);font-size:.75rem}
.vr-calls{display:grid;grid-template-columns:minmax(0,1fr) 3.2rem;gap:.4rem;align-items:center}
.vr-trk{position:relative;height:12px;background:linear-gradient(to right,transparent calc(50% - .5px),var(--rule-2) calc(50% - .5px),var(--rule-2) calc(50% + .5px),transparent calc(50% + .5px))}
.vr-trk i{position:absolute;top:1px;bottom:1px;left:calc(50% + var(--a) * 50%);right:calc(50% - var(--b) * 50%);border-radius:3px}
.vr-trk i.pos{background:var(--pos)}.vr-trk i.neg{background:var(--neg)}
.vr-calls span{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink-2);font-size:.75rem}
.vr-prog:hover,.vr-wl:hover,.vr-calls:hover,.vr-prog:focus-visible,.vr-wl:focus-visible,.vr-calls:focus-visible{background:var(--surface-2);outline:none;border-radius:3px}
details.tv{margin-top:.75rem;font-size:.8125rem}
details.tv summary{cursor:pointer;color:var(--ink-2)}
details.tv .tw{margin-top:.5rem}
.k-new.ln{stroke:var(--fam-new)}.k-new.pt{fill:var(--fam-new)}
.ln.dash{stroke-dasharray:7 5}
.sw.lkey.k-new{border-top-color:var(--fam-new)}.sw.lkey.dash{border-top-style:dashed}
.rng{stroke-width:2;stroke-linecap:round}.rng.k-new{stroke:var(--fam-new)}
.fullr{stroke:var(--rule-2);stroke-width:1;stroke-dasharray:3 3}
.tx-lab{fill:var(--ink);font-size:12px;font-variant-numeric:tabular-nums}
.smx.ab{grid-template-columns:repeat(auto-fit,minmax(min(100%,22rem),1fr))}
.ab-h{margin-top:1.1rem}
.pr{display:grid;grid-template-columns:minmax(10rem,19rem) minmax(0,1fr) 4.6rem;gap:.75rem;align-items:center;font-size:.8125rem;padding:.2rem 0;border-bottom:1px solid var(--rule)}
.pr-l{color:var(--ink);line-height:1.4}.pr-vs{color:var(--ink-3)}
.pr-p{text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums;font-size:.75rem;white-space:nowrap}
@media (max-width:720px){
  .hb{grid-template-columns:minmax(0,1fr) 5.6rem;}
  .hb-l{grid-column:1 / -1}
  .hb-ax>div:first-child{display:none}
  .sr{grid-template-columns:minmax(0,1fr) 5.4rem}
  .sr-l{grid-column:1 / -1}
  .sr-ax>div:first-child{display:none}
  .vr{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
  .vr-l{grid-column:1 / -1}
  .vr-h{display:none}
  .pr{grid-template-columns:minmax(0,1fr) 4.4rem}
  .smx.ab .tx-lab,.smx.ab .tx-tick{font-size:14.5px}
  .pr-l{grid-column:1 / -1}
}
/*/viz-css*/
'''


# ---------------------------------------------------------------- splice into the page
ANCHORS = [  # (name, anchor text, where) - where: 'after-para' (after the </p> that follows the anchor), 'after', 'before'
    ('matrix', '<p class="note">其他配对：', 'after-para'),
    ('paired', '<!--/viz:matrix-->', 'after'),
    ('lines', '<h3>按难度看终优</h3>', 'after'),
    ('case25', '<h3>验证步骤与判定标准</h3>', 'before'),
    ('probe', '<p class="cap" id="cap-7">', 'before'),
    ('target', '<p class="cap" id="cap-9">', 'before'),
    ('anatomy', '<p class="cap" id="cap-8">', 'before'),
    ('alloc', '<p class="cap" id="cap-10">', 'before'),
    ('val', '<p class="cap" id="cap-14">', 'before'),
    ('cost', '<p class="cap" id="cap-15">', 'before'),
    ('ablation', '<p class="cap" id="cap-ab">', 'before'),
]
BUILDERS = dict(matrix=chart_matrix, paired=chart_paired, lines=chart_lines, case25=chart_case25, probe=chart_probe,
                target=chart_targeting, anatomy=chart_anatomy, alloc=chart_alloc, val=chart_validation, cost=chart_cost,
                ablation=chart_ablation)


def splice(page):
    if '/*viz-css*/' in page:
        page = re.sub(r'/\*viz-css\*/.*?/\*/viz-css\*/\n', lambda m: CSS, page, flags=re.S)
    else:
        i = page.index('/* tooltip */')
        page = page[:i] + CSS + page[i:]
    for name, anchor, where in ANCHORS:
        block = f'<!--viz:{name}-->\n{BUILDERS[name]()}\n<!--/viz:{name}-->'
        if f'<!--viz:{name}-->' in page:
            page = re.sub(rf'<!--viz:{name}-->.*?<!--/viz:{name}-->', lambda m: block, page, flags=re.S)
            continue
        i = page.index(anchor)
        if where == 'after-para':
            j = page.index('</p>', i) + len('</p>')
        elif where == 'after':
            j = i + len(anchor)
        else:
            j = i
        page = page[:j] + '\n' + block + '\n' + page[j:]
    return page


if __name__ == '__main__':
    page = open(REPORT, encoding='utf-8').read()
    new = splice(page)
    open(REPORT, 'w', encoding='utf-8').write(new)
    print(f'wrote {REPORT}: {len(page)} -> {len(new)} chars; charts: {", ".join(n for n, _, _ in ANCHORS)}')
