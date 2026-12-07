"""Summarize a Sort batch: finished cases, first/final optimal counts per difficulty.

Usage: python batch_progress.py <batch_dir>
e.g.   python batch_progress.py /path/to/MARL_RSIHarness/VDN-MLAQ/data/sort_dialog/mlaq/20261124_1639_gpt61sol
"""
import glob
import json
import os
import sys
import time

PLANNED = {1: 20, 2: 28, 3: 30, 4: 30, 5: 30, 6: 24}   # first 30 cases per difficulty, 162 in total


def main(batch):
    tot = dict(done=0, first=0, final=0, steps=0, tokens_in=0, tokens_out=0)
    print(f"{'难度':<4}{'完成/计划':>10}{'首优':>6}{'终优':>6}  非最优 case（首次/最终步数）")
    for opt, planned in PLANNED.items():
        done = first = final = 0
        misses = []
        for d in sorted(glob.glob(os.path.join(batch, f"run_{opt - 1}", "case_*")),
                        key=lambda p: int(p.rsplit("_", 1)[1])):
            f = os.path.join(d, "case_result.json")
            if not os.path.isfile(f):
                continue
            r = json.load(open(f))
            if r.get("finished") is not True:
                continue
            done += 1
            s1, s2 = r.get("success_end_step"), r.get("end_step")
            first += s1 == opt
            final += s2 == opt
            tot["steps"] += s2 or 0
            tok = r.get("converge_token") or {}
            tot["tokens_in"] += sum(tok.get("input_token", []))
            tot["tokens_out"] += sum(tok.get("output_token", []))
            if s2 != opt:
                misses.append(f"{d.rsplit('_', 1)[1]}={s1}/{s2}")
        tot["done"] += done; tot["first"] += first; tot["final"] += final
        if done:
            print(f"{opt:<6}{done:>4}/{planned:<5}{first:>6}{final:>6}  {', '.join(misses) or '—'}")
    print(f"合计  {tot['done']:>4}/162  {tot['first']:>6}{tot['final']:>6}  "
          f"终步数合计 {tot['steps']}，token 输入 {tot['tokens_in']:,} 输出 {tot['tokens_out']:,}")
    results = glob.glob(os.path.join(batch, "run_*", "case_*", "case_result.json"))
    if results:
        newest = max(os.path.getmtime(p) for p in results)
        print(f"最近一次 case 结果写入：{time.strftime('%F %T', time.localtime(newest))}")


if __name__ == "__main__":
    main(sys.argv[1])
