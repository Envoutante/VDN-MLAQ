# VDN-MLAQ v5：可迁移的固定队友信用

从 [v4](../vdn_mlaq_v4/README.md) 派生（2026-11-25）。全局选边仍用完整状态个体表的和值 `Q_tot = ΣQ_i`，
团队 TD 学习与 v2/v4 相同。改动集中在"让谁去提出新动作"。

## 为什么改

用 gpt-6.1-sol 在 Sort 4 步、6 步上热启动运行 v4（11/25）时：

- v4 的统计按 `(目标, 完整状态, 基准联合动作, 智能体)` 记账。这样的组合几乎不会重复，135 次扩展中按历史改善率选人 0 次，
  41 次都是"该组合下每人先试一次"的冷启动。v4 的核心机制没有运行。
- 冷启动单人请求 41 次，记到改善 4 次（约 10%），说明"固定队友、只换一人"本身能产生更短路线。
- 同一批基线诊断中，非最优 case 里 72% 的 LLM 扩展只是重新提出永久记忆中已有的动作；v4 只在单人请求中排除了它们。

## 改了什么

1. **统计按"参与者组合"汇总**：可选组合是 3 个单人和 3 个两人组合（`Alice`、`Bob`、`Chad`、`Alice+Bob`、`Alice+Chad`、
   `Bob+Chad`）。改善次数按组合累计，跨状态、跨 case 共享，保存在 `lang_tree.pth` 的 `arm_stats`。
   每个组合先各试一次，之后按 `改善率 + sqrt(2 ln N / n)` 选择。v4 的逐状态统计照常记录，只用于分析。
2. **两人组合**：选中两人时，两人对话提出各自动作，第三人固定为基准动作。Sort 的最短路线常需要相邻两人在交接面板同步动作。
3. **所有请求都排除已知动作**：单人、两人和全员请求都把临时树与永久记忆中该状态已有的联合动作列为禁用，
   重复提案在调用检查器之前被退回。`case_result.json` 的 `known_action_rejections` 记录退回次数。

改善的判定、每五次扩展安排一次全员想象、无基准时全员想象，都与 v4 相同。日志关键字为 `v5 <mode>` 与 `v5 exploration result`，
mode 为 `arm_cold_start`、`arm_pending`、`arm_value`、`joint_no_anchor`、`joint_periodic`。

## 运行

```bash
ALG=vdn_mlaq_v5 SNAP=<基线 run_k/lang_tree.pth> START_OPT=<k+1> END_OPT=<k+1> \
  bash $D/scripts/run_warmstart.sh
```

也可用 `run_MLAQ.py` / `run_benchmark.py`（`--llm gpt-6.1-sol --no_video`）。环境资源文件与 v4 硬链接共享，请勿就地修改资源文件。
