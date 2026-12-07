# MLAQ + LangMARL v5 + 价值认证的探索分配（最终算法候选）

从 [v5](../mlaq_langmarl_v5/README.md) 派生（2026-11-28），把 [mlaq_langmarl_v4_cert](../mlaq_langmarl_v4_cert/README.md)
的"价值认证的探索分配"原样合入。只支持 Sort。方案见工作区 `方案_两个改进点_20261127.md`。

## 组成

- **改进点一（v4 + v5）**：评审给出逐人建议，并给出从第一处要改的步骤直到目标的多步修正路线；路线在下一次想象开始时
  逐步经检查器与状态预测器验证，通过的转移写入永久记忆，是否采用由价值迭代决定。
- **效率模块（cert）**：case 以标注最优步数完成时，认证其记忆最短路线上的状态；之后临时树里的已认证状态不再调用 LLM 扩展，
  直接接入记忆中的最短路线。

11/27 热启动验证（d4+d5，各 60 个 case，与原批次逐 case 配对）：v5 对 LangMARL v4 最终最优 55 vs 50（7:2），
交接 case 10/14 vs 4/14；cert 加在 v4 上 LLM 调用 −42%/−36%、撞 40 节点上限 0 vs 11，最终最优 48 vs 50。
本版本检验两者合并后是否同时保留 v5 的最优率和 cert 的省调用。

## 与 v5 的代码差异

只有 cert 的改动，与 mlaq_langmarl_v4_cert 相同：

1. 新增 `prompting/certified.py`（证书生成与在临时树中的使用）。
2. `prompting/lang_tree.py`：`certified` 表，`load()` 同时读取。
3. `prompting/dialog_model_prompter.py`：`fill_temp_lang_tree` 计算 UCB 前调用 `apply_to_temp_tree`；`case_reset` 清零 `cert_counts`。
   v5 的修正路线验证完成后会再调用一次 `fill_temp_lang_tree`，所以路线新加的虚拟节点同样受认证约束。
4. `runner/roco_runner.py`：case 以标注最优步数完成时认证起点出发的记忆最短路线，`case_result.json` 写入 `certified` 统计。

日志关键字：`v5 advised plan`、`cert:`。

## 运行

完整 162 case（从空记忆开始，gpt-6.1-sol，reasoning low，不录视频）：

```bash
cd algorithms/mlaq_langmarl_v5_cert
MUJOCO_GL=egl PYTHONUNBUFFERED=1 $D/envs/mlaq/bin/python -u run_benchmark.py --llm gpt-6.1-sol \
    --epoch mlaq_langmarl_v5_cert/<YYYYMMDD_HHMM>_gpt61sol_full --no_video
```

环境资源文件与 v5 硬链接共享，请勿就地修改资源文件。
