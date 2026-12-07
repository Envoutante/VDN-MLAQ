# MLAQ + LangMARL v5：评审给出多步修正路线并逐步验证

从 [v4](../mlaq_langmarl_v4/README.md) 派生（2026-11-27），v4 机制全部保留，增加改进点一的 1b（方案见工作区
`方案_两个改进点_20261127.md`）。只支持 Sort。

## 为什么改

需要两次以上"同一步交接"的 13 个 case，LangMARL v4 只做到 3 个，其余版本都是 0；它剩下的 13 个失败中 10 个属于这类。
v4 的评审每次只允许给每位机器人一条建议，每个 case 最多执行 3 次，最多评审 2 次；建议又按实际执行过的状态保存，
第一处改正后路线经过新状态，后面步骤的建议就对不上。

## 改了什么

1. **评审同时给出修正路线**：回复在逐人建议之外可带 `plan`：从第一处要改的步骤开始、直到到达目标的完整联合动作序列
   （每步给出每位机器人的确切动作，最多 8 步）。若执行已到达目标，只接受比实际执行更短的路线。逐人建议照旧生效。
2. **逐步验证**：下一次想象的第一轮开始时，从路线起点出发，已在永久记忆中的转移直接沿用，其余交给检查器与状态预测器，
   按预测出的新状态继续验证下一步，遇到第一处被拒或失败即停。通过的转移写入永久记忆与临时树，是否采用由价值迭代决定。

`trajectory_feedback` 计数新增 `plans`、`invalid_plans`、`plan_tried`、`plan_steps_verified`、`plan_known_steps`、
`plan_new_edges`、`plan_rejected`、`plan_reached_goal`；日志关键字 `v5 advised plan`，`trajectory_feedback.jsonl` 事件 `plan_added`。

## 运行

```bash
ALG=mlaq_langmarl_v5 SNAP=<LangMARL v4 批次 run_k/lang_tree.pth> START_OPT=<k+2> END_OPT=<k+2> \
  bash $D/scripts/run_warmstart.sh
```

环境资源文件与 v4 硬链接共享，请勿就地修改资源文件。
