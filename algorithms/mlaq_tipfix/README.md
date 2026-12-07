# MLAQ + 修正提示中的面板规则（公平性对照）

从 [MLAQ 基础版](../mlaq/README.md) 派生（2026-11-27），只改提示词中的一句话，用来检验 Sort 中"同一步交接"失败有多少来自提示错误。

## 为什么改

三人对话实际使用的提示（`environments/rocobench/dialog_envs/task_sort.py` 的 Tip 1）写着 "Note that the target panel must be empty"，
例子也教机器人先把挡路的方块挪开再放。但环境自己的合法性检查允许"放到同一步被别人拿走方块的面板上"
（同文件约第 747 行，占用检查排除了本步被拿起的方块），162 个 case 的标注最优步数也按允许交接计算（其中 22 个必须交接）。
11/27 的探针中，单次提案去掉"可以交接"那一行规则后，必须交接状态上的交接从 15/19 降到 0/19。
LangMARL 评审的提示则写明 "A destination can be freed by a pick in the same step"，信息不对等。

## 改了什么

Tip 1 的最后一句改为 "Note that the target panel must be empty, or be emptied in the same step by another robot picking up the cube on it."
其余（包括例子）不变。这是按环境规则修正提示，不是加策略提示。

环境资源文件与 mlaq 硬链接共享，请勿就地修改资源文件。
