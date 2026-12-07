# LangMARL v4，评审提示去掉交接规则（公平性对照）

从 [LangMARL v4](../mlaq_langmarl_v4/README.md) 派生（2026-11-27），只删评审提示 `SORT_REVIEW_CONTEXT` 中的一句
"A destination can be freed by a pick in the same step."，其余不变。

## 为什么改

三人对话的提示写着目标面板必须为空（见 [mlaq_tipfix](../mlaq_tipfix/README.md)），评审的提示却写明可以同一步交接。
LangMARL v4 在交接 case 上的优势（22 个中做到 12 个，基线 3 个）可能部分来自评审多知道这条规则。
这个版本检验评审只凭执行记录能否发现交接：若仍能，改进点一的收益来自按人、按步的归因；若不能，收益主要来自规则信息。

环境资源文件与 v4 硬链接共享，请勿就地修改资源文件。
