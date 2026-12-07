# MLAQ 基础版

## 算法定义

执行 MLAQ 原有状态价值迭代、全局 UCB 和联合想象，不使用个体 Q 控制搜索。保留 Q 对照记录所需的旁路 VDN 估值方法；这些方法不会替代 MLAQ 的决策。

## 代码来源

- 搜索与图实现来自 Git `3f5088a`，算法分支已固定展开，不是重新编写算法。
- MLAQ 的原始参考为 `d966ea7`；`3f5088a` 是本项目已适配、已用于隔离对照的基线。保留现有文本行尾空白规范化、API 请求适配、usage 统计、断点续跑完成标记、Q 对照日志等历史改动，不能声称整个项目与作者仓库逐字相同。
- 环境、解析器、运行器、模型列表、证书/代理适配取拆分前 `8c3dcd9`；两个来源间环境及运行器没有差异。
- 本次新增的是目录/路径适配、版本固定、跨版本 epoch 校验；没有修改奖励、折扣、TD 步长、UCB 或提示词内容。
- `algo` 内部字段是旧数据/记录器兼容标记，启动不接受 `--algo`。VDN 的旧标记仍为 `vdn-mlaq`，输出身份使用目录名 `mlaq`。

## 运行

在项目根目录、已激活 mlaq 环境后：

```bash
python algorithms/mlaq/run_benchmark.py --llm deepseek-v4-flash --compare_q
```

单独运行：

```bash
python algorithms/mlaq/run_MLAQ.py --task sort_dialog --optimal_steps 2 --skip_display
```

输出到项目根目录 `data/<task>/mlaq/<批次>/`；不写进算法目录。密钥读取项目根 `.env`。启动时切换到本算法目录，以保证原有场景和任务文件的相对路径有效。

续跑新批次：`--epoch mlaq/YYYYMMDD_HHMM`。只允许本版本前缀，防止误覆盖其他算法。历史 `vdn-mlaq/…` 目录不自动改名或续写；复用历史数据需明确复制到新批次后再操作，不要只按旧目录名推断算法版本。

三个版本保留 `prompting.lang_tree` 类路径，各自进程可读取旧 pth。不要在同一 Python 进程中混合导入不同版本；离线工具应将选定算法目录放到 sys.path 首位。v2 加载旧图按已有实现重建 Q/个体计数，不代表精确恢复中断时的全部搜索状态。

## 支持范围与后续修改

保留原入口已有任务类型。
已做的离线验证不等于真实 LLM 效果实验。未来改变价值学习或探索规则时，从完整目录复制为下一个编号 v3、v4，并更新本文、runtime_layout.py 的 ALGORITHM 及默认临时保存目录。不要命名为 latest/final，也不要在已发表结果对应版本中悄悄更改算法。

## 使用 gpt-6.1-sol（2026-11-24 新增）

`--llm_source gpt-6.1-sol` 从项目根 `.env` 读取 `GPT61_API_KEY` 与 `GPT61_API_BASE`。该模型是推理模型：
接口只稳定接受默认 `temperature=1`，用 `max_completion_tokens` 代替 `max_tokens`，并需指定推理强度。
`llm_options.py` 按模型名生成请求参数；其他模型仍用原来的 `temperature=0`，行为不变。
`--reasoning_effort` 可选 `low`（默认，接口支持的最低档）、`medium`、`high`、`xhigh`；运行时 `args_*.json`
记录 `reasoning_effort` 和实际生效的 `temperature=1.0`。采样不再确定，与以往 deepseek 批次比较时需多次重复。
此改动只涉及 API 请求参数，没有修改搜索、价值迭代、UCB 或提示词。

`--no_video`（2026-11-25 新增，`run_benchmark.py` 同样接受）：跳过相机渲染与回放视频导出。Sort/Sandwich 的
`SortOneBlockTask`/`MakeSandwichTask` 继承 `environments/rocobench/envs/base_env.py`，开关在其中的
`render_all_cameras` 与 `export_render_to_video` 生效；物理仿真、动作与结果不受影响。
