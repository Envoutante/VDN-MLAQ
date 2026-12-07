# miao 分支：研究工作区快照（2026-12-07）

本目录是研究工作区的快照，和 `algorithms/` 下的代码一起放在 `miao` 分支上。

## 目录内容

| 路径 | 内容 |
|---|---|
| `README.md` | 工作区索引与实验日志：各批次的状态、结果，以及 12/02 接口故障与 12/03 重跑的记录 |
| `reports/` | HTML 汇报与方法页；`c2_paper/` 是 C² 论文大纲（`c2_outline.pdf`），`c2_paper/zh_draft/` 是中文详细稿（`c2_paper_zh.pdf`） |
| `analysis/` | 分析与数字生成脚本，以及它们的 JSON 输出（`c2_paper_numbers.py` 生成论文用的 `numbers.tex`，`compare_*.py` 做逐 case 对比） |
| `scripts/` | 实验启动脚本（热启动、补测等） |
| `logs/` | 实验运行日志与额度读数 |
| `MLAQ*.md`、`方案_*.md` | 研究历程、逐 case 数据记录（截至 11/24）、改进方案 |

代码改动在仓库的 `algorithms/` 下：新增各算法版本目录（如 `mlaq_tipfix`、`mlaq_langmarl_v5_cert`），以及 `tools/llm_retry.py`（流式空回复重试）。

## 上传时做的处理

- 私人路径一律换成占位符：
  - 文档里写作 `$D`（数据盘上的项目目录）和 `<工作区>`；
  - 脚本里写作 `/path/to/MARL_RSIHarness_data` 和 `/path/to/MARL_RSIHarness`。
  - 运行脚本前要改回实际路径。
- 接口地址换成了 `<ENDPOINT>`。`run_MLAQ.py` 里 gpt-6.1-sol 的默认地址改成了 `http://YOUR_GPT61_ENDPOINT/v1`；实际地址和 key 从 `.env` 读取，`.env` 不入库。
- 没有上传的内容：
  - 实验数据 `data/`：几个 GB，按仓库规则不入库；
  - 第三方论文 PDF（`papers/`）；
  - LaTeX 中间文件。
