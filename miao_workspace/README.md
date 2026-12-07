# MARL_RSIHarness 工作区索引

`/home` 已用 98%，体积大的内容放在 `$D/`（下称 `$D`），这里只留软链接。
新增目录或大文件时，请同步更新本表。

| 路径 | 内容 | 实际位置 |
|---|---|---|
| `VDN-MLAQ/` | 代码仓库，`codex/overcooked-ai` 分支，提交 `2e2c72a`（约 1.5G，各算法版本带完整环境副本）。说明见 `VDN-MLAQ/README.md`。工作区有未提交改动：`algorithms/mlaq` 接入 gpt-6.1-sol（见下） | 本盘 |
| `VDN-MLAQ/data` | 实验输出（`data/<task>/<算法>/<批次>/`），仓库 `.gitignore` 与本地 `.git/info/exclude` 排除 | 软链接 → `$D/data/` |
| `VDN-MLAQ/.env` | API 配置（gpt-6.1-sol 的 `GPT61_API_KEY`、`GPT61_API_BASE`），权限 600，不入库 | 本盘 |
| `MLAQ研究完整历程_截至20261124(1).md` | 研究历程、证据、调研与开放问题（截至 2026-11-24） | 本盘 |
| `MLAQ实验数据_逐案例与批次口径_20261124.md` | 逐批、逐 case 实验数据，离线诊断，厨房原始结果（664K） | 本盘 |
| `方案_两个改进点_20261127.md` | 结合全部 Sort 实验与调研的下一步方案：改进点一补全 LangMARL（多步修正、经价值验证的跨任务经验），改进点二价值认证的探索分配；含诊断数据、验证步骤、成本与判定标准（待用户决定） | 本盘 |
| `reports/mlaq_lineage_report.html` | 可视化汇报：版本系谱、各版本改动、Sort 与厨房结果、诊断与下一步（2026-11-24，约 50K，浏览器直接打开） | 本盘 |
| `reports/mlaq_versions_report_20261127.html` | 截至 11/27 的版本全景报告（"MLAQ 版本全景"）：系谱、20 个版本与 2 个原型的改动与结果、两个模型的完整实验、热启动、诊断、提示规则与环境不一致的公平性问题、调研定位、当前方案与进行中的验证（截至 13:04）。约 134K，浏览器直接打开；已发布为私有页面 https://claude.ai/artifact/C3jTwdxxcw5C45h7Js2DJJ（只有所有者和被分享的人能打开）。刷新：`python3 $D/analysis/report_viz_20261127.py`（从数据重建 11 张图：版本差距矩阵、逐难度输赢、终优折线、case 25 路线对比、规则与交接、找改进点、首处错步、LLM 扩展去向、热启动验证、累计额度、2×2 消融）后再 `python3 $D/analysis/fill_val.py` 刷新验证表，然后重新发布同一文件。11/30 更新为 Version 6：加入 11/28–11/30 四个完整实验（v5 152、v4 + 认证 151、v5 + 认证 162 和 159）、2×2 消融图与配对、最终算法条目、公平性对照结论与重放核对 | 本盘 |
| `reports/mlaq_versions_report_v6_20261130.html` | 上一行报告第 6 版（11/30）的本地独立副本，与线上发布的版本内容逐字一致，外加 `<!doctype>` 与 UTF-8 声明，可直接用浏览器打开（源文件缺这两项，直接打开可能乱码）。字体从 Google Fonts 加载，离线时退回系统字体。之后再改报告请改源文件，这份不会自动更新 | 本盘 |
| `reports/c2mlaq_method_20261130.html` | C² 方法介绍页（Critique + Certification，名称暂定；MLAQ 只作为实现框架和基线）。11/30 Version 2 按用户认可的叙事重写：LLM × MARL 方向 → 机制错配（信用分配、探索，附 VDN 移植、建议漏斗、预算泄漏等证据）→ 核心想法（保留原则、重新设计形式）→ 方法（组件 A 反事实修正式信用分配、组件 B 价值认证探索、case 25 实例）→ 算法 → 理论（Bellman 原则保持）→ 实验（15 张数据图，图 1 为从直接移植到重新设计的阶梯）→ 相关工作 → 局限 → 复现映射。图表与正文数字由 `$D/envs/mlaq/bin/python $D/analysis/method_page_20261130.py` 从批次数据生成（会调用 `diagnostics_20261127/` 下的诊断脚本并核对正文断言），重跑后重新发布同一文件。私有页面 https://claude.ai/artifact/Y45P9UD1DDA4AnPPZdVu1E（Version 2；Version 1 为旧叙事） | 本盘 |
| `reports/c2mlaq_method_v1_20261130.html` | 方法页第 1 版（旧叙事，以 C²-MLAQ 为名）的本地独立副本，外加 `<!doctype>` 与 UTF-8 声明，可直接用浏览器打开；仅作存档 | 本盘 |
| `reports/c2mlaq_method_v2_20261130.html` | 方法页第 2 版（LLM × MARL 叙事，名称 C²）的本地独立副本，与线上 Version 2 内容一致，外加 `<!doctype>` 与 UTF-8 声明，可直接用浏览器打开；不会自动更新 | 本盘 |
| `reports/c2mlaq_method_v3_20261130.html` | 方法页第 3 版（线上 Version 3）的本地独立副本：在第 2 版基础上修正三处把假设写成事实的措辞（记忆转移可靠性改为“假设 2 + 实测 2,314 条全部为真”；错误修正“最多浪费几次验证调用”改为以假设 2 为前提；C² 的预算泄漏 0% 标明“按设计”，只用来核对机制生效），图 1 把“评审建议写进提示”单独列为语言路线、C² 的重新设计从“编译为验证过的联合动作”开始。可直接用浏览器打开 | 本盘 |
| `reports/c2_paper/` | C² 论文大纲（LaTeX，xelatex + ctex 编译）：`c2_outline.tex` → `c2_outline.pdf`（52 页；12-07 补入公平基线完整实验与 47 个留出 case 的结果：清单新增 e4–e6、表 6 加公平基线行、新表 11、¶7.16b 与 §7.10、第五部分待办更新）。含首页（中英标题、五句摘要草稿、论点）、第一部分论文逐段大纲（12-01 改写，分三个文件 `part1a_front_intro_related.tex`、`part1b_setting_failure_method.tex`、`part1c_theory_experiments_end.tex`：摘要到结论共 72 段，每段给主旨句、展开要点、证据（数字/定理/图表/实验编号）与衔接，每节有目的、篇幅和读者应接受的结论；改写前的版本备份为 `c2_outline_before_paragraphs.tex.bak`）、第二部分数学理论（设定、记号、假设 A1–A3，引理 1–3、定理 1/3/4/5/7/8、命题 2/6/9/10/11 及证明与作用）、第三部分已有实验清单（六条线共 54 项，含主结果表、配对检验、2×2、阶梯图、漏斗、泄漏、假设检验、公平性、不用标注的下界）、第四部分图表规划、第五部分缺失实验与待办、第六部分附录（版本代号对照、复现脚本、较长证明）。全部数字经 `\Nb{键}` 读自 `numbers.tex`，由 `$D/analysis/c2_paper_numbers.py` 从批次数据生成（用 `$D/envs/mlaq/bin/python` 运行；deepseek 时期的数字解析自记录文件 `MLAQ实验数据_逐案例与批次口径_20261124.md`）；`refs.bib` 中 MLAQ、LangMARL、Stechly 等条目标“待核实”。改数字只需重跑脚本再 `latexmk -xelatex c2_outline.tex` | 本盘 |
| `reports/c2_paper/zh_draft/` | C² 论文中文详细稿（12-02，英文论文的写作底稿）：`c2_paper_zh.tex` → `c2_paper_zh.pdf`（39 页；12-07 补入公平基线与 47 个留出 case：摘要、引言、图 1、表 6、§7.9、新 §7.10 与表 11、局限、结论、附录），按大纲第一部分逐段写成全文：摘要、1 引言（含表 1 机制错配、图 1 阶梯）、2 相关工作（表 2 定位对比）、3 问题设定（定义、四种 LLM 角色、引理 1、假设 A1–A3、Sort 与测试集口径）、4 为什么原样移植会失败（定理 1、命题 2、定理 3、表 4 漏斗、表 5 泄漏、设计要求 R1–R3）、5 方法（图 3 回路、算法 1–3、图 4 case 25 实例）、6 理论（引理 2–3、定理 4/5/7/8、命题 6/9/10/11 与注 1–3）、7 实验（表 6–10、图 7 交互；图 5/6 为占位）、8 讨论与局限（7 条）、9 结论；附录 A 全部证明、B 实现细节（评审输入与回复格式、编译规则、证书表、超参数）、C 补充结果（按难度、按交接、配对全表、热启动汇总、deepseek 记录）、D 诊断与探针、E 版本代号、F 复现与成本、G 中英术语对照。分文件 `zh_s0_abstract.tex`…`zh_s8_end.tex`、`zh_appendix.tex`；数字经 `\Nb{键}` 读自 `../numbers.tex`，参考文献用 `../refs.bib`；段首灰色 [¶x.y] 标签对应大纲段号（`\showtagsfalse` 关闭）；红色【待补】为缺口。在本目录 `latexmk -xelatex c2_paper_zh.tex` 编译 | 本盘 |
| `papers/` | Baseline 论文 PDF，按 核心方法 / RoCoBench / Overcooked 分目录，索引见 `papers/README.md` | 软链接 → `$D/papers/` |

## 只在 /mnt/data 上的内容

| 路径 | 内容 |
|---|---|
| `$D/envs/mlaq/` | Python 3.8 conda 环境（mujoco 2.3.0、dm_control 1.0.8、numpy 1.22.0、openai 0.27.2、torch 2.4.1 CPU），约 1.7G。重建脚本 `$D/envs/setup_mlaq_env.sh` |
| `$D/logs/` | 环境搭建与实验运行日志 |
| `$D/scripts/` | 实验脚本：`run_pilot_gpt61sol.sh` 只跑每个难度前 N 个 case（`N`、`MAX_OPT`、`EPOCH` 可用环境变量改）；`batch_progress.py <批次目录>` 汇总一个 Sort 批次的完成数、首优、终优 |
| `$D/.cache/` | pip / conda 下载缓存，可删 |

## Sort 批次（gpt-6.1-sol，low，temperature 1）

| 批次 | 内容 | 状态 |
|---|---|---|
| `mlaq/20261124_smoke_gpt61sol` | 冒烟测试，难度 1 的 case 0 | 完成，1/1 |
| `mlaq/20261124_gpt61sol_pilot` | 难度 1、2 各前 5 个 case | 完成，10/10 首优 |
| `mlaq/20261124_1639_gpt61sol` | 完整基线 162 个 case，`run_benchmark.py`；日志 `$D/logs/baseline_gpt61sol_20261124_1639.log`，进程号记在 `$D/logs/baseline_gpt61sol.current` | 完成（11/24 16:39 → 11/25 02:07）：首优 115/162，终优 133/162，终步数合计 615；约 16.5 美元额度；错误记忆始终为空 |
| `vdn_mlaq_v4/20261125_1500_gpt61sol_full` | VDN 线当前最好版本 v4 的完整实验，162 个 case，从空记忆开始，关闭视频；日志 `$D/logs/full_vdn_mlaq_v4_20261125_1500.log` | 完成（11/25 15:00 → 11/26 07:18）：首优 113/162，终优 120/162，对基线逐 case 6:19 |
| `mlaq_langmarl_v3/20261125_1500_gpt61sol_full` | LangMARL 线当前最好版本 v3 的完整实验，同上；日志 `$D/logs/full_mlaq_langmarl_v3_20261125_1500.log` | 完成（11/25 15:00 → 11/26 02:18）：首优 119/162，终优 142/162，对基线逐 case 11:2 |
| `vdn_mlaq_v1/20261126_0854_gpt61sol_full` | VDN v1（deepseek 下 VDN 线最好：首优 136、终优 143）的完整实验，162 个 case，从空记忆开始，关闭视频；日志 `$D/logs/full_vdn_mlaq_v1_20261126_0854.log`。v1 为此接入了 gpt-6.1-sol 与 `--no_video`（未提交） | 停止（11/26 08:54 → 13:42）：2 步 case 22 死循环（复制记忆路线时沿 ΣQ_i 绕圈，v1 没有防环检查），按用户决定停掉、不续跑。已完成 42 个 case：1 步 20/20，2 步 case 0–21 终优 19/22；半截 case 在批次目录 `aborted_20261126_1342/` |
| `mlaq_langmarl_v4/20261126_0858_gpt61sol_full` | LangMARL v4（热启动验证对基线 11:0、对 v3 5:1）的完整实验，162 个 case，从空记忆开始，关闭视频；日志 `$D/logs/full_mlaq_langmarl_v4_20261126_0858.log`。结果：首优 122、终优 149（基线 115、133），终优逐 case 对基线 17:1（符号检验 p=0.0001）、对 v3 8:1（p=0.04）；需同一步交接的 22 个 case 终优 12（基线 3） | 11/26 08:58–11/26 夜间完成 |
| `vdn_mlaq_v7/20261126_1348_gpt61sol_full` | VDN 修复版 v7（v4 的个体探索 + MLAQ 联合价值选路 + 只数调用过 LLM 的想象轮）的完整实验，162 个 case，从空记忆开始，关闭视频；日志 `$D/logs/full_vdn_mlaq_v7_20261126_1348.log`（子进程输出有缓冲，进度以批次目录为准）。冒烟测试 `vdn_mlaq_v7/20261126_smoke_*`（3 步 case 0–1 一次最优；4 步 case 17 三次执行均 5 步，无报错）。结果：首优 121、终优 133（基线 115、133），终优逐 case 对基线 6:6、首优 10:4（p=0.18），对 v4 终优 16:3（p=0.004）；6 步 21/24（基线 18）；ΣQ_i 分歧 945 次决策中 2 次 | 11/26 13:48–11/27 凌晨完成 |
| `mlaq_langmarl_v5/20261128_1358_gpt61sol_full` | LangMARL v5（v4 + 评审给出多步修正路线；热启动验证对 v4 终优 55 vs 50，7:2）的完整实验，162 个 case，从空记忆开始，关闭视频，原提示词；日志 `$D/logs/full_mlaq_langmarl_v5_20261128_1358.log`。结果：首优 124、终优 152（v4 122、149），终优逐 case 对 v4 9:6（p=0.61）、对基线 21:2；需两次以上交接的 13 个 case 终优 8（v4 3）；10 个失败全部撞 40 节点上限；LLM 调用 4314 | 完成（11/28 13:58 → 11/29 06:15 前） |
| `mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full` | 最终算法候选：v5 + 价值认证的探索分配（效率模块，热启动验证在 v4 上 LLM 调用 −42%/−36%），完整实验，同上；日志 `$D/logs/full_mlaq_langmarl_v5_cert_20261128_1358.log`。结果：首优 124、终优 162/162（每个难度、22 个交接 case 全部最优），终优逐 case 对 v4 13:0（p=0.0002）、对 v5 10:0（p=0.002）、对基线 29:0；撞上限 0；LLM 调用 2255（v4 4004，−44%），真实 API 输入 token −48%、输出 −38%；全部 162 条执行轨迹经精确模拟器重放核对、178 条证书与 BFS 核对无误（`$D/analysis/verify_full_20261128.py`） | 完成（与上一行并行）；两次运行合计约 30.6 美元 |
| `mlaq_langmarl_v4_cert/20261129_1214_gpt61sol_full` | 2×2 消融补齐：LangMARL v4 + 价值认证探索（无多步修正计划）的完整实验，162 个 case，从空记忆开始，关闭视频，原提示词；日志 `$D/logs/full_mlaq_langmarl_v4_cert_full_20261129_1214.log`。结果：首优 125、终优 151，对 v4 3:1（p=0.63），需两次以上交接的 13 个 case 终优 3（同 v4）；撞上限 0；LLM 调用 2290（−43%）；轨迹重放与 161 条证书核对无误 | 完成（11/29 12:14 → 11/30 10:43 前） |
| `mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2` | v5 + 价值认证探索的第二次重复（检验 162/162 是否稳定），同上；日志 `$D/logs/full_mlaq_langmarl_v5_cert_full_rep2_20261129_1214.log`。结果：首优 126、终优 159，对 v4 10:0、对 v5 8:1、对 v4+cert 8:0、对第一次运行 0:3（5 步 case 4、22、26，均需多次交接，执行次数用完，未撞上限）；撞上限 0；LLM 调用 2401；轨迹重放与 171 条证书核对无误 | 完成（与上一行并行）；两次运行合计约 22.0 美元 |
| `mlaq_tipfix/20261202_0819_gpt61sol_full` | 公平基线（P0，12-02 用户批准）：MLAQ 只把对话提示 Tip 1 改为与环境一致（允许同一步交接），完整实验，162 个 case，从空记忆开始，关闭视频；日志 `$D/logs/full_mlaq_tipfix_20261202_0819.log`。启动它的那条 shell 卡在取进程号上（命令替换等待后台子 shell），不影响运行本身；它恢复时只会发现补测目录已存在并跳过 | **中断，结果不可用**：12/02 08:19 启动，12:47 停在 3 步 case 29（77/162），进程消失、日志无报错，多半是上一会话结束时随那条卡住的启动 shell 同组被结束。运行期间接口约 21% 的流式回复为空（264/1228），空回复被当成 LLM 的回答，导致重新规划乃至整 case 失败（2 步 case 20）。已由下一行的重跑取代 |
| `mlaq_tipfix/20261203_1757_gpt61sol_full` | 公平基线重跑（12-03 用户批准）：设置同上一行，客户端加了空回复重试（`VDN-MLAQ/tools/llm_retry.py`，见下文“12/02 接口故障”）；日志 `$D/logs/full_mlaq_tipfix_20261203_1757.log`。用 `setsid nohup` 启动，独立会话，不随 Claude 会话结束 | 完成（12/03 17:57 → 12/04 03:23）。空回复 0/3415，重试 1 次（流中断，重试成功）。首优 126、终优 143（基线 115、133），终优逐 case 对基线 19:9（p=0.087），LLM 调用 3415（基线 4052）。输给基线的 9 个 case 全是无需交接的 case，每个都比最优多一步、调用 86–144 次；赢的 19 个里 9 个需要交接 |

完整实验逐 case 对比：`python3 $D/analysis/compare_full_20261128.py [--json OUT]`（结果存于 `$D/analysis/compare_full_20261128.json`）。方法页的图表与数字：`$D/envs/mlaq/bin/python $D/analysis/method_page_20261130.py`（重写 `reports/c2mlaq_method_20261130.html` 中 `<!--viz:*-->` 块和 `data-n` 数字，并核对正文中的断言）；不用标注的下界离线测算：`python3 $D/analysis/labelfree_bound_20261130.py`（简单松弛）与 `labelfree_pdb_20261130.py`（两两模式数据库）。

完整批次每个 case 结束时保存 `lang_tree.pth` 与 `memory.pth`，每个难度结束时在 `run_k/` 再备份一份，用于从任一难度热启动对比。

### 补测每个难度第 30 个以后的 case（12/02 起，用户批准）

完整实验每个难度只跑前 30 个 case（`--num_cases` 默认 30），3、4、5 步各有 8、24、15 个 case 没测过。补测时每个难度从源批次
自己跑完该难度 case 29 时的快照（`run_<k>/case_29/lang_tree.pth`）出发，用 `run_warmstart.sh` 跑 case 30 起剩下的全部 case，
等价于源批次在该难度多跑了这些 case；后面的难度看不到它们。三个难度互不依赖，并行跑。脚本 `$D/scripts/ext_after_full.sh`
（源批次未跑完时先等该难度结束）。批次名为 `<源批次>_ext_d<难度>`，每个目录里的 `EXT.txt` 和 `WARMSTART.txt` 记录来源与快照哈希。
清单 `$D/logs/ext_20261202_chains.list`，日志 `$D/logs/ext_<源批次>_d<难度>.log`。12/03 的重跑：清单 `$D/logs/rerun_20261203_1757.list`，重跑批次名加后缀 `_rerun1203`（日志同）；逐 case 对比 `python3 $D/analysis/compare_ext_20261202.py [--json OUT]` 已改为读重跑批次。12/04 结果存于 `$D/analysis/compare_ext_20261204.json`：47 个新 case 终优 基线 32、公平基线 41、C² 44 / 45；全部 209 个 基线 165、公平基线 184、C² 206 / 204，C² 对公平基线 24:2 / 22:2（p<0.001），LLM 调用 5546 / 4301 / 2784 / 3036。12/03 重跑共花费 $28.40。

**12/03–12/04 结果（全部干净，12-07 已写入论文大纲与中文稿，数字宏由 `c2_paper_numbers.py` 第 4c 节生成）**

| 配置 | 162 个测试 case 终优（首优） | 对公平基线 | 47 个留出 case 终优 | 其中需 ≥2 次交接的 7 个 | 全部 209 个终优 | 209 个的 LLM 调用 |
|---|---|---|---|---|---|---|
| 原提示基线 | 133（115） | 9:19 | 32 | 0 | 165 | 5,546 |
| 公平基线 | 143（126） | — | 41 | 5 | 184 | 4,301 |
| C² 第 1 次 | 162（124） | 19:0（p<0.001） | 44（对公平基线 5:2，p=0.45） | 4 | 206 | 2,784 |
| C² 第 2 次 | 159（126） | 16:0（p<0.001） | 45（6:2，p=0.29） | 5 | 204 | 3,036 |

- 公平基线对原基线 19:9（p=0.087）；输的 9 个全是不需交接的 case，每个都比最优多一步，调用 86–144 次（原基线 0–66 次），原因待诊断（只需分析日志）。
- C² 对公平基线的 19 个胜例 = 这 9 个退步 case + 1 个交接一次 + 9 个交接至少两次。首优两者相当（13:15）。
- 留出 case 上多次交接 C² 并不比公平基线好（7 个中 4/5 对 5），论文已收窄“C² 解决多次交接”的表述。

| 源批次 | 补测批次 | 状态 |
|---|---|---|
| `mlaq/20261124_1639_gpt61sol`（原提示基线） | `…_ext_d3`、`…_ext_d4`、`…_ext_d5` | 完成（12/02 11:29）。3 步干净，有效；4、5 步受接口空回复污染（13/47 个 case 有空回复，其中 8 个失败），作废，由 `…_ext_d4_rerun1203`、`…_ext_d5_rerun1203` 取代（12/03 19:53 完成，空回复 0，重试 1 次） |
| `mlaq_langmarl_v5_cert/20261128_1358_gpt61sol_full`（C² 第 1 次） | 同上 | 完成。3 步干净，有效；4、5 步受污染（5 个 case，1 个失败），作废，由 `…_rerun1203` 重跑取代（12/03 完成，空回复 0） |
| `mlaq_langmarl_v5_cert/20261129_1214_gpt61sol_full_rep2`（C² 第 2 次） | 同上 | 完成。3 步干净，有效；4、5 步受污染（7 个 case，3 个失败），作废，由 `…_rerun1203` 重跑取代（12/03 完成，空回复 0） |
| `mlaq_tipfix/20261202_0819_gpt61sol_full`（公平基线，作废） | 同上 | 未开始：源批次中断，3 条等待链按设计退出（ABORT） |
| `mlaq_tipfix/20261203_1757_gpt61sol_full`（公平基线重跑） | `…_ext_d3`、`…_ext_d4`、`…_ext_d5` | 完成（12/04 03:00，空回复 0） |

**12/02 接口故障**：当天接口间歇返回空的流式回复（无内容、无 finish_reason），10:00–10:15 达 89%，之后约 10%；11/24–11/29 的全部完整实验空回复不超过 0.7%（多数约 0.1%），不受影响。客户端只在抛异常时重试，空回复直接当作回答。受影响的 case 可按 case 目录里大小为 0 的 `*_response.txt` 找出；受污染批次目录里有 `CONTAMINATED.txt`。

**12/03 客户端修复**：`VDN-MLAQ/tools/llm_retry.py`，接入 `mlaq`、`mlaq_tipfix`、`mlaq_langmarl_v5_cert` 三个版本的`new_query_once` 流式分支（原文件备份在会话临时目录）。流式回复没有 finish_reason，或没有内容且 finish_reason 不是 `length`，即视为传输失败，与抛异常一样等待后重试：等待 5、10、20、40、60、120、180 秒，再 5 次 300 秒，共 13 次、约 32 分钟；每次重试在日志里打一行 `[llm-retry]`，全部失败打 `[llm-retry] GAVE UP` 并沿用最后一次回复。健康接口上的回复都以 `stop` 结束（11/28–11/29 C² 评审 406 次中 404 次，另 2 次正是这种故障），所以这项修改只在接口出故障时起作用，新旧实验条件一致。C² 的评审调用以前出错即放弃，现在同样重试（健康接口下它从未出错）。流式分支不再使用 `max_query`。离线测试（伪造接口）与真实接口冒烟测试（`mlaq_tipfix/20261203_smoke_retry`、`mlaq_langmarl_v5_cert/20261203_smoke_retry`，各 1 个 2 步 case，仅作测试）均通过。

### 热启动对比（每个难度从基线跑完上一难度的记忆出发；按用户决定只跑 4 步和 6 步，跳过 5 步）

脚本 `$D/scripts/run_warmstart.sh`（`ALG`、`SNAP`、`START_OPT` 必填；中断后用 `START_CASE` 续跑）。批次目录里的 `WARMSTART.txt` 记录所用快照及其 sha256。对照组是基线批次 `mlaq/20261124_1639_gpt61sol` 的 4–6 步结果（同一快照出发）。

| 批次 | 算法 | 日志 | 状态 |
|---|---|---|---|
| `vdn_mlaq_v4/20261125_0620_gpt61sol_ws3` | VDN v4，4 步（快照 `run_2`） | `$D/logs/warmstart_vdn_mlaq_v4_20261125_0620.log` | 06:20 启动 |
| `mlaq_langmarl_v2/20261125_0620_gpt61sol_ws3` | LangMARL v2，4 步（快照 `run_2`） | `$D/logs/warmstart_mlaq_langmarl_v2_20261125_0620.log` | 06:20 启动 |
| `vdn_mlaq_v4/20261125_0623_gpt61sol_ws5` | VDN v4，6 步（快照 `run_4`） | `$D/logs/warmstart_vdn_mlaq_v4_d6_20261125_0623.log` | 06:23 启动 |
| `mlaq_langmarl_v2/20261125_0623_gpt61sol_ws5` | LangMARL v2，6 步（快照 `run_4`） | `$D/logs/warmstart_mlaq_langmarl_v2_d6_20261125_0623.log` | 06:23 启动 |

快照取自 `mlaq/20261124_1639_gpt61sol/run_2/` 与 `run_4/` 的 `lang_tree.pth`（基线错误记忆为空）。4 步批次的外壳脚本已停，4 步跑完后由 `$D/scripts/finish_after_pid.sh` 补做难度备份。vdn_mlaq_v4 与 mlaq_langmarl_v2 已按 mlaq 的方式接入 gpt-6.1-sol（未提交）。

### 改进验证（11/25 09:24 启动，同一快照，4 步与 6 步各一批，关闭视频）

| 批次（`<算法>/20261125_0924_gpt61sol_<ws3|ws5>`） | 内容 |
|---|---|
| `vdn_mlaq_v5/…` | VDN 线新版本：改善率按单人/两人组合汇总，所有扩展排除已知动作。6 步批次按用户决定于 13:06 停止，只完成 case 0–7（8/24）：调用量约为基线 4 倍，剩余 case 已无法改变结论；中断的半截 case 移到批次目录下 `aborted_*/`，记录见该批次 `WARMSTART.txt` |
| `mlaq_langmarl_v3/…` | LangMARL 线新版本：评估 180 秒并重试、按建议定向扩展、排除已知动作 |
| `mlaq_exclude_known/…` | 消融：基线只加"排除已知动作" |
| `mlaq/20261125_0924_gpt61sol_rep_ws3`、`…_rep_ws5` | 基线在同一快照上重跑，估计温度 1 下的随机波动 |

批次与日志清单 `$D/logs/validation_20261125_0924.list`；对比：`python3 $D/analysis/compare_warmstart.py $D/analysis/compare_20261125.json`。
诊断脚本 `$D/analysis/diag_cases.py`（需在算法目录下用实验环境运行），基线诊断结果 `$D/analysis/diag_baseline_gpt61sol.json`。

### 第二轮改进验证（11/25 13:58 启动，基线快照热启动，4、5、6 步各一批，关闭视频）

| 批次（`<算法>/20261125_1358_gpt61sol_<ws3|ws4|ws5>`） | 内容 |
|---|---|
| `vdn_mlaq_v6/…` | v4 + 有"同一步交接"机会时优先单独问那个人，提示中写明队友本步腾空/占用的面板 |
| `mlaq_langmarl_v4/…` | v3 + 评审给出确切动作，按建议定向扩展时先直接验证建议的联合动作 |

依据：162 个 case 中 22 个的最优解必须用"同一步交接"，基线只做到 3 个（占基线 29 个失败中的 19 个）。冒烟测试（`*/20261125_1330_smoke_d4c17`、`…_d4c25`）中两个新版本都把以前所有版本都没做到的 4 步 case 17 做到最优。
清单 `$D/logs/validation_20261125_1358.list`；对比：`python3 $D/analysis/compare_warmstart.py $D/analysis/compare_20261125b.json`（已支持 5 步）。

### 两个改进点的验证（11/27 起，方案见 `方案_两个改进点_20261127.md`，关闭视频）

各批次与原完整实验从同一快照出发、逐 case 配对：LangMARL 系对照 `mlaq_langmarl_v4/20261126_0858_gpt61sol_full`，
MLAQ 系对照 `mlaq/20261124_1639_gpt61sol`。`_cert` 版本的快照先用 `$D/scripts/seed_certificates.py` 按源批次此前已完成的
case 重建证书（种子在 `$D/data/sort_dialog/<算法>/seeds/`，证书已与精确最短步数核对，全部正确）。

| 批次 | 内容 | 日志 | 状态 |
|---|---|---|---|
| `mlaq_cert/20261127_smoke_ws3`、`mlaq_langmarl_v4_cert/20261127_smoke_ws3` | 冒烟：4 步 case 0–1 | `$D/logs/smoke_<算法>_20261127.log` | 11/27 12:03 启动；case 0 均一次最优，证书写入正常 |
| `mlaq_langmarl_v5/20261127_smoke_d4c25` | 冒烟：4 步 case 25–27（需两次交接，v4 失败的 case） | `$D/logs/smoke_mlaq_langmarl_v5_20261127.log` | 11/27 12:05 启动 |
| `mlaq_langmarl_v4_cert/20261127_1206_gpt61sol_ws3`、`…_ws4` | LangMARL v4 + 改进点二，4 步（L4 `run_2` 快照）、5 步（`run_3` 快照） | `$D/logs/val_mlaq_langmarl_v4_cert_d{4,5}_20261127_1206.log` | 完成（11/28 12:10 前）：终优 48 vs 50（0:2），LLM 调用 −42%/−36%，撞 40 节点上限 0 vs 11 |
| `mlaq_cert/20261127_1206_gpt61sol_ws3`、`…_ws4` | MLAQ + 改进点二，4 步（基线 `run_2` 快照）、5 步（`run_3` 快照） | `$D/logs/val_mlaq_cert_d{4,5}_20261127_1206.log` | 完成：终优 43 vs 42（1:0），LLM 调用 +16%/+1%（在原版 MLAQ 上不省） |
| `mlaq_langmarl_v5/20261127_1211_gpt61sol_ws3`、`…_ws4` | LangMARL v5（1b 多步修正路线），4 步（L4 `run_2` 快照）、5 步（`run_3` 快照） | `$D/logs/val_mlaq_langmarl_v5_d{4,5}_20261127_1211.log` | 完成：终优 55 vs 50（7:2，胜例全是需多次交接的 case），交接 case 10/14 vs 4/14；冒烟中 4 步 case 25 评审第一次就给出 4 步最优路线 |
| `mlaq_tipfix/20261127_1241_gpt61sol_ws3`、`…_ws4` | 公平性对照：MLAQ，只把对话提示 Tip 1 改为与环境一致，4 步、5 步（基线快照） | `$D/logs/val_mlaq_tipfix_d{4,5}_20261127_1241.log` | 完成：终优 48 vs 42（9:3），交接 case 5/14 vs 0/14 |
| `mlaq_langmarl_v4_nohint/20261127_1241_gpt61sol_ws3`、`…_ws4` | 公平性对照：LangMARL v4 删去评审提示中的交接规则，4 步、5 步（L4 快照） | `$D/logs/val_mlaq_langmarl_v4_nohint_d{4,5}_20261127_1241.log` | 完成：终优 49 vs 50（1:2），交接 case 4/14 vs 4/14 |

11/28 用户决定（按建议）：实验沿用原提示词，同时报告两个对照组；价值认证定位为最终算法的效率模块；启动 v5 与 v5+cert 两个完整实验（见上方完整实验表）。

对照组的由来：对话提示 Tip 1 写着目标面板必须为空，而环境的合法性检查和标注最优步数都允许同一步交接，LangMARL 评审的提示又写明可以交接（见两个版本的 README）。
对比：`python3 $D/analysis/compare_val_20261127.py [--partial]`（11/27 后加的批次登记在 `$D/analysis/val_20261127_extra.tsv`）。探针输出与诊断脚本：`$D/analysis/probe_20261127/`、`$D/analysis/diagnostics_20261127/`。

## 运行 MLAQ 基线（gpt-6.1-sol）

```bash
cd <工作区>/VDN-MLAQ
export MUJOCO_GL=egl
$D/envs/mlaq/bin/python -u algorithms/mlaq/run_MLAQ.py \
  --task sort_dialog --llm_source gpt-6.1-sol --reasoning_effort low \
  --optimal_steps 1 --num_cases 1 --tsteps 8 --skip_display --no_video --epoch mlaq/<批次名>
```

`--no_video`（2026-11-25 起默认使用）跳过相机渲染和回放视频导出，不改变物理仿真与结果；基线整批约省 1.5 小时（约 16%）和 1.1 GB 磁盘。`run_benchmark.py` 也接受 `--no_video`；`$D/scripts` 里的脚本默认关闭视频，设 `VIDEO=1` 可恢复。目前只在 mlaq、vdn_mlaq_v4、mlaq_langmarl_v2 三个版本里实现。

gpt-6.1-sol 的接口只稳定接受默认 `temperature=1`，推理强度最低档为 `low`（不支持 `light`），这些在 `algorithms/mlaq/llm_options.py` 中处理。
以往 deepseek 批次为 `temperature=0`，两者不是同一采样条件。

尚未在本机的内容：以往实验数据与日志（原在 Windows `D:/MyDocuments/Project/MLAQ/`）。拷入时放 `$D/data/`。
