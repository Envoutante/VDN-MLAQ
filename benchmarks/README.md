# 跨基准任务

MAPF、BoxNet2、Hospital、Blocks World、Sandwich 五个任务的统一适配。各算法版本共用同一套环境、提示词、案例和执行流程，
`algorithms/` 下的算法代码不需要为新任务改动。

| 任务 | 地图 | 最优步数 | 例数 | 案例来源 |
|---|---|---|---:|---|
| `mapf` | `bays`、`bridge` | 5–9 | 20 + 20 | 自建，固定随机种子抽样 |
| `boxnet2` | `packNW`、`packSE` | 3–4 | 12 + 12 | 自建 |
| `boxnet2` | `row`（更难的布局） | 5–6 | 12 | 自建 |
| `hospital` | `pockets`、`cross` | 8–10 | 9 + 9 | 自建，8、9、10 步轮流排列 |
| `mapf` | `ring5`、`tee4`、`tee5`（4–5 个机器人） | 8–14 | 4 + 4 + 8 | 自建，12/17 直接规划探底用 |
| `boxnet2` | `row5`、`long5`（5 个箱子） | 6–8 | 8 + 8 | 同上 |
| `hospital` | `tee` | 12–24 | 16 | 同上 |
| `sort` | 步长 `1`–`6` | 1–6 | 209 | RoCoBench Sort 的文字版，只供 `direct.py` 使用 |
| `blocksworld` | 步长 `2,4,6,8,10,12` | 2–12 | 179 | 仓库自带数据，每种步长前 30 例 |
| `sandwich` | 步长 `6,8,10` | 6–10 | 42 | 仓库自带数据与仿真环境 |

自建案例的最优步数由广度优先搜索得到（`make_cases.py`），与同门 12/17 报告的步数范围相同，但地图和案例不是同一批。

## 运行

```bash
python -m benchmarks.run --algorithm mlaq --task mapf --maps bays --batch 20261217_bays
MUJOCO_GL=egl python -m benchmarks.run --algorithm mlaq --task sandwich --maps 6,8,10 --batch 20261217
```

- 同一批次内的案例按顺序运行并共用记忆；MAPF、BoxNet2、Hospital 每张地图单独一个批次。
- 重复同一命令即断点续跑。输出在 `data/<任务>_dialog/<算法>/<批次>/run_<k>/case_<i>/`，逐请求账本为批次目录下的 `requests.jsonl`。
- `--endpoint` 是 `.env` 中的字段前缀。不同接口的结果不能混在一个对比里。
- 单个案例超过 600 次请求时记为失败（`--case_requests`）。

## 工具

- `report.py`：首次最优、最终最优、请求、token、费用，以及两两配对检验。
- `trajectories.py`：用真实剩余步数标注每一步想象与执行，统计次优从哪一步开始、评审有没有找到最优路线。
- `forbidden_audit.py`：核查“已知动作不再提议”是否挡住了当前目标的最优动作。
- `direct.py`：直接规划对照，不经对话和记忆，直接请模型写整条路线；`--compare` 与其他方法逐例比较，`--selftest` 离线自检。新的对比都应带上它。
- `mismatch.py`：规则与实际有出入的探底（12/18）。提示里的说明书不变，实际环境的地图或够得到的位置改一处（走不通 / 捷径），直接规划写完就执行，比较带历史与不带历史两种做法；`--make_cases` 生成 `cases/mismatch_*.json`，`--selftest` 离线自检，`--report` 汇总。Sort 的够得到范围因此改为实例属性 `self.reach`（逐个转移核对过，与原来一致）。
- `selftest.py`：用会出错的模拟模型离线跑完整流程，并用广度优先搜索核对全部证书。改动代码后先跑它。

## 与 Sort 流程的差别

流程与 `roco_runner` 相同（想象、执行至多三次、评审、写证书）。适配层对 `mlaq_langmarl_v5_cert` 做了三处调整，Sort 上不会触发：

1. 评审的规则说明、动作写法换成当前任务的，修正路线长度上限由 8 步放宽到 16 步（`critic.py`）。
2. 证书按目标分表保存。
3. 各案例目标不同的任务（Blocks World、Sandwich）里，已知动作只有在后继已有通往当前目标的路线时才不再提议。
   原规则禁掉记忆中的全部动作，会挡住新目标的最优动作。

MLAQ 基线的代码保持原样，有两处已知行为需要在解读结果时考虑：

- `check_path_exist` 只迭代 10 轮，认不出超过 10 步的已知路线。
- 某一步首次尝试就放弃决策时会崩溃，执行器把它记为决策失败。

`mlaq_langmarl_v5_cert` 起的 C² 版本，价值迭代已改为迭代到收敛（Sort 的 324 个记忆快照上结果不变）。

`mlaq_langmarl_v7_cert` 在执行之前不读取标注最优步数，评审提示对所有任务相同（不使用各任务的 `review_hint`）。
Sort 上的 MLAQ 与 C²（包括 v7）都在原来的仿真环境里运行，不走本目录的 `sort` 文字版。v7 接新接口用 `algorithms/mlaq_langmarl_v7_cert/run_benchmark.py --endpoint GPT61_NEW`（12/19，见 `$D/scripts/sort1219.sh`）。
自检会用代理环境核对前一点：规划器一读取 `optimal_steps` 就报错。

Sandwich 环境原来的食材描述会把所有接触到的下方食材拼在一起，这里只取最上面的一个（`sandwich.py`），所有方法一致。

Overcooked-AI（厨房）的统一入口是 `benchmarks/overcooked.py`（12/19）：`--algorithm` 可选 MLAQ 系列各版本（按各自的 `run_MLAQ.py --task overcooked_dialog` 启动）或 `act_only`，
`--endpoint` 选接口（密钥从 `.env` 读，不进仓库），`--selftest` 离线自检。目前地图固定为 Forced Coordination（官方版本里叫 `random0`）。
v7 的厨房入口原先沿用 v5 的 `review_context` 参数，一启动就报错，12/19 已改为通用评审（只给规则、动作写法和检查要点）。
