# LangMARL v4 + 价值认证的探索分配

从 [mlaq_langmarl_v4](../mlaq_langmarl_v4/README.md) 派生（2026-11-27），只加"价值认证的探索分配"（方案见工作区 `方案_两个改进点_20261127.md` 的改进点二）。用来检验改进点二在 LangMARL v4 之上是否仍然省调用、不掉最优率。

## 为什么改

gpt-6.1-sol 完整实验中，基线 998 次 LLM 扩展里 666 次（67%）、LangMARL v4 525 次里 235 次（45%）发生在此前 case
已以标注最优步数走完的路线上，在这些状态上几乎不可能再找到更好的动作。与此同时，基线 29 个失败中 22 个、
LangMARL v4 13 个失败中 12 个撞上临时树 40 节点上限而提前结束。"排除已知动作"（`mlaq_exclude_known`）只是逼 LLM
换一个动作，热启动对照无效；这里改为在这些状态上不调用 LLM。

## 改了什么

1. **证书**：case 以标注最优步数完成时，沿永久记忆中从起点出发的最短路线，把第 k 步前的状态记为已认证，
   最优剩余步数 = 最优步数 − k，存入永久记忆的 `certified` 表并随树保存，跨 case 累积（`prompting/certified.py`、
   `runner/roco_runner.py` 的 case 收尾）。标注最优步数与 MLAQ 原算法判定"已最优、停止搜索"用的是同一信息。
2. **使用**：每次刷新临时树（`fill_temp_lang_tree` 末尾、计算 UCB 之前），临时树里的已认证状态去掉虚拟子节点并标记
   动作已穷尽，不再调用 LLM 扩展（也不在此触发按建议的定向扩展：已认证状态的后续已最优）；若该状态还没有已知边，就把记忆中从它出发的最短路线接入临时树，沿途状态同样认证。
   已认证状态的最优后续已在记忆中，新提案最多与之持平，所以不会让路线变差。
3. `LangTree.load` 同时读取 `certified` 表（原来只读节点）。

`case_result.json` 新增 `certified`：`virtual_removed`（去掉的虚拟子节点数）、`adopted_edges`（接入的记忆边数）、
`added`（本 case 新增或收紧的证书数）、`total`（证书表大小）。日志关键字 `cert:`。

## 热启动

从其他批次的快照热启动时，先用 `$D/scripts/seed_certificates.py` 按该批次此前已完成的 case 重建证书（不改动原快照），
再把生成的快照交给 `run_warmstart.sh`：

```bash
python $D/scripts/seed_certificates.py --alg algorithms/mlaq_langmarl_v4_cert --snapshot <批次>/run_2/lang_tree.pth \
    --batch <批次> --max_opt 3 --out $D/data/sort_dialog/mlaq_langmarl_v4_cert/seeds/<名称>.pth
ALG=mlaq_langmarl_v4_cert SNAP=<生成的快照> START_OPT=4 END_OPT=4 bash $D/scripts/run_warmstart.sh
```

已生成的种子快照在 `$D/data/sort_dialog/mlaq_langmarl_v4_cert/seeds/`，证书均已与精确最短步数核对无误。

环境资源文件与 mlaq_langmarl_v4 硬链接共享，请勿就地修改资源文件。
