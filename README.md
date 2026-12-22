# 混合模型分层前缀缓存的恢复边界选择

**科研课堂 · 2026 年 12 月 22 日结题**　[答辩 PPT（含讲稿）](defense/恢复边界选择_研究型结题版.pptx) · [PDF 预览](defense/恢复边界选择_研究型结题版.pdf) · [逐页证据索引](defense/README.md) · [交互图表](docs/r12-balance.html)

同一段前缀有多个合法检查点时，从更深处恢复可以少算一段，但可能要等 SSD 搬运。前序请求的计算能掩盖部分等待。我们固定缓存放置、请求顺序、计算和传输规则，只改变恢复点，比较最深点（Longest）、逐请求成本（Local-cost）和已到达队列推演（Entry）。

| 结题问题 | 主要发现 | 复核材料 |
| --- | --- | --- |
| 排队何时改变选择？ | 浅点已就绪、深点可立即预取且无资源争抢等干扰时，若少算的时间小于搬运耗时、却大于预取后剩余等待，考虑预取就会倾向深点。 | [两点推导与临界复核](docs/r12-balance-results.md) |
| 只估计预取时间够用吗？ | 百炼留出窗口中，计入多条前序续算后，506 次改选命中 483 次，仍漏报 23 次、误报 54 次。共享、瞬时占用与请求间影响仍需推演。 | [预取机会复核](docs/r12-coverage-check.md) |
| 多看队列的收益有多大？ | 90 组主网格中 Entry 比 Local-cost 快 23 组，另 67 组持平。按请求数加权，平均响应缩短 66.39 ms（1.73%），至少缩小了与离线最优差距的 78.36%。 | [离线界](docs/r12-balance-bounds.md) · [逐组数据](docs/evidence/r12-balance.bounds.csv) |

主网格使用 Qwen3.5-4B 成本模型、单计算槽、串行搬运和共享预取额度。百炼原窗、百炼留出与 Weka 共 1,590 个请求位置，各回放 30 档，合计 47,700 次请求与档位组合。响应时间从到达到预填充完成，主表未计选点开销。硬件实测用于标定。平均响应改善不能直接推断线上首字延迟、尾延迟或吞吐改善。详见[真机验证](docs/r10-local-acceptance.md)和[代码会话的外推范围](docs/r11-coding-agent-recovery.md)。

## 离线复核

解压后在本文件所在目录运行，使用 Python 3.12 或 3.13 标准库即可。以下命令无需联网、原始轨迹、模型权重或 GPU。

~~~sh
python scripts/check_fixture.py
python -m scripts.validation.check_r12_delivery
python scripts/simulate.py --prefetch-mib 160 --policy local-cost adaptive offline
~~~

第一条检查四档预算的 36 个手算组合等用例。第二条检查冻结输入、重算 126 组汇总并核对离线界与答辩数字。第三条演示三请求小样例，逐请求和自适应策略均为 31 ms，离线最优为 30.75 ms。这个样例独立于 R12 主实验。

## 仓库导航

- [模拟器](src/restore_edge_select/) · [模型与成本配置](configs/) · [手算输入](fixtures/) · [脚本索引](scripts/README.md)
- [R01–R12 阶段台账](docs/work-plan.md) · [研究文档](docs/README.md) · [实验复现与数据准备](docs/experiment-index.md) · [归档证据](docs/evidence/)
- [研究协议](docs/recovery-research-protocol.md) · [协作约定](CONTRIBUTING.md)

完整轨迹回放需另备百炼与 Weka 原始数据。仓库保留清单、配置、脚本和精简证据。本地环境、原始轨迹、模型权重与运行输出均不随包分发。
