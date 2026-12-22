# 结题答辩与证据索引

[最终 PPT](恢复边界选择_研究型结题版.pptx) · [PDF 预览](恢复边界选择_研究型结题版.pdf) · [工程答辩速查](恢复边界选择_工程答辩速查.md) · [仓库首页](../README.md)

第 1–28 页为主讲，第 29–32 页为答疑附录。逐页讲稿与答疑提示在 PowerPoint 的备注区。PDF 供阅读幻灯片，封面按最终 PPT 补齐了署名。早期报告中的页码对应当时的草稿，查阅最终版以本表为准。

| 页码 | 对照内容 | 证据与方法 |
| --- | --- | --- |
| 1–4、29 | 合法恢复点与三类策略 | [恢复语义](../docs/simulator-baseline.md) · [策略与离线最优](../docs/trace-oracle.md) |
| 5–9 | 两点分界和 Weka 请求 398 | [成本模型](../docs/r12-balance-results.md) · [临界探针](../docs/evidence/r12-balance.probes.csv) |
| 10–14 | 排队、容量、多前驱与百炼请求 333 | [覆盖时间分析](../docs/r12-coverage-check.md) · [预测汇总](../docs/evidence/r12-coverage.csv) · [事件对照](../docs/evidence/r12-unshared.json) |
| 15–16 | 百炼 B481 人工干预与整队影响 | [R08 反例](../docs/r08-counterexample-mechanisms.md) · [放置对照](../docs/r12-coverage-check.md#追加检查整队收益与放置) |
| 17–22、24–25 | 三批负载、成本扫描与策略对比 | [逐请求归档](../docs/evidence/r12-balance.zip) · [126 组汇总](../docs/evidence/r12-balance.summary.csv) · [交互图表](../docs/r12-balance.html) |
| 23 | 主网格收益与离线界 | [求界方法](../docs/r12-balance-bounds.md) · [90 组数据](../docs/evidence/r12-balance.bounds.csv) |
| 26–28 | 尾延迟、适用域与选点规则 | [12× 补测](../docs/r12-balance-results.md) · [多前驱模型](../docs/r12-coverage-check.md) |
| 30 | 看后继的增量收益 | [R12 分组对照](../docs/evidence/r12-followers.csv) · [R08 额外搜索](../docs/r08-entry-refinement.md) |
| 31–32 | 实验环境、成本来源和文献 | [标定与补测](../docs/r12-weka-ssd.md) · [本机验证](../docs/r10-local-acceptance.md) · [模型配置](../configs/qwen3.5-4b.json) · PPT 末页文献链接 |

**第 23 页的两个分母。** 1.73% 用 Local-cost 的总响应时间作分母。78.36% 用相对 Local-cost 最多可省的时间作分母。5,490 个窗口与档位组合中，5,418 个求得精确最优，另 72 个使用离线响应下界，因此第二个百分比是保守下界。12× 补测和 B481 人工对照均在主网格之外。

**第 30 页的后继对照。** 固定计算速度 1×，取 SSD 耗时 1×、4×、16×。4,770 次配对中 2,298 次没有已到达后继。其余 2,472 次只有百炼留出 16× 的一次选点发生变化。该档 282 条请求不看后继时平均快 2.68 ms。CSV 末列为不看后继减最多看四条后继的平均响应时间。此处比较两个队列推演设置，不能与第 23 页的逐请求基线混用。

[离线检查](../scripts/validation/check_r12_delivery.py)从归档重算汇总并核对各表，离线最优界和后继对照使用已保存的结果。若已按[实验索引](../docs/experiment-index.md)备齐原始轨迹，可在仓库根目录用 PowerShell 运行以下命令复跑第 30 页的 R12 子集。

~~~powershell
$env:PYTHONPATH='src'
python -m scripts.data.audit_r12_followers
~~~
