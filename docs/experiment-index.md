# 实验输入与复现

脚本按任务分类，见[脚本索引](../scripts/README.md)。下列命令均从实验仓库根目录运行。

- **续算：** [4K](evidence/prefill-vulkan-4k.json) 与 [8K](evidence/prefill-vulkan-8k.json) 成本网格来自 RTX 4060 Laptop 上的 Qwen3.5-4B Q4_K_M、llama.cpp b10923 Vulkan。按已恢复前缀与后缀插值，网格外不外推。
- **搬运：** [基础路径](evidence/load-io-profile.json)、[SSD 经锁页内存上传](evidence/load-staged-ssd-profile.json)；原始[分段读数](evidence/load-staged-ssd.csv)、[双路径并发](evidence/boundary-physical-channels.csv)、[与 prefill 并发](evidence/boundary-joint-contention.csv)。
- **主对照：** [算法、离线最优、表格及复算](trace-oracle.md)。[压缩包](evidence/replay-inputs.zip)保留原始回放和参数，[真实两槽恢复与外推](archive/gpu-studies/gpu-boundary-restore.md)可独立核对。
- **第三阶段 CPU 对照：** [动态状态干预、门控与留出回放](archive/cpu-studies/dynamic-cpu.md)。
- **CPU 最新增量与离线验收：** [成果入口](archive/cpu-studies/dynamic-cpu-latest.md)。可先运行 `python -m scripts.validation.check_dynamic_cpu_delivery`，无需网络或原始公开轨迹。

早期前瞻研究已合并为[有限暂存容量下的前缀恢复边界选择](dynamic-gpu-lookahead-report.md)。报告统一列出结论、证据、适用边界与后续方向，第 6 节索引各轮详细推导和复现命令。

前瞻算法的分轮输入、反例和复现命令集中在[主报告第 6 节](dynamic-gpu-lookahead-report.md#6-合并与复现索引)和[证据附录](archive/gpu-studies/dynamic-gpu-lookahead-appendices.md)。

本项目所有动态因素研究均遵循[研究约束与因素取舍协议](recovery-research-protocol.md)：先按影响程度和可量化性排序，再用消融、留出与损失预算决定是否简化。

R02 的 CPU 判据、反例、GPU 观测与复算命令见[阶段验收](r02-cross-review.md)。

R07 的到达、跨模型与跨负载验证见[扩展结果及复现命令](r07-extension-results.md#复核与复现)。可先运行 `python -m scripts.validation.check_r07_extension`，无需原始轨迹。

R08 的跨模型、跨容量和原生成本留出见[结果及复核命令](r08-model-capacity-results.md#复核与出处)。归档可以用 `python -m scripts.validation.check_r08_capacity` 离线复核，无需下载权重或请求轨迹。 后续反例的逐条复算与候选策略分别见 [R08-CPU-03](r08-counterexample-mechanisms.md) 和 [R08-CPU-04](r08-entry-refinement.md#自验复现和交接)。新源窗、尾部干预与不替换决策见 [R08 接替验证](r08-takeover-results.md)。

R09 研究 CPU 选点时间与质量、预取及 GPU 关键路径余量和预设预算；见[实验与统计设计](r09-decision-time-budget-plan.md)及[实证、数据与复核命令](r09-decision-time-budget-results.md#结论与复核入口)。

R10 的本机接口、机制、预填充和流式服务留出见[本地验收](r10-local-acceptance.md)。使用[归档复算入口](r10-real-execution-experiment-plan.md#6-主实验复跑与归档复算)核对正式结果，所需的冻结输入包存于本机忽略目录。

R11 代码会话的轨迹准备与外推见[轨迹说明](r11-coding-agent-recovery.md)。

R12 结题可先运行 `python -m scripts.validation.check_r12_delivery` 离线复核。另见[逐页证据与后继对照](../defense/README.md)、[离线界](r12-balance-bounds.md)与[预取机会](r12-coverage-check.md)。

R12-CPU-03 至 06、ANA-03：[双因素实验、预取对照及复算](r12-balance-results.md) · [交互图表](r12-balance.html)。

R12 百炼与 Weka 的 [1× 等时补测和复算](r12-weka-ssd.md#等时补测复算)。Weka 原始 SSD 扫描、串行对照及离线枚举见[结果及复算](r12-weka-ssd.md#复算)。

R11 的代码 Agent 工具循环、Weka 父子代理原始时序回放与长前缀 GPU 配对见[结果及复算](r11-coding-agent-recovery.md#复算)。

## CPU 前瞻审计数据归档

主报告与附录中以文件名标注的 `dynamic-lookahead-*.csv` 收在[审计数据 ZIP](evidence/lookahead-audit-csv.zip)，[SHA-256 清单](evidence/lookahead-audit-csv.sha256)列出归档成员。CSV 内容不变；JSON 摘要、反例输入和 GPU 实测仍单独保留。`scripts/validation/` 中的归档检查会按需读取，缓存写入 Git 忽略的 `outputs/lookahead-evidence/`，无需先手动解包。

~~~sh
python -m scripts.validation.lookahead_evidence verify
python -m scripts.validation.lookahead_evidence list
python -m scripts.validation.lookahead_evidence extract dynamic-lookahead-snapshot-gap-7760.csv
~~~

`extract` 不带文件名时提取全包。重新生成的新审计结果先写入 `outputs/`；不要将解包副本放回 `docs/evidence/`。

## 从公开轨迹重新运行主对照

~~~sh
python -m scripts.data.fetch_bailian
python -m scripts.data.fetch_bailian --verify-only
python scripts/check_fixture.py
python -c "from pathlib import Path; Path('outputs').mkdir(exist_ok=True)"
traces="qwen_coder_blksz_16.jsonl qwen_traceA_blksz_16.jsonl qwen_traceB_blksz_16.jsonl"
common="--trace $traces"  # 下列命令按 POSIX shell 展开变量；PowerShell 中可直接填写文件名。
python -m scripts.cpu.replay.study_load_routing $common --cohort 109 --windows 3 --path ssd --rates 1 8 11 12 16 32 --max-prompt 3584 --grid docs/evidence/prefill-vulkan-4k.json --request-metrics --no-snapshots --policies next4 entry mixed-reuse-estimate reuse-cross-tier-fallback adaptive adaptive-screened adaptive-strict --out outputs/adaptive-holdout-109.csv
python -m scripts.cpu.replay.study_load_routing $common --cohort 120 --windows 2 --path all --rates 1 8 11 12 16 32 --max-prompt 3584 --grid docs/evidence/prefill-vulkan-4k.json --request-metrics --no-snapshots --zero-only --policies next4 entry mixed-reuse-estimate adaptive-mean adaptive-mean-audit adaptive adaptive-strict --out outputs/adaptive-objectives-120.csv
~~~

手算和零开销回放是确定性的。注入决策耗时的结果取决于运行机器；要复算原表，使用压缩包里的原始 CSV。其余主对照参数见[自适应实验清单](evidence/adaptive-manifest.json)和[本机成本实验清单](evidence/local-cost-study-manifest.json)。

逐请求反例可用固定其余边界的干预重建：

~~~sh
python -m scripts.cpu.replay.study_tail_witness --trace qwen_traceA_blksz_16.jsonl --window 77 --placement ssd --spacing 1 --budget 128 --rate 32 --path all --reference-policy mixed-estimate --intervene-policy mixed-projected-entry
python -m scripts.cpu.replay.study_tail_witness --trace qwen_coder_blksz_16.jsonl --window 89 --placement split --spacing 1/4 --budget 128 --rate 32 --max-prompt 3584 --grid docs/evidence/prefill-vulkan-4k.json --overlap-profile configs/overlap-ssd-compute-half-control.json
python -m scripts.cpu.replay.study_tail_witness --trace qwen_coder_blksz_16.jsonl --window 96 --placement ssd --spacing 1 --budget 128 --rate 32 --overlap-profile configs/overlap-disabled-control.json --ssd-estimate-factor 2 --intervene-policy reuse-cross-tier-guard
~~~

## 调度与传输拓扑的独立对照

以下实验用于检查结论能否跨暂存释放规则、预取放置、双槽及传输通道成立。它们与单槽选点的离线最优表使用不同的事件约束。

~~~sh
for cohort in 18 24; do
  python -m scripts.cpu.replay.study_reservation_placement --cohort $cohort --out "outputs/reservation-placement-$cohort.csv"
done
python -m scripts.cpu.replay.study_reservation_placement --cohort 24 --timer-ms 100 --zero-only --out outputs/reservation-placement-timer-24.csv
python -m scripts.cpu.analysis.summarize_reservation_placement outputs/reservation-placement-18.csv outputs/reservation-placement-24.csv outputs/reservation-placement-timer-24.csv
python -m scripts.cpu.replay.study_reservation_placement --cohort 24 --windows 1 --trace qwen_thinking_blksz_16.jsonl --timer-ms 100 --zero-only --out outputs/reservation-timer-witness.csv
for cohort in 18 24; do
  python -m scripts.cpu.replay.study_batch_recovery --cohort $cohort --out "outputs/batch-recovery-$cohort.csv"
  python -m scripts.cpu.replay.study_batch_recovery --cohort $cohort --no-io-contention --out "outputs/batch-no-io-$cohort.csv"
done
python -m scripts.cpu.analysis.summarize_batch_recovery outputs/batch-recovery-18.csv outputs/batch-recovery-24.csv
python -m scripts.cpu.analysis.summarize_batch_recovery outputs/batch-no-io-18.csv outputs/batch-no-io-24.csv
python -m scripts.cpu.replay.study_batch_recovery --cohort 18 --start-window 21 --windows 1 --trace qwen_coder_blksz_16.jsonl --out outputs/batch-attribution-local.csv
python -m scripts.cpu.replay.study_batch_recovery --cohort 18 --windows 1 --trace qwen_coder_blksz_16.jsonl --out outputs/batch-attribution-stress.csv
~~~

~~~sh
python -m scripts.cpu.replay.study_queue_objective --skip 24 --long 8192 --rates 1 32 --out outputs/boundary-queue-objective-8k.csv
python -m scripts.cpu.analysis.summarize_queue_objective outputs/boundary-queue-objective-8k.csv --expected-cases 288
python -m scripts.cpu.replay.study_queue_objective --skip 18 --rates 32 --loss-source docs/evidence/boundary-queue-loss-input.csv --diagnostics outputs/queue-counterfactual.jsonl --repeats 0 --out outputs/queue-selected.csv
~~~

~~~sh
for lanes in shared independent; do
  python -m scripts.cpu.replay.study_queue_objective --skip 24 --long 8192 --lanes $lanes --lane-core --rates 1 32 --out "outputs/lane-objective-24-$lanes.csv"
done
python -m scripts.cpu.replay.study_queue_objective --skip 24 --long 8192 --lanes coupled --lane-core --lane-probes --rates 1 32 --out outputs/lane-objective-24-coupled.csv
python -m scripts.cpu.replay.study_queue_objective --skip 24 --long 8192 --lanes coupled --joint-prefill --lane-core --lane-probes --rates 1 32 --out outputs/lane-objective-24-joint.csv
python -m scripts.cpu.analysis.summarize_lane_objective outputs/lane-objective-24-shared.csv outputs/lane-objective-24-independent.csv outputs/lane-objective-24-coupled.csv outputs/lane-objective-24-joint.csv
~~~

## 双槽计时留出验证

只读已存的三组原始配对：同时提交、150 ms 校准和 300 ms 留出。该实验用于证明简单进度估计的误差，和真实深恢复评估是不同对照。

~~~sh
python -m scripts.gpu.analysis.validate_batch_join docs/evidence/batch-warm.json docs/evidence/batch-stagger-150.json docs/evidence/batch-stagger-300.json
~~~

## GPU 归档区间审计

主报告第 3.23 节的区间审计使用已有 CSV。运行 `python -m scripts.validation.audit_gpu_interval_coverage --check docs/evidence/dynamic-gpu-interval-audit-7870.json` 可复核冻结区间、来源哈希与逐批计数。
