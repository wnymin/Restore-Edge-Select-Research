# 研究阶段台账与 R01 分工记录

## 阶段台账

2026-12-22，R12 存算成本与恢复选点完成课程结题归档。[最终答辩与证据](../defense/README.md)覆盖主网格、离线界、有效预取机会与后继对照。各阶段验收范围沿用原记录。连续批处理、多卡并行和线上净收益仍未验证。

| 阶段 | 主题 | 状态 | 计划与验收入口 |
| --- | --- | --- | --- |
| `R01` | 动态因素辨别与在线选点对照 | 历史计划；CPU B1–B3 已验收，GPU 按分线证据记录，不标整轮已验收 | [R01 双人分工](#r01) · [CPU 验收](dynamic-cpu-completion.md) · [GPU 证据汇总](archive/gpu-studies/dynamic-gpu-lookahead-appendices.md#round-gpu-findings) |
| `R02` | 固定容量下的后续状态判据 | 2026-11-19 已按限定子域验收，保留完整求值 | [R02 计划](archive/r02-process/next-round-plan.md) · [独立分工](archive/r02-process/r02-independent-work-protocol.md) · [CPU 交付](archive/r02-process/r02-cpu-results.md) · [GPU 交付](archive/r02-process/r02-gpu-observation.md) · [验收结论](r02-cross-review.md) |
| `R03` | 动态因素量化、在线可用性与影响评估 | 2026-11-19 已结项（R03/v1.0）；本方接替完成 MET/INV/APP-01/APP-02/INT-01，因素级不可识别 L、组合证据和成本边界已作为结论登记 | [因素结果与后续顺序](r03-factor-sequence.md) · [结项记录](r03-completion.md) · [分工计划归档](archive/r03-process/r03-factor-assessment-plan.md) |
| `R04` | Online dynamic boundary-selection strategy and validation | 2026-11-20 CPU scope accepted: CPU-01 delivered; CPU-02 completed by user takeover; CPU-03 triggered and tested with no observed standalone gain; no independent collaborator artifact/replication. Broader GPU/service validation remains separate. | [R04 plan](archive/r04-process/r04-trace-validation-plan.md) / [final acceptance](r04-final-acceptance.md) |
| `R05` | Static/dynamic strategy regimes and online portfolio switching | Completed (2026-11-20); CPU scope accepted with positive net holdout result; single-owner execution by user side; acceptance requires net improvement over strongest fixed baseline on frozen holdout, otherwise report failure without claiming success. | [R05 plan](r05-strategy-portfolio-plan.md) / [CPU report](r05-strategy-portfolio-report.md) |
| `R06` | 模型与成本适用域验证 | 2026-11-20 CPU 交付验收，重校准只在合成高成本组达到性能判据 | [R06 计划](archive/r06-process/r06-model-cost-transfer-plan.md) · [R06 结项](r06-completion.md) |
| `R07` | `entry-replay` 泛化性研究 | 2026-11-23 预登记的 CPU 扩展验证完成；原 4B 选点接近离线最优，模型资源配比改变后发现跨窗缺口；2026-11-24 补充本机真实调度机制和接口资格验证，非完整策略闭环 | [扩展结果](r07-extension-results.md) · [设计](r07-entry-replay-generalization.md) · [到达分线结果](r07-arrival-results.md) · [反常点](archive/r07-process/r07-anomaly-register.md) · [扩展预登记](archive/r07-process/r07-extension-preregistration.md) · [本机真实调度](r07-live-scheduling-results.md) |
| `R08` | 模型 × 暂存容量：验证近最优结论的适用域 | 2026-11-24 已复核 R08 实验交付；近最优仅在部分模型／容量组合成立，原生 27B 未覆盖 | [结果与验收](r08-model-capacity-results.md) · [预登记与勘误](archive/r08-process/r08-preregistration.md) · [后续计划与负责人变更](r08-counterexample-optimization-plan.md) · [后续接替结项：候选不替换](r08-takeover-results.md)（2026-11-24；未做独立盲验或真实策略 A/B） |
| `R09` | 恢复边界的选点时间、质量与预算 | 2026-11-25 已结项；单次并行余量存在，但正预算未过留出，预设 0 ms 额外搜索；不改默认策略 | [计划与分工](r09-decision-time-budget-plan.md) · [结果与验收](r09-decision-time-budget-results.md) |
| `R10` | `entry-replay` 的真实执行与服务收益验证 | 2026-11-26（JST）本机范围验收。60 对预填充主实验的正收益未达门槛，主实验及可比较的 23 对单槽服务均无选点差异。连续合批策略性能未覆盖，A100／V100 未执行 | [实验方案与分工](r10-real-execution-experiment-plan.md) · [验收、证据及未覆盖项](r10-local-acceptance.md) · [R10-ANA-01 自然负载分析](r10-natural-workload.md) |
| `R11` | 代码 Agent 的工具循环与混合缓存恢复边界 | 2026-11-27 完成当前范围审查。真实到达回放零前瞻改选，完成长上下文续算配对，论文主线判据未通过 | [计划、分工与结果](r11-coding-agent-recovery.md) |
| `R12` | 百炼与 Weka 的存算成本、预取机会与恢复选点 | 2026-12-15 完成 CPU 回放、计算成本归一化及等时补测。以 512 token 计算为参照，1× 下百炼改选 602/7,488，Weka 6/684；未实测服务提速 | [计划、分工与结果](r12-weka-ssd.md) · [追加存算双因素计划](r12-balance-plan.md) · [2026-12-15 CPU-03 至 06、ANA-03 已验收：相同速度比不保证选点相同](r12-balance-results.md) · [R12-ANA-04 主网格离线界](r12-balance-bounds.md) · [R12-ANA-05 有效预取机会复核](r12-coverage-check.md) |

<a id="r01"></a>

## R01 双人分工：动态感知的恢复边界选择

以下保留 R01 原有 A1–A3／B1–B3 分工与证据；已验收工作不重复排期。

目标：在能拉开策略差距的成本配置下，解释同一配置内哪些请求与负载状态会改变选点收益，建模并验证利用这些信息的在线决策。动态状态是否比静态硬件规格更有解释力，作为待检验的假设。

| 组别 | 负责的问题 | 工作量安排 | 主要交付物 |
| --- | --- | --- | --- |
| A：需要 GPU 验证 | 动态因素能否在真实服务内改变选点？哪些量可在决策前观测，并据此做低开销决策？ | A1 物理配对与成本拆分；A2 状态建模及留出验证；A3 低开销规则与实测对照。每项约占组内三分之一，可用 CPU 分析实测。 | 真实配对与配置、可复算分析、在线信号与规则、实测边界及成本范围。 |
| B：只需 CPU 验证 | 在固定执行器内，动态状态通过哪些机制影响选择？何时值得付出推演成本？ | B1 配对干预及标注；B2 状态模型与在线策略；B3 留出回放及离线最优对照。每项约占组内三分之一。 | CPU 复现脚本、动态策略与例证、留出表和适用边界。 |

## B 组：只需 CPU 验证的工作说明

首轮 B1 合成干预已完成：[动态 CPU 配对结果与复现](archive/cpu-studies/dynamic-cpu-interventions.md)。144 个配置、864 条单点干预。B 组 B1–B3 已于 2026-11-18 完成验收，详见 [CPU 结项记录](dynamic-cpu-completion.md)；后续仅保留一般化保证、真实误差覆盖和跨组交叉验证。

本节可独立作为协作者的工作依据。使用现有模拟器、归档的 Vulkan 续算及传输成本、合成轨迹与公开轨迹；无需 GPU、模型权重、真实推理服务或 A 组新数据。先读 [主对照](trace-oracle.md)、[模拟规则](simulator-baseline.md)和[复现入口](experiment-index.md)。

1. **B1：定位效果来自哪里。** 从已归档的 SSD 11/12 倍、16 倍及 RAM/SSD 同时受压配置中，挑选确有策略差距的配置；另取基线已最优的低成本配置作阴性对照。固定成本、初始对象放置、候选和服务规则，只改变到达间隔、共享关系或初始占用；每类先做最小合成轨迹，再从归档回放筛选匹配案例。记录可见队列、剩余额度、对象就绪／在途、可重叠时间、单请求成本差。对同一决策快照改选一次，后续沿固定基线决策，分别报告目标和后续请求完成时间变化。保存有翻转和无翻转的案例、参数与种子。
2. **B2：建立状态模型并实现决策。** 用选点时可见的特征，估计沿用 local-cost、直接改选或启动现有窗口推演的收益。先做可解释的门控，比较仅用静态成本的版本及移除动态特征后的版本。离线/全轨迹标签仅用于训练、分析或评价，不进入在线特征；模型参数只在校准集选择。新增策略用独立模块或脚本实现，复用现有事件语义，并保留原有策略用于对照。
3. **B3：冻结策略后验收。** 在留出的轨迹窗口及整组硬件成本组合上比较 local-cost、固定启用窗口推演、仅按硬件档位选策略和新策略。固定共同输入；分别报告不计开销的平均响应、实际选点耗时、含耗时净增益、P95/单请求损失及离线最优接近率。最优未证实时给区间，基线已最优时标明无可降空间。不设固定接近率门槛；不能稳定超过简单策略时，交付限制与失败案例。运行 python scripts/check_fixture.py，并提供从仓库根目录可执行的命令、输入版本、数据分组和随机种子。

B1 可复用 [单次改选反例脚本](../scripts/cpu/replay/study_tail_witness.py)和[状态采集入口](../scripts/cpu/replay/study_load_routing.py)；B2 先比较已有 adaptive / adaptive-screened 的筛选，再决定需要新增哪些特征。完整公开轨迹回放按[数据说明](../data/README.md)准备；合成对照和归档分析可直接开始。

B 组新增材料放在 scripts/、src/restore_edge_select/ 和 docs/evidence/，实验报告单独放 docs/，文件名优先用 dynamic-cpu 或 dynamic_cpu 前缀；涉及模拟器公共接口时由 B 组集中修改。

### B 组验收状态（2026-11-18）

B1、B2、B3 均已完成并验收：

- **B1：已完成。** 已完成动态状态配对干预、翻转与无翻转案例、公开轨迹匹配及目标／后续请求影响记录。
- **B2：已完成。** 已冻结只使用决策时可见信息的动态门控，并与静态门控、硬件分档和原有 `entry` 路径对照；新增 `entry-replay` 仅优化固定边界推演，不改变边界选择结果。
- **B3：已完成。** 已完成 480 个留出配置及离线最优对照，报告零开销响应、选点耗时、含开销净收益、P95、单请求损失和离线最优接近率；未认证精确最优的配置保留区间。

结论是：动态状态确实能改变恢复边界收益，但在计入本机选点开销后，尚无证据表明动态策略稳定优于简单 `entry` 基线。因此 B 组的失败案例和适用边界属于交付结果，不构成未完成项。B 组结项不代表 A 组 GPU 验证或整个项目完成。
## A 组：需要 GPU 验证的研究任务

后续以[统一报告的研究方向](dynamic-gpu-lookahead-report.md#5-后续方向与验收条件)为准。A 组优先用归档或受控 GPU 对照区分候选可行性、目标关键路径和请求间代价；只有现有证据无法区分算法预测时才补实验。下面的 A1–A3 记录已有验证路径，新的接口或执行方式不作为两组汇合条件。

1. **A1：实测动态变量是否改变相对收益。** 以现有 RTX 4060 Laptop 双槽作为起点，固定提示词、候选与模型，配对改变同行是否活跃、启动时差、同行待处理工作量。在换硬件前优先找到接近恢复回本点的边界和方向稳定的对照。记录真实槽缓存 token、冷读量、恢复接口与服务端阶段耗时、目标与同行首 token 响应及共同完工时间。条件允许时用独立传输微基准校验重叠与争用；无法拆分的时间保持未归因。
2. **A2：校准可提前观测的信号。** 对比只使用独占成本的规则与加入同行状态的规则；服务结束后的实际重叠、响应与恢复计时仅用于解释。将校准和留出按种子及工况切分，衡量预测方向、响应差和跨工况误差。等待、传输与续算只有在实际被分别测量时才据此向模拟器提供参数范围。
3. **A3：冻结并验证低开销规则。** 与固定驻留、固定深恢复及独占成本策略做配对比较；同时报告目标、同行、两项响应之和、完工时刻和决策开销。若收益来自牺牲目标请求，明确适用的优化目标和代价。小样本的实测最优只指已测候选的配对参照，不能称为全轨迹离线最优。整槽恢复与 CPU 模拟的细粒度预取有不同执行语义，不把二者的结果当成同一实验。

A 组新增通用分析、报告和精简证据优先使用 dynamic-gpu 或 dynamic_gpu 前缀；机器专用测量脚本按[协作约定](../CONTRIBUTING.md)留在本机。发现本机无法形成稳定翻转时，保留反例；远程 GPU 只复核最能区分机制的用例，不作为 B 组前置条件。

首轮实测见[同行进度配对](archive/gpu-studies/dynamic-gpu-peer-progress.md)，机制复测见[浅驻留延迟提交对照](archive/gpu-studies/dynamic-gpu-delay-control.md)，选点前信号的跨工作量留出见 [A2 规则与结果](archive/gpu-studies/dynamic-gpu-a2-signals.md)，实时分派见 [A3](archive/gpu-studies/dynamic-gpu-a3-live.md)。系统候选见[同槽提前恢复](archive/gpu-studies/dynamic-gpu-early-restore-plan.md)；汇总证据见[GPU 机制附录](archive/gpu-studies/dynamic-gpu-lookahead-appendices.md#round-gpu-findings)。

补充 GPU 干预见[固定边界的阶段变化与实时留出](archive/gpu-studies/dynamic-gpu-phase-study.md)、[独立设备暂存池的容量翻转](archive/gpu-studies/dynamic-gpu-staging-study.md)、[执行器隔离](archive/gpu-studies/dynamic-gpu-executor-study.md)和[真实状态暂存](archive/gpu-studies/dynamic-gpu-model-stage-study.md)。供模拟用的区分是：逻辑准入等待只在延后可消费时刻、实际压到关键路径时，才转化为目标延迟；真实的合批仍要单独建模。

## 并行边界与汇合

两组立即并行：A 从归档双槽配对和本机开始，B 从归档 CPU 配置和合成反例开始。B 不等待新校准，A 不等待新算法；任一组的成果都可独立验收。两组只在汇合时交换机制案例及证据：至少注明成本配置来源、目标函数、边界、决策前状态、基线与改选效果、计时语义及可复现入口。由 B 将有意义的实测范围作为补充敏感性配置，由 A 选择可在双槽环境表达的模拟反例复测，均为已有交付后的交叉验证。

[模拟验收](simulator-baseline.md) · [CPU 策略与离线证据](trace-oracle.md) · [真实服务](archive/gpu-studies/gpu-boundary-restore.md) · [复现](experiment-index.md)
