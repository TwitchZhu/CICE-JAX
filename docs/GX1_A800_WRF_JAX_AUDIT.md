# CICE-JAX 单 A800 的 gx1 九十天性能审查

2026-12-07。审查对象为近思作业 7410416、当前 CICE-JAX 工作树、WRF-JAX 1.1.28 和 CLM-JAX 3.2.46。本文复算已有运行，对照两个参考模型的论文和源码，给出下一轮候选、反向对照与验收方法。候选在 A800 上的收益待实测。

## 结论与目标

**近思 A800 首轮只提交一套组合方案。** 在现有环境先核对强迫、热力和辐射的逐场结果，再运行一次完整的 `gx1_90day`。以下七条给出这套方案的范围、取值和算例。后文保留的单项对照用于解释归档结果和排查偏差。

九十天常规步均值为 **202.82 ms/步，整卡利用率 71.48%**。用这两个均值做量级估算，每步约有 145 ms 忙碌等效时间。假设忙碌工作量固定，达到 90% 对应约 **161 ms/步**，需从关键路径压缩约 **42 ms/步**。即使理想地隐藏全部 24.85 ms 主机强迫准备，在这一假设下也只有约 81.5%。实际改动会同时改变设备工作量，因此 161 ms 仅用于安排实验，正式判据是实测利用率超过 90%、整步墙钟下降并通过科学验证。整卡采样衡量设备忙碌时间，SM 占用率和显存带宽利用率需要独立计数器。[逐步计时](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/timing/steps.csv) · [整卡采样](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/gpu.csv)

## 七条实施建议与算例

### 1. 海洋格点可以提前取出来吗？初始化一次，供独立柱物理复用

CLM-JAX 从 restart 读取陆点的二维坐标，再按这些索引把强迫映射到紧凑陆点数组。CICE 可在网格掩码和 halo 就绪后，按原物理区顺序生成海点索引并上传 GPU。therm1 与 dEdd 首先使用这套索引，只收集各自需要的字段。热力和辐射沿用 `tmask | opmask`，其中 `opmask` 包含耦合海洋有面积、CICE T 点被掩为陆地的特殊位置。ridging 写回仍用自身的 `tmask`。EVP、水平输运和交错风场插值沿用规则网格的邻点和 halo。到这些阶段、history 或 restart 需要完整场时，按原位置写回。[CLM 拓扑](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/io/restart.py#L289-L290) · [CLM 强迫映射](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/timeline.py#L242-L284) · [CICE 网格掩码](../cicecore/cicedyn/infrastructure/ice_grid.py#L485)

**gx1 例子。** 实读本例 KMT，320 × 384 个物理格点中有 86,354 个海点、36,526 个陆点，KMT 总和 2,698,979 与日志相符。五冰类的候选数组由 614,400 缩到 431,770 个格点–类别组合。一个今天无冰的海点仍然有索引，明天结冰时可以直接找到它。核对时把紧凑场散回原格点，比对沿岸格点与原始 history 的位置和值，计时包含收集和写回。[KMT 输入](../../CICE/input/CICE_data/grid/gx1/kmt_gx1.bin) · [作业日志](../cases/gx1_90day_A800/cice.runlog.20261129-165442-141441#L1739)

### 2. JRA55 能否一次准备多步？按 24 小时准备，积分逐小时取用

沿用 CLM 的时间块方法。每块先列出 24 个时次需要的三小时原始记录，去重后读取；每条记录完成一次原有网格映射和缺测处理，相邻两块复用边界记录。把与海冰状态独立的逐小时输入沿时间轴留在 GPU。每个物理步按块内位置取值，再用该步冰浓度完成气温裁剪等状态相关处理。首版固定 24 小时，直接针对归档常规步平均 24.85 ms 的主机强迫准备时间。[CLM 时间块](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/timeline.py#L248-L287) · [CICE 强迫记录](../cicecore/cicedyn/general/ice_forcing.py#L2065) · [步内气温修正](../cicecore/drivers/standalone/cice/CICE_RunMod.py#L750)

**逐小时取值例子。** 对位于 00 时和 03 时两条瞬时记录之间的 01 时，气温、比湿、东西风和南北风按原时间权重插值；短波、长波和降水取 00–03 时的三小时平均记录。检查时逐小时对照旧入口，覆盖换记录、换块、跨年和重启首步。计时从第一块开始准备，一直量到最后一步完成，块间等待读入的时间计入总账。

### 3. 短波能否只处理有冰点？只把当时有冰的格点–类别装入一个大批

dEdd 在热力、新冰形成、输运和 ridging 之后执行。到达辐射入口时，用此刻的类别面积 `aicen > puny` 从有效海点中选列，一次生成紧凑索引。首版建议容量 **98,304 个格点–类别组合**，有入射短波的组合做完整光学，暗冰组合做原有雪和融池更新。所有输出先按各字段的无冰规则准备好，再把有效结果按索引写回一次。零冰时直接完成背景输出，尾槽屏蔽，超容量时用已有分批计算覆盖整套活动列。容量是据单步计数留余量的工程建议，九十天峰值和显存由候选作业记录。[CLM SNICAR 选列与回填](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/snow_snicar.py#L1255-L1334) · [dEdd 入口](../cicecore/cicedyn/general/ice_step_mod.py#L1701)

**第 65 步例子。** 76,269 个有冰组合中，38,778 个有入射短波，37,491 个处于暗冰条件，建议容量还余 22,035 槽。原实现经过 38 批，其中 33 批全无冰，已经跳过光学求解。此次改动要省去这 33 次空批循环及其携带大输出数组的开销。若某海点的第 2 类冰退尽，该类的 `fswintn` 写零，`albicen` 和 `dhsn` 按原规则保留，其他有冰类别照常处理。用零冰、全暗和明暗混合三种输入检查这些字段及逐层吸收和透射。[第 65 步计数](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_counts.json) · [无冰输出](../icepack/columnphysics/icepack_shortwave_jax.py#L945) · [逐字段写回](../cicecore/cicedyn/general/ice_step_mod.py#L1900)

### 4. therm1 的无冰点有更新吗？全体海点做背景，有冰类别做垂向热力

therm1 在有效海点上先准备当步背景。无冰海点有降雪等通量，有些字段要清零，有些取新值。重的垂向求解只对步初已有冰的类别执行，判据为 `aicen_init > puny`。现有 `therm1_skip_vertical` 路径可作无冰结果的逐场参考。实现应按原顺序合并类别结果、融池和通量，公共更新每点生效一次。随后 therm2 仍能在开水上形成新冰。[热力背景入口](../icepack/columnphysics/icepack_therm_vertical.py#L917) · [类别判定](../icepack/columnphysics/icepack_therm_vertical.py#L1245) · [新冰形成](../icepack/columnphysics/icepack_therm_itd.py#L533)

**退冰遇到降雪的例子。** 假设某海点步初完全无冰，当小时 `fsnow = 2 × 10⁻⁵ kg m⁻² s⁻¹`。按 `fsloss = fsnow × (1 − aice)`，该点本步的 `fsloss` 就是 2 × 10⁻⁵。即使该点昨天仍有冰、今天仍占着有冰批的一个槽，写回时也要得到今天的这个数。用一个在槽内和一个在槽外的完全开水点，给定相同输入，二者应得到相同的背景通量。[降雪项计算](../icepack/columnphysics/icepack_therm_vertical.py#L1025)

### 5. therm1 能否沿用旧槽？固定 24,576 个水平点槽位，增量追加新冰

维护海点成员标志、槽位对应的海点编号和已用长度。每步在有效海点上检查步初冰况，首次出现冰的点稳定追加到末尾，再次结冰的点复用原槽。当前实现每次对全体列做稳定排序并重排输入，这部分可用增量维护取代。接近满容量时先压紧仍有冰的点，若当步冰点数仍超容量，走现有完整分批路径。重启从当前物理状态重建槽位。单批可统一用 `vmap`，每个槽自带本步有效标志；退冰和填充槽采用数值有效的占位输入，写回时取第 4 条定义的背景，并在 Picard 归约及失败标志中只计真实活动槽。[当前排序与打包](../icepack/columnphysics/icepack_therm_vertical.py#L924) · [有效槽参与 Picard 的条件](../icepack/columnphysics/icepack_therm_vertical.py#L1205)

**九十天容量例子。** 初始场有冰 15,323 点，末次 restart 有冰 14,711 点，其中 11,949 点重合，两端并集为 18,085 点。24,576 槽比这个已知下界多 6,491 槽；中途结冰又退尽的点会扩大实际并集。第 65 步 therm1 实际只用到 15,760 个有冰水平点。每次使用相同的容量，日末汇总已用槽峰值、实际有冰峰值和回退次数，即可检查余量。此处一个槽代表一个水平海点，槽内带五类冰。[初始场](../../CICE/input/CICE_data/ic/gx1/iced_gx1_v6.2005-01-01.nc) · [末次 restart](../cases/gx1_90day_A800/restart/iced.2008-03-31-00000.nc) · [单步计数](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_counts.json)

### 6. Picard 是否已经会提前退出？沿用 Fortran 收敛与重试机制，暂缓按历史排序

Icepack Fortran 只对有冰类别求解。每柱每轮检查表面、雪层、冰层温度变化和能量残差，达到收敛条件即退出，最多 100 轮。首次求解按初始表面冷暖选择边界条件；若解与该边界条件不一致，再切换条件求解。JAX 现有实现可逐柱冻结已收敛状态，启用批级停止时检查是否还有真实活动柱待算。首版保留这些判据。CLM Richards 用上步子步数估计工作量的排序方法作为后续选择，首次结冰顺序只用于追踪槽位。[Fortran 收敛判据](../../CICE/icepack/columnphysics/icepack_therm_mushy.F90#L1795) · [退出](../../CICE/icepack/columnphysics/icepack_therm_mushy.F90#L1441) · [边界条件重试](../../CICE/icepack/columnphysics/icepack_therm_mushy.F90#L527) · [JAX 批内判断](../icepack/columnphysics/icepack_therm_mushy.py#L938)

**三槽示例。** 假设 A、B 两柱有冰，C 槽已退冰。A 第 3 轮收敛，B 第 7 轮收敛。A 的状态从第 3 轮起固定，B 继续推进；到下一次批级检查时，A、B 均已完成，这一批即可跳过后续工作。C 全程排除在待收敛和失败计数之外。用同一输入回放应得到相同的有效柱收敛标志、重试选择和物理输出。

### 7. 近思机时紧张，怎样验收？本地验数，A800 跑一次组合候选

先在现有可用环境让基线和候选读取同一份输入，检查上述正常、退冰、零冰、溢出和重启场景。对等价索引和调度改动逐场比较；涉及主机到设备的算术迁移时记录首个差异的字段、时次和量级。之后以相同 FP64、输入、网格、输出频率和 GPU 采样规则提交一次 2,160 步候选作业，和现存九十天归档配对。同步记录首块准备、强迫换块等待、整步墙钟、显存峰值和容量回退。归档源码散列不完整，结果注明当前候选提交和环境；这次比较衡量整套方案的效果。[回放工具](../configuration/scripts/benchmark_gpu/replay_column_batches.py) · [逐场核对](../configuration/scripts/tests/compare_case.py) · [重启核对](../configuration/scripts/tests/restart_test.py)

**怎样读结果。** 归档常规步是 71.48% 和 202.82 ms/步。假设候选实测为 91% 和 180 ms/步，且同配置的守恒、逐场和重启检验通过，就同时满足利用率与吞吐目标；若为 91% 和 210 ms/步，则只有利用率达标。这里的候选数字仅用于演示判读。正式报告还列出包含块准备和文件输出的全作业墙钟，便于判断真实机时节省。

## 三个优先项在两个参考模型中的对应实现

| 优先项 | CICE-JAX 的 A800 证据 | WRF-JAX 如何处理类似问题 | CLM-JAX 如何处理类似问题 | 本次 CICE 方案如何借鉴 |
| --- | --- | --- | --- | --- |
| JRA55 强迫 | 常规步 34.64 ms，其中主机准备 24.85 ms；每三步有一次峰值。 | 侧边界时钟到达输入间隔时才装载下一记录，再更新状态中的边界场。可借鉴的是把记录切换和普通步分开。WRF 论文的侧边界间隔是 6 小时。[边界刷新](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/trajectory.py#L1494-L1523) | WFDE5 按时间块收集唯一上下界记录，复用已映射的记录，用 JAX 派生各步输入并沿时间轴堆叠。公开配置示例取 48 步。[时间块](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/timeline.py#L248-L287) · [示例配置](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/config.toml#L9-L20) | 按 24 小时准备强迫块，检查小时场及跨块耗时。 |
| dEdd 短波 | 第 65 步 38 批中 33 批无冰；未归入具体算子 scope 的 D2D 合计 14.01 GB。 | RRTMG 对独立水平列批处理，光学和上下向传输保留层序；Tiedtke 的稀疏子过程展示了固定容量索引和溢出回退。二者分别对应光学并行轴与活动列筛选。[RRTMG](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_ra_rrtmg_sw.py#L1939-L2015) · [Tiedtke](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_cu_tiedtke.py#L1433-L1483) | SNICAR 的单 GPU 路径对合格雪柱计数，选择能容纳它们的预设容量，超出最大容量走全列；在紧凑列上求解，再按字段各自的背景恢复整场。[GPU 入口](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/surface_albedo_execution.py#L1298-L1368) · [选列与回填](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/snow_snicar.py#L1255-L1319) | 打包当前有冰组合，一次回填并核对背景输出。 |
| therm1 / Picard | 第 65 步设备跨度 87.34 ms，期间有 54.51 ms 间隙、47 次单字节条件回读。 | MYJ 把同一列的垂向递推放进一个 CUDA 核，横向并行；普通 scan 提供参考递推和导数。它对应 Picard 内部的层求解。[列内核](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/core/column_scan.py#L24-L96) | 更接近 Picard 的例子是 Richards 自适应土壤水求解。上次的子步数作为工作量提示，与层数一起为列排序；32 列一组执行融合核，按本次真实条件退出并恢复原序。[调度](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/richards_gpu.py#L58-L95) · [提示来源](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/soil_water_movement.py#L1055-L1072) | 复用热力槽位和现有收敛机制，历史工作量排序暂缓。 |

## CLM-JAX v3.2.46 的实测与生产路径

Shijin Yuan 等的 2026 年 11 月 25 日 arXiv 预印本对应 CESM2.1.3 的 CLM5.0 BGC-Crop、f09_g17、WFDE5 强迫。2019–2023 年按无闰日历连续推进，半小时一步，共 87600 步。双方均为双精度。表 1 给出单 A800 **96.80% 平均利用率、0.7692 s/模拟小时**，相对同机 64 核 gfortran 和 ifort 分别快 4.04 和 2.57 倍。GPU 用 `nvidia-smi` 每 5 s 采样，积分计时扣除初始化、编译、文件输出。CLM 使用 JAX/jaxlib **0.10.2**、CUDA 12.9；本例 CICE 使用 **0.9.2**。论文以 CLM 自身微扰集合评价五年 32 个变量，还用 100 步反传核验土温方向导数。论文给的是整套模型成绩，各项核函数的独立加速量仍待消融。审查使用论文指向的 GitHub 仓库，固定提交 `d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7`，包内声明版本为 3.2.46。[论文与表 1](https://arxiv.org/html/2611.34574v1) · [代码归档 DOI](https://doi.org/10.5281/zenodo.24488761) · [源码版本与依赖](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/pyproject.toml#L5-L18)

**驱动和计时。** 公开驱动先装载一个强迫块，等待该块就绪并记录 `forcing_chunk_seconds`，之后才开始块内第一步的计时。每个物理步结束会等待 carry 和 history。源码的 `step_nonwriting_seconds` 扣除文件写入，仍包含设备传输和当步可能发生的编译；论文另声明排除编译。公开配置中的 48 步是示例值，论文对五年运行的分块值未单列。复现时应同时保留纯积分与含强迫块准备的墙钟，不能由表 1 的 96.80% 推断整项作业的利用率。CLM 在有步末同步的条件下仍可取得高利用率，这给 CICE 的“先去除哪些同步”提供了对照。[强迫与步首](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/application.py#L1060-L1096) · [步末同步](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/application.py#L1195-L1204) · [分账定义](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/application.py#L1349-L1363)

**强迫数据怎样复用。** `_load_mapped_record` 用最多 3 条记录的缓存跨块复用映射结果。它把 7 个 WFDE5 场沿同一轴堆叠后统一映射；块内对每个时刻选取上下界，派生输入后再沿时间堆叠。温、湿、风等使用时间插值，降水按权重选记录，太阳短波另用天顶角。重启入口可以替换首个时次的耦合输入。CICE 值得复用的是“每条记录映射一次、按原物理语义派生”，例如缓存换槽后的 halo，而 JRA55 的长短波和降水仍取其当前三小时平均。CPU 读取与 GPU 计算重叠是 CICE 的后续实验；这段 CLM 驱动实际在块入口等待。[记录缓存](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/timeline.py#L196-L206) · [映射与派生](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/wfde5.py#L89-L167) · [重启首步处理](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/forcing/timeline.py#L332-L360)

**雪光学如何处理背景和重试。** 在单 GPU、启用 JIT 时，`SurfaceAlbedoExecutor` 选择紧凑 SNICAR 路径。非城镇、有日照且雪水当量超过阈值的柱进入强光学计算。默认候选容量为 32768、65536，从小到大选择，容量须小于总列数才参与选择；超出候选容量走全列。掩码保护尾部填充值，极薄雪使用底面反照率；其他输出按字段定义构造背景。光学重试也有独立的活动集合与上限，GPU 允许提前退出，发布版用自定义 JVP 对参考程序求导。对应 CICE，区分“需要完整光学”“暗冰仍需雪/融池更新”“无冰”三种输出语义，再决定各自如何回填。两档容量和全域回退的编译、内存代价应按 CICE 的 614400 个格点–类别槽重新测量。[紧凑与全列分支](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/snow_snicar.py#L1255-L1334) · [重试](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/snow_snicar.py#L1149-L1171) · [前向与 JVP](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/surface_albedo_execution.py#L1302-L1340)

**自适应列求解如何减少长尾。** Richards GPU 路径用当前层数和可选的上一步实际子步数构造排序键，执行稳定排序。提示只决定相邻列如何编组；本次求解仍由实际剩余时间、误差与最大试算次数控制。专用前向核处理每组 32 列，导数由可微参考实现计算。另一个土壤温度路径先剥离拓扑、整组模板与仅供边界准备的输入，再执行融合列算子。这两处对 therm1 的启发分别是“缩小批内工作差异”和“减少循环携带的输入输出”。若 Picard 的历史提示预测能力弱，就只按已知的当前步特征或原有冰况编组。任何提示都须允许在重启时重建，并验证求解顺序、梯度、误差标志及融池状态。[Richards 单列与排序](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/richards_gpu.py#L58-L95) · [退出与求导](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/soil_water_movement.py#L815-L885) · [土温列核](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/soil_temperature_gpu.py#L17-L64)

## 性能或数值出现偏差时可用的诊断对照

| 待检验的默认假设 | 已有证据及其范围 | 在相同 A800、同版本 SIF、同一输入下如何判定 |
| --- | --- | --- |
| therm1 有冰容量取网格 10%、背景取 20% 适合 A800 | OPT-026 的 3090 五天稳态墙钟只降 **1.68%**，且同时改变了两个容量。A800 九十天目前提供采用后基线。 | 依次比较 12288×2、8192×3（背景容量均为 24576），再比较 8192×3 与 8192×2。另以 `--therm1-batch-size 0` 做全域稠密回放，先检查显存。若稠密或较小批在代表性冰况和整步中胜出，即有依据替换原规则。[OPT-026 原始结果](../cases/gx1_5day_3090/gx1_5day_therm1_percent_20261129_084624/comparison.json) |
| dEdd 有冰打包和日照排序的收益足以覆盖写回 | 旧 gx3 对照中分批使墙钟 **265.06 → 243.54 ms/步**，GPU 忙碌率却从 **75.44% → 70.25%**。当前 A800 的 33 次重复大拷贝提出了另一种成本。 | 以 `--radiation-batch-size 0`、`--radiation-batch-size 16384 --no-radiation-sunlit-batches`、当前 16384 日照分批做三路回放。选表现较好的基线，单独比较紧凑计算后集中回填。以同输入全部通量及逐层吸收相符、整步变快作取舍。若主要时间仍在光学内，再试专用核。[gx3 对照](../cases/archive/optimization/gx3_5day_radiation/README.md) · [现有开关](../configuration/scripts/run_case.py#L54-L59) |
| 只要预读 JRA55 原始记录，就能消除换记录时的主机峰值 | 重新按 `step % 3` 拆分计时。预读窗口 31–60 步的三组 `forcing.cpu_read` 均值仍为 **39.89、16.14、20.83 ms**，各 10 步；其余常规步分别为 **42.97、15.69、15.95 ms**（702、706、706 步）。 | 这些是不同步号的观察，因果贡献由同输入的分段计时判定。优先量 7 场 halo/scatter、派生与 18 场 stack，再决定只缓存映射结果或连插值一并移到 GPU。把建缓存和填首块的时间计入端到端结果。[A800 原始阶段表](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/timing/stages.csv) |
| 缩短内核或减少回读应当优先于整步 | 3090 的 OPT-023 大幅减少 D2D，却使整步慢 5.31%，且改变了融池字段。CLM 每步仍等待结果，WRF 则在适用路径允许有界异步提交。 | 先单独比较同步 EVP 与 `--async-evp-timing`，随后才改变阶段计时栅栏，做同步端点的整步测量。若某个改动只提高忙碌率或使物理结果改变，保留原基线并记录原因。短波局部禁用 command buffer 有历史兼容用途；如试开，仅在固定驱动上作独立回放并检查重复执行的一致性。[OPT-023](../cases/gx1_5day_3090/gx1_5day_therm1_grid_common_20261128_165223/comparison.json) · [CICE 辐射编译选项](../cicecore/cicedyn/general/ice_step_mod.py#L2013) |

本节列出的反向对照供组合候选出现偏差时定位原因。首轮近思机时按第 7 条安排。

## 一、WRF-JAX 如何组织参数化

Shijin Yuan 等的 arXiv 预印本使用 WRF 4.5、九个区域、三个月份，共 27 组十天积分。水平网格 700 × 700，质量点场 699 × 699 × 44，步长 18 s，辐射间隔 10 min。单 A800-SXM4-80GB、JAX 0.9.2、四个 CPU 线程，以 3–240 模拟小时的持续积分计时，扣除初始化、编译和文件 I/O。表 3 给出 **96.50% GPU 利用率**（各 case 等权），**174.951 s/模拟小时**。128 进程 Xeon CPU Max 9462 的单精度 gfortran 和 ifort 分别为 205.538 和 183.963 s/模拟小时。论文沿用参考实现的混合精度、分支阈值、查表转换和递推次序。24 h 的逐例全场 RMSE 比值中位数为 1.05–1.07，240 h 为 1.02–1.04，参照 WRF 自身改变并行分解引起的差异。另有扰动集合和 100 步反传方向导数检验。上述结果支持端到端移植在给定负载上的表现，各项优化的单独贡献仍需消融实验。[论文方法、表 2 与表 3](https://arxiv.org/html/2610.35095v1)

本次通过官方 tag 核实提交 `8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9`，将默认配置、trajectory、column_scan 及下列六个物理源文件的 Git blob 与该提交逐一核对。下表给出版本源码实际提供的路径；默认配置与论文计时实验各有各的参数记录。[固定版本源码](https://github.com/Tongji-AOS/WRF-JAX/tree/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9)

| 实现 | WRF-JAX 具体做法 | 对 CICE-JAX 的意义 |
| --- | --- | --- |
| 时间步与编译 | 默认 `compiled-direct`、单步 block、按阶段分组、关闭逐阶段同步和 stage scan。满足条件时，主机最多连续提交 8 个单步调用；辐射事件有独立调度和完成边界。事件组按顺序合并更新，返回有用字段，保留日历和舍入所需边界。 | 可先合并 CICE 的纯设备阶段和收紧等待边界。跨步提交需要能表达 history、日历、强迫和失败步语义。代码中的多步 scan 是另一条可选路径。[默认配置](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/config/default_run.json#L24-L49) · [事件分组](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/trajectory.py#L2556-L2614) · [提交边界](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/trajectory.py#L4413-L4434) |
| Thompson 微物理 | 按雨、云水、冰、雪、霰分开沉降准备与推进；雪沉降用反向层序的 scan 传递落速和所需子步，耦合层在若干准备调用处保留优化边界。 | 有层间依赖就沿层递推，把独立柱放到并行轴。CICE 的温度、盐度和融池更新也有先后语义，应在原阶段输出处逐项比对。[沉降递推](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_mp_thompson.py#L4260-L4316) · [耦合顺序](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_mp_thompson.py#L4945-L4959) |
| Tiedtke 对流 | 单层饱和调整可用固定容量的 `nonzero(size=...)` 收集活动柱，以有效槽掩码计算并散回。超出容量时走完整列计算。不同层的通量按依赖顺序推进。 | 静态数组形状可以与动态活动格点共存。CICE 已有固定容量分批；更值得借鉴的是仅收集本子过程所需的量，并明确定义容量溢出和尾批。[稀疏列实现](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_cu_tiedtke.py#L1433-L1483) |
| MYJ 边界层 | 垂直扩散分前扫和回代，`scan_columns` 在 CUDA 上用 Pallas/Triton 让每个程序处理 128 个独立列位置，在一个 kernel 内沿层推进。其他后端用同一递推体的 `lax.scan`，自定义 JVP 也从普通递推求导。布局保留行、层、列内位置。 | 这是最值得复用的算子设计。CICE 可计量 Picard 三对角求解或短波上下扫，再选一个窄算子试作。CICE 仅 7 层冰、1 层雪，且已有静态展开；单独引入专用 kernel 的启动与布局代价也要计时。[MYJ 前扫与回代](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/myjpbl.py#L611-L694) · [CUDA 内核和求导](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/core/column_scan.py#L13-L96) |
| Noah 陆面 | 以陆地、海冰、冰川分别构造掩码；冰川列可接收预先准备的索引，并用本时刻掩码检查有效性。部分普通地表通量仍走整块数组运算。 | 固定网格和 halo 映射可预计算。冰缘、融池、日照和厚度类别随积分变化，须按当步的物理状态更新活动掩码。[Noah 地表分派](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_sf_noahdrv.py#L627-L743) |
| RRTMG 长短波 | 水平独立柱在输入准备、云参数和气体光学等处使用 `vmap`，有依赖的上下向传输沿层扫描。默认配置分别给 RRTMG、Thompson、Tiedtke 配置 16384、131072、262144 柱的块上限。 | 分块单位和适宜容量取决于中间量、工作集与活跃比例。CICE 的 16384 是“格点 × 冰类别”组合数；当前大开销出现在批间输出搬运，光学公式可以单独测。[短波列批处理](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_ra_rrtmg_sw.py#L1939-L2015) · [短波上下扫](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_ra_rrtmg_sw.py#L3677-L3705) · [长波列批处理](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/src/wrf_jax/physics/module_ra_rrtmg_lw.py#L6122-L6190) · [块配置](https://github.com/Tongji-AOS/WRF-JAX/blob/8cd3114a4cdebb9369bb7dbc6dcd067d421ff4d9/config/default_run.json#L22-L39) |

同卡比较时，WRF 每步有约 2150 万个三维质量点，且连续动力步之间按规定间隔调用辐射。CICE 每步 122880 个水平格点，第 65 步有冰格点仅占 12.83%，驱动还消费逐小时强迫。由 WRF 提供的是组织并行、控制状态大小与核实数值的办法。其 96.50% 由不同物理负载、不同时间窗口得出，直接移用批大小、降低 CICE 精度或延长辐射调用间隔均缺乏本例依据。[WRF 论文表 2–3](https://arxiv.org/html/2610.35095v1) · [CICE 批次计数](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_counts.json)

## 二、A800 基线复算

近思记录使用 A800-SXM4-80GB、驱动 550.127.08、JAX/jaxlib 0.9.2、x64。2008-01-01 起报，1 小时步长，共 2160 步。320 × 384 B 网格，5 冰类、7 冰层、1 雪层，`ktherm=2`、线性 ITD、EVP 240 子步、remap、ridging、dEdd、平整冰融池、混合层海洋、JRA55 大气和 default 海洋强迫。独立高级雪、BGC、气溶胶、FSD 与波浪等以本例开关为准。当前工作树的 HEAD 为 `1a4e469` 且有已有修改；作业日志记录实际选项，目录中未附整套历史源文件散列。下文的运行数据属于归档作业，源码建议对应当前实现。[实际 namelist](../cases/gx1_90day_A800/ice_in) · [环境与开关](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/environment.json) · [作业入口](../configuration/scripts/machines/submit_jinsi_gx1_90day.sh)

| 计时范围 | 利用率 | 墙钟或用途 |
| --- | ---: | --- |
| A800 常规步，2144 步，6 段，422 个样本 | **71.48%** | 均值 **202.82 ms/步**，中位数 194.67 ms。主验收参照 |
| A800 第 31–60 步，4 个样本 | 71.75% | 连续墙钟 216.15 ms/步，计入 84 个强迫场记录预读为 224.38 ms/步 |
| A800 全作业 | 分账报告 | 总墙钟 1308.30 s，其中编译/加载 717.18 s、执行 440.89 s、输出 61.79 s、初始化 83.25 s，另有 profiler、结束等分项 |
| 3090 九十天，同一常规步筛选，854 个样本 | 83.61% | 404.03 ms/步。A800 吞吐约为其 1.99 倍，两台主机与驱动不同 |

复算使用 `steps.csv` 中步号大于 10、步号异于 65、compile/output/profiling 三列均为零的行。逐步墙钟取 `logged_wall_seconds`；按步号连续性分段，在每段首个 `start_monotonic` 和末个 `end_monotonic` 各裁一秒，用同一单调时钟与 `gpu.csv` 配对，对入选的一秒样本等权平均。31–60 步窗口有专门预读和日志缓冲，另报含预读墙钟。3090 取九十天目录中的 0.9.2 环境。[A800 窗口](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/timing/window_summary.json) · [分账定义](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/timing/definitions.json) · [3090 九十天记录](../cases/gx1_90day_092/profiles/)

在这 2144 步上对 `stages.csv` 的 `execution_seconds` 按阶段取均值，得到 physics **161.65**、forcing **34.64**、history **4.09**、input_sync **0.79**、status **0.76**、diagnostics **0.39** ms/步。forcing 内主机准备为 **24.85**，上传加设备准备为 **9.55**；physics 内独立 EVP 计时为 **17.42**。阶段墙钟含提交和等待，子项已包含在父项内。编译占冷作业约 55%，缓存主要改善冷启动指标；持续积分目标由上述常规步衡量。[原始阶段表](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/timing/stages.csv)

## 三、物理时间线与源码定位

第 65 步的物理标记跨度 287.84 ms，设备事件并集 142.53 ms。同一作业常规步 physics 均值 161.65 ms，可见采 trace 的一步与常规积分的计时条件不同。下表按该步 GPU 的 HLO 模块名合并重叠事件，取各单次调用的首末跨度。模块内间隙还可能有其他模块或未归属事件；各行用于定位，不累计成预计节省量。[原始 GPU trace](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/plugins/profile/2026_11_29_17_08_24/gpu010.trace.json.gz) · [提交与设备活动汇总](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_trace.json)

| 单步设备模块 | 跨度 ms | 活动并集 ms | 间隙 ms | 审查结果 |
| --- | ---: | ---: | ---: | --- |
| therm1 编译入口 | 87.34 | 32.83 | **54.51** | 113 次 CUDA graph 提交、15 次 graph 更新、47 次单字节条件回读 |
| dEdd 短波编译入口 | 55.70 | 34.35 | **21.35** | 1748 个独立 kernel 关联 ID、43 次单字节回读，另有大量 D2D |
| therm2 列计算 | 24.62 | 20.75 | 3.88 | 先看 ITD、rebin 和清理本身。准备与写回另计 |
| remap | 17.98 | 17.92 | 0.06 | 此步设备事件连续。进一步提高吞吐应量带宽和各 tracer 的实际字节数 |
| B 网格 EVP | 18.01 | 15.75 | 2.26 | 240 次子步已在编译循环内。算子效率和驱动计时栅栏可分别测试 |
| ridging 列计算 | 11.50 | 9.06 | 2.44 | 已整列批处理。后续看参与重分布的列和循环携带字段 |

### JRA55 强迫与设备供给

**最有依据先改的主机路径。** 按相同步号模 3 分组，A800 的 `forcing.cpu_read` 均值为 **42.92、15.70、16.01 ms**（余数依次为 0、1、2）。这与三小时记录切换周期吻合。该计时包含主机强迫准备与海洋入口，磁盘读取只占其中一部分。源码已复用年度 NetCDF 句柄和两槽缓存；更新槽位时，7 个输入场分别经过 scatter、halo 和缺测处理，通用 scatter 会构造网格索引。每步主机还执行插值、掩码和通量派生，驱动将 18 个大气场 `np.stack` 后送入设备。已有定窗预读解决部分磁盘读取，窗口中主机准备仍有 25.62 ms/步。[JRA55 双槽与插值](../cicecore/cicedyn/general/ice_forcing.py#L2034) · [scatter](../cicecore/cicedyn/infrastructure/comm/serial/ice_boundary.py#L726) · [18 场打包](../cicecore/drivers/standalone/cice/CICE_RunMod.py#L575)

**多步强迫块。** 本次候选固定为 24 小时。对块内需要的三小时记录去重，每条记录完成一次缺测处理和原有网格映射，复用跨块重叠记录；按步生成与海冰状态独立的强迫场，沿时间轴留在设备。积分按块内步号直接取用。四个状态场沿用时间插值，短长波和降水按原三小时平均记录选取。依赖当前 `aice` 的气温裁剪、SST 等留在实际步内。若候选仍有主机等待，可分别诊断读 slab、halo/scatter、派生、stack、H2D 和峰值显存。检查重启首步、闰日、跨年/循环年、尾块、缺测和 halo 的逐场数值。把首块准备、跨块等待和传输都计入端到端墙钟。[强迫派生](../cicecore/cicedyn/general/ice_forcing.py#L1524) · [状态相关准备](../cicecore/drivers/standalone/cice/CICE_RunMod.py#L750)

### 短波辐射的全域输出搬运

**最值得先改的物理模块。** 此步 614400 个格点–类别槽、每批 16384，外层固定 **38 批**。5 批含冰，其中 3 批走完整光学、2 批走暗冰，余下 33 批走跳过分支。当前函数先建立全域背景，再把整组输出作为 `fori_loop` 的循环状态；含冰批对子集 scatter。暗冰仍有雪和融池更新。局部关闭 CUDA command buffer 是基线兼容设置。[批与光照计数](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_counts.json) · [循环与回写](../cicecore/cicedyn/general/ice_step_mod.py#L1831) · [辐射编译选项](../cicecore/cicedyn/general/ice_step_mod.py#L2013)

我按原始设备事件的 `args.hlo_module`、`args.hlo_op`、`memcpy_details.size` 重计。仅缺少细分源码 scope 的辐射 D2D 就有 **1339 次、14.01 GB、累计 21.73 ms**。其中 `copy.145`、`copy.148` 各搬 39,321,600 字节 × 38 次；`copy.91`、`copy.94` 各搬同样大小 × 33 次。这四项约 **5.58 GB**。重复次数恰对应全批数和空批数。需要在同输入编译的 optimized HLO 和 buffer assignment 中把这些 copy 对回 while/conditional 的操作数、别名和输出字段；现有 trace 已能识别模块与字节数，具体 Python 字段归属待此核验。D2D 累计时长属于设备活动，不能同时作为待消除的设备间隙。[原始事件](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/plugins/profile/2026_11_29_17_08_24/gpu010.trace.json.gz)

**本次候选。** 只对有冰组合打包并一次写回，容量和字段例子见第 3 条。同输入回放覆盖全暗、全无冰、尾部填充、裸冰、雪、融池及逐层吸收和透射。若组合候选仍出现大拷贝，再用 HLO 定位具体输出缓冲区。[既有试验记录](OPTIMIZATION_LOG.md#opt-017辐射按入射短波分批与实验代码归档) · [原上下扫](../icepack/columnphysics/icepack_shortwave_jax.py#L120)

### therm1 与 Picard

15760 个有冰格点，默认有冰批容量 12288，实际两批分别有 12288 和 3472 个有冰格点，另有 4 组纯背景。代码已将物理区提取、批量推进和写回置于同一个外层 JIT。内部按初始类别冰面积稳定排序，对输入树 gather，嵌套 `lax.map/cond` 选择整组背景、单批背景或列求解，然后 scatter 恢复原网格。Picard 逐列冻结，按前 4 次、随后至多 12 组 × 8 次做批量收敛检查。三对角前扫/回代已用静态列表展开。[批处理与恢复](../icepack/columnphysics/icepack_therm_vertical.py#L893) · [Picard](../icepack/columnphysics/icepack_therm_mushy.py#L926) · [三对角](../icepack/columnphysics/icepack_therm_mushy.py#L379)

47 次 D2H 共 47 字节、设备拷贝累计约 0.117 ms。HLO 中四个 cond 各回读 10 次，另外两个分别 5 次和 2 次。主机 graph 更新合计 18.11 ms，launch API 合计 25.41 ms。最大的几个设备间隙之后发生 graph 提交，其中两个间隙之前的事件是 `cond.799`、`cond.800`。这些主机和设备区间可能重叠。首选诊断是将 HLO 编号映射到背景分组、类别、首次/重试 Picard 以及批级停止，区分“回读很小”和“之后的工作何时被提交”。[回读和间隙明细](../cases/gx1_90day_A800/profiles/cice.runlog.20261129-165442-141441/dispatch_trace.json)

**本次候选。** 采用第 4 至 6 条的背景更新、固定槽位和有效柱判据。3090 的 OPT-023 曾将 therm1 D2D 从 3500 次降到 30 次，但整步慢 5.31%，同输入 `ffracn` 最大绝对差达到 1；OPT-005 也曾大幅减少回读而整步持平。应保留雪/裸冰、冻结/融化、融池重试次序和所有背景通量。[OPT-023 对照](../cases/gx1_5day_3090/gx1_5day_therm1_grid_common_20261128_165223/comparison.json) · [同输入结果](../cases/gx1_5day_3090/gx1_5day_therm1_grid_common_20261128_165223/therm1_same_input.json) · [历史回读实验](OPTIMIZATION_LOG.md#opt-005therm1-gpu-条件与循环图)

### 时间步的其他部分

| 部分 | 当前行为 | 改动优先级与边界 |
| --- | --- | --- |
| 调度、错误与诊断 | 常规步在输入、物理完成、status、history、强迫上传等处计时。传入 ready 树的 `record_stage` 调用 `block_until_ready` 和 `effects_barrier`。每步 status 已先在设备归约，再一次取回；驱动还取设备显存统计并写日志。 | 若组合候选仍显示 EVP 计时等待，可再对照已有 `--async-evp-timing`；旧 3090/JAX 0.9.2 固定批基线曾为 408.89 → 382.78 ms/步。再做只在观测窗口端点同步的生产计时路径，保留每日诊断、致命错误所在步与写盘前的校验。异步路径用端点全树就绪的连续墙钟，不用 Python 调用返回时间。 |
| therm2、ridging、ITD 和状态更新 | 已对整列做 `vmap/JIT`，重分档带批级判定，类别转移、清理和示踪物恢复有依赖顺序。更新状态在热力和动力后各有调用。 | 保留类别顺序、质量/盐/热通量与父子示踪依赖。3090 的 therm2 整阶段融合曾把模块跨度从 65.01 降至 62.33 ms，而整步从 418.82 增至 424.98 ms。优先分析 A800 列计算中的有效工作。 |
| EVP、水平应力、remap、halo | EVP 有编译子循环，remap 按 tracer 依赖组织积分。步末短波 halo 和耦合准备均已有编译入口。 | remap 单步跨度中活动占约 99.7%，继续压缩的是设备计算/访存。EVP 单独测暂停计时同步的收益，保留 240 子步、B 网格循环/开放边界和动量、守恒检查。 |
| 混合层、融池、雪、其他可选物理 | 本例启用混合层与平整冰融池。雪层参与热力和光学。独立高级雪、FSD、骨架层与垂向 BGC 等关闭。 | 保护 SST、雪焓、融池状态跨阶段的读写次序。关闭方案不进入这次性能归因；共用函数的改动覆盖其原有调用与开关。 |
| history、restart、初始化、编译 | history 在设备逐步累积，按输出日历写盘；restart 在相应步骤拷至主机。输出分账 61.79 s，编译/缓存加载 717.18 s。 | 持续积分快慢、含 I/O 总时间和首次编译分别报告。保障日历、月边界、restart 续跑和端点快照完整性；复用同版本持久编译缓存可单独改善作业周转。 |

相关实现与对照见[主循环](../cicecore/drivers/standalone/cice/CICE_RunMod.py#L275)、[阶段计时](../cicecore/cicedyn/infrastructure/comm/serial/ice_timers.py#L190)、[水平动力](../cicecore/cicedyn/dynamics/ice_dyn_evp.py#L247)、[remap](../cicecore/cicedyn/dynamics/ice_transport_remap.py#L634)、[therm2 与 ridging](../cicecore/cicedyn/general/ice_step_mod.py#L911)、[3090 异步 EVP 实验](../cases/gx1_5day_3090/gx1_5day_jax092_20261127_095117/comparison.json)和[therm2 融合实验](../cases/gx1_5day_3090/gx1_5day_therm2_stage_20261127_170848/comparison.json)。

## 四、A800 对照与判定

1. **锁定比较口径。** 复用归档的 A800、SIF、FP64、输入和 namelist 信息，记录候选提交、工作树差异、GPU、驱动与缓存状态。[现有提交入口](../configuration/scripts/machines/submit_jinsi_gx1_90day.sh)
2. **提交前回放。** 在现有可用环境用相同输入检查 therm1、辐射及三小时强迫切换。逐阶段同步和详细 trace 用于诊断，性能窗口取端点同步的连续墙钟。[回放工具](../configuration/scripts/benchmark_gpu/replay_column_batches.py)
3. **一次组合运行。** 按第 7 条完成一套候选的九十天积分，配对现有归档的相同日期与步号。报告常规步均值和中位数、整卡均值与样本数、含首块准备的墙钟、全作业墙钟以及 GPU 独占情况。
4. **对物理输出负责。** 纯调度、IO 和等价索引改动先在同硬件同环境以零容差比全部对应输出，匹配掩码、非有限值和模拟日期。柱回放检查首次/重试 Picard 的次数、收敛标志、失败格点，所有辐射通量和冰雪/融池层状态。全场核查 `aicen/vicen/vsnon/trcrn`、速度、半球面积体积、能量/盐/淡水收支、月 history 和连续/重启一致性。若专用核改变舍入，记录首个分叉步骤/字段，对照既有 Fortran 集合及梯度有限差分，单独判定科学可接受性；保留纯 JAX 参考以核对 JVP/VJP。[逐场对照工具](../configuration/scripts/tests/compare_case.py) · [restart 检查](../configuration/scripts/tests/restart_test.py) · [既有四季 ECT](../cases/ECT/ect2005_01_A800_comparison/report.md) · [梯度检验设计](CICE-JAX北极海冰梯度有限差分检验方案.md)
5. **达标定义。** 建议沿用本报告的九十天常规步整卡均值，要求 **>90%**，同配置常规步墙钟下降，且科学对照通过。另报全作业含编译、输出的指标，以及按原始强迫进入到步末的墙钟，避免把等待移到积分窗口外。已有 3090 短窗口的 90% 和有 profiler 的单步结果各自只承担对应的验证用途。

