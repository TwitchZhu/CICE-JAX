# CICE-JAX 的单 GPU 适配

本文按时间步的执行顺序记录主要 JAX 适配，涵盖状态存放、JIT 边界、批处理、循环控制和数组写回。物理流程以 CICE 6.6.3 为基础。每轮实验的基线、数值验证和耗时见[优化追踪记录](OPTIMIZATION_LOG.md)及下文链接的实验报告。

## 模型状态与时间步边界

- **单进程整网格。** case 创建器将 `nprocs` 设为 1，block 尺寸设为全局网格尺寸。初始化将状态、网格常量和数值参数组织为 JAX pytree，以 `jax.device_put` 放到 GPU。数组通过各阶段的返回值传递，Python 字典更新负责替换数组引用。参考[创建入口](../cice_setup.py)和[设备状态初始化](../cicecore/drivers/standalone/cice/CICE_JAXState.py)。
- **按物理阶段编译。** Python 驱动负责日历、强迫读取、阶段顺序和输出。`jax.jit` 将准备、求解和写回中的数组运算编译成设备程序。层数、字段布局等结构参数可作为静态参数参与编译，`dt`、`yday` 等运行值可作为动态输入复用已编译程序。JAX 的 `vmap` 将单柱函数批量化，GPU kernel 的划分与融合由 XLA 决定。参考[时间步驱动](../cicecore/drivers/standalone/cice/CICE_RunMod.py)和[物理阶段实现](../cicecore/cicedyn/general/ice_step_mod.py)。
- **显式主机接口。** 强迫文件由 CPU 读取，再将所需字段送入设备侧准备逻辑。状态检查与诊断先在设备汇总，再按需用 `jax.device_get` 取回。history/restart 写盘也有对应的设备到主机数据路径。同步计时使用 `block_until_ready` 等待设备完成。参考[驱动中的强迫与诊断阶段](../cicecore/drivers/standalone/cice/CICE_RunMod.py)和[阶段计时器](../cicecore/cicedyn/infrastructure/comm/serial/ice_timers.py)。

## therm1：纵向热力学与 Picard

**Fortran 原版逐冰雪柱运行 Picard 循环，每一轮检查该柱的收敛状态，达到条件后提前退出。JAX 增加了整批收敛检查。** 单柱仍逐轮检查，收敛后冻结结果。整批先推进 4 次，再最多推进 12 组、每组 8 次，总上限为 100 次。每组之后，在下一组求解前可通过命名 `vmap` 轴上的 `lax.pmax` 判断是否仍有未收敛的有效柱。没有待推进的柱时，后续组跳过求解。分组逻辑已见于仓库初始提交 `a731af5`。参考 [JAX Picard 求解器](../icepack/columnphysics/icepack_therm_mushy.py)与原版 `icepack_therm_mushy.F90` 的 `picard_solver`。

therm1 的其他适配包括以下几项：

- **合并 JIT 入口。** `_therm1_compiled` 把物理格点提取与展平、批量列求解、结果写回放在同一个外层 JIT 内。关闭 Picard 统计与冰塘输入调试时，`step_therm1` 调用该入口或其 GPU 控制流变体，合并五组更新字段后在常规分支返回。参考 [`step_therm1` 与 `_therm1_compiled`](../cicecore/cicedyn/general/ice_step_mod.py)。
- **按有冰格点分批。** `--therm1-batch-size 4096` 以初始各厚度类别面积 `aicen_init > puny` 判断格点是否含冰，将含冰格点稳定排在前面，再按固定容量分批。含冰批走完整列求解，全无冰批走跳过纵向求解的背景路径，最后恢复原格点位置。容量 `0` 使用全域 `vmap`。参考 [`_icepack_step_therm1_batch`](../icepack/columnphysics/icepack_therm_vertical.py)与[OPT-002](OPTIMIZATION_LOG.md#opt-002therm1-有冰格点分批)。
- **合并冷表面和融化表面的求解路径。** 有雪、无雪两种求解器分别执行一次按条件选择的首次求解，并在需要时重试。保留各列的边界条件、初始状态、表面一致性检查和收敛判据。参考 [`two_stage_solver_*`](../icepack/columnphysics/icepack_therm_mushy.py)与[OPT-007](OPTIMIZATION_LOG.md#opt-007therm1-冷融化表面求解路径合并)。

三个相关设置各有独立用途。实际运行值可从 `cice.runlog.*` 的开头核对。

- `PICARD_BATCH_STOP = True` 是运行模板的常量。`step_therm1` 同时要求 `ktherm == 2`，才启用上述 `4+12×8` 批量检查。格点批容量由 `--therm1-batch-size` 单独控制。
- `PROFILE_PICARD = False` 是运行模板的默认值。打开统计后，therm1 走诊断路径，在指定步把按厚度类别和首次求解／重试汇总的迭代直方图与未收敛计数读回主机。关闭时，日志显示 `Picard iteration statistics: None`，Picard 求解及批量收敛检查仍按各自配置运行。
- therm1 GPU 条件与循环图实验已于 2026-11-26 归档至本地分支 `codex/experimental-jax-dispatch-20261126`，当前模型使用普通 therm1 执行路径。实验记录见 [OPT-005](OPTIMIZATION_LOG.md#opt-005therm1-gpu-条件与循环图)。

## therm2 与 ITD：整列编译和类别转移

- **整列批量 JIT。** `THERM2_BATCH_JIT = True` 将热力学厚度分布更新、新冰、侧向融化和类别清理组织进批量列求解。`CLEANUP_CATEGORY_UNROLL = 5` 用于指定清理循环的展开设置。`REBIN_STATIC_TRACERS = True` 以静态示踪物布局恢复相关字段。两项清理配置也传给 ridging。参考 [`_therm2_columns_compiled`](../cicecore/cicedyn/general/ice_step_mod.py)与 [ITD 实现](../icepack/columnphysics/icepack_itd.py)。
- **跳过整批无转移的 rebin 操作。** `--therm2-rebin-guard` 在厚度类别正向和反向扫描时检查该扫描位置。整批均无类别转移时跳过重分配，有转移时按原有的逐列判据执行。运行模板默认关闭该显式选项，已核对的 3090 正式命令主动开启。参考[OPT-004](OPTIMIZATION_LOG.md#opt-004therm2-类别转移批次检查)。

## 水平动力、输运与 ridging

- **EVP 子步移入编译后的循环。** B 网格 EVP 以 `lax.fori_loop` 推进 `ndte` 次，保留 `unroll=4`。时间步仍在 EVP 前准备动力诊断场，并在 EVP 后处理应力和水平输运。参考 [`_evp_bgrid_compiled`](../cicecore/cicedyn/dynamics/ice_dyn_evp.py)。
- **动力诊断清零与应力入口。** 清零时按形状和类型复用不可变零数组，随后把动力诊断初始化编成独立 JIT。水平应力入口只整理所需字段传给已编译函数，减少 Python 侧遍历和参数整理。参考[OPT-010](../cases/archive/optimization/gx3_5day_opt010/README.md)与[OPT-013](../cases/archive/optimization/gx3_5day_opt013/README.md)。
- **Remap 示踪物积分。** 原 JAX 积分循环携带完整示踪物维度的数组，逐个动态取出和写回。当前 `transport_integrals` 按静态依赖顺序构造每个示踪物的中间结果，子示踪物直接引用父结果，最后统一堆叠通量。求积公式和累加顺序保持一致。真实输入重放中，完整 remap 的 GPU kernel 数从 929 降到 571，每次调用的局部中位耗时约从 25 ms 降到 15 ms。该数据来自本地 RTX 3060 Ti 的 gx3 实验。参考 [remap 实现](../cicecore/cicedyn/dynamics/ice_transport_remap.py)与[OPT-014](../cases/archive/optimization/gx3_5day_opt014/README.md)。
- **Ridging 整列求解、整批停止与示踪物写回。** `RIDGE_BATCH_JIT = True` 启用整列批量 JIT，`RIDGE_BATCH_STOP = True` 在命名 `vmap` 轴上检查是否仍有未完成的列。`ridge_shift` 按示踪物分别保存中间广延量，再向量化恢复独立类别的浓度并按父子依赖顺序堆叠，减少对整块数组的 scatter 写回。参考 [`_ridge_columns_compiled`](../cicecore/cicedyn/general/ice_step_mod.py)、[Icepack ridging](../icepack/columnphysics/icepack_mechred.py)与[OPT-008](OPTIMIZATION_LOG.md#opt-008ridging-示踪量数组组织与类别恢复)。

## 辐射与步末 halo

- **辐射按格点与厚度类别的组合分批。** `--radiation-batch-size 16384` 将含冰的格点—类别组合排到前面，以固定容量执行完整的 Delta-Eddington 辐射。当前写回实现先按网格顺序建立一次背景结果，然后只处理并写回含冰批次，丢弃末批的填充项。容量 `0` 使用全域路径。当前辐射 JIT 保留局部禁用 CUDA command buffer 的兼容设置。参考[OPT-003](OPTIMIZATION_LOG.md#opt-003radiation-有冰类别分批)与[OPT-012](../cases/archive/optimization/gx3_5day_opt012/README.md)。
- **步末 halo 合并。** `_scale_factor_halo_compiled` 将短波 `scale_factor` 的 T 格点 halo 更新放进独立 JIT，合并边界复制。JIT 的静态配置只包含域设置，日历推进时可以复用可执行程序。参考 [步末处理](../cicecore/drivers/standalone/cice/CICE_RunMod.py)与[OPT-011](../cases/archive/optimization/gx3_5day_opt011/README.md)。

## 运行与验证记录

已核对的 3090 正式采样配置使用 JAX/jaxlib 0.6.2、x64、单 GPU，启用 therm1 容量 4096、辐射容量 16384 及 therm2 转移检查。Picard 统计和 therm1 GPU 控制流实验开关保持关闭。运行命令和数据位置见 [3090 运行说明](3090_RUN.md)。

各优化的匹配对照、数值一致性检查和回退试验见[优化追踪记录](OPTIMIZATION_LOG.md)和对应实验目录。第 31–60 步是近期报告的固定性能窗口。GPU CSV 记录整卡忙碌率，kernel 数量、主机提交及设备回读由 trace 或 profiler 另行测量。完整 90 天运行与各项优化的逐项对照属于不同验证范围。
