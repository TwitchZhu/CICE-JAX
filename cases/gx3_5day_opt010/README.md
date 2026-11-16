# OPT-010：减少动力诊断清零的重复 JAX 调度

2026-11-16，本地 RTX 3060 Ti 8 GB，WSL Ubuntu-22.04，JAX/jaxlib 0.6.2，x64，单 GPU。采用 gx3、2005 年强迫、5 天 / 120 步。

本轮接受 `ice_flux.init_history_dyn()` 的零数组复用：两组无 profiler 对照的第 31–119 步平均耗时合并后由 **205.83 ms 降到 190.97 ms，减少 7.22%**，对应吞吐增加 7.78%。两组 GPU 利用率均提高约 4–5 个百分点。输出完全一致。

## 改动与原因

`init_history_dyn()` 位于 `step_dyn_horiz()` 入口、EVP 之前，初始化动力诊断场及保存动力计算前的冰状态。此前逐字段调用 `jnp.zeros_like()`，即使形状和类型相同也重复调度。

现在每次调用内按 `(shape, dtype)` 复用不可变 JAX 零数组。不同字段随后通过 `.at` 更新仍独立。快照、冰龄、`krdgn` 的全一初始化、NumPy 路径保持原行为。模型源码只修改 `cicecore/cicedyn/general/ice_flux.py`；物理方程、求解容差、迭代次数及计算顺序未变。此实现针对当前单 GPU 整网格运行，未验证多设备分片。

第 30、50 步真实状态的独立同步测试中，函数中位耗时分别由 14.050 → 2.560 ms、15.394 → 2.959 ms。此结果只表示局部函数耗时，整步收益以下面的完整运行对照为准。

## 完整运行对照

运行顺序为 baseline1 → candidate1 → candidate2 → baseline2。每次均新建目录，不覆盖旧 case。无 profiler、无快照导出；普通日志仍保留原有前 1–7 步细分计时。参数相同：therm1 batch 4096、radiation batch 16384、therm2 rebin guard 开启，实验性 GPU 控制流关闭。

主窗口均为第 31–119 步（89 步），编译与集中文件输出重叠均为零。四次模型源文件、运行脚本、参考函数及 namelist 哈希一致；基线通过 `--original-reset` 将该函数替换为本轮修改前版本。

- 第一组：`reset_baseline1_retry` → `reset_candidate1`。均值 206.860 → 190.632 ms/步，耗时减少 7.85%；中位数 204.010 → 187.893 ms，P95 229.966 → 216.036 ms。GPU 均值 65.58% → 70.86%，有效样本 81 → 74；功耗 107.60 → 112.16 W。
- 第二组：`reset_baseline2` → `reset_candidate2`（实际先跑候选）。均值 204.805 → 191.317 ms/步，耗时减少 6.59%；中位数 202.261 → 188.957 ms，P95 223.672 → 206.411 ms。GPU 均值 66.13% → 70.45%，有效样本 80 → 74；功耗 111.52 → 113.17 W。
- 两次基线/候选等权平均：205.833 → 190.974 ms/步；GPU 各次均值的平均约 65.85% → 70.66%，提高 4.80 个百分点。GPU SM 时钟均处于 1965–1980 MHz。
- 整体 physics 平均约 182.69 → 168.36 ms/步。EVP 入口平均约 32.02 → 31.87 ms/步，主要收益在它之前的初始化。
- 扩展到第 11–119 步，两组分别为 205.953 → 190.844、204.961 → 191.811 ms/步，方向一致。第 31–49、51–119 步结果详见 `run_summary.json`。

GPU 使用 200 ms 间隔的 `nvidia-smi` 采样，以接收时单调时钟匹配步骤窗口，前后各去掉 1 s。它是整张 GPU 的忙碌率采样，不能说明某个物理模块的利用率，也不是 SM occupancy。仅有两组运行，不据此给出严格统计置信区间。不同采样窗口的历史 74.6% 或其他 GPU 的记录不能直接作为这轮 A/B。

## 编译、执行与保存分账

以下为整次运行 `TIMING_TOTAL`，单位秒，顺序为 wall / compile / run / output：

- baseline1：149.420 / 41.538 / 32.907 / 66.661。
- candidate1：144.658 / 41.673 / 30.887 / 64.278。
- candidate2：145.297 / 41.193 / 31.275 / 64.718。
- baseline2：146.668 / 41.179 / 32.812 / 64.787。

剩余时间主要为初始化（约 7.8–8.3 s）。这四次使用已有编译缓存，compile 是计时器记录的编译/载入范围，不代表冷编译成本。output 包含 history 与 restart 文件输出；输出耗时波动不算作本次模型优化收益。run 排除计时器记录到的编译和集中输出，但含强迫、诊断、调度等；本轮主要指标是后段整步耗时。

初次 `baseline_capture` 含采样与首次编译，wall 863.874 s、compile 659.968 s、run 69.840 s、output 77.297 s、profiler control 46.338 s。它还保存真实输入，不能与普通运行直接比较速度或 GPU 均值。

## 后段瓶颈定位

请求采集第 30–50 步。基线 host trace 仅记录到第 47 步，候选记录到第 50 步，因此两份轨迹统一分析完整的第 31–45 步。

基线约 9446.8 个 kernel/步，72.66% 小于 10 微秒，中位 2.24 微秒；观测到 56 次 stream synchronize/步。按 HLO 模块统计的设备 kernel 时间并集如下（ms/步；不包含 host 调度及等待）：

- EVP：30.78 ms，2047 个 kernel。
- therm1：23.79 ms，3378 个 kernel；host `step_therm1` 范围内有 43 次同步/步。
- remap 输运：21.73 ms，929 个 kernel。
- ridging：19.77 ms，1052 个 kernel。
- therm2 columns：18.97 ms，618 个 kernel。
- radiation：16.83 ms，576 个 kernel。

清零改动后 `jit_broadcast_in_dim` 从 32 降到 3 个 kernel/步，总 kernel 数减少 29。原先这些 kernel 的设备时间总计仅约 0.059 ms/步，因此收益主要涉及它们周围的创建、主机调度及等待开销，而非浮点计算量。不能把 host 与 GPU 两套时钟相减，或把同步次数直接换算为空闲时间。

下一步优先调查 therm1 的循环/分支执行和同步来源，其次 EVP 与 remap 的短 kernel。已有分批策略仍要执行无冰格点所需的背景计算；不能直接丢弃这些格点。kernel 多是线索，是否值得重构须用完整步对照验证。

## 数值与边界验证

- 四次完整运行的 3 个 NetCDF 输出、共 241 个变量逐项一致；维度、数据类型、掩码与数据一致，有效数据均有限；3 个文件 SHA-256 也完全相同。
- 带 profiler 的候选亦与本轮采样基线的 241 个变量一致。
- 第 30、50 步真实输入上，清零函数返回 pytree 的全部叶子一致。
- `test/test_dynamic_history_reset.py` 已通过：B/C/CD 网格、冰龄开关、混合形状/类型、快照、原输入不变、共享零数组后的独立更新，共 6 个子案例。
- 检查了改动的 diff 空白问题；therm1 源文件已恢复，无本轮差异。

未进行 90 天、3090 或近思集群验证；不能保证上述百分比在其他硬件上复现。

## 未接受的尝试

1. therm1 batch 从 4096 改到 2048。真实第 30、50 步的 134 个输出及边界验证一致，但对应配对均值由 49.383 → 59.952、104.882 → 146.789 ms，反而更慢，没有进入完整模型对照。
2. therm1 先统一计算背景，再覆盖含冰批次。scatter/fori_loop 与保留 lax.map 两个版本在真实输入上均有局部收益，但候选都在全无冰边界发生 native segmentation fault；原版通过。运行时/编译器根因尚未确定。两版已撤回，补丁和失败记录保留，不能作为已接受加速成果。
3. 初次 `reset_baseline1` 在初始化中失败：参考函数使用了复制的模块 globals，尚未分配的 `sig1` 为 None。已将参考函数绑定到实时模块 globals；此为实验脚本问题，失败结果不纳入统计，重跑使用新目录 `reset_baseline1_retry`。

`check_background.py` 是失败原型的测试脚本，当前模型已恢复原版；直接重跑不会重现候选，不应把其结果当作原型重新验证。

## 文件与复现

核心记录为 `run_summary.json`、`verification.json`、`reset_check.json`、两份 `profile_summary.json`，以及四次运行的 metadata、日志、GPU CSV、timing CSV。`candidate.patch` 只含本轮接受的模型改动。原始轨迹、快照、NetCDF、编译缓存留在本地，不提交 Git。

实验在用户已有工作树修改之上进行。metadata 记录全部模型源码哈希，每个 case 的本地 `source.patch` 记录当时完整模型差异；为避免混入用户修改，这些完整补丁不纳入本轮提交。因此仅检出本轮提交不等同于恢复全部实验环境，复现前需核对 metadata 哈希及归档模板/强迫文件。

在仓库根目录的 WSL shell 中，用未用过的标签顺序运行（不会覆盖已有目录）：

```bash
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt010/benchmark.py repeat_base_a --original-reset
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt010/benchmark.py repeat_candidate_a
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt010/benchmark.py repeat_candidate_b
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt010/benchmark.py repeat_base_b --original-reset
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt010/analyze.py repeat_base_a repeat_candidate_a repeat_candidate_b repeat_base_b
```

分析器会更新当前目录下 `run_summary.json`；如需保留本轮汇总，应先复制留档。新采样可加 `--profile --detailed`；`--capture` 保存第 30、50 步输入，会干扰耗时统计。采样与正式性能对照分开运行。
