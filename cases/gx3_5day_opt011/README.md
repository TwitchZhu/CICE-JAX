# OPT-011：英文流程注释与步末 halo 融合

2026-11-16。本地 Windows / WSL Ubuntu-22.04，RTX 3060 Ti 8 GB，JAX/jaxlib 0.6.2，x64，单 GPU。gx3、2005 年强迫、5 天 / 120 步。正式性能窗口按用户要求固定为 **第 31–60 步，共 30 步**。

本轮保留步末 `scale_factor` halo 的独立 JIT 入口。其真实输入独立测试从约 **3.4–3.8 ms 降到 0.18 ms**，每次调用的 GPU kernel 从 **10 降到 5**。六次完整运行输出完全相同。

后两组完整循环分别观测到 3.9%、3.2% 的耗时下降，但强迫读取也变快，**不能把这些整步差值全部归因于 halo 改动**。GPU 利用率没有稳定提高。therm1 批次展开尝试发生 native segmentation fault，已经撤回。

## 英文注释

`cicecore/drivers/standalone/cice/CICE_RunMod.py` 的 `ice_step()` 总览、0–13 阶段说明及中文注释已翻译为英文，保留原有流程说明。检查 `cicecore` 和 `icepack` 的 Python 文件，没有剩余中文文本；配置工具用于生成中文报告的字符串不在此次注释翻译范围内。

翻译单独提交为 `0ce6785`。`check_comments.py` 对翻译前文件与该提交移除 docstring 后的 AST 进行比较，结果完全相同。此结论仅指注释提交，不指随后添加的 halo JIT 调用。

## 接受的代码改动

`ice_step()` 第 13 阶段原来直接调用 `ice_halo_update_center_jax()`，由 Python 逐条提交边缘切片、索引拼接和写回。现在调用 `_scale_factor_halo_compiled(array, config, iglob)`，在一个 JIT 入口内执行同一边界函数。

静态参数只来自网格和边界配置；数组和 `iglob` 是运行时参数，不把逐步变化的日历放进缓存键。此专用 JIT 入口用于区分静态配置与设备数组，避免将整个状态树传入编译函数。一个 JIT 入口仍可产生多个 kernel，不能称为一个 kernel。

物理公式、边界操作顺序、halo 位置、调试记录位置及现有阶段计时均保留。therm1、EVP、辐射算法和上一轮零数组复用均未更改。

基线在同一程序中把该 JIT 入口替换为原先的 eager halo 操作；两端共用新调用处的配置打包，因此存在共同的轻量包装开销。

## 正式对照：第 31–60 步

顺序为 baseline1 → candidate1 → candidate2 → baseline2，发现读取波动后再补 baseline3 → candidate3。各自新建 case；无 profiler、无快照导出，沿用原先第 1–7 步的细分计时设置。主窗口内记录到的编译、集中输出均为零。

- 第一组：237.526 → 206.867 ms/步，观测差值 −12.91%；GPU 60.84% → 69.90%。这组基线有明显强迫读取延迟：第 36、45、54 步 `forcing.cpu_read` 分别为 405.6、140.7、129.0 ms。窗口内 forcing 平均 33.946 → 13.801 ms。保留数据，但不以此组差值宣传 halo 收益。
- 第二组（实际先候选后基线）：208.321 → 200.197 ms/步，观测差值 −3.90%；中位数 203.850 → 197.741 ms，P95 229.723 → 222.283 ms。physics 为 179.193 → 175.413 ms；forcing 为 13.697 → 8.264 ms。GPU 70.50% → 72.50%。
- 第三组：209.425 → 202.758 ms/步，观测差值 −3.18%；中位数 211.393 → 199.455 ms，P95 233.533 → 231.998 ms。physics 为 178.911 → 177.841 ms；forcing 为 14.201 → 8.133 ms。GPU 69.33% → 68.80%。

后两组 physics 都下降，平均下降约 2.43 ms/步；这仍是同步墙钟阶段测量，不是纯 GPU 时间。整体耗时包含强迫、诊断、history 累积、调度与等待，不能把 forcing 波动算成 halo 加速。独立 halo 测试和 kernel 计数提供更直接的机制证据。

所有窗口固定为 31–60，没有为了获得更好结果删除单步或调整窗口。本轮运行绝对耗时受机器状态影响，不与 OPT-010 的 31–119 步均值直接拼接或累加加速百分比。

## GPU 采样

以 `nvidia-smi` 每 200 ms 采样，使用接收时的单调时钟匹配步骤区间，并在窗口两端各去掉 1 s。每次有效样本约 20–25 个，采样值本身也有时间平均，不能当作独立统计试验。后两组基线 / 候选 SM 时钟都为 1980 MHz；功耗分别 109.89 → 111.45 W、111.23 → 111.60 W。

后两组 GPU 忙碌率一升一降，**没有稳定提高的证据**。NVML 表示整卡忙碌采样，不是 SM occupancy，也不能给单独的 therm1 或 halo 分配利用率。

## 编译、执行与输出分账

以下来自整次运行 `TIMING_TOTAL`，单位秒，依次为 wall / compile / run / output：

- baseline1：160.964 / 45.998 / 36.099 / 68.923。
- candidate1：163.692 / 47.107 / 34.301 / 73.931。
- candidate2：158.193 / 47.292 / 32.819 / 69.645。
- baseline2：168.657 / 45.700 / 33.944 / 80.900。
- baseline3：160.855 / 46.644 / 34.095 / 70.644。
- candidate3：159.364 / 45.305 / 32.811 / 68.487。

其余主要是初始化。使用已有持久编译缓存，compile 包含已计时的编译/载入，不是公平的冷编译比较；run 排除已记录编译及集中保存，仍包含主机工作与等待；output 包含 history 和 restart 写出。没有将输出时间变化算作本轮优化效果。

## 数值、边界与 kernel 验证

- `check_halo.py`：第 30 步独立同步中位数 3.822 → 0.180 ms，第 50 步 3.409 → 0.176 ms，结果逐元素完全一致。采用交替顺序，预热后每种 100 个样本。
- 同一脚本覆盖 45 组边界/形状组合：东西向 cyclic/open/closed；南北向 cyclic/open/closed/tripole/tripoleT；标量及两种附加维度。每组切换数组值并重放两次，均完全一致。
- `profile_halo.py`：第 50 步真实输入，每种预热后采集 5 次调用。通过 CUDA correlation ID 关联设备事件，eager 每次 10 个 kernel，融合版本每次 5 个。该同步微基准只用于 kernel 计数，不替代完整步耗时。可选 TensorFlow Python trace 导入提示不影响已验证存在的关联 GPU 事件。
- 六次完整运行各 3 个 NetCDF、241 个变量逐项相同，包括维度、类型、掩码和数据；有效值均有限。文件 SHA-256 完全一致，且与 OPT-010 已接受候选一致。
- 六次运行源码、脚本与配置哈希一致，区别仅为标签和 baseline override。模型源码 diff 与空白检查通过，therm1 文件没有本轮差异。

未跑 90 天、3090、近思集群或多 GPU。边界函数测试覆盖其他边界组合，不代表完整模型的其他网格配置已经验证。

## 拒绝的 therm1 展开实验

最初将 `_icepack_step_therm1_batch()` 的 `lax.map` 改为 `lax.scan(unroll=2)`，每轮处理两批，保持原有条件、格点顺序和每批物理计算。

候选首次 compile/load 为 656.370 s，另外 lowering 11.440 s、首次执行 1.074 s。编译期间一次观测 RSS 约 6.8 GB、WSL 可用内存约 274 MiB、swap 已用 1894 MiB；这不是精确峰值。

第 30 步的 134 个输出一致，中位耗时 40.144 → 29.975 ms。但随后在输出第 50 步结果前发生 native segmentation fault。配对进程未逐个标出失败操作，因此不能确定故障具体发生在基线还是候选调用内部，运行时/编译器根因也尚未隔离。第 50 步及无冰、密集冰、重放检查均未完成。

该实现没有通过安全性验证，未进入完整模型对照，已经恢复原文件；不能把第 30 步局部收益视作可用优化。证据为 `unroll_rejected.patch`、`snapshot_check.console/json`、`unroll_failure.json`。`check_snapshot.py` 对应此失败原型，当前源码已恢复；直接运行会比较原版，复现实验需隔离恢复该补丁。

后续 therm1 工作应先定位这种执行/回放失败，再考虑更大范围展开。当前不启用或推广未经验证的变体。

## 记录与复现

主要记录：`run_summary.json`、`verification.json`、`halo_check.json`、`halo_profile.json`、`comments_check.json`，以及各 case 的 metadata、GPU CSV、步骤和阶段 CSV。`candidate.patch` 仅记录本轮 halo 改动。

实验基于已有工作树修改；每个 case 的本地 `source.patch` 记录完整模型差异，metadata 记录源码哈希。完整差异补丁不纳入本轮提交，以免混入其他工作。原始轨迹、快照、NetCDF、编译缓存及完整日志保留本地；Git 记录必要汇总、计时 CSV、脚本与清单。复现前需核对源码哈希并准备归档模板和强迫文件，单独检出本轮提交不足以恢复所有本地环境。

从仓库根目录的 WSL shell 运行，必须使用新标签：

```bash
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt011/benchmark.py repeat_baseline --baseline
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt011/benchmark.py repeat_candidate
~/miniconda3/envs/cice_jax/bin/python cases/gx3_5day_opt011/analyze.py repeat_baseline repeat_candidate
```

分析器更新 `run_summary.json`，复现前应为本轮汇总另行留档。`--detailed` 可对第 31–60 步增加细分同步计时；本轮正式对照均未使用它。`verify.py` 专门核验本轮六次记录，不能用于只有两次运行的新汇总。
