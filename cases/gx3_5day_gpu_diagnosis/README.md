# DIAG-001：普通时间步的 GPU 利用率诊断

2026-11-12，诊断完成。保留 OPT-001～004；本轮没有修改物理算法、运行器或计时器，也没有开展新的优化对照。运行时源码为 `770ac4c`，完整源码哈希见 `capture.json`；本目录随 `DIAG-001:` 本地 Git 提交保存，未推送 GitHub。

## 结论

**优先研究 therm1 内部的迭代控制、标量回读和小 kernel 提交。** GPU 利用率低不能只解释为保存慢，也不能只通过增加有冰格点计算量解决。本次普通时间步存在大量短 kernel，以及编译后的控制流带来的主机反馈。

- therm1 每步平均 **75.79 次 4 字节 D2H 回读及对应数量的 `cuStreamSynchronize`**；整个窗口每步共 **88.79 次**该同步调用。therm1 占约 **85.4%**。
- therm1 每步约 **4,101 个 kernel**；所有阶段共约 **10,521 个 kernel/步**，其中 **72.9% 小于 10 微秒**，中位数 **2.353 微秒**。
- therm1 主机函数耗时 **58.543 ms/步**，主线程 CPU 时间 **55.475 ms/步**；其设备 kernel 时间约 **24.162 ms/步**。主线程工作包含 Python、XLA、驱动及可能的轮询；这不是“55 ms 都是 Python”，也不能将主机和设备时间直接相减或相加。
- therm1 内 `cuStreamSynchronize` 总计 **24.600 ms/步**，CUDA graph 提交 **11.007 ms/步**，D2D API **9.250 ms/步**。这些是主机 API 占用时间，包含等待设备工作，**不是可全部消除的额外开销**。
- 普通 H2D 约 **1.73 MB/步、设备拷贝 0.436 ms/步**；D2H 约 **1.72 KB/步、设备拷贝 0.171 ms/步**。更值得关注的是大量小反馈的延迟和串行依赖，而不是本窗口的 PCIe 数据吞吐量。D2D 约 153.53 MB/步，设备拷贝约 1.981 ms/步；这些统计不包含 kernel 内部的访存，不能据此排除 kernel 的显存带宽瓶颈。

代码中 Picard 已采用 `4 + 12×8` 分组及 `unroll=4`，同时保留逐列收敛后的冻结；源码也明确标注 XLA 可能把条件谓词读回主机。因此下一步应在现有优化上继续检查控制流降低成本，不能简单宣称尚未使用批量停止。详见 `icepack/columnphysics/icepack_therm_mushy.py` 的 Picard 分组，以及 `icepack_therm_vertical.py` 的类别和活动列处理。此次按模块定位了回读，尚未逐一证明每个回读对应哪一个源码条件。

## 实验范围和计时

- WSL Ubuntu 22.04.5，RTX 3060 Ti 8 GB，驱动 610.88，JAX/jaxlib 0.6.2，x64；详见 `environment.json`。
- gx3 五天、120 步；沿用 `gx3_5day_optimization/final` 的输入和 namelist，在独立 `run/` 下保存结果。
- 参数：`--therm1-batch-size 4096 --radiation-batch-size 16384 --therm2-rebin-guard`。
- 全物理分项同步仍只在前 1～7 步开启；采集第 20～40 步，分析完整内窗 **21～39 步，共 19 步**。EVP 原有边界同步保留。
- 该窗口编译/加载 **0 s**，保存 **0 s**，完整循环平均 **266.529 ms/步**。同次运行、采集停止后的 41～119 步平均 **250.358 ms/步**。两个窗口约相差 6.5%，仅作为采集开销与运行波动的背景，不是受控性能对照。
- 全作业日志：编译/加载 **63.910 s**，`run` 桶 **51.283 s**，保存 **76.594 s**，总时间 **200.347 s**。采集器从外部启动/导出，原日志没有将其划入 `profiling` 桶，故 **51.283 s 包含采集控制开销，不作为纯执行基准**。全作业各 Timer、逐步与阶段数据见原日志和 `timing/`。
- GPU 200 ms 采样：分析窗口两端各剔除 1 s，剩余 14 个样本，平均忙碌率 **62.7%**，SM 时钟均为 **1965 MHz**，平均功率 **102.4 W**。没有观察到该窗口 SM 降频；此次没有采集 SM 实际 occupancy、带宽利用率或 stall counter。

`nvidia-smi` 的 GPU utilization 表示采样时间内的忙碌情况，不表示算力达到峰值的百分比。减少无效计算可能同时缩短运行时间和降低该指标；验收仍应优先使用预热后完整时间步耗时。

## 各阶段证据

以下主机范围来自轻量包装器记录的单调时钟，不添加新的 GPU 等待。设备数字来自关联 ID 归属的 kernel 区间并集，包含采集扰动；两种时间存在重叠，不能相加。正式阶段 Timer 与 EVP 见 `stage_window.csv`，本段主机范围不替代同步阶段 Timer。

- **therm1**：主机 58.543 ms/步；kernel 24.162 ms/步；4,100.63 kernel、75.79 次标量回读/步。
- **therm2**：主机 24.608 ms/步；列求解 kernel 16.583 ms/步；618 kernel、8 次标量回读/步。8 次同步累计 12.940 ms，包含列求解等待；本轮保留 rebin guard。
- **horizontal**：主机 61.759 ms/步；其中 EVP kernel 31.403、remap kernel 22.652 ms/步；分别 2,047、929 kernel/步。原有同步 EVP Timer 为 34.614 ms/步，其 `record_stage` 同步部分约 28.372 ms，主要不能当作空闲浪费。
- **ridging**：主机 37.921 ms/步；列求解 kernel 30.621 ms/步；1,398 kernel、1 次标量回读/步。该次同步累计 28.271 ms，说明“一次同步很长”也可能主要是等待 GPU 工作。
- **radiation**：主机 28.180 ms/步；kernel 17.317 ms/步；576 kernel、4 次标量回读/步。局部禁用 command buffer 的兼容设置仍保留；576 次独立 kernel 提交 API 累计约 6.183 ms/步。
- 其他顶层阶段：forcing 10.476、status 1.630、diagnostics 4.787、history 8.148 ms/步，合计约 **25.0 ms/步**。history 是本窗口的累积过程，未保存 NetCDF。

详见 `host_scopes.csv`、`gpu_modules.csv`、`cuda_api.csv`、`scope_cuda_api.csv`、`transfers.csv`。kernel 数量和主机 launch API 数量不同，CUDA graph 一次提交可以执行许多 kernel。

## 时间线精度与不能据此下的结论

Nsight Systems 2023.4.4 短探针记录到 CUDA API 和 NVTX，但未记录 GPU kernel，因此没有用它运行完整模型。JAX profiler 完整采集到 **247,292 条设备事件**，本分析窗口按 CUDA correlation ID 归属 **223,866 条**；所有设备事件均可找到对应主机 API。TensorFlow Python hook 的缺失提示不代表此次 GPU 活动没有被记录。

前后六个已同步的校准 kernel 表明 GPU/主机时间戳存在偏差，末尾可超过 5 ms。仅按校准点拟合的线性映射，会让 **32,567 / 51,482** 组对应 GPU 事件早于主机提交，最坏约 **3.915 ms**；联合校准点和提交先后约束，没有可行的仿射映射。因而拒绝用这份轨迹做逐个空闲间隙的 CPU 因果归因。主机单调时钟与主机标记的校准偏移散布约 2.27 微秒，主机统计不受这一 GPU 对齐失败影响。

保留设备自身时钟的辅助统计：活动区间并集约 **151.112 ms/步**，除以主机循环时间得到约 **56.7% 的活动覆盖估计**；原始设备跨度内空隙累计约 **114.469 ms/步**，超过 1 ms 的空隙共 229 个、累计 626.910 ms。以上不是可靠的跨时钟空闲归因，也不等于 NVML 利用率或实际 SM occupancy；不能将 114 ms 宣称为可全部回收的加速空间。

完整校验见 `clock_validation.json`、`clock_check.console`；`check_clock.py` 可重新计算。原始 `trace.json.gz`、XPlane、Nsight 文件留在本地，校验值见 `local_artifacts.json`。未对原始轨迹做伪造对齐或覆盖。

## 下一步建议（本轮未实施）

1. **先做一轮 therm1 控制流实验**：减少类别/批次及 Picard 分组中的主机反馈，尝试少量循环展开和不同检查间隔；保留逐列收敛冻结、100 次上限和原有物理判据。用同输入及完整五天对照评估多做计算与减少同步的取舍，同时记录编译时间、显存、kernel 数和回读数。不能通过提前截断迭代换取速度。
2. **再考虑 radiation 的提交成本**：研究兼容的融合或循环展开，保持既有 CUDA replay 修复；不能直接解除 command-buffer 限制并假定正确。
3. **整理较大的 JIT 边界和日常诊断/历史累积提交**：检查可合并的准备、回写和小计算。应保留可比较的 EVP 计时模式，不靠取消测量口径制造加速。
4. **设备端热点继续关注 EVP、ridging、remap**：其 kernel 时间高；需要可靠的硬件计数器再判断带宽、FP64、寄存器和 occupancy，当前证据不足以选定某一种。

近思 A800 应使用相同代码、输入和 SIF，在同一作业资源下做五天匹配对照，并再次检查 profiler 的时钟和事件覆盖。主机反馈问题值得跨机器验证，但 CUDA/JAX 降低控制流的方式和硬件延迟可能不同；本地参数和收益不能直接推广到近思，也不能承诺利用率超过 90%。90 天留作后续验收。

## 数值核验、文件用途与复现

120 步完成；三份 NetCDF 与 OPT-004 `candidate/warm3.json` 保存的 SHA-256 **逐文件完全一致**，对应此前核验的 241 个变量。本轮没有改物理源码，没有重复跑物理单元测试。分析脚本核验了步数、19 步窗口、编译/保存为零、设备区间并集恒等式和输出 SHA。

- `capture.py`：一次性完整模型采集；拒绝覆盖已有运行，直接重跑会报错。
- `analyze_trace.py`：可重复生成当前窗口 CSV/JSON；`check_clock.py`：可重复时钟校验；`inspect_trace.py`：事件格式清单。
- `run/`：本次唯一新 case，保存 namelist、原始日志、NetCDF。已移除临时 `run.py` 防止误启动；旧的 GNU/JAX 结果不受影响。
- `probe.py`、`jax_probe.py` 及其 console：采集工具预检，非性能基准。已存在的探针输出也应保留。
- `capture.json`：运行 HEAD、模型源码 SHA、配置哈希、主机区间和输出哈希。`source.patch` 为空，表示模型源码相对运行 HEAD 无改动。
- Git 保存脚本、报告、日志、CSV/JSON 和配置；大型轨迹、SQLite、NetCDF 留在本地。只取得 Git 记录可以审阅结果；重新计算 GPU 统计还需取回对应原始轨迹。

在项目根目录、相同 Python 环境下重新分析已有结果：

```bash
python cases/gx3_5day_gpu_diagnosis/check_clock.py
python cases/gx3_5day_gpu_diagnosis/analyze_trace.py
```
