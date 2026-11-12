# OPT-005：therm1 的 GPU 控制流实验

2026-11-12，本轮完成并停止。**标量回读显著减少，therm1 单阶段略快，但普通完整时间步没有明确加速。保留为默认关闭的实验选项。** 本轮源码和证据随 `OPT-005:` 本地 Git 提交保存，不推送 GitHub。

## 实现与范围

在原 `_therm1_compiled` 函数体上创建独立 JIT 入口，只对 therm1 启用 XLA command buffer 的 `WHILE`、`CONDITIONAL` 类型，让可捕获的条件与循环在 GPU 上执行。实现位于 `cicecore/cicedyn/general/ice_step_mod.py`，入口参数位于 `configuration/scripts/run_case.py`。

新增 `--therm1-gpu-control-flow`，默认关闭，与 `--disable-cuda-command-buffer` 互斥。物理函数体、Picard `4 + 12×8` 调度、逐列冻结、收敛判据、100 次迭代上限、无冰处理、计时同步及 radiation 局部 CUDA replay 兼容设置均保持原样。该开关作用于普通融合 therm1 路径，不覆盖 Picard 逐列调试路径。

基准提交 `d515f75`。两组均使用相同源码，保留 `--therm1-batch-size 4096 --radiation-batch-size 16384 --therm2-rebin-guard`；候选额外开启新参数。每次运行 JSON 记录实际 HEAD、89 个源码文件的 SHA-256、namelist 哈希、开关、输出哈希和未提交 patch。

实验期间 `configuration/scripts/machines/submit_jinsi.sh` 的 GPU 资源行另有改动，未用于本地运行，也未纳入本轮代码提交。部分原始 `.patch` 保存了当时的完整工作树差异；本轮代码归属以实际提交和源码哈希为准。

环境为 WSL Ubuntu 22.04、RTX 3060 Ti 8 GB、JAX/jaxlib 0.6.2、x64；gx3，2005-01-01 至 2005-01-06，120 个一小时时间步。没有修改本机环境、SIF 或集群配置，没有近思性能结果。此执行方式有跨机器验证价值，支持情况和收益仍取决于 JAX/XLA、CUDA、驱动及硬件。

## 同输入与回读计数

使用归档的真实第 20 步 therm1 输入，134 个输出字段完全一致且有限。

- 预热后 40 对交替计时，中位数 **49.220 → 45.951 ms（−6.6%）**；均值 **51.285 → 50.297 ms（约 −1.9%）**。全部样本保留在 `snapshot_check.json`。
- 独立 profiler 每组 5 次：D2H 回读 **76 → 3 次/调用**，`cuStreamSynchronize` 同样 **76 → 3 次/调用，减少 96.1%**。
- kernel **4,108 → 4,181/调用**；D2D 为 881、H2D 为 2 次/调用，两组相同。减少主机反馈不意味着 kernel 数一定减少。
- 次数只对应固定第 20 步输入，未声称整个五天每步都恰好如此。profile 用于计数，不用于正式吞吐，也没有使用跨 CPU/GPU 时钟的空闲归因。
- 首次准备加首次执行：基线 **27.798 s**，候选 **365.868 s**。基线已有缓存，候选首次编译；不能作为公平冷编译对照，也不称为纯编译时间。完整五天的编译/加载另计。

首次新基线采集缺少 GPU 事件，已判为无效并保存在 `archive/empty_capture/`，零计数不能作为结果。采集器预热后有效补采的记录为 `feedback.json`、`feedback.console`，对应 `profiles/gpu_control_checked_baseline` 和 `profiles/gpu_control_checked_candidate`。脚本拒绝接受没有 GPU 事件的采集；原始 XPlane 和压缩 trace 留在本地。

## 普通模式完整五天

顺序为基线 warm1 → 候选 warm1 → 候选 warm2 → 基线 warm2。正式完整循环取第 11～119 步，包含 forcing、物理、诊断、history 累积；窗口内没有编译或保存。

- 第一组：**257.561 → 257.505 ms/步**，基本持平。
- 第二组：**240.319 → 242.883 ms/步**，候选慢约 1.1%。
- 两组均值：**248.940 → 250.194 ms/步，候选慢约 0.5%**。没有完整循环加速证据，也不把这个小差值视为普遍退化结论。
- 全程扣除编译/保存后的执行：**42.360 → 42.365 s**，基本持平。
- GPU 平均忙碌率：**65.29% → 67.49%**，增加约 2.20 个百分点，未到 90%。这是包含 Windows 其他进程的整卡 NVML 忙碌采样，不是 SM occupancy。
- 编译/加载：**69.949 → 69.292 s**；保存：**87.042 → 81.339 s**；总时长：**209.940 → 204.919 s**。本轮未改 I/O，总时长差异伴随保存波动，不能据此宣称计算加速。

每次运行依次为编译/加载、执行、保存、总时长（秒）：

- baseline warm1：67.690 / 43.835 / 96.122 / 219.085。
- candidate warm1：72.425 / 43.014 / 85.659 / 215.061。
- candidate warm2：66.158 / 41.716 / 77.019 / 194.776。
- baseline warm2：72.208 / 40.884 / 77.962 / 200.795。

详见 `runs.csv`、`summary.json`、`results.json` 及各模式 `timing/warm1`、`timing/warm2`。同步等待包含 GPU 实际计算，不能把减少的同步次数或原同步累计时间直接换算为可回收运行时间。

## 阶段诊断

另外各完成一次五天 detailed 模式，额外逐阶段同步，不混入普通模式均值。therm1 稳定阶段 **50.780 → 47.810 ms/步（−5.8%）**；EVP **35.125 → 33.920 ms/步**，EVP 未改动，其变化不解释为本轮收益。

以下为基线 → 候选的“编译/加载累计；执行累计；保存累计”（秒）；父子阶段重叠，不可相加：

- therm1：33.699 → 26.264；11.968 → 10.605；0 → 0。
- EVP：0.707 → 0.611；4.474 → 4.315；0 → 0。
- physics：72.623 → 59.835；42.946 → 40.106；0 → 0。
- forcing：0.188 → 0.171；1.440 → 1.111；0 → 0。
- diagnostics：0.384 → 0.337；0.673 → 0.687；0 → 0。
- history：0.909 → 0.894；0.998 → 1.008；35.775 → 36.963。
- restart：编译、执行近零；保存 25.959 → 27.009。

**所有阶段**，包括 therm2、radiation、ridging、transport、准备和回写，均列于 `stage_comparison.csv`；每次运行的 Timer 分列见 `timers.csv`，EVP 为 Timer 19。全局 output 还包含初始化输出。

detailed 全作业依次为编译/执行/保存/总时长：基线 **75.434 / 46.694 / 80.555 / 212.162 s**；候选 **62.531 / 43.783 / 81.758 / 197.628 s**。这些诊断不替代普通循环结论。

## 未保留的 OPT-005-F1

先尝试 Picard `4 + 6×16` 检查间隔，保留逐列冻结与迭代上限。134 个字段一致，但中位数 **48.782 → 49.506 ms**，没有加速；回读 **76 → 76**，kernel **4,108 → 4,108**。该改动没有命中此输入的回读来源，已回退，未加入最终参数、未开展完整五天对照。补丁、脚本和结果位于 `archive/block16/`；原始 trace 在 `profiles/8` 和 `profiles/16`。

## 核验、决定与后续

- 六次完整运行均完成 120 步，三份 NetCDF 的 SHA-256 每次均与保留版本一致。完整变量比较覆盖 241 个变量，包括维度、类型、掩码、属性和有效值。
- 同形状按“真实输入 → 全无冰 → 密集冰 → 全无冰 → 原输入”切换，五次各 134 个数组一致且有限，见 `replay_check.json`。密集冰由真实冰格点构造，用于触发多个有冰批次。
- 25 项相关回归测试通过，见 `tests.log`；CLI、源码和输出核验见 `verification.json`。测试仍有此前环境已有的 NumPy 二进制尺寸警告。未验证全模型梯度、其他物理选项、gx1、90 天及近思性能。
- **保留默认关闭的实验开关，原默认路径继续使用。** 减少主机反馈是已验证的机制变化，当前普通完整循环没有加速证据，因此不推广为默认优化。

本轮已停止。下一轮可检查真实时间步中 graph 更新、缓冲区变化和相邻阶段的执行重叠；这些是待检验方向，尚未确认是瓶颈。

## 使用与文件管理

用最新 `cice.setup` 创建新 case 后，候选命令增加最后一个参数：

```bash
python path/to/new_case/run.py --therm1-batch-size 4096 --radiation-batch-size 16384 --therm2-rebin-guard --therm1-gpu-control-flow
```

近思应在同一 SIF、代码、输入、GPU 资源和输出文件系统下，对比有/无最后一个参数的五天作业。`probe_gpu_control.py` 可核查基本条件图能力，仍需完整数值和吞吐验证。

`baseline/`、`candidate/` 是本轮仅有的两个运行目录；最终物理输出来自各自 detailed，数值与普通运行一致。临时 `run.py` 已移除以保护结果。`benchmark.py`、`validate.py`、`analyze.py`、`summarize.py` 用于对照与汇总；已有标签拒绝重跑，新标签会更新对应模式输出，后续实验应另建目录。

`check_snapshot.py`、`check_replay.py`、`profile_feedback.py` 依赖此前的 `gx3_5day_therm1/archive/therm1_input.zip`。Git 保存报告、脚本、配置、文本日志、CSV/JSON 和失败补丁；NetCDF、XPlane、压缩 trace、缓存保持本地，校验值见 `local_artifacts.json`。只有 Git 文本记录不能重新计算原始 profiler 数据。
