# Case 索引

统一追踪入口：[优化追踪记录](../docs/OPTIMIZATION_LOG.md)。按 OPT-001 至 OPT-009 记录改动、收益、放弃方案、启用参数和近思验证状态；后续轮次继续追加。

各轮优化的代码、报告、文本日志、计时/GPU 数据及核验记录随本地 Git 提交保存。NetCDF、输入快照、缓存及压缩归档仍在本地；下方原五天和九十天等历史目录也仍为本地资料，克隆仓库后需另行取得。后续每轮完成并验证后提交一次，不自动推送 GitHub。

## 当前看哪些结果

- **最新 therm1 层更新实验（已回退）**：[gx3_5day_layers](gx3_5day_layers/README.md)。移除六个独立层循环，局部 therm1 略快，但两组普通完整循环平均慢约 1.4%，GPU 忙碌率下降。七次输出一致，34 项回归及层/列检查通过；恢复 OPT-008 模型，候选补丁与全部结果归档。
- **最新保留的 ridging 优化**：[gx3_5day_ridging](gx3_5day_ridging/README.md)。示踪量中间数组按行保存、类别恢复向量化；两组普通五天完整循环平均耗时减少约 3.0%，ridging 详细诊断减少约 29.0%。GPU 忙碌率 68.58% → 65.77%，利用率问题仍待研究；八次输出一致，附完整计时、边界与回归核验，近思待验证。
- **最新保留的 therm1 优化**：[gx3_5day_surface](gx3_5day_surface/README.md)。合并冷/融化表面的首次求解与重试路径，两组普通五天完整循环平均快约 5.7%；GPU 忙碌率约 67.9%，尚未达到 90%。附数值核验、逐阶段编译/运行/保存和候选补丁，近思待验证。
- **最新 therm1 矩阵构造实验（已回退）**：[gx3_5day_matrix](gx3_5day_matrix/README.md)。kernel 略减，但两组五天完整循环均未加速，平均慢约 8.4%，therm1 详细诊断基本持平。六次完整输出一致；模型恢复原实现，候选补丁、所有阶段计时和核验记录归档。
- **最新 therm1 GPU 控制流实验**：[gx3_5day_picard](gx3_5day_picard/README.md)。固定真实输入回读 76 → 3 次，therm1 阶段约快 5.8%；两组普通五天完整循环均值略慢约 0.5%，没有整步加速证据，保留为默认关闭的实验开关。六次完整输出一致，含失败方案和完整计时记录。
- **最新 GPU 利用率诊断（未改物理算法）**：[gx3_5day_gpu_diagnosis](gx3_5day_gpu_diagnosis/README.md)。完整五天数值一致；第 21～39 步发现 therm1 每步约 76 次标量回读/同步，优先研究控制流开销。附 profiler 时钟限制、主机/API/设备分项证据和近思验证建议。
- **最新 therm2 五天优化**：[gx3_5day_therm2](gx3_5day_therm2/README.md)。三组普通对照完整循环平均缩短约 2.1%，详细诊断 therm2 缩短约 36.7%；短作业平均总时间增加，保留为默认关闭的实验选项。含九次五天运行、同输入核验及源码校验记录，近思 A800 待验证。
- **最新 radiation 五天优化**：[gx3_5day_radiation](gx3_5day_radiation/README.md)。两组均启用 therm1 优化，radiation 分批带来稳定循环约 8.1% 的新增缩短；含逐步计时、GPU 和数值核验。近思 A800 待验证。
- **第二轮 therm1 五天优化**：[gx3_5day_therm1](gx3_5day_therm1/README.md)。两组交替复测，稳定循环缩短约 9.4%，含编译/运行/保存、逐阶段计时和数值核验。近思 A800 待验证。
- **第一轮保存优化结果**：[gx3_5day_optimization/final](gx3_5day_optimization/final/optimization_report.md)。120 步，2005-01-01 至 2005-01-06，含总报告、正式输出与逐步统计。
- **第一轮保存优化的基线**：[gx3_5day_optimization/baseline](gx3_5day_optimization/baseline/README.md)。用于与同轮 final 比较，是保存的历史结果。
- **第一轮完整物理阶段计时**：[gx3_5day_optimization/diagnostics](gx3_5day_optimization/diagnostics/README.md)。120 步全阶段同步诊断，用于定位热点。
- **原五天 GNU / Intel / JAX 对照**：[gx3_5day](gx3_5day/README.md)。原有文件全部保留。
- **九十天 GNU / Intel / JAX 结果**：`gx3_90day/`，2008 年实验；原有三端结果全部保留。

最新目录说明见 [gx3_5day_therm2/README.md](gx3_5day_therm2/README.md)，上一轮见 [gx3_5day_radiation/README.md](gx3_5day_radiation/README.md)，上一轮见 [gx3_5day_therm1/README.md](gx3_5day_therm1/README.md)，第一轮见 [gx3_5day_optimization/README.md](gx3_5day_optimization/README.md)。后续实验新建 case，避免覆盖这些已核验结果。

## 历史配置与诊断

下面的目录保留原位，其设置和用途与本轮完整五天实验不同；部分历史输出此前已清理，以现存文件及各目录说明为准。

- `gx3_5day_centos7/`：CentOS 7 / 旧版 JAX 的环境兼容验证，属于历史环境实验。
- `gx3_1step/`：历史多步数值诊断；名称虽含 1step，目录说明中的当前配置为五步，并使用简化物理设置。
- `gx3_compare/`：24 步、一天的数值对照配置。
- `gx3_diagnose/`：单步 remap 与同步诊断配置。
- `gx3_loop_smoke/`：两步 upwind 时间循环冒烟测试。
- `gx3_remap_2step/`：两步 remap 检查。
- `gx3_test/`：早期 gx3 配置参考。

## 2026-11-12 清理记录

本轮新增的六个 `gx3_5day_opt_*` 目录已收拢到 `gx3_5day_optimization/`。三个正式结果直接保留，三次中间试验及一次性脚本压缩归档，多余中间状态快照已清理。正式 NetCDF、原始日志、GPU 采样和计时数据经过文件哈希检查，内容保持一致。

源码目录 `configuration/scripts/summarize_timing.py` 是保留的通用报告导出工具。目录整理没有重新运行模型，也没有修改物理代码。
