# GPU 诊断与结果比较

从 CICE-JAX 源码根目录调用这些工具。OPT-019 及更早结果使用 JAX/jaxlib 0.6.2，OPT-020 对照使用独立的 `cice_jax092` 环境。

## OPT-020 单 GPU 五天对照

在 3090 服务器上传当前源码。从项目根目录用 `conda env create -f environment.yml` 创建环境后执行：

```bash
conda activate cice_jax092
CUDA_VISIBLE_DEVICES=5 bash configuration/scripts/benchmark_gpu/gx1_jax092_compare.sh \
  "/home/super/zxy/cice-dirs/cases/gx1_5day_jax092_$(date +%Y%m%d_%H%M%S)" \
  /home/super/zxy/CICE/input \
  /home/super/zxy/cice-dirs/cases/gx1_5day_evp_remap_20261126_202448/candidate1
```

脚本创建三个 gx1 五天 case，均使用 2008 年输入、x64、同一张卡和新实验目录下的编译缓存。第三个路径只读，用于将 0.9.2 同步基线与已采纳的 0.6.2 结果逐变量核对；省略它时报告将版本迁移标为待核验。

- `baseline` 使用独立 EVP 计时、therm1 有冰批量 4096、无冰四批合并。
- `async_evp` 仅在常规时间步略过 EVP 入口和出口的计时同步，保留完整物理步完成点。
- `batch8192` 沿用基线计时，有冰批量改为 8192、无冰两批合并。两个方案中，无冰大组容量均为 16384。

第 30 步采集 trace，第 31–60 步统计整步墙钟和整卡利用率。三组顺序运行，编译分账包含缓存复用的影响。基线在第 61 步将 therm1 和辐射的实际输入各保存一次，该开销进入基线全程执行时间。五天运行结束后单独重放两种 therm1 批量和两种辐射批量。Picard 统计另行执行。

下载实验根目录的 `comparison.json`、`therm1_replay.json`、`radiation_replay.json`，以及三个 case 各自的 `profiles/cice.runlog.*/dispatch_trace.json`。整卡显存列是采样到的设备最大用量；物理步 GPU 活动覆盖率来自第 30 步 trace。各报告的数值核对、缺测状态和样本窗口应与耗时一起阅读。

- `gx1_dispatch_diagnostics.sh` 新建并运行一个 gx1 五天 case，采样第 30 步 trace，汇总第 31–60 步耗时和 GPU 利用率。
- `summarize_dispatch_trace.py` 根据已有 profile 生成 therm1 和辐射的提交、拷贝、回读及 GPU 间隙统计。
- `compare_therm1.py` 精确比较两次或四次五天输出，记录稳定窗口性能。两次运行目录为 `baseline1`、`candidate1`，四次运行另含 `candidate2`、`baseline2`，通过 `--repeat` 选择四次比较。

服务器创建与运行命令见 [3090 运行文档](../../../docs/3090_RUN.md)。

历史性能候选及专用运行入口保存在本地 Git 分支 `codex/experimental-jax-dispatch-20261126`，提交 `e3f1376`。
