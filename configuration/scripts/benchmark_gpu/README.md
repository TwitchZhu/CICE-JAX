# GPU 诊断与结果比较

从 CICE-JAX 源码根目录调用这些工具，使用既有 JAX/jaxlib 0.6.2 环境。

- `gx1_dispatch_diagnostics.sh` 新建并运行一个 gx1 五天 case，采样第 30 步 trace，汇总第 31–60 步耗时和 GPU 利用率。
- `summarize_dispatch_trace.py` 根据已有 profile 生成 therm1 和辐射的提交、拷贝、回读及 GPU 间隙统计。
- `compare_therm1.py` 精确比较两次或四次五天输出，记录稳定窗口性能。两次运行目录为 `baseline1`、`candidate1`，四次运行另含 `candidate2`、`baseline2`，通过 `--repeat` 选择四次比较。

服务器创建与运行命令见 [3090 运行文档](../../../docs/3090_RUN.md)。

历史性能候选及专用运行入口保存在本地 Git 分支 `codex/experimental-jax-dispatch-20261126`，提交 `e3f1376`。
