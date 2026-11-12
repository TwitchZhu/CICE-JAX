# gx3 五天优化：第一轮有效结果

**先看 [最终优化报告](final/optimization_report.md)。** 本轮已经结束，下一轮应新建 case。

## 三个有效结果目录

- **final/**：最终有效结果。原名 `gx3_5day_opt_measured`；保存总报告、正式输出、GPU 采样、逐步计时以及全部实验汇总。
- **baseline/**：正式优化前对照。原名 `gx3_5day_opt_control`；与 final 使用相同缓存条件和物理配置，运行原始写入实现。该目录是历史结果，不作为当前代码的运行入口。
- **diagnostics/**：详细物理阶段诊断。原名 `gx3_5day_opt_detail`；包含 120 步、4,561 次阶段调用的明细。额外同步会影响耗时，不用它代替 final 的常规性能数据。

日志和比较 JSON 中保留实验时的原始 case 名。移动后已调整配置中的相对源码、数据路径，原始配置同时存放在归档中。

## 常用文件

- [完整报告](final/optimization_report.md)
- [全部六次实验总耗时](final/timing_report/all_runs.csv)
- [常规运行的 120 步明细](final/timing_report/steps.csv)
- [各物理阶段汇总](diagnostics/timing_report/stage_summary.csv)
- [每步、每次阶段调用](diagnostics/timing_report/stages.csv)
- [数值一致性与 GPU 对照](final/optimization_comparison.json)

## archive/：中间试验与溯源材料

`round1_trials.zip` 压缩保存三个中间 case：

- `gx3_5day_opt_baseline`：首次冷启动基线。
- `gx3_5day_opt_final`：中间候选，包含后来撤回的 EVP 展开 16 次试验。名称中的 final 不代表最终采用。
- `gx3_5day_opt_verified`：最终代码首次生成缓存的验证运行。

压缩包还保存四份一次性实验脚本、三个正式 case 移动前的配置/入口，以及一份原始 EVP 输入快照。压缩包条目以项目根目录为基准，保留原目录布局。它用于溯源；重放需在独立副本中恢复相应布局和代码版本。

EVP 微基准的小型 JSON 另存于 archive，便于直接查看。其展开参数试验未进入最终代码。

## .jax_cache/ 与清理校验

`.jax_cache/` 是本轮约 14 MiB 的 JAX 持久编译缓存，保留用于节省后续本地编译时间；它不属于实验结果，也不代表可在近思复用的可执行文件。

[cleanup_manifest.json](cleanup_manifest.json) 记录归档内容和文件哈希。归档的 58 个文件以及移动后的 25 个关键结果文件均已校验。多余快照和已归档工作目录已移除，释放约 810 MiB。

final 保留当前运行入口，但直接重跑会覆盖其 history/restart。后续优化使用新建 case，保留本轮对照结果。
