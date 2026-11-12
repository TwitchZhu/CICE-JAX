# 逐步物理阶段诊断

原 case：`gx3_5day_opt_detail`。这是最终代码使用 `--detailed-timing` 完成的五天诊断，120 步、4,561 次阶段调用。

- [每个时间步](timing_report/steps.csv)
- [每次阶段调用](timing_report/stages.csv)
- [各阶段汇总](timing_report/stage_summary.csv)

详细计时增加同步开销。常规执行性能以 [final](../final/optimization_report.md) 为准，父子阶段的时间不能重复相加。

该目录保存已核验的诊断结果。运行入口已归档；如需再次诊断，使用新版 cice.setup 新建 case，并传入 `--detailed-timing`。
