# OPT-015　therm1 的 GPU 提交

环境为本地 RTX 3060 Ti、WSL、JAX/jaxlib 0.6.2、x64，源码基于 `532cf10` 和运行时工作区。实验沿用 gx3 2005 年 5 天配置、therm1 批容量 4096、辐射批容量 16384 和 therm2 rebin guard。Picard 批次收敛、逐列冻结和 100 次迭代上限沿用基线。

## 固定输入回放

第 30、50 步的输入来自 `cases/archive/optimization/gx3_5day_opt010/baseline_capture`。正式基线、打包候选、背景循环候选各在独立 GPU 进程中通过 `_therm1_compiled` 执行。每个真实步先预热，再记录 40 次同步墙钟时间。额外检查第 50 步构造的无冰、密集冰及切回原输入。五个场景各有 134 个输出，逐字段比较路径、形状、dtype、原始字节 SHA256 和有限性。

每种实现的独立 trace 在同一第 50 步输入上记录三次调用，根据主机 CUDA API 的 correlation ID 归属 GPU 活动。三次得到相同计数。CUDA graph 提交次数、GPU kernel 数与流同步次数分别描述不同层级的开销。

| 实现 | kernel/调用 | CUDA graph 提交/调用 | D2D 拷贝/调用 | D2H 回读/调用 | 流同步/调用 | 第 30 / 50 步中位数（ms） |
|---|---:|---:|---:|---:|---:|---:|
| 正式基线 | 3378 | 88 | 881 | 43 | 43 | 40.11 / 41.13 |
| 前缀计数打包、共享索引写回 | 3234 | 98 | 881 | 43 | 43 | 39.18 / 44.74 |
| 五类背景更新静态展开 | 3162 | 69 | 852 | 43 | 43 | 41.36 / 43.50 |

第一种候选保存在 `packing_candidate.txt`。第二种保留稳定排序、批大小以及热力求解器，针对跳过垂向求解的背景批按原序展开五个厚度类别，让编译器合并相邻更新。正式基线和两种候选的五个场景逐字段一致。前缀打包的独立梯度测试见 `packing_test.console`。

局部首次编译/缓存载入分别为 188.54、191.06、192.87 s。测速使用不同进程，GPU 时钟及系统负载会影响跨进程比较。初始预跑 `replay_baseline/` 的参考函数包装与生产入口有差异，trace 解析也提前结束。表中采用修正后的 `baseline1` 完整记录。

## 完整模型对照

四个新 case 按 `run_b1 → run_c1 → run_c2 → run_b2` 顺序执行。两端共享本地编译缓存，使用相同物理参数和普通计时入口。主窗口为第 31–60 步，整卡采样间隔 200 ms，窗口两端各裁 1 s。详细的采样、分项时间和数值对照保存在各 case 和 `comparison.json`。

| 实现与运行次序 | 整步 ms | physics ms | GPU 平均忙碌率 | 整次编译/载入 s | 执行 s | 输出 s |
|---|---:|---:|---:|---:|---:|---:|
| 原版 B1 | 219.17 | 165.70 | 61.27% | 49.82 | 33.59 | 74.92 |
| 背景展开 C1 | 244.28 | 186.43 | 56.68% | 225.27 | 48.66 | 82.52 |
| 背景展开 C2 | 227.11 | 179.08 | 66.04% | 54.77 | 36.52 | 84.22 |
| 原版 B2 | 211.44 | 180.61 | 70.24% | 57.67 | 35.73 | 88.18 |

逐对比较，候选平均整步耗时增加 11.45% 和 7.41%。各运行均完成 120 步，三份 NetCDF 的 241 个变量精确相同，文件 SHA256 也与 OPT-014 已接受结果一致。候选作为显式参数 `--therm1-background-unroll` 供 gx1 对照，默认沿用普通类别循环。启用开关时，新建 case 的日志包含 `Therm1 background category unroll: True`。

## gx1 五天对照

使用 gx1 320×384、2008 年 forcing、3600 秒步长和 120 步。原版和候选各跑一次，记录第 31–60 步。输入年份与已有 gx1 九十天配置一致。服务器通过 FTP 更新模型源码和 `configuration/`，其中 `configuration/scripts/benchmark_gpu/gx1_therm1.sh` 和 `compare_therm1.py` 负责两次运行和输出比较。源码根目录保留创建器 `cice.setup` 和 `cice_setup.py`。

本地 3060 Ti 8 GiB 基线在第 1 步依次通过 therm1、therm2、EVP，在 `_transport_remap` 申请 2,182,142,440 字节时发生显存不足，退出码 1。申请前最近一次整卡采样为 6,411 MiB / 8,192 MiB。本地验证覆盖初始化和部分首步。详见 [本地运行日志](gx1_local/baseline1.console)。

在 3090 的 `cice_jax` tmux 会话中，从已确认的源码根目录运行。例中 5 是之前跑 gx1 的 GPU 编号，可按本次分配修改。目录名用于新的一组实验。

```bash
cd /home/super/zxy/CICE-JAX
export CUDA_VISIBLE_DEVICES=5
suite=/home/super/zxy/cice-dirs/cases/gx1_5day_therm1_01
bash configuration/scripts/benchmark_gpu/gx1_therm1.sh "$suite" /home/super/zxy/CICE/input
```

通过 FTP 取回 `$suite/comparison.json`、两份 `*.console` 以及各 case 的 `cice.runlog.*` 和 `profiles/`。数值复核用的 NetCDF 位于各 case 的 `history/`、`restart/`。

### RTX 3090 实测

原版和候选版都完成了 120 步。三份 NetCDF 的 241 个变量精确一致，三个文件的 SHA256 也分别一致。第 31–60 步均无编译、输出或 profiler 控制时间重叠。原始数据见 [3090 对照汇总](../../../gx1_5day_3090/therm1.json)。

- 平均整步耗时从 613.14 降到 597.81 ms/步，降低 2.50%。中位数从 602.60 降到 591.87 ms/步，降低 1.78%。
- physics 从 561.68 降到 553.86 ms/步，减少 7.83 ms/步。EVP 分别为 105.53 和 105.51 ms/步。forcing 减少 7.02 ms/步，其中 CPU 读入减少 6.68 ms/步。
- 整卡 GPU 平均利用率从 87.10% 升至 87.85%，增加 0.75 个百分点。中位数均为 94%，有效采样分别为 82 和 80 个。
- 整次运行的编译或缓存加载分账分别为 720.21 和 264.62 s，执行分别为 99.68 和 92.92 s，输出分别为 14.93 和 15.83 s。按脚本顺序运行时，两次共享编译缓存，整次墙钟包含不同的缓存预热开销。

当前结果覆盖一次 gx1 五天配对。第 31–60 步的 therm1 分项耗时与 CUDA graph 提交次数待测，现有汇总可量化整步和 physics 的变化。背景循环展开继续由显式参数启用。
