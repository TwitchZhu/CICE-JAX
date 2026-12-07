# CICE-JAX 配置组合

配置沿用 CICE 的 `configuration/scripts` 分层：

```text
scripts/
  ice_in                      CICE 6.6.3 基础 namelist
  version.txt                 快照版本
  options/set_nml.gx3          网格、初值与数据路径
  options/set_nml.gx1
  options/set_nml.gbox80       80×80 理想化矩形网格
  options/set_nml.box2001      理想化动力实验
  options/set_nml.boxslotcyl   开槽圆柱旋转输运实验
  options/set_nml.run5day      模拟时长与输出频率
  options/set_nml.run90day
  options/set_nml.run1year
  options/set_nml.yi2008       模型起始年与强迫起始年
  options/set_nml.qc           五年 QC 模型配置
  options/set_nml.diag1
  options/set_nml.diag24
  tests/experiments.json       实验名称到网格/选项组合的映射
  tests/compare_case.py        两个 case 的 NetCDF 状态比较
  tests/restart_test.py        JAX box2001 重启连续性流程
  tests/compare_qc.py          两个 case 的官方 CICE QC 比较
  machines/submit_jinsi.sh     近思 Slurm + SIF 作业模板
  run_case.py                 通用单 GPU 运行模板
cases/gx3_5day/                旧五天对照脚本及历史参考快照
```

`scripts/ice_in` 与 `options/set_nml.*` 对应相邻 CICE 仓库的原始配置，`version.txt` 沿用旧五天快照记录的 CICE 6.6.3 版本。创建 case 不需要再访问 Fortran 仓库。`cases/gx3_5day/reference` 保留作历史来源，新的创建入口统一读取 `scripts/`。现有 case 不会自动更新。

从项目根目录创建：

```bash
python cice.setup -c cases/gx1_90day -g gx1 -s run90day,yi2008 --inputdata ../CICE/input
```

或者使用同一组合的预设（两个命令选一个）：

```bash
python cice.setup -c cases/gx1_90day --preset gx1_90day --inputdata ../CICE/input
```

依次应用：基础 `ice_in` → 网格选项 → `-s` 中从左到右的选项 → JAX 单进程完整网格布局。后出现的值覆盖前面的值。`--preset` 与 `-g/-s` 互斥；三个参数都不提供时，保留旧默认 `gx3_5day`。只提供 `-g` 时仅应用基础和网格，不自动加入五天配置。

预设包括 `gx3_5day`、`gx1_90day`、`gx3_90day`、`gx3_1year`、`gx3_qc`、`gx1_qc`、`box2001`、`boxslotcyl`。具体映射和官方测试行在 `scripts/tests/experiments.json`。`medium/long` 属于 Fortran 作业时限，在批处理脚本配置资源和时限；`qcchk` 属于 Fortran 测试机制。JAX 创建参数采用 `--preset` 或 `-g/-s`。

网格支持 gx3 100×116、gx1 320×384 和 gbox80 80×80，均单进程、单 GPU、完整网格。模型物理、年份与输出设置保留选项快照的值。若要增加实验组合，编辑 JSON；若要增加 namelist 选项，加入 `options/set_nml.<名称>`，每行一个基础 namelist 已有的字段赋值。

创建入口根据最终配置检查所需的外部初值、grid/kmt、启用时的 bathymetry，以及 `fyear_init` 对应的 JRA55 文件是否存在；路径搜索与当前模型读取器的六种文件名组合一致。检查范围为文件存在性，NetCDF 内容和时间覆盖需在运行前确认。gx3/gx1 的输入根目录必须包含 `CICE_data/`。

两个 box 实验使用内部网格、初值和理想化强迫，创建时可省略 `--inputdata`：

```bash
python cice.setup -c cases/box2001 --preset box2001
python cice.setup -c cases/boxslotcyl --preset boxslotcyl
```

等价组合分别为 `-g gbox80 -s box2001` 和 `-g gbox80 -s boxslotcyl`。前者连续运行 240 步，后者运行 288 步。`tests/restart_test.py` 准备独立的 240 步连续运行及 120+120 步续跑用例，并复用通用比较脚本检查最终核心重启；实现尚待执行验证。

`case.json` 保存组合、来源、源码/数据相对路径、生成 namelist 和所用快照的 SHA256。`run.py` 运行时仍引用源码树，复现实验也需记录源码 Git 提交和镜像校验值。仅 `--preset gx3_5day` 附带五天专用 `compare_all.py`；其他实验不能复用其中硬编码的 120 步、2005-01-06 判据。

启用 `tr_fsd`、`wave_spec` 且 `wave_spec_type='random'` 的 case 需要显式随机种子。新版入口支持：

```bash
python cases/CASE_NAME/run.py --wave-seed 1234
sbatch configuration/scripts/machines/submit_jinsi.sh cases/CASE_NAME --wave-seed 1234
```

种子写入运行日志；该参数不会自动开启随机波浪。现有 case 保存的 `run.py` 不会随模板自动更新，使用前应核对其参数支持。当前重启文件不保存随机 key，同一种子重启不能保证连续随机轨迹。这个入口尚待运行验证。

历史文件的空间边界由 `icefields_nml` 中的 `f_bounds=.true.` 控制，网格输出流 `histfreq='g'` 总是写边界。输出包含 T/U/N/E 的八个 `*_bounds` 变量、四个顶点及坐标 `bounds` 属性。现有 case 的 namelist 和历史结果不会自动改变。

`qc` 配置为 2005 年开始、无闰年、5 年、每小时一步，共 43,800 步；循环使用 2005 年强迫，日频非平均 history、年频 restart。`tests/compare_qc.py` 校验两个 case 的每日输出，并调用指定 CICE 源码的官方 QC 脚本与查表文件。实现尚待执行验证；长时实验配置不等于已通过长时稳定性验证。

## 比较与重启验证

以下命令在项目根目录执行，需要 NumPy、netCDF4；比较过程不导入 JAX。
输入只区分 case A/B，可以比较 JAX–Fortran、Fortran–Fortran 或 JAX–JAX。
把两端的 `history/`、`restart/` 放到独立 case 目录；可附带 `ice_in` 和日志。
创建 JAX case 仍使用 `cice.setup`，无需新增比较 JSON 或结果收集步骤。

```bash
python configuration/scripts/tests/compare_case.py cases/case_a cases/case_b --check-config
python configuration/scripts/tests/compare_case.py cases/case_a cases/case_b \
  --kind restart --latest --atol 0 --rtol 0 --output cases/comparisons/final_state
python configuration/scripts/tests/restart_test.py prepare --output cases/box2001_restart
python configuration/scripts/tests/compare_qc.py cases/qc_a cases/qc_b --cice-root ../CICE
```

普通比较默认写 `cases/comparisons/case_a_vs_case_b/report.md`，QC 默认目录加 `_qc`。
每次比较只生成一个 `report.md`；已有输出目录会报错，重复比较请用 `--output` 指定新目录。
报告包含覆盖范围、完整性问题和主要字段的最大绝对差、RMSE、相对 L2。
默认核查全部含 `ni/nj` 的数值字段，简报只展示主要状态字段；`--variables hi aice` 可限定字段。
历史文件按 CF 日期、日历、平均区间配对；重复时间/流会报错。核心 restart 按日期属性配对并核对 `istep1`。
`--latest` 仅支持 restart，比较两端各自最后时刻。仅支持 NetCDF 结果，旧二进制需由模型读取后输出 NetCDF。
核心 restart 一端缺少 `ice_in` 日历设置时只匹配日期和步数，并注明日历未验证；两端声明了不同日历则不可比。
所有统计使用共同有效格点；缺字段、mask 不同、非有限值、维度或单位不一致均单独报告。
`--log-a` / `--log-b` 可指定运行日志检查成功结束标记；不自动选择可能属于旧运行的日志。
`--check-config` 是逐行 namelist 文本核查，配置差异需要结合实验目的解释。

默认不设容差，只报告差异。显式 `--atol` / `--rtol` 使用 `abs(B-A) <= atol + rtol*abs(A)`，
未指定的另一项为 0。退出码：0=完成统计或在容差内；1=超过容差/QC 失败；2=输入不完整或执行错误。
数值 PASS 只针对已比较的有效样本，不表示 NetCDF 字节一致，也不替代计划步数、物理合理性和配置一致性审核。

重启准备会创建 `continuous/`、`first_half/`、`resumed/` 和 `README.md`，后者包含本地与近思提交指令。
先完成 first_half，再执行 `restart_test.py stage cases/box2001_restart`；此步骤校验第 120 步的日期，
复制 checkpoint 和存在的历史累积文件。标准整日边界已清空累积量时，必须能确认该日 history 的平均区间已结束。
完成连续和续跑作业后，执行 `restart_test.py compare cases/box2001_restart`，默认以零容差比较第 240 步最终核心状态。
脚本不会运行模型或自动提交作业，也不处理随机波浪 PRNG 状态续存。

QC 要求至少 1825 个连续日频 `iceh_inst.*.nc` 文件，每文件一个时刻、`hi` 单位 m，
两端实际日期、日历、坐标、面积和缺测位置须一致。调用官方完整 main（两阶段与南北半球 skill 检验），
仅停用绘图；临时日志在结束后清理，报告记录脚本及两张表的 SHA256。
沿用官方算法的 float32 和低冰厚筛选；“差异域为空”不等于全部变量 BFB。
官方实现会在主机内存中载入整段时间序列，gx1 五年比较需预留数 GB 以上内存。

新增回归文件：`test_compare_case.py`、`test_restart_workflow.py`、`test_qc_compare.py`。
2026-11-16 本轮仅实现和静态核查，尚未执行回归测试、真实结果比较或模型实验。

具体实验命令见项目根目录的 `测试文档.md`；旧五天直接运行说明见 `docs/SERVER_RUN.md`。
