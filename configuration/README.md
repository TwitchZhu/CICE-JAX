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

等价组合分别为 `-g gbox80 -s box2001` 和 `-g gbox80 -s boxslotcyl`。前者连续运行 240 步，后者运行 288 步。官方 `box2001` 的 restart 测试还包含第 5 天接续运行与最终结果比较，这部分自动测试流程待接入 JAX。

`case.json` 保存组合、来源、源码/数据相对路径、生成 namelist 和所用快照的 SHA256。`run.py` 运行时仍引用源码树，复现实验也需记录源码 Git 提交和镜像校验值。仅 `--preset gx3_5day` 附带五天专用 `compare_all.py`；其他实验不能复用其中硬编码的 120 步、2005-01-06 判据。

`qc` 配置为 2005 年开始、无闰年、5 年、每小时一步，共 43,800 步；循环使用 2005 年强迫，日频非平均 history、年频 restart。JAX 生成这些模型设置，但尚未实现官方 `qcchk` 的基线比较和质量判定。长时实验配置不等于已通过长时稳定性验证。

具体实验命令见项目根目录的 `测试文档.md`；旧五天直接运行说明见 `docs/SERVER_RUN.md`。
