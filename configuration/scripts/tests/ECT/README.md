# CICE-JAX 集合一致性试验（ECT）

gx1 全球网格在 2005 年 1、4、7、10 月 1 日分别起报，每次积分 90 天。每季的 10 个 Intel Fortran 扰动成员提供内部差异基线，近思 JAX 0.9.2 的未扰动轨迹与这 10 个成员逐一配对。物理配置、扰动定义、集群命令和文件交接见[试验设计](../../../../docs/ECT_DESIGN.md)。

| 脚本 | 执行位置 | 输入与职责 | 主要产物 |
|---|---|---|---|
| [generate_ect_initial_conditions.py](generate_ect_initial_conditions.py) | 本地 Python | 从四份 gx1 月初场生成每季十份类别冰体积 `vicen` 扰动初值 | `ic/gx1/ect_2005/` 和扰动清单 `perturbations.csv` |
| [xingyi_ect_2005.sh](xingyi_ect_2005.sh) | 星逸 Fortran 源码根目录 | `prepare` 建例和编译，`submit` 提交，`check` 核对成员和时效，`pack` 归集结果 | Intel 回传包及其 `members.tsv` |
| [fortran_internal_rmse.py](fortran_internal_rmse.py) | 本地 Python | 读取已解包的 Intel 成员目录，对每季 45 对成员计算逐变量、逐时效 RMSE | 逐对、逐季、四季均值 CSV，固定网格及报告 |
| [jinsi_ect_2005.sh](jinsi_ect_2005.sh) | 近思 CICE-JAX 根目录 | `prepare`、`submit`、`check`、`pack`，一个 Slurm 作业使用一张 A800，顺序完成四季 JAX 积分 | 每季一份 `fields.nc` 及精简回传包 |
| [jinsi_ect_fields.py](jinsi_ect_fields.py) | 近思 SIF 内，由上项调用 | 设置当季初值与采样，核对初始化读入，从初始 history 和七个 restart 提取五项物理量 | `fields.nc`、`initial_check.json` |
| [compare_ensemble.py](compare_ensemble.py) | 本地 Python 3.11+、NumPy、netCDF4 | 按日期、时效、格点和成员配对计算 RMSE 与 MAE，复核已归档的 Intel 内部 RMSE | 逐对、逐季、四季 CSV |
| [plot_ensemble.py](plot_ensemble.py) | 本地 Python、NumPy、Matplotlib | 读取汇总表绘制两半球的四季 RMSE 倍率和逐季 MAE 分布 | `rmse_ratio.png`、`seasonal_mae.png` |
| [plot_case_summary.py](plot_case_summary.py) | 本地 Python、NumPy、Matplotlib | 汇总八个等权日期与半球组合，绘制 RMSE 曲线及 RMSE、MAE 箱线图 | `eight_case_mean.csv`、`eight_case_rmse_curves.png`、`eight_case_rmse_boxes.png`、`eight_case_mae_boxes.png` |

### 完整 ECT 比较与绘图

在项目根目录执行。四个路径依次为星逸原始输出、近思解包后的四季目录、已有 Intel 基线、新结果目录。绘图可在单独的 Matplotlib 环境执行，所有图中文字使用英文，`--font` 可选。

```bash
python configuration/scripts/tests/ECT/compare_ensemble.py \
  cases/ECT/ect2005_01 cases/ECT/ect2005_A800/ect2005_01 \
  cases/ECT/ect2005_01_fortran_internal cases/ECT/ect2005_01_A800_comparison
python configuration/scripts/tests/ECT/plot_ensemble.py \
  cases/ECT/ect2005_01_A800_comparison
python configuration/scripts/tests/ECT/plot_case_summary.py \
  cases/ECT/ect2005_01_A800_comparison
```

`pairwise.csv` 同行保存单对的 RMSE 和 MAE。`seasonal.csv` 保存各日期、各区域的两个成员对均值。`eight_case_mean.csv` 是主表，汇总八个日期与半球组合，每例权重为 1/8。曲线和箱线图展示七个积分时效。初始化单列在 CSV 的第 0 步。`four_season.csv` 是按区域分别汇总的诊断表，其中 `global` 表示在全网格上直接计算的误差。[本轮结果报告](../../../../cases/ECT/ect2005_01_A800_comparison/report.md)

### 计算 Fortran 内部差异

在项目根目录使用安装 NumPy 和 netCDF4 的 Python 3.11+ 环境。输入目录应包含 `members.tsv` 和 `<YYYYMMDD>/m01` 至 `m10`；输出参数指定一个新的目录。以下为本轮 WSL 命令。

```bash
python configuration/scripts/tests/ECT/fortran_internal_rmse.py \
  cases/ECT/ect2005_01 cases/ECT/ect2005_01_fortran_internal \
  --kmt /mnt/f/data/CICE_test_data/CICE_data/grid/gx1/kmt_gx1.bin
```

相对第 0 步取初始化 history，第 1、6、24、120、720、1440、2160 步取核心 restart。程序核对成员初值路径、成功日志、文件内模拟时间、FP64 精度、固定网格和有效值。海冰密集度 `aice`、等效冰厚 `hi`、等效雪厚 `hs` 分别沿五个厚度类别求和，冰速 `uvel`、`vvel` 保持原生 U 网格分量。初始化和积分输出均使用这一变量定义。

各区域采用固定海洋格点、包含开水、格点等权。T 海洋掩码取自初始 history；`--kmt` 可与官方 gx1 网格独立核对。按 CICE 的 B 网格定义，U 点要求本点、东、北和东北四个 T 点均为海洋。gx1 东西周期，最北一行为陆地。使用各自网格的纬度划分北半球（≥ 0）和南半球（< 0）。全球 RMSE 直接在全球有效点上计算。

| 输出 | 内容 |
|---|---|
| `pairwise_rmse.csv` | 日期、有效时间、步号、变量、单位、区域、有效点数、两个成员编号和 RMSE；21,600 行 |
| `seasonal_rmse.csv` | 各季每个时效、变量和区域的 45 对 RMSE 算术平均 `D_F`；480 行 |
| `four_season_rmse.csv` | 同一时效、变量和区域的四季等权均值 `mean_F`；120 行 |
| `grid_gx1.nc` | 对照用固定 T/U 掩码及有效点纬度 |
| `report.md` | 第 90 天五个变量的半球与全球基线，附完整数据索引 |

星逸继续使用独立的 `xingyi_ect_2005.sh`，按原流程上传至 Fortran 源码根目录。已经进入近思队列的作业继续使用提交时部署的脚本与辅助文件；新批次按本目录相对路径上传两个近思脚本。
