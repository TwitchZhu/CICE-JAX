# CICE-JAX 集合一致性检验设计

**目标。** 用 Intel Fortran CICE 集合内部的全场 RMSE 作为基线，衡量单 GPU、FP64 的 JAX 0.9.2 与集合的差异。分别报告海冰密集度、等效冰厚、等效雪厚及两个冰速分量在四个起报日期和 90 天内各输出时效的结果。

## 参考实现与积分

脚本入口、依赖和 Fortran 内部差异的本地计算命令见 [ECT 脚本说明](../configuration/scripts/tests/ECT/README.md)。

2005 年四季的星逸 Intel 与近思 A800 对照已完成。分半球 RMSE、参照 WRF-JAX 图 5 的 MAE 分布，以及北半球冰速差异的格点定位见[本批结果报告](../cases/ECT/ect2005_01_A800_comparison/report.md)。

| 项目 | ECT 试验设定 |
|---|---|
| Fortran 编译器 | 星逸，Intel Fortran（`ifort`），24 个 MPI 进程 |
| JAX 环境 | 近思，JAX / jaxlib 0.9.2，FP64，单张 NVIDIA A800 80 GB |
| 网格 | 全球 gx1，320 × 384，B 网格，5 个冰厚类别 |
| 起报时刻 | 2005 年 1 月 1 日、4 月 1 日、7 月 1 日、10 月 1 日，均为 00:00 UTC |
| 大气强迫 | 2005 年 JRA55，按模拟日期读取 |
| 初值扰动 | 两极有冰格点的类别冰体积 `vicen`（m），按格点和类别随机向上或向下扰动 1 ULP |
| 集合成员 | 每次起报含 10 个扰动 Fortran 成员和 1 个未扰动 JAX 成员，四季共 44 次全球积分 |
| 时间步长与积分长度 | 1 小时（3,600 秒），每次积分 90 天，共 2,160 步 |
| 采样时效 | 第 0 步核对初值；积分后取第 1、6 小时和第 1、5、30、60、90 天的瞬时场 |
| 评价变量（restart） | 海冰密集度 `Σ aicen`、等效冰厚 `Σ vicen`、等效雪厚 `Σ vsnon`、冰速分量 `uvel` 和 `vvel`。Σ 表示对五个冰厚类别求和。 |
| 比较指标 | 主指标 RMSE，辅以 MAE。每例分别平均 45 对 Fortran–Fortran 和 10 对 JAX–Fortran 的误差 |
| 汇总口径 | 4 个起报日期 × 2 个半球 = 8 个评估算例，每例权重 1/8，两极各占 50% |

## 物理扰动与五个输出量

每个 Fortran 成员在同一份全球 gx1 初值上同时扰动北极和南极的有效有冰格点。随机方向按格点和冰厚类别独立抽取。每个成员完成一次全球积分，南北半球的 RMSE 分别取自该次积分的输出。未扰动 JAX 使用同一季节的全球基础初值。

**扰动冰厚。** 直接修改 restart 中各冰厚类别对格点等效冰厚的贡献 `vicen`（m）。对有效海洋格点中有冰且体积为正的类别，在原始存储精度下随机向上或向下取一个相邻可表示值（1 ULP）。类别面积 `aicen` 固定，故类别内平均冰厚 `vicen/aicen` 随之微调，格点初始冰缘保持一致。只选两个方向都保持正值且处于原厚度类别内的点，各成员共用这一掩码。记录实际扰动点数、初始冰量变化、种子及文件哈希；在模型读入后核对扰动落点。通过固定主种子、日期和成员编号生成随机流，原始初值只读。

| 评价量 | restart 字段 | 每个格点的取值 | 网格与单位 |
|---|---|---|---|
| 海冰密集度 | `aicen` | 五个类别的冰面积占比之和 | T，0–1 |
| 等效冰厚 | `vicen` | 五个类别的单位格点面积冰体积之和 | T，m |
| 等效雪厚 | `vsnon` | 五个类别的单位格点面积雪体积之和 | T，m |
| 冰速 x 分量 | `uvel` | 直接取网格 x 方向速度 | U，m/s |
| 冰速 y 分量 | `vvel` | 直接取网格 y 方向速度 | U，m/s |

按模拟日期、日历和时效配对两份 FP64 瞬时场。每份场先按上表取得格点值，再在相同的有效海洋格点上计算误差。开水区计入统计，各格点等权。[ECT 字段读取与类别求和](../configuration/scripts/tests/ECT/fortran_internal_rmse.py)

## 全场 RMSE 与四季汇总

主报告采用**两极等权的八算例均值**。四个起报日期各提供两个评估算例，每例使用同日期、同半球的 Fortran 集合内部差异作参照。北半球取纬度 ≥ 0 的有效海洋格点，南半球取纬度 < 0 的有效海洋格点。密集度、冰厚、雪厚用 T 网格纬度 `TLAT`，两个冰速分量用 U 网格纬度 `ULAT`。同一日期的两极共享全球积分。把八例的 `D_F`、`D_J` 各按 1/8 加权，再用两类均值计算增幅。另存逐半球结果与全网格统计（CSV 的 `region=global`）用于诊断。

在每个范围内，设 `F₁ … F₁₀` 为十个 Fortran 成员的场，`J` 为同一时刻的一份 JAX 场，`N` 为该范围的有效格点数。每一对场先得到一个标量 `r(A,B) = √[Σₖ (Aₖ − Bₖ)² / N]`，再对配对结果取算术平均。全球 RMSE 直接由全球格点计算。

| 报告量 | 配对 | 计算 |
|---|---|---|
| Fortran 集合内部差异 `D_F` | 10 个成员两两比较，每对取一次，共 45 对 | `D_F = (Σᵢ<ⱼ r(Fᵢ,Fⱼ)) / 45` |
| JAX 对集合的差异 `D_J` | 同一份 JAX 分别与 10 个成员比较，共 10 对 | `D_J = (Σᵢ r(J,Fᵢ)) / 10` |

保留每季两项均值及其物理单位。按空间范围、变量和时效分别对四季的 `D_F`、`D_J` 等权取算术平均，得到 `mean_F`、`mean_J`，再计算相对增幅 `100 × (mean_J − mean_F) / mean_F`。增幅为正表示 JAX 对集合的平均差异较大。参考均值为零时报告两项绝对值，并将相对增幅记为未定义。缺步、掩码冲突及非有限值单列为数据质量异常。

## 执行计划与文件交接

以下是本轮约定的归档文件名。初始场路径相对于 `CICE_data/`，运行与比较产物路径相对于本轮独立的结果目录，`<日期>` 取 `20050101`、`20050401`、`20050701`、`20051001`，`<成员>` 取 `m01` 至 `m10`。模型原生日志保留原名。

| 顺序 | 执行内容 | 生成、传递与收集的文件 |
|---|---|---|
| 1. 准备基础场并生成扰动场 | 每季保留一份只读基础场，复制为 10 个可直接读入的完整 Intel 初值，只更新合格类别的冰体积 `vicen`。固定随机算法、种子和遍历顺序，按南北半球分别核对改变的类别元素数和改变量。 | **Intel 接收** `ic/gx1/ect_2005/<日期>/<成员>/iced_perturbed.nc`，共 40 份。**近思接收** `ic/gx1/<原始文件名>`，共 4 份核心初值。归档 `ic/gx1/ect_2005/perturbations.csv`，逐成员记录源文件和产物 SHA-256、随机算法与种子、两半球改变数及冰量变化。 |
| 2. Intel 跑参考集合 | 每季 10 次，每次读本成员的扰动初值，沿用相同的 Intel 可执行文件、MPI 分解和强迫，各积分 90 天。初始化后在类别场上核对读入的扰动，再保存五项瞬时状态。 | **从 Intel 收集** `runs/intel/<日期>/<成员>/fields.nc`、`ice_in`、`cice.runlog.*`。公共文件 `runs/intel/build.txt` 记录 Fortran 源码版本、编译选项、可执行文件 SHA-256、MPI 版本、进程与线程数。 |
| 3. 近思跑 JAX | 每季 1 次，直接读同季的未扰动基础场，一个单 GPU 作业依次完成四段 90 天积分。 | **从近思收集**每季的 `fields.nc`、`initial_check.json`、`ice_in`、`case.json` 和 `cice.runlog.*`。四季共用一份环境记录、一份容器摘要、一个作业号和一对 Slurm 日志，具体包内路径见下文。 |
| 4. 汇集并比较 | 比较端直接读取星逸 320 份原生快照和近思 4 份 `fields.nc`，核对时间轴、单位、网格与有效值。对每个季节、变量、时效和区域分别计算 45 对 Intel 内部、10 对 JAX–Intel 的 RMSE 和 MAE。 | **本批输出目录** `cases/ECT/ect2005_01_A800_comparison/`。逐对 `pairwise.csv`、逐季 `seasonal.csv` 和四季 `four_season.csv` 均含两半球与全球。`report.md` 汇总结果及图表。 |

### 第一步需要的基础初值

| 起报日期 | `CICE_data/ic/gx1/` 中的原始文件名 | 来源或准备工作 |
|---|---|---|
| 2005-01-01 | `iced_gx1_v6.2005-01-01.nc` | 本地 gx1 月初场 |
| 2005-04-01 | `iced_gx1_v6.2005-04-01.nc` | 本地 gx1 月初场 |
| 2005-07-01 | `iced_gx1_v6.2005-07-01.nc` | 本地 gx1 月初场 |
| 2005-10-01 | `iced_gx1_v6.2005-10-01.nc` | 本地 gx1 月初场 |

四份初值均位于 `CICE_data/ic/gx1/`，NetCDF 文件头中的日期与起报日期一致，均包含 `aicen`、`vicen`、`vsnon`、`uvel`、`vvel`。本地已确认大气强迫文件 `CICE_data/forcing/gx1/JRA55/8XDAILY/JRA55_gx1_03hr_forcing_2005.nc`。

ECT 建例选用 `gx1` 与 `run90day`；历史 `gx1_90day` 预设含年份覆盖项 `yi2008`。为每季显式设置 `year_init=2005`、`fyear_init=2005`、`month_init=1/4/7/10`（按季取一个值）、`day_init=1` 和对应的 `ice_ic`。在两端日志中核对起报日期与首个强迫时次。[历史预设](../configuration/scripts/tests/experiments.json)

### 本地生成与 FTP 上传

在本地项目根目录，使用安装 NumPy 和 netCDF4 的 Python 3.11 或更新环境执行。参数指向包含 `ic/` 和 `grid/` 的 `CICE_data` 目录。

```powershell
python configuration/scripts/tests/ECT/generate_ect_initial_conditions.py "F:/data/CICE_test_data/CICE_data"
```

生成目录为 `CICE_data/ic/gx1/ect_2005/`。四个日期目录各含 `m01` 至 `m10`，例如 `20050101/m01/iced_perturbed.nc`。40 份 NetCDF 共约 6.92 GB。脚本使用固定主种子 `2005`，以日期和成员编号区分随机流，在临时目录写入、读回核对 `vicen` 并生成 `perturbations.csv`，全部完成后发布目录。目标目录已存在时脚本提示路径并退出。

用 FTP 将整个 `ect_2005/` 上传到 Intel 服务器的 `CICE_data/ic/gx1/` 下，保留目录结构。清单中 `file` 相对于 `ect_2005/`，`sha256` 可用于上传后核对。近思 JAX 使用 `ic/gx1/` 中四份原始月初场；若服务器已有同名文件，可按清单中 `source_sha256` 核对复用。

### 星逸 Intel 命令

本地已生成四季各 10 份扰动场，NetCDF 总计 6,920,725,440 字节。独立读回校验覆盖全部 40 份文件：SHA-256 与清单一致，每个改动的 `vicen` 元素与原值相差 1 ULP，文件头和其他字段逐字节一致。

上次从星逸的 Fortran 源码目录 `$HOME/HDD_POOL/zxy/CICE` 建例，进入同级 `cice-dirs/cases/<case>/` 编译、提交，模型在 `cice.settings` 指定的 `ICE_RUNDIR` 中运行。历史 Intel 日志记录了 `/HOME/iocas_mmu/iocas_mmuxy_7/HDD_POOL/zxy/CICE/input/CICE_data`。本轮新建 40 个普通 case，以 `cice.run` 提交 24×1 的 gx1 积分。[上次 gx1 操作记录](../测试文档.md) · [Intel 日志](../cases/xingyi_intel_smoke_gx1_24x1_run90day_yi2008.gx1_90day_2008/cice.runlog.261120-222639)

FTP 上传两项：将完整的 `ect_2005/` 放到星逸 `CICE/input/CICE_data/ic/gx1/` 下，将 [xingyi_ect_2005.sh](../configuration/scripts/tests/ECT/xingyi_ect_2005.sh) 放到星逸 **Fortran** 源码根目录，与 `cice.setup` 同级。登录节点使用 Bash 和 Python 3.6+ 标准库，沿用服务器已有的 `xingyi_intel` 机器配置。

```bash
cd "$HOME/HDD_POOL/zxy/CICE"
tag=ect2005_01
bash xingyi_ect_2005.sh prepare "$tag" && bash xingyi_ect_2005.sh submit "$tag"
yhq
```

`prepare` 核对上传的 40 份 SHA-256，建立成员 case，编译一次并为其余 39 个成员复用同一可执行文件。`submit` 从各自的 case 目录执行 `yhbatch -p debug -t 00:30:00 ./cice.run`，作业回执保存在各 case 的 `ect_submission`。队列处理中断后用同一个标签重试 `submit`，脚本跳过已有回执的成员；若提示 `.submitting`，先核对该成员的 `yhq` 记录和 `ect_submission.tmp`。独立重复试验使用新标签。

```bash
# After the jobs finish, including from a new login shell
cd "$HOME/HDD_POOL/zxy/CICE"
bash xingyi_ect_2005.sh check ect2005_01
cat ../cice-dirs/cases/ect2005_01/members.tsv
```

`members.tsv` 依次列出起报日期、成员编号、case 目录和实际运行目录。按每行回收 case 中的 `ice_in`，以及运行目录中的 `cice.runlog.*`、`history/iceh_ic.<起报日期>-00000.nc` 和七份 `restart/iced.<模拟日期>-<当日秒数>.nc`。同时保留该批的 `members.tsv`、`executable.sha256`、首个 case 的编译日志、`cice.settings`、`env.xingyi_intel` 与 `Macros.xingyi_intel`。初始 history 以 FP64 保存五个目标量及类别量，供核对模型读入状态。七份核心 restart 来自同一次连续积分：起报后第 1、6 小时及第 1、5 天各写一次，此后取第 30、60、90 天的输出。每批共收集 **40 份初始化快照和 280 份核心 restart**。`check` 核对成功日志与八个目标文件；下一阶段按文件内时间、单位和精度整理为下述 `fields.nc`。

### 近思 JAX 命令

在近思已有的 `/public/home/qinbo/zxy/CICE-JAX` 源码和 `cice_jax092.sif` 环境中，按仓库相对路径上传 [jinsi_ect_2005.sh](../configuration/scripts/tests/ECT/jinsi_ect_2005.sh) 与 [jinsi_ect_fields.py](../configuration/scripts/tests/ECT/jinsi_ect_fields.py)。四份未扰动月初场位于同级 `../CICE/input/CICE_data/ic/gx1/`。`prepare` 在登录节点用 SIF 建例，核对容器校验文件和星逸扰动清单记录的四份基础场 SHA-256。

```bash
cd /public/home/qinbo/zxy/CICE-JAX
ect=configuration/scripts/tests/ECT/jinsi_ect_2005.sh
tag=ect2005_01
bash "$ect" prepare "$tag" && bash "$ect" submit "$tag"
squeue -j "$(cat "cases/$tag/submission/job_id")"
```

`submit` 一次申请一张 GPU，默认时限 12 小时。若 GPU 分区公布 A800 类型，脚本按该类型申请；仅公布通用 GPU 资源时沿用站点模板的 `gpu:1`。计算节点继承 Slurm 的 `CUDA_VISIBLE_DEVICES`，确认实际唯一设备为 A800、JAX/jaxlib 均为 0.9.2、FP64 已开启后，依次启动四个模型进程。四季均完成且作业退出后，执行：

```bash
cd /public/home/qinbo/zxy/CICE-JAX
bash configuration/scripts/tests/ECT/jinsi_ect_2005.sh check ect2005_01
bash configuration/scripts/tests/ECT/jinsi_ect_2005.sh pack ect2005_01
```

FTP 下载 `cases/ect2005_01/ect2005_01_jax_results.tar.gz`。包内每季的 `<日期>/unperturbed/fields.nc` 保存 8 个时刻、5 个 FP64 瞬时场及固定 T/U 海洋掩码和纬度。第 0 步取初始化 history，其余七步取核心 restart。类别面积、冰体积、雪体积分别沿五个类别求和。每季的 `initial_check.json` 单独报告有效 T 海洋格点上五类 `vicen` 的比较元素数、不相等数和最大绝对差（m）。`check` 显示四季的读入差异并复核文件校验值。回传包另含各季的 `ice_in`、`case.json`、模型日志，以及该作业共用的环境记录、SIF 摘要、作业号和两份 Slurm 日志。

### 比较端的最小数据集

**星逸 FTP 回传。** 将新版 `xingyi_ect_2005.sh` 上传至星逸 Fortran 源码根目录。已有试验完成后执行：

```bash
cd "$HOME/HDD_POOL/zxy/CICE"
bash xingyi_ect_2005.sh pack ect2005_01
```

FTP 下载 `$HOME/HDD_POOL/zxy/cice-dirs/cases/ect2005_01/ect2005_01_intel_results.tar.gz` 即可。包内按 `日期/成员/` 存放 320 份目标 NetCDF、40 份 `ice_in` 和 40 份成功日志。批次公共文件共 6 份：`members.tsv`、`executable.sha256` 和 `build/` 下首个成员的配置、Intel 环境、编译选项与编译日志。总计 406 份文件。

- **44 份 `fields.nc`**。例如，首季 Intel 成员 01 为 `runs/intel/20050101/m01/fields.nc`，首季 JAX 为 `runs/jax/20050101/unperturbed/fields.nc`。这是采样后整理的文件，每份包含初始化后（相对第 0 步）及第 1、6、24、120、720、1440、2160 步，共 8 个时刻、5 个原生网格瞬时场，记录模拟时间、相对步号和变量单位。两端事先配置这些时刻的 FP64 采样，可从对应的核心 restart 提取。第 0 步用于读入核查，第 1 至 2160 步的七个时效用于积分差异评价。
- **一份公共网格 `inputs/grid_gx1.nc`**。保存 T、U 网格纬度 `TLAT`、`ULAT` 和各自固定的有效海洋掩码，由同一份 gx1 网格生成，供所有成员和区域复用。
- **一份运行索引 `runs/manifest.csv`**。每次积分一行，记录实现、日期、成员、实际读取初值的 SHA-256、强迫资料标识、运行和采样的完成状态、`fields.nc` 路径与 SHA-256。保留两端配置与原生日志，形成从每个 RMSE 回溯到成员初值、环境和输出的记录。
