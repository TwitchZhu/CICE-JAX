# CICE-JAX 服务器直接运行：以 gx3_5day 为例

执行顺序：准备源码和输入数据 → 创建 Python 环境 → 检查 GPU → 创建 case → 运行 → 查看结果 → 可选 Fortran 对比。

本页介绍在可以直接运行程序的 NVIDIA GPU 节点上执行五天试验。近思 SIF 作业模板见 [submit_jinsi.sh](../configuration/scripts/machines/submit_jinsi.sh)，配置组合见 [配置说明](../configuration/README.md)，gx1 九十天及其他长时试验命令见项目根目录 `测试文档.md`。JAX 使用一个 Python 进程运行完整网格。近思宿主机使用 glibc 2.17，Ubuntu 22.04 SIF 提供模型运行所需的用户态库。

## 近思 A800：从上传 SIF 到运行 gx1_90day

**上传。** 本例将源码放在 `/public/home/qinbo/zxy/CICE-JAX`，与现有数据所在的 `CICE` 目录同级。通过 FTP 按原层级上传本次工作树的 `cice.setup`、`cice_setup.py`、`configuration/`、`cicecore/`、`icepack/`。将 3090 打包生成的 `cice_jax092.sif` 和 `cice_jax092.sif.sha256` 上传到该源码根目录。SIF 提供 Python/JAX 环境；计算节点从绑定目录加载本次修改的模型代码。新 case 从更新后的 `configuration/scripts/run_case.py` 生成入口。

**提交。** 在近思登录节点执行下列命令。脚本校验 SIF，使用 Slurm 分配的一张 GPU 新建 2008 年 gx1 九十天 case（2160 个一小时时间步）。它从源码的同级目录 `../CICE/input` 读取输入，在本例中该目录为 `/public/home/qinbo/zxy/CICE/input`。therm1 使用默认的 10%/20% 分批，第 31–60 步采稳定窗口，第 65 步采 trace 和批次计数。

```bash
cd /public/home/qinbo/zxy/CICE-JAX
sbatch configuration/scripts/machines/submit_jinsi_gx1_90day.sh
```

**按作业号找 case 和命令。** 将下面的作业号替换为 `sbatch` 返回的数字。case 创建后，`run_commands.txt` 记录实际展开的建例和运行命令、工作目录及容器环境变量；同目录的 `submit_jinsi_gx1_90day.sh` 保存 Slurm 实际执行的脚本副本，`cice_jax092.sif.sha256` 记录本次镜像。实际卡型与驱动见 `profiles/.../environment.json`。

```bash
job=12345
case_dir="cases/gx1_90day_a800_${job}"
squeue -j "$job"
cat "$case_dir/run_commands.txt"
```

作业输出位于源码根目录的 `cice_gx1_90day-$job.out` 和 `.err`。结束后检查：

```bash
grep -E 'Therm1 batch configuration|CICE COMPLETED SUCCESSFULLY|Final calendar:|TIMING_TOTAL' "$case_dir"/cice.runlog.*
ls -lh "$case_dir/restart/iced.2008-03-31-00000.nc"
profile=$(dirname "$case_dir"/profiles/cice.runlog.*/therm1_batch_config.json)
cat "$profile/therm1_batch_config.json"
python3 -c 'import json,sys; s=json.load(open(sys.argv[1]))["sustained_integration"]; print(s["status"], s["mean_wall_ms"], "ms/step,", s["mean_gpu_percent"], "% GPU,", s["samples"], "samples")' "$profile/timing/window_summary.json"
```

最终步数应为 2160。回传该 case 的 `cice.runlog.*` 和 `profiles/` 即可分析性能。history 和 restart NetCDF 保存在 case 内，供后续科学对照。

## 3090 对照固定四批合并与按网格比例分批

在同一张 RTX 3090 上依次运行两个新的 gx1 五天 case。基线为 4096×4。候选有冰批容量取物理水平格点数的 10% 向上取整，纯背景组用覆盖 20% 所需的最少完整批数，按格点取整。gx1 对应 12288×2。两组均用第 31–60 步连续整步墙钟和一秒整卡采样，第 65 步采集 trace 与批次计数。五天输出精确一致且窗口有效时，顶层 `comparison.json` 的 `best_config` 给出本次配对中耗时较短的配置与复用参数。

```bash
cd /home/super/zxy/CICE-JAX
conda activate cice_jax092
CUDA_VISIBLE_DEVICES=5 bash configuration/scripts/benchmark_gpu/gx1_therm1_batch_sustained.sh \
    "/home/super/zxy/cice-dirs/cases/gx1_5day_therm1_percent_$(date +%Y%m%d_%H%M%S)" \
    /home/super/zxy/CICE/input percent-10-20
```

## 近思 A800 上运行按比例分批的 therm1

在近思源码根目录上传当前的 `cice.setup`、`cice_setup.py`、`environment.yml`、`configuration/`、`cicecore/`、`icepack/`，以及运行镜像 `cice_jax092.sif` 和校验文件 `cice_jax092.sif.sha256`。镜像提供运行环境，作业从绑定的源码目录运行。已确认数据目录为 `/public/home/qinbo/zxy/CICE/input/CICE_data`，含 `forcing`、`grid`、`ic`。在登录节点的源码根目录执行以下命令。

```bash
sha256sum -c cice_jax092.sif.sha256
job=$(sbatch --parsable configuration/scripts/machines/submit_jinsi_therm1_matrix.sh \
    /public/home/qinbo/zxy/CICE/input/CICE_data)
job=${job%%;*}
squeue -j "$job"
# Once the job has started:
tail -f "cice_therm1-$job.out"
```

脚本在一张 A800 上运行一个 gx1 五天 case，有冰批 10%，纯无冰组目标 20%。脚本继承 Slurm 的 `CUDA_VISIBLE_DEVICES` 并检查 A800 与 FP64 JIT；混合 GPU 队列可追加站点配置的 A800 资源约束。

```bash
report="cases/gx1_5day_therm1_a800_${job}/result.json"
python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["selected_config"], indent=2))' "$report"
```

`result.json` 给出选定容量、稳定窗口和第 65 步 therm1 的提交及设备跨度。该近思作业只采集所选规则的一次运行。

## 为近思重建 JAX 0.9.2 SIF

在 3090 服务器上打包已完成对照的 `cice_jax092` 环境。进入源码根目录，将基础镜像 `cice_jax_base_ubuntu22.04.sif` 放在此目录。构建机使用 Apptainer 及其 fakeroot 构建支持，临时目录使用 `TMPDIR`（默认 `/tmp`）。以下命令在 base 中准备打包工具，随后用现有 Python 3.11.15、JAX/jaxlib 0.9.2 CUDA 12.9 环境构建。脚本先核对 Conda 构建标识，再运行镜像 CPU FP64 JIT、NetCDF 及 SHA-256 校验。

```bash
conda activate cice_jax092
apptainer version
conda run -n base conda-pack --version || conda install -y -n base -c conda-forge conda-pack
bash configuration/scripts/machines/build_jinsi_sif.sh
```

环境已创建时直接激活。将新镜像和校验文件传到近思对应项目根目录。在 Slurm 已分配 GPU 的计算节点上保留调度器给出的卡号，运行 FP64 JIT 冒烟检查。镜像提供 CUDA 用户态库，计算节点通过 `--nv` 提供宿主 NVIDIA 驱动。确认 GPU 检查通过后再使用新镜像跑 case。

```bash
sha256sum -c cice_jax092.sif.sha256
nvidia-smi
apptainer exec --nv --cleanenv \
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation required}" \
    --env JAX_PLATFORMS=cuda cice_jax092.sif \
    python -c 'import jax, jaxlib, jax.numpy as jnp; assert jax.__version__ == jaxlib.__version__ == "0.9.2"; jax.config.update("jax_enable_x64", True); x = jnp.arange(8, dtype=jnp.float64); y = jax.jit(lambda z: z * z)(x); assert y.device in jax.devices("cuda") and y.dtype == jnp.float64 and float(y[-1]) == 49.0; print(jax.__version__, jax.devices(), y.dtype)'
```

新镜像的 GPU 实测和整步验证待在近思执行。比较源码改动时，两组使用同版镜像。长期复用编译缓存时，在项目根目录运行下面的命令，然后提交作业。容器通过 `APPTAINERENV_` 将缓存路径传给 JAX，项目目录对计算节点和容器均可见。

```bash
mkdir -p .jax_cache_a800_092
export APPTAINERENV_JAX_COMPILATION_CACHE_DIR="$PWD/.jax_cache_a800_092"
```

对已经创建好的新 case，在源码根目录显式选择 0.9.2 镜像提交。将 `cases/CASE_NAME` 换为该 case 的实际路径：

```bash
sbatch --export=ALL,CICE_JAX_SIF=./cice_jax092.sif \
  configuration/scripts/machines/submit_jinsi.sh cases/CASE_NAME
```

## 近思：一次 sbatch 创建并运行 gx3_90day

下面这一节在近思登录节点提交，申请到资源后，在同一个作业内用 SIF 创建 case 并运行。后续章节介绍五天试验的直接运行方式。

上传当前工作树中的 `cice.setup`、`cice_setup.py`，以及完整的 `configuration/`、`cicecore/`、`icepack/` 目录。使用当前文件，避免只上传旧 Git 提交而漏掉尚未提交的源码修改。将新镜像 `cice_jax092.sif` 和校验文件放在源码根目录。原 `cice_jax.sif` 可并存，作业模板省略 `CICE_JAX_SIF` 时使用该文件。

目录布局与本例所需输入如下，保持文件名和相对层级：

```text
工作目录/
  CICE-JAX/
    cice_jax092.sif
    cice.setup
    cice_setup.py
    configuration/
    cicecore/
    icepack/
  CICE/input/CICE_data/
    ic/gx3/iced_gx3_v5.nc
    grid/gx3/grid_gx3.bin
    grid/gx3/kmt_gx3.bin
    forcing/gx3/JRA55/8XDAILY/JRA55_gx3_03hr_forcing_2008.nc
```

也可以直接上传整个 `CICE_data/`。上述四个文件足够用于当前未额外修改的 `gx3_90day` 预设：bathymetry 未启用，海洋强迫为 `default`，波浪强迫关闭。此预设组合为 gx3 → run90day → yi2008，初始场仍用 `iced_gx3_v5.nc`，模型日期和强迫起始年为 2008；不使用初始文件中的时间。网格 100×116，步长 3600 秒，共 2160 步，从 2008-01-01 运行至 2008-03-31 00:00（闰年）。2005 年强迫不能替代这里的 2008 年文件。

在近思的 **CICE-JAX 源码根目录**执行一次：

```bash
sbatch --export=ALL,CICE_JAX_SIF=./cice_jax092.sif --job-name=cice_gx3_90day \
  configuration/scripts/machines/submit_jinsi.sh \
  cases/gx3_90day \
  --preset gx3_90day \
  --inputdata ../CICE/input
```

脚本申请 gpu 分区、单节点、单进程、1 张 GPU（`--gres=gpu:1`，不指定型号）、8 核、120G 内存；现有默认时限为 10 天。可按已确认的运行耗时和队列限制用 `sbatch --time=...` 覆盖时限；90 个模拟日不等于 90 天实际运行时间。此次仅静态检查，尚未实测近思九十天耗时。

`--preset` 表示在作业内新建 case；创建失败立即退出，不继续运行。同名 case 已存在时会报错，不自动覆盖或跳过创建。创建参数放在运行参数之前，需要传入 `run.py` 参数时用 `--` 分隔，例如在上述命令末尾追加 `-- --detailed-timing`（会增加同步开销，正常吞吐运行无需启用）。源码、case 和数据放在此共同上级目录下，脚本会将该目录绑定进容器；若使用指向此目录之外的符号链接，需要另加绑定。

已有 case 只运行时省略创建参数，沿用原来的方式：

```bash
sbatch --export=ALL,CICE_JAX_SIF=./cice_jax092.sif --job-name=cice_gx3_90day \
  configuration/scripts/machines/submit_jinsi.sh cases/gx3_90day
```

这会按现有 `ice_in` 重新运行，不会自动从中断处续跑，且会覆盖同名 history/restart 输出。

查看作业与模型日志：

```bash
squeue -u "$USER"
# 作业开始并生成模型日志后执行：
tail -f "$(ls -t cases/gx3_90day/cice.runlog.* | head -n 1)"
```

Slurm 输出位于提交目录的 `cice_gx3_90day-<作业号>.out/.err`，创建失败也看这两个文件。模型结果位于 `cases/gx3_90day/history/` 和 `restart/`。正常结束应有 `CICE COMPLETED SUCCESSFULLY`，最终核心 restart 为 `restart/iced.2008-03-31-00000.nc`，其中步数应为 2160。配置每 30 个模拟日写 restart、按月平均 history；五天试验的专用 `compare_all.py` 不适用于本例。

## 1. 准备目录和数据

将包含本次修改的 CICE-JAX 源码上传或克隆到服务器，采用下面的目录布局：

```text
工作目录/
  CICE-JAX/
    cice.setup
    cice_setup.py
    environment.yml
    configuration/
    cicecore/
    icepack/
    docs/
  CICE/
    input/
      CICE_data/
        ic/gx3/iced_gx3_v5.nc
        grid/gx3/
        forcing/gx3/
  cice-dirs/
    cases/                         后续统一在这里执行命令
      gx3_5day_jax/                 创建命令将生成此目录
```

输入使用与此前 GNU/Intel 五天试验相同的数据，包含完整的 gx3 网格、初始场和 2005 年 JRA55 forcing。创建命令检查初始场、grid/kmt 文件、forcing 目录及所选强迫起始年的文件是否存在，不下载数据，也不打开 NetCDF 校验其内容。

`CICE/` 在这个流程中只提供输入数据，不要求安装其编译环境。数据也可以存放在其他位置，创建 case 时修改 `--inputdata` 即可。该参数指向 **包含 `CICE_data/` 的目录**，例如 `CICE/input/`，不是 `CICE_data/` 本身。

从上述“工作目录”进入一次：

```bash
mkdir -p cice-dirs/cases
cd cice-dirs/cases
```

**下面所有命令都在 `cice-dirs/cases/` 执行，无需进入源码目录或 case 目录。** 已有这个目录时直接进入即可。

## 2. 创建并激活 GPU 环境

CICE-JAX 和 WRF-JAX 共用 `cice_jax092`。仓库的 `environment.yml` 采用 WRF-JAX v1.1.28 的 Linux x86-64 GPU 包版本和构建号。两个模型均从这个环境启动。[上游 GPU 配方](https://github.com/Tongji-AOS/WRF-JAX/blob/1.1.28/environment-gpu.yml)

首次安装时直接执行创建命令。替换旧的同名环境时，在使用它的作业结束后，先执行 `conda activate base` 和 `conda env remove -n cice_jax092 -y`。

```bash
conda env create -f ../../CICE-JAX/environment.yml
conda activate cice_jax092
export CUDA_VISIBLE_DEVICES=5
export JAX_PLATFORMS=cuda
conda list jaxlib
```

## 3. 确认当前节点可以使用 GPU

共享环境使用 Python 3.11.15，`jaxlib` 的 GPU 构建号为 `cuda129_py311h6689f8c_200`。

```bash
nvidia-smi
JAX_PLATFORMS=cuda python - <<'PY'
import jax
import jax.numpy as jnp
import jaxlib

assert jax.__version__ == jaxlib.__version__ == "0.9.2"
jax.config.update("jax_enable_x64", True)
x = jnp.arange(8, dtype=jnp.float64)
y = jax.jit(lambda values: values * values)(x)
assert y.device in jax.devices("cuda") and y.dtype == jnp.float64
assert float(y[-1]) == 49.0
print("JAX", jax.__version__, jax.devices(), y.dtype)
PY
```

通过时会打印 JAX 0.9.2、CUDA GPU 和 `float64`。生成的 `run.py` 同样要求 CUDA。

本例使用默认的第一张可见 GPU。如果节点有多张卡，可以在确认可用卡号后设置 `CUDA_VISIBLE_DEVICES`；已有 GPU 可见性限制时沿用现有设置。本版本没有实现跨多张 GPU 的网格分解。

## 4. 创建 gx3 五天 case

```bash
python ../../CICE-JAX/cice.setup \
  --case gx3_5day_jax \
  --preset gx3_5day \
  --inputdata ../../CICE/input
```

等价入口是 `python ../../CICE-JAX/cice_setup.py`，参数相同。`--case` 和 `--inputdata` 都相对于执行命令的目录解析，也接受用户提供的绝对路径；生成的文件内部保存相对路径。

本例选择 `gx3_5day`。配置从随仓库分发的 `configuration/scripts/` 中 CICE 6.6.3 namelist 快照按“基础 → gx3 → diag1 → run5day”生成，对应 `quick_suite` 的 `smoke gx3 8x2 diag1,run5day` 项，再改为 JAX 的单进程完整网格布局。不读取个人 `~/.cice_set`。它不是执行完整的官方 test suite，也不创建 Fortran 案例。

主要设置：100×116 网格，5 个厚度类别、7 个冰层、1 个雪层；`dt=3600` 秒，2005-01-01 至 2005-01-06，共 120 步；保留 mushy、dEdd、EVP、remap 和 ridging 配置。`8x2` 是 Fortran 对照的并行布局，不是 JAX 的启动进程数。

生成内容：

```text
gx3_5day_jax/
  ice_in                 模型配置，数据路径相对于这个 case
  case.json              源码/数据相对路径、预设来源和初始配置校验值
  run.py                 运行入口，复制自仓库的运行模板
  compare_all.py         本五天试验的 GNU/Intel/JAX 比较脚本
  history/               history 输出
  restart/               restart 输出
```

case 可以建在源码树之外。`case.json` 中的 `source` 指向此次创建命令所在的 CICE-JAX 源码；运行时直接使用这份源码，不另外复制模型实现。若整体迁移目录，请保留相对布局；单独移动 case 后需调整 `case.json` 的 `source` 和 `ice_in` 的输入路径。`case.json` 的 `inputdata` 是创建记录，模型实际读取的是 `ice_in`。

已有同名 case 时，**创建命令**停止，避免覆盖配置；需要新试验时换一个 `--case` 名称。已有 case 重新运行则直接执行下一步。现在支持 `-g gx3/gx1` 和 `-s run90day,yi2008` 等选项组合，以及九十天、一年、五年 QC 配置预设；详见配置说明。`--preset` 与 `-g/-s` 互斥，仍不支持 `-m/-e/-p` 或 `--suite/--test`。长时配置尚需实际运行验证。

## 5. 直接运行

```bash
python gx3_5day_jax/run.py
```

程序会自动进入 case 目录读写文件。第一次运行需要 JIT 编译，首步明显慢于稳定时间步。终端首先显示日志路径；详细进度写入 `gx3_5day_jax/cice.runlog.<时间戳>`，完成时终端显示 `Completed gx3_5day_jax`。

日志末尾搜索 `TIMING_TOTAL completed=` 可查看分开计算的 `compile_seconds`（JAX 追踪、降低和后端编译/缓存装载）、`run_seconds`（时间循环扣除编译、保存及 profiler 启停）、`output_seconds`（全部 history/restart 保存，已扣除编译）。`initialization_seconds` 等剩余分项与这三项相加等于 `wall_seconds`。`TIMING_OUTPUT` 进一步区分 history 和 restart 保存。监控不可用时明确输出 `unavailable`，不再用首步耗时代替编译；具体口径见 [gx3 五天案例说明](../cases/gx3_5day/README.md)。

默认关闭 GPU profiler，仍记录阶段计时；第 1–7 步记录细分物理计时。需要与本地优化过程一致的第 5–10 步 GPU 采样时，改为运行：

```bash
python gx3_5day_jax/run.py --profile
```

这两个命令是两种运行方式，通常只选其中一个。启用采样会增加开销，并在 `profiles/cice.runlog.<时间戳>/` 保存记录。

新版入口支持逐步物理阶段计时，适合在独立诊断 case 上运行：

```bash
python gx3_5day_jax/run.py --detailed-timing
python configuration/scripts/summarize_timing.py gx3_5day_jax/cice.runlog.<时间戳>
```

导出的 `steps.csv`、`stages.csv`、`stage_summary.csv` 分别提供逐步、逐阶段调用和阶段汇总的编译、执行、输出耗时。编译列包含 JAX 缓存加载；嵌套阶段包含在父阶段中。详细模式会在全部时间步增加同步，因此正式吞吐比较仍使用默认模式。

Timer 主表分列显示 `run`（原累计时间扣除编译）、`compile`（追踪、lowering、后端编译/缓存加载）、`total`（原累计时间），单位均为秒；启用 `timer_stats` 时节点统计也使用 `run`。`TIMER_SCOPE` 保留原字段和覆盖范围。编译监控不完整时 `run` 和 `compile` 显示 `N/A`，保留已测得的 `total`。

与 Fortran 对比时使用 `run`，并匹配时间步数与计时范围：多数物理 Timer 默认只覆盖前 1–7 步，需要 `--detailed-timing` 才能取得全程累计；`Total`、`TimeLoop`、`ReadWrite` 等仍保留其范围内的初始化/I/O，纯执行与保存分项另见 `TIMING_TOTAL`。`Timer 19: evp` 在默认模式下覆盖全部 EVP 调用，包含融合的准备、子循环及回写，比 Fortran 同名计时更宽。编译扣除并不消除这些范围差异或计时同步开销。历史日志保持原样，新的主表格式在下次运行时生效。

近思可将 `--detailed-timing` 作为 case 路径之后的参数传给 `submit_jinsi.sh`。前后对照应使用相同的 A800 资源、SIF、输入、输出文件系统和编译缓存条件；本地五天检查用于验证数值和筛选改动，集群加速比需在近思实测。该选项需要由新版 `cice.setup` 创建的入口。

therm1 默认将物理水平格点数的 10% 向上取整作为有冰批容量，纯无冰组使用覆盖 20% 所需的最少完整批数。它按步首各类别的冰面积重新排列格点，含冰批走柱求解，无冰批保留通量、雪和融池等更新，最后恢复原格点顺序。`--therm1-batch-size 4096 --therm1-background-group-size 4` 可复现固定基线；批容量设为 0 使用全域求解。

在近思的 **CICE-JAX 源码根目录**执行以下命令，分别创建两个相同配置的五天 case，再复用现有 SIF 提交对照，源代码从绑定目录读取：

```bash
python cice.setup --case cases/gx3_5day_therm1_base --preset gx3_5day --inputdata ../CICE/input
python cice.setup --case cases/gx3_5day_therm1_packed --preset gx3_5day --inputdata ../CICE/input
sbatch configuration/scripts/machines/submit_jinsi.sh cases/gx3_5day_therm1_base
sbatch configuration/scripts/machines/submit_jinsi.sh cases/gx3_5day_therm1_packed --therm1-batch-size 4096
```

阶段诊断可以追加 `--detailed-timing`。比较预热后的完整循环、therm1 分项和全部输出变量；单独记录首次编译与缓存加载。A800 的最佳批次大小及加速比需要实测，本地结果尚不能确定集群默认参数。

Delta-Eddington radiation 的有冰类别分批使用 `--radiation-batch-size 16384`，默认 `0` 使用原全域算法。正数指定每批的“格点—类别”组合数；含冰批次保留完整光学计算及极夜下的雪、融池更新，无冰批次使用原有无冰输出，最后恢复类别顺序。超过一批会继续处理，尾批填充不会回写。此选项仅作用于 `dEdd` 系列分支，并沿用现有 radiation CUDA command buffer 兼容设置。

评估 radiation 的新增收益时，两组均启用同样的 therm1 参数。在 **CICE-JAX 源码根目录**创建新的五天 case 后提交：

```bash
python cice.setup --case cases/gx3_5day_rad_base --preset gx3_5day --inputdata ../CICE/input
python cice.setup --case cases/gx3_5day_rad_packed --preset gx3_5day --inputdata ../CICE/input
sbatch configuration/scripts/machines/submit_jinsi.sh cases/gx3_5day_rad_base --therm1-batch-size 4096
sbatch configuration/scripts/machines/submit_jinsi.sh cases/gx3_5day_rad_packed --therm1-batch-size 4096 --radiation-batch-size 16384
```

两个批次参数都由新版 `cice.setup` 生成的 `run.py` 接收。A800 上仍需使用相同资源和输入做数值、预热完整循环及阶段对照；批大小保持显式设置。

therm2 的类别转移批次检查使用 `--therm2-rebin-guard`，默认关闭。每个 rebin 扫描位置先对整批列判断是否需要转移；全部无需转移时跳过该位置的重分配，有转移时保留原来的逐列掩码、正向/反向顺序及物理计算。新冰生成和 cleanup 的其余工作保持原有流程。此选项需要新版创建的 `run.py`，并作用于整列批量 JIT 路径。

在近思对照时，两组使用相同的 `--therm1-batch-size 4096 --radiation-batch-size 16384`，候选组额外传入 `--therm2-rebin-guard`；可放在 `submit_jinsi.sh` 的 case 路径之后。该检查在单 GPU 的命名 `vmap` 轴上进行归约，不涉及 MPI 通信。近思收益需实测。

入口保留当前经过五天试验的优化设置：x64、Picard 分块收敛、therm2/ridge 批量 JIT 等。短波计算继续沿用源码中局部关闭 CUDA command buffer 的兼容设置。只有遇到 command buffer 兼容问题时，再尝试全局关闭选项：

```bash
python gx3_5day_jax/run.py --disable-cuda-command-buffer
```

**重新运行会覆盖同名 history/restart 输出，日志以时间戳区分。** 如需同时保留两组输出，创建另一个 case；无需为继续运行逐项删除旧日志或目录。

## 6. 查看进度和最终输出

运行过程中可在另一个终端激活环境并进入同一个 `cice-dirs/cases/`，查看最新日志：

```bash
tail -f "$(ls -t gx3_5day_jax/cice.runlog.* | head -n 1)"
```

也可以单独查看 GPU：

```bash
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 1
```

运行结束后检查：

```bash
tail -n 20 "$(ls -t gx3_5day_jax/cice.runlog.* | head -n 1)"
ls -lh gx3_5day_jax/restart/iced.2005-01-06-00000.nc
ls -lh gx3_5day_jax/history/
```

日志应有 `CICE COMPLETED SUCCESSFULLY` 和 `Final calendar: istep1=121, npt=120`。结束日志中的 121 是循环结束后的计数；最终 restart 内的 `istep1` 应为 120，日期为 2005-01-06 00:00。

五天配置沿用月平均 history，并写初始场；不能期待五个每日 history 文件。最终 `restart/iceh_rm.*` 保存的是 history 累积恢复信息，不是五天的每日历史场。

## 7. 可选：与已有 GNU/Intel 结果比较

先将同一个五天试验的 GNU/Intel 结果放到如下目录。这里只收集结果，不需要重新编译 Fortran：

```text
gx3_5day_jax/
  gnu/
    logs/cice.runlog.<时间戳>
    restart/iced.2005-01-06-00000.nc
    history/*.nc
  intel/
    logs/cice.runlog.<时间戳>
    restart/iced.2005-01-06-00000.nc
    history/*.nc
```

三端均完成后执行：

```bash
python gx3_5day_jax/compare_all.py
```

报告写入本 case 的 `comparison_logs/<时间戳>/`，包含 GNU–Intel、GNU–JAX、Intel–JAX。脚本检查最新日志的完成标志、restart 的 120 步和最终日期，然后报告变量误差、掩膜差异及非有限值；不设置所谓官方浮点误差阈值。`compare_all.py` 当前针对这个五天预设，修改模拟时间后不能原样用于其他试验。

已有 Fortran 结果尚未收集时，可先完成 JAX 运行，之后再比较；创建和运行 JAX case 不依赖 `gnu/`、`intel/` 目录。
