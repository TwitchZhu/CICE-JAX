# CICE-JAX 服务器直接运行：以 gx3_5day 为例

执行顺序：准备源码和输入数据 → 创建 Python 环境 → 检查 GPU → 创建 case → 运行 → 查看结果 → 可选 Fortran 对比。

本页介绍在可以直接运行程序的 NVIDIA GPU 节点上执行五天试验。近思 SIF 作业模板见 [submit_jinsi.sh](../configuration/scripts/machines/submit_jinsi.sh)，配置组合见 [配置说明](../configuration/README.md)，gx1 九十天及其他长时试验命令见项目根目录 `测试文档.md`。JAX 使用一个 Python 进程运行完整网格。近思宿主机为 glibc 2.17，JAX 0.9.2 的 Linux CUDA 12 插件 wheel 要求 glibc 2.27 或更高版本，因此使用 Ubuntu 22.04 SIF 提供用户态库。[JAX CUDA 12 插件发布文件](https://pypi.org/project/jax-cuda12-plugin/0.9.2/#files)

## 为近思重建 JAX 0.9.2 SIF

现有 `cice_jax.sif` 包含 JAX 0.6.2。切换到 0.9.2 时，用新环境重建并上传 `cice_jax092.sif`。从项目根目录，在可联网且已安装 Conda 和 Apptainer 的 Linux x86-64 构建机执行。项目根目录需放置现有的 `cice_jax_base_ubuntu22.04.sif`。选用 Ubuntu 22.04 构建 Conda 环境，使软件包与基础镜像的用户态系统一致。

```bash
conda env create -f environment.yml
conda activate cice_jax092
conda install -c conda-forge conda-pack
conda pack -n cice_jax092 -o cice_jax092_env.tar.gz
apptainer build --fakeroot --mksquashfs-args '-processors 2 -mem 512M' \
    cice_jax092.sif configuration/scripts/machines/cice_jax092.def
apptainer test --cleanenv cice_jax092.sif
sha256sum cice_jax092.sif > cice_jax092.sif.sha256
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

首次安装时执行，要求服务器已有可用的 Conda 和 NVIDIA 驱动，且安装时能访问 Conda/PyPI 或相应镜像：

```bash
conda env create -f ../../CICE-JAX/environment.yml
conda activate cice_jax092
python -m pip check
```

升级从新建 `cice_jax092` 开始，原 `cice_jax` 可继续用于 0.6.2 基线。新环境使用 Python 3.11、NumPy、SciPy、netCDF4 和 JAX/jaxlib 0.9.2。JAX 的 `cuda12` extra 由 pip 安装 CUDA 12 和 cuDNN。官方文档给出的 Linux CUDA 12 基本驱动要求是 525 或更新版本，实际可用性以 GPU 检查为准。环境已创建时直接激活即可。[JAX 0.9.2 发布信息](https://pypi.org/project/jax/0.9.2/) · [JAX GPU 安装说明](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)

## 3. 确认当前节点可以使用 GPU

```bash
nvidia-smi
JAX_PLATFORMS=cuda python - <<'PY'
from importlib.metadata import version
import jax
import jax.numpy as jnp
import jaxlib

assert jax.__version__ == jaxlib.__version__ == "0.9.2"
assert version("jax-cuda12-plugin") == version("jax-cuda12-pjrt") == "0.9.2"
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

therm1 有冰格点分批试验使用 `--therm1-batch-size 4096`。它按当前冰面积重新排序格点，完整求解含冰的批次，无冰批次保留通量、雪和融池等轻量更新；超过一批时继续处理后续批次，最后恢复原格点顺序。每个格点内部的类别顺序与收敛阈值不变。`0` 为默认值，使用原全域算法；正数为每批格点数，大于等于域内格点总数时也使用原算法。此参数需要新版生成的 `run.py`。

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
