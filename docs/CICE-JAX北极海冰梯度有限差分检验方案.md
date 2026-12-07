# CICE-JAX 北极海冰梯度的有限差分检验

本实验检验北极平均等效冰厚对六个初始海冰场的敏感度。对每个扰动方向，用**反向模式自动微分（AD）**计算方向导数，再用**有限差分（FD）**从前向模拟中独立估算同一方向导数。

## 1. 目标函数与积分窗口

从 **2005 年 1 月 1 日 00:00 UTC** 的 gx1 全球初态出发，使用同期强迫和完整海冰物理配置，每步 1 小时，连续积分 100 步。取 **1 月 5 日 04:00 UTC** 的瞬时状态。

目标函数 $J$ 是**第 100 步北极圈内按海洋格点面积加权的平均等效冰厚**，单位为米。先求各格点的等效冰厚 $h_i^{(100)}$，再取区域平均：

$$
h_i^{(100)}=\sum_{n=1}^{5}\mathrm{vicen}^{(100)}_{i,n},
\qquad J=\frac{\sum_{i\in R} A_i h_i^{(100)}}{\sum_{i\in R} A_i}.
$$

$R$ 包含 T 网格中心纬度 **TLAT ≥ 66.56°N** 的有效海洋格点，$A_i$ 是格点面积。$\mathrm{vicen}_{i,n}$ 是第 $n$ 个厚度类别的冰体积除以整个格点面积。按上式求得的 $J$ 等于区域海冰总体积除以区域海洋总面积，分母包含开阔水面。所有试验共用同一区域。

## 2. 每次扰动一个初始场

六个场分别检验。每个方向覆盖该变量在全球 gx1 网格上的全部有效位置。**5 个厚度类别**描述同一格点里的薄冰和厚冰，**7 个垂直层**描述每类冰从表面到底部的热状态。

**正向单边差分**用于三个非负变量。每个方向覆盖水平网格和 5 个厚度类别。


| 初始控制场                   | 三档扰动幅度$h$       |
| ---------------------------- | --------------------- |
| 类别面积分数$\mathrm{aicen}$ | 0.001、0.0003、0.0001 |
| 类别平均冰厚$H$              | 0.01、0.003、0.001 m  |
| 类别平均雪厚$H_s$            | 0.01、0.003、0.001 m  |

类别冰厚和雪厚分别满足 $\mathrm{vicen}=\mathrm{aicen}\,H$ 和 $\mathrm{vsnon}=\mathrm{aicen}\,H_s$。改变面积分数时，从同格开水面积中分配新增面积，保持 $H$、$H_s$ 固定并更新冰量和雪量。改变冰厚或雪厚时，固定面积分数。冰厚扰动限于已有冰且留有类别上界余量的位置；雪厚扰动取有雪且雪层状态有效的位置。

**中心差分**用于两个冰速分量和冰内焓。两个冰速分量各是一个二维 U 网格场。冰内焓的每个方向同时覆盖水平网格、5 个厚度类别和 7 个垂直冰层。


| 初始控制场                                       | 三档扰动幅度$h$            |
| ------------------------------------------------ | -------------------------- |
| 冰速$\mathrm{uvel}$、$\mathrm{vvel}$（分别检验） | 0.01、0.003、0.001 m/s     |
| 冰内焓$\mathrm{qice}$                            | 10 000、3 000、1 000 J/m³ |

冰速在有效冰区 U 点上扰动。扰动冰内焓时固定初始盐度，正负两侧均须符合该层的热力学范围。

## 3. 随机方向导数检验

1. **计算基准值与梯度。** 从基准初态积分 100 步，得到目标函数值 $J_0$。在该初态对 $J$ 做一次反向传播，得到它对六个初始控制场的梯度。反传和扰动试验使用同一套初态构造规则，同步更新派生量和网格边界数据。
2. **选方向。** 每个变量独立生成 **500 个随机方向**。在有效位置抽取标准高斯随机数 $z$。中心差分取 $v=z/\mathrm{RMS}(z)$，单边差分取 $v=|z|/\mathrm{RMS}(z)$。这样 $h$ 就是扰动的均方根幅度。固定种子和有效位置，按最大档检查物理范围，同一方向复用于全部三档。
3. **比结果。** 设 $x$ 为当前检验的初始场，其他独立初值和强迫固定。每次从扰动初态重新积分 100 步，按下式计算变化率。

将梯度投影到扰动方向 $v$，得到目标函数的方向导数：

$$
D_{\mathrm{AD}}=\nabla_x J\cdot v.
$$

非负变量只向正侧扰动，复用基准值 $J_0=J(x)$：

$$
D_{\mathrm{FD}}^{+}(h)=\frac{J(x+hv)-J_0}{h}.
$$

冰速和冰内焓分别向正、负两侧扰动：

$$
D_{\mathrm{FD}}^{\mathrm{c}}(h)=\frac{J(x+hv)-J(x-hv)}{2h}.
$$

例如检验冰厚时，沿同一方向分别使用 0.01、0.003、0.001 m 三档幅度，得到三个单边差分值。每个值都与该方向的同一个 $D_{\mathrm{AD}}$ 比较。

## 4. 汇总结果

按**变量和幅度**分别汇总 500 个方向。对可分辨且非零的差分值，计算百分比相对差：

$$
r=100\%\times\frac{|D_{\mathrm{AD}}-D_{\mathrm{FD}}|}{|D_{\mathrm{FD}}|}.
$$

报告相对差的中位数、上下四分位数、均值，以及两种变化率的符号一致率。若两次积分的目标差已接近浮点分辨率，单列样本数和绝对差。保存随机种子、有效扰动位置数及异常积分数，便于复查。

三个单边差分场各需 $500\times3=1\,500$ 次扰动积分，三个中心差分场各需 $500\times3\times2=3\,000$ 次。**合计 13 500 次扰动积分、9 000 次方向与幅度比较**，另计一次基准求值与反传。

方法与配置依据见 [WRF-JAX 第 2.6 节](https://arxiv.org/html/2610.35095v1#S2.SS6)、[项目 gx1 起报设置](ECT_DESIGN.md)和 [CICE-JAX 状态变量定义](../cicecore/cicedyn/general/ice_state.py)。

## 5. 在 3090 上运行

用 FTP 把本地文件同步到服务器的 `/home/super/zxy/CICE-JAX`，保留相对目录。

- `configuration/scripts/tests/arctic_gradient/` 下的 `run_3090.sh`、`run_gradient_check.py` 和 `gx1_model.py`。
- `configuration/scripts/options/set_nml.run100hour`，用于创建 100 小时案例。
- 与本地同版本的 `cicecore/` 和 `icepack/` 源码，包含强迫更新、逐过程反传和列分批实现。

连接 3090 后执行 `tmux new-session -A -s cice_jax`。在会话内运行以下命令，示例选择 CUDA 5 号卡。

```bash
cd /home/super/zxy/CICE-JAX
conda activate cice_jax092
CUDA_VISIBLE_DEVICES=5 bash configuration/scripts/tests/arctic_gradient/run_3090.sh
```

默认案例目录为 `../cice-dirs/cases/gx1_arctic_gradient_20050101`，输入目录为 `../CICE/input`，均相对源码根目录。也可用第一、第二个参数指定案例和输入路径。首次启动创建 2005 年 gx1 案例，同版本续跑使用相同命令。

脚本检查 Python 3.11.15、JAX/jaxlib 0.9.2、单张 CUDA 卡和 FP64。案例内的 `.jax_cache/` 保存持久编译缓存。gx1 有 122 880 个物理水平格点，therm1 按网格大小计算有冰批（12 288 点）和纯无冰组（24 576 点）。辐射每批处理 16 384 个格点与厚度类别组合。梯度试验另将 therm2 和脊化每批设为 1 024 个水平格点，基准和扰动共用此设置。反传的峰值显存与耗时以 3090 运行记录为准。

控制量作用于已初始化的模型状态；静态网格、参数及初始辐射辅助场取基准值。驱动逐小时使用相同的 JRA55 输入，并根据各次模拟当时的冰面积更新气温上限。基准轨迹每 10 步将变化的状态写入案例目录的临时检查点；逆序重算时，每个物理过程单独回传，以控制显存占用。运行需要案例目录有可写磁盘空间。

梯度试验的水平输运重映射逐个处理 5 个厚度类别。反传时按需重算当前类别的场重构、东西和南北通量积分、以及通量更新。每个类别都使用完整水平网格及其全部示踪量，冰速对输运几何的梯度由各类别共同贡献。

**从旧版显存报错后重跑。** 同步新版 `cicecore/cicedyn/dynamics/ice_transport_driver.py` 和 `configuration/scripts/tests/arctic_gradient/gx1_model.py`，在源码根目录执行下列命令。新案例保存新版源码指纹，后续续跑使用同一命令。

```bash
CUDA_VISIBLE_DEVICES=5 bash configuration/scripts/tests/arctic_gradient/run_3090.sh \
  ../cice-dirs/cases/gx1_arctic_gradient_20050101_remap
```

**查看运行记录。** 案例内的 `gradient.console` 按启动顺序追加模型输出。`arctic_gradient/launches/` 为每次启动单独保存脚本副本、实际命令及环境变量（`run_commands.txt`）、当次日志（`gradient.console`）和物理 GPU 信息（`device.csv`）。`gpu.csv` 每秒采集一次整卡利用率和显存等指标，覆盖模型初始化、编译、反传和有限差分积分。显存采样值反映采样时刻的整卡占用。

**查看梯度结果。** 案例内的 `arctic_gradient/` 保存以下文件。

- `baseline.npz` 保存基准值 `J0` 和六个控制场的完整初态梯度。数组轴沿用模型顺序；冰内焓为“水平 i、水平 j、垂直冰层、厚度类别”。
- `directions.csv` 保存各次比较的正负扰动目标、AD 与 FD 方向导数、绝对差及状态。单边差分行的 `j_minus` 是基准值。`summary.csv` 按控制场和幅度汇总；相对差和符号一致率使用百分数。
- `results.sqlite` 在每次比较后提交结果。每个变量的首个方向、每 10 个方向及正常退出时刷新 CSV。再次执行同一命令，会复用已落盘的基准梯度和比较结果。数据、源码或运行环境签名发生变化时，使用新案例目录。
- `experiment.json` 记录本次试验的批大小、浮点计算环境、源码与输入指纹及各场的有效扰动位置数。

汇总中的 `resolved` 表示目标差可分辨且 AD 有限；`unresolved` 表示目标差落在两次目标值浮点间距之和的 10 倍以内；`invalid_ad` 表示 AD 含非有限值；`failed` 表示该扰动积分触发物理失败标记或目标值非有限。进度统计与数值误差分开报告。

## 6. 在近思 A800 80 GB 上运行

用 FTP 将当前版本的 `cice.setup`、`cice_setup.py`、`configuration/`、`cicecore/` 和 `icepack/` 同步到近思的 `/public/home/qinbo/zxy/CICE-JAX`。其中包括 `set_nml.run100hour`、梯度目录下的四个脚本和逐类别输运实现。复用源码根目录的 `cice_jax092.sif`、`cice_jax092.sif.sha256` 和同级的 `../CICE/input/CICE_data/` 输入数据。

本次修复涉及 EVP 零速度、零应变的范数和干融池面积的平方根。登录节点使用独立目录重新计算 gx1 基准梯度，旧 A800 案例保留作对照。

```bash
cd /public/home/qinbo/zxy/CICE-JAX
suite=cases/gx1_arctic_gradient_20050101_a800_fix1
sbatch --export=ALL,CICE_GRADIENT_SUITE="$suite" configuration/scripts/tests/arctic_gradient/submit_jinsi_a800.sh
```

脚本使用近思已有的 `gpu` 分区，申请 1 张 GPU、8 个 CPU 核、120G 主机内存，时限 10 天。计算节点校验镜像和实际分配的 A800 型号、显存，再启动 gx1 的 100 步基准反传与有限差分。重映射每批 1 个厚度类别。队列使用多种卡型时，可通过 `sbatch --gres` 指定站点公布的 A800 80 GB 资源类型。

作业号见 `sbatch` 输出。源码根目录的 `cice_arctic_grad-<作业号>.out` 和 `.err` 记录启动过程与错误。模型开始后，可在登录节点查看进度。

```bash
suite=cases/gx1_arctic_gradient_20050101_a800_fix1
tail -f "$suite/case/gradient.console"
```

`$suite/jobs/<作业号>/` 保存提交脚本、镜像校验文件和容器命令。`$suite/case/arctic_gradient/launches/` 保存各次运行的 GPU 采样。基准梯度写入 `baseline.npz` 后开始方向检验；`summary.csv` 中 6 个控制场的 3 档幅度各有 500 个已完成样本时，共完成 9 000 次比较。两份结果都在 `$suite/case/arctic_gradient/`。

达到时限后，在前一作业退出后用同一条 `sbatch` 命令续跑。脚本复用同一案例、编译缓存、已写入的基准梯度和已提交的方向比较。如果作业在基准梯度落盘前退出，下次提交会重新计算基准轨迹与反传。

## 7. gx3 网格的 10 步 NaN 对照

gx3 案例使用 100 × 116 个物理水平格点，从 `iced_gx3_v6.2005-01-01.nc` 起报，读取 gx3 上的同期 JRA55 强迫。每步 1 小时，积分 10 步，目标函数取 2005 年 1 月 1 日 10:00 UTC 的北极圈海洋平均等效冰厚。案例沿用 gx1 的三个 halo 掩膜开关、FP64、5 类冰、7 个垂直冰层和六个初始控制场。两套网格各自使用配套的初态、海陆分布、格点面积和强迫文件。therm1 按同一比例折算，有冰批 1 160 点、纯无冰组 2 320 点。

本地 WSL 调试案例位于 `cases/gx3_arctic_gradient_20050101_10step_local/case/`，使用 `run_gradient_check.py` 的 `--baseline-only` 模式。

基准前向和反传完成后，案例目录下的 `arctic_gradient/baseline_summary.json` 保存步数、目标值及每个控制场在有效掩膜内的总数、NaN 数、Inf 数、有限值数、有限非零数。某场的 NaN 数大于零表示该场在 10 步窗口已出现 NaN。全部有限时，结论限于这 10 步，梯度精度仍需另行比较有限差分。

### gx3 单步修复与复测

先修复了 EVP 中静止速度和零应变的范数导数。随后在 `step_therm1` 的平整冰融池生成过程中复现了另一处异常。新融池面积正比于水体积的平方根。零体积处即使传入零伴随量，原写法也会产生 NaN。现在干融池取零面积、零切向量，有水时沿用原平方根公式。WRF-JAX 对裁剪平方根定义了零分支导数，CLM-JAX 在干冠层计算湿润面积分数时为分数次幂提供安全输入，再选择零湿润面积。[CICE 融池实现](../icepack/columnphysics/icepack_meltpond_lvl.py) · [WRF-JAX 平方根规则](https://github.com/Tongji-AOS/WRF-JAX/blob/1.1.28/src/wrf_jax/core/wrf_math.py#L39-L54) · [CLM-JAX 冠层干湿分支](https://github.com/zhenw2023/CLM-JAX/blob/d48d617a8125b4eab5ecce3ca388ec3fb8a94ac7/src/clm_jax/physics/canopy_hydrology.py#L367-L385)

本地 RTX 3060 Ti、FP64、2005 年 1 月 1 日 00:00 至 01:00 UTC。修复前后目标值均为 1.2288226781273903 m。六个初始场的完整梯度共 603,200 个分量，全部有限；其中 81,094 个位置属于规定的扰动掩膜。每个控制场另抽取首个随机方向做三档有限差分，原定最小幅度下，雪厚和冰内焓的相对差分别为 44.12% 和 9.24%。统计范围为这一个模型时间步。[梯度统计](../cases/gx3_arctic_gradient_20050101_1step_therm1/case/arctic_gradient/baseline_summary.json) · [方向导数抽查](../cases/gx3_arctic_gradient_20050101_1step_therm1/verification.json)

沿同一雪厚方向将单边差分幅度缩至 `1e-6 m` 后，FD 为 0.0256865697601，AD 为 0.0256865685324，相对差约 0.0000048%。[雪厚步长复核](../cases/gx3_arctic_gradient_20050101_1step_therm1/snow_step_size.json)
