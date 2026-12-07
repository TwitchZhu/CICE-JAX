# CICE 6.6.3 参数化方案与 JAX 移植状态

按本文列出的过程和选项，CICE 6.6.3 有 **17 组核心物理参数化，共 41 个方案选项**。另有 **9 组动力与数值方案，共 22 个选项**，以及 **8 项可选物理过程与示踪模块**。同一行的备选公式分别计数，关闭值、连续调参、查表数据版本、输入输出设置及组合配置独立于方案计数。多个方案可以共同生效，例如热力学、短波和融池方案。

物理基线采用本项目记录的 CICE 6.6.3 和对应 Icepack 提交。选项来自 Fortran 参数手册和源码，移植状态依据当前 CICE-JAX 源码中的计算与调用分支。[项目基线](../README.md) · [CICE 参数手册](https://github.com/CICE-Consortium/CICE/blob/c734c12bfb19632cd700cb06b22c3ea62b4adeae/doc/source/user_guide/ug_case_settings.rst) · [Icepack 参数手册](https://github.com/CICE-Consortium/Icepack/blob/daa41638c6cef298583f35ee4dec5ab1bb077aea/doc/source/user_guide/ug_case_settings.rst)

**已 JAX 化**表示当前时间步或初始化包含相应实现。**部分 JAX 化**表示已有实现且存在明确的分支缺口。**gx3 五天对照**列记录参考 namelist 采用的设置，归档对照比较了第 120 步重启文件的 `aicen`、`vicen`、`vsnon`、`uvel`、`vvel` 五个字段。其他分支的对照验证状态待逐项核实。[参考 namelist](../configuration/cases/gx3_5day/reference/ice_in) · [五天对照记录](../README.md#main-state-differences)

## 核心物理参数化 · 17 组、41 个选项

| 物理过程 | CICE 方案与配置值 | 选项数 | 我们的 JAX 化状态 | gx3 五天对照 | JAX 源码 |
| --- | --- | ---: | --- | --- | --- |
| 冰雪垂向热力学 `ktherm` | `1` Bitz–Lipscomb（BL99），`2` mushy-layer | 2 | 两种均已 JAX 化 | `2` | [列热力学](../icepack/columnphysics/icepack_therm_vertical.py) |
| BL99 海冰导热 `conduct` | `MU71` Maykut–Untersteiner，`bubbly` Pringle 等 | 2 | 两种均已 JAX 化，在 BL99 中选择 | `bubbly` 已配置，mushy-layer 使用自身导热计算 | [BL99 导热](../icepack/columnphysics/icepack_therm_bl99.py) |
| 底部凝结冰冻结 `congel_freeze` | `one-step` 立即冻结，`two-step` 延迟冻结 | 2 | 两种均已 JAX 化 | `two-step` | [列热力学](../icepack/columnphysics/icepack_therm_vertical.py) |
| 海水冰点 `tfrz_option` | `constant` 常数，`linear_salt` 盐度线性，`minus1p8` 固定 −1.8 °C，`mushy` 糊状层液相线 | 4 | 四种均已 JAX 化 | `mushy` | [冰点计算](../icepack/columnphysics/icepack_therm_shared.py) |
| 冰–海盐通量 `saltflux_option` | `constant` 固定参考盐度，`prognostic` 预报盐度 | 2 | 两种均已 JAX 化 | `constant` | [热力学通量](../icepack/columnphysics/icepack_therm_vertical.py) |
| Frazil 淡水／盐通量 `cpl_frazil` | `external` 由外部处理，`fresh_ice_correction` 修正淡冰通量，`internal` 由 Icepack 输出完整通量 | 3 | 三种约定均有 JAX 分支，`external` 的实际通量由外部调用方提供 | `fresh_ice_correction`（初始化默认值） | [默认值](../cicecore/cicedyn/general/ice_init.py) · [新冰通量](../icepack/columnphysics/icepack_therm_itd.py) |
| 短波辐射 `shortwave` | `ccsm3` CCSM3，`dEdd` 三波段 Delta-Eddington，`dEdd_snicar_ad` 五波段雪光学 Delta-Eddington | 3 | 三种均已 JAX 化，五波段依赖雪光学表 | `dEdd` | [辐射入口](../cicecore/cicedyn/general/ice_step_mod.py) · [短波光学](../icepack/columnphysics/icepack_shortwave_jax.py) |
| CCSM3 反照率 `albedo_type` | `ccsm3` 随冰雪状态变化，`constant` 四个固定反照率 | 2 | 两种均已 JAX 化，在 `shortwave=ccsm3` 中选择 | `ccsm3` 已配置，辐射使用 `dEdd` | [CCSM3 短波](../icepack/columnphysics/icepack_shortwave.py) |
| 融池 | `tr_pond_lvl` 平整冰融池，`tr_pond_topo` 地形融池，`tr_pond_sealvl` 海平面融池 | 3 | 三种均已 JAX 化，初始化要求互斥选择 | 平整冰融池 | [融池调用](../icepack/columnphysics/icepack_therm_vertical.py) · [配置校验](../cicecore/cicedyn/general/ice_init.py) |
| 融池再冻结 `frzpnd` | `cesm` CESM 公式，`hlid` Stefan 冰盖厚度公式 | 2 | 两种均已 JAX 化，适用于平整冰与海平面融池分支 | `hlid` | [平整冰融池](../icepack/columnphysics/icepack_meltpond_lvl.py) · [海平面融池](../icepack/columnphysics/icepack_meltpond_sealvl.py) |
| 积雪再分配 `snwredist` | `bulk` 按平整冰与脊冰的积雪比例分配，`ITDsd` 按厚度分布，`ITDrdg` 按厚度分布与脊冰 | 3 | 三种均已 JAX 化。Fortran 手册简写为 `ITD` 的方案在 JAX 中使用 `ITDsd`，字面值 `ITD` 会在雪时间步报错 | 关闭（`none`） | [雪时间步](../cicecore/cicedyn/general/ice_step_mod.py) · [积雪再分配](../icepack/columnphysics/icepack_snow.py) · [bulk 方案](../icepack/columnphysics/icepack_therm_vertical.py) |
| 大气边界层 `atmbndy` | `constant` 固定交换系数，`mixed` 风应力采用稳定度修正且热通量采用固定系数，`similarity` 相似理论 | 3 | 三种均已 JAX 化 | `similarity` | [大气边界层](../icepack/columnphysics/icepack_atmo.py) |
| 冰底热交换 `fbot_xfer_type` | `constant` 固定换热系数，`Cdn_ocn` 随冰–海拖曳变化 | 2 | 两种均已 JAX 化，`Cdn_ocn` 要求开启 `formdrag` | `constant` | [冰底热交换](../icepack/columnphysics/icepack_therm_vertical.py) · [配置校验](../cicecore/cicedyn/general/ice_init.py) |
| 海冰强度 `kstrength` | `0` Hibler，`1` Rothrock | 2 | 两种均已 JAX 化 | `1` | [海冰强度](../icepack/columnphysics/icepack_mechred.py) |
| 冰脊参与函数 `krdg_partic` | `0` 旧参与函数，`1` 新参与函数 | 2 | 两种均已 JAX 化 | `1` | [冰脊参与函数](../icepack/columnphysics/icepack_mechred.py) |
| 冰脊厚度再分配 `krdg_redist` | `0` 旧再分配函数，`1` 新再分配函数 | 2 | 两种均已 JAX 化 | `1` | [冰脊再分配](../icepack/columnphysics/icepack_mechred.py) |
| 海床应力 `seabed_stress_method` | `LKD` 线性冰脊龙骨吃水，`probabilistic` 概率接触 | 2 | 两种均已 JAX 化，由 `seabed_stress` 启用 | 关闭 | [海床应力调用](../cicecore/cicedyn/dynamics/ice_dyn_evp.py) · [应力公式](../cicecore/cicedyn/dynamics/ice_dyn_shared.py) |

## 动力与数值方案 · 9 组、22 个选项

| 过程 | CICE 方案与配置值 | 选项数 | 我们的 JAX 化状态 | gx3 五天对照 | JAX 源码 |
| --- | --- | ---: | --- | --- | --- |
| 海冰动力 `kdyn` | `1` EVP，`2` EAP，`3` VP | 3 | EVP、EAP 已 JAX 化，VP 部分 JAX 化，见下方不动点函数行 | `1` | [动力分派](../cicecore/cicedyn/general/ice_step_mod.py) · [EAP](../cicecore/cicedyn/dynamics/ice_dyn_eap.py) · [VP](../cicecore/cicedyn/dynamics/ice_dyn_vp.py) |
| EVP 求解器 `evp_algorithm` | `standard_2d` 标准二维，`shared_mem_1d` 一维共享内存 | 2 | 两种均有 JAX 实现。C／CD 网格采用 `standard_2d`，其中 C／CD 的专用 T／U 应力处理仍待补齐 | `standard_2d`，B 网格 | [EVP](../cicecore/cicedyn/dynamics/ice_dyn_evp.py) · [一维 EVP](../cicecore/cicedyn/dynamics/ice_dyn_evp1d.py) · [C／CD 网格](../cicecore/cicedyn/dynamics/ice_dyn_evp_cgrid.py) |
| EVP 公式 `revised_evp` | `.false.` 原版 EVP 公式，`.true.` 修订 EVP 公式 | 2 | 两种均已 JAX 化 | `.false.` | [EVP 参数计算](../cicecore/cicedyn/dynamics/ice_dyn_shared.py) |
| 水平输运 `advection` | `remap` 线性重映射，`upwind` 一阶迎风 | 2 | 两种均已 JAX 化 | `remap` | [重映射](../cicecore/cicedyn/dynamics/ice_transport_remap.py) · [迎风](../cicecore/cicedyn/dynamics/ice_transport_driver.py) |
| 冰厚分布近似 `kitd` | `0` δ 函数近似，`1` 线性重映射 | 2 | 两种均有 JAX 路径，`1` 执行跨厚度类别的线性重映射 | `1` | [冰厚分布](../icepack/columnphysics/icepack_itd.py) · [类别更新](../icepack/columnphysics/icepack_therm_itd.py) |
| 冰厚类别边界 `kcatbound` | `-1` 单类别，`0` 原始，`1` 整数边界，`2` WMO，`3` 渐近 | 5 | 五种均有 JAX 版初始化实现，`-1` 对应单厚度类别 | `0`，5 类 | [类别边界](../icepack/columnphysics/icepack_itd.py) · [配置校验](../cicecore/cicedyn/general/ice_init.py) |
| 黏性上限 `capping_method` | `max` 取最大值，`sum` 求和 | 2 | 两种均已 JAX 化 | `max` | [上限设置](../cicecore/cicedyn/general/ice_init.py) · [动力黏性计算](../cicecore/cicedyn/dynamics/ice_dyn_shared.py) |
| C／CD 网格黏性插值 `visc_method` | `avg_zeta` 平均黏性系数，`avg_strength` 平均冰强度 | 2 | 两种均有 JAX 分支 | `avg_zeta` 已配置，算例使用 B 网格 | [C／CD 动力](../cicecore/cicedyn/dynamics/ice_dyn_evp_cgrid.py) |
| VP 不动点函数 `fpfunc_andacc` | `1` 第一种不动点函数，`2` 第二种不动点函数 | 2 | 部分 JAX 化，`1` 已实现，`2` 触发显式异常 | 使用 EVP | [VP 求解器](../cicecore/cicedyn/dynamics/ice_dyn_vp.py) |

## 可选物理过程与示踪模块 · 8 项

下表每行按一个模块计数。波谱类型、查表来源和示踪物种类是相应模块的子设置。

| 模块 | 启用配置 | 我们的 JAX 化状态 | gx3 五天对照 | JAX 源码 |
| --- | --- | --- | --- | --- |
| 形状拖曳 | `formdrag` | 已 JAX 化，依赖融池、平整冰示踪和内部风应力计算 | 关闭 | [拖曳系数](../icepack/columnphysics/icepack_atmo.py) · [配置校验](../cicecore/cicedyn/general/ice_init.py) |
| 海洋混合层 | `oceanmixed_ice` | 已 JAX 化，独立模式在耦合准备阶段调用 | 开启 | [时间步驱动](../cicecore/drivers/standalone/cice/CICE_RunMod.py) · [混合层计算](../icepack/columnphysics/icepack_ocean.py) |
| 雪粒变质 | `snwgrain` | 已 JAX 化，依赖 `tr_snow`，支持 `test`、`snicar`、`file` 三种老化表来源 | 关闭 | [雪时间步](../cicecore/cicedyn/general/ice_step_mod.py) · [雪物理](../icepack/columnphysics/icepack_snow.py) |
| 气溶胶示踪 | `tr_aero` | 已 JAX 化，包含列内更新与短波光学计算 | 关闭 | [气溶胶](../icepack/columnphysics/icepack_aerosol.py) · [短波光学](../icepack/columnphysics/icepack_shortwave_jax.py) |
| 水同位素示踪 | `tr_iso` | 已 JAX 化，包含冻结分馏和冰柱示踪通量 | 关闭 | [同位素](../icepack/columnphysics/icepack_isotope.py) · [列热力学](../icepack/columnphysics/icepack_therm_vertical.py) |
| 浮冰尺寸分布与波浪破碎 | `tr_fsd`、`wave_spec_type`、`wave_height_type` | 已 JAX 化，包含内部波高和 `constant`、`profile`、`random` 波谱。耦合波高在 Fortran 基线和 JAX 配置中均缺少实现 | 关闭 | [波浪破碎](../icepack/columnphysics/icepack_wavefracspec.py) · [波谱输入](../cicecore/cicedyn/general/ice_forcing.py) · [配置校验](../cicecore/cicedyn/general/ice_init.py) |
| 骨架层生物地球化学 | `skl_bgc` | 部分 JAX 化。已有骨架层计算，`skl_bgc=true` 且 `z_tracers=false` 时，therm2 在新冰／侧融示踪索引处显式停止 | 关闭 | [骨架层计算](../icepack/columnphysics/icepack_algae.py) · [therm2 入口](../cicecore/cicedyn/general/ice_step_mod.py) |
| 垂向生物地球化学 | `z_tracers` | 已实现 JAX 列物理及时间步调用，配套强迫和示踪组合的对照待逐项核实 | 关闭 | [垂向 BGC](../icepack/columnphysics/icepack_zbgc.py) · [BGC 时间步](../cicecore/cicedyn/general/ice_step_mod.py) |

基础示踪还有冰龄、一年冰面积和平整冰面积／体积，gx3 五天配置启用了这三项。上表的模块计数覆盖带独立物理过程的可选模块。常用路径的 JIT、GPU 批处理和已有验证记录见优化追踪文档。[参考 namelist](../configuration/cases/gx3_5day/reference/ice_in) · [优化与验证记录](OPTIMIZATION_LOG.md)

## 核心物理参数化公式与梯度

下文按原表的配置顺序列出各方案的主方程、实现中的关键闭合项和分段条件。多层求解、光学递推和多示踪反应使用方程或算子表示，完整系数及更新次序见每项源码。$[x]_+=\max(x,0)$，$\operatorname{clip}(x,l,u)=\min(\max(x,l),u)$，$\epsilon$ 表示相应源码中的小量保护值（通常为 `puny`）。$a_n,v_n,v_{s,n}$ 为第 $n$ 个冰厚类别的面积分数、单位网格面积冰体积和雪体积，有效类别的冰厚 $h_i=v_n/a_n$、雪厚 $h_s=v_{s,n}/a_n$。$T$ 通常以摄氏度计，长波和饱和水汽公式中的 $T_K$ 使用开尔文。

### 冰雪垂向热力学 `ktherm`

**`1` · Bitz–Lipscomb（BL99）。** 设层盐度为 $S$，熔点 $T_m=-\mu S$，其中 $\mu$ 对应 `depressT`。启用盐水包效应（`l_brine`）时，冰层体积焓和相应温度导数为

$$
q_i(T,S)=-\rho_i\!\left[c_i(T_m-T)+L_f(1-T_m/T)-c_wT_m\right],\qquad
\left.\frac{\partial q_i}{\partial T}\right|_S=\rho_i\left(c_i-\frac{L_fT_m}{T^2}\right).
$$

纯冰支路为 $q_i=\rho_i(c_iT-L_f)$，雪层为 $q_s=\rho_s(c_iT-L_f)$。盐水支路以二次方程反演温度，系数 $A=c_i$，$B=(c_w-c_i)T_m-q_i/\rho_i-L_f$，$C=L_fT_m$。代码取 $T=\min(T_m,(-B-\sqrt{[B^2-4AC]_+})/(2A))$。迭代采用的冰比热为 $c_i-L_fT_m/(T^{(m)}T^{\rm old})$。内部离散热收支为

$$
\frac{\Delta z_k(q_k^{\rm new}-q_k^{\rm old})}{\Delta t}
=F_{k-1/2}-F_{k+1/2}+I_k,\qquad
F_{k+1/2}=K_{k+1/2}\frac{T_k-T_{k+1}}{\Delta z_{k+1/2}}.
$$

$I_k$ 是层吸收短波能量通量。冰底给定海水冰点，计算表面温度时冷表面用净表面通量与顶部导热平衡，融化表面用 $T_s=0$ 并把剩余热量用于融化。内部表面通量为 $F_s=F_{\rm sw,sfc}+\varepsilon F_{\rm lw,in}-\varepsilon\sigma T_{s,K}^4+H_s(\theta_a-T_{s,K})+H_l(Q_a-Q_s)$，其中 $Q_s=q_0 e^{-T_0/T_{s,K}}/\rho_a$。

**梯度。** 冰温上限、判别式下限、有雪阈值、表面融化切换以及可选的层内短波再分配均是分段的。BL99 使用固定 100 次 `lax.scan`，收敛后保留已收敛状态。反传经过实际执行的迭代，收敛次数变化处可能产生梯度跳变。[BL99 温度求解](../icepack/columnphysics/icepack_therm_bl99.py) · [焓反演与表面收支](../icepack/columnphysics/icepack_therm_shared.py)

**`2` · Mushy-layer。** 冰层含总体盐度 $S$ 和液态体积分数 $\phi$。Assur 液相线的两组系数为 $(a_1,b_1)=(-18.48,0)$、$(a_2,b_2)=(-10.3085,62.4)$。液态盐度与逆函数为

$$
S_b(T)=
\begin{cases}
0 & T>0,\\
(T+b_1/a_1)/(T/1000+(1+b_1/1000)/a_1) & T_b<T\le0,\\
(T+b_2/a_2)/(T/1000+(1+b_2/1000)/a_2) & T\le T_b,
\end{cases}
\quad
T_f(S_b)=\frac{S_b}{a_j-(a_j/1000)S_b}-\frac{b_j}{a_j},
$$

其中 $T_b=-7.6362968855\,^\circ\mathrm C$，逆函数在 $S_b\le123.6670280$ 取 $j=1$，其余取 $j=2$。$\phi=S/\max(S_b,S,\epsilon)$，且

$$
q=(1-\phi)\rho_i(c_iT-L_f)+\phi\rho_wc_wT,\qquad
K=2.3(1-\phi)+0.5375\phi,\qquad q_b=\rho_wc_wT .
$$

焓反演在 $q>\rho_wc_wT_f(S)$ 时使用全液支路 $T=q/(\rho_wc_w)$。其余状态按 $q>q(T_b,S)$ 选择较暖的一段液相线，否则选择较冷的一段。对所选段，把 $S_b=(a_jT+b_j)/(1+(a_jT+b_j)/1000)$ 和 $\phi=S/S_b$ 代入焓式并乘去分母，得到二次式 $AT^2+BT+C=0$。代码取 $T=(-B+\sqrt{\max(B^2-4AC,\epsilon)})/(2A)$。

热方程为 $\partial_t q=\partial_z(K\partial_zT)+w\partial_z q_b+I$，其中 $w$ 按该方程的纵向速度符号约定。模型以三对角系统和 Picard 迭代更新温度，热迭代中固定液态体积分数。盐度离散更新可写为 $S_k^{\rm new}=\max(0.01,S_k+\Delta t\,D_k)$，$D_k=q_{d,k+1}(S_{b,k+1}-S_{b,k})/\Delta z_k+\dot S_{{\rm slow},k}+w_f(S_{b,k-1}-S_{b,k})/\Delta z_k$，顶、底的邻层盐度分别取融池水和海水。重力排盐使用渗透率 $\Pi=3\times10^{-8}[\phi-0.05]_+^3$，快速排盐乘以 $[Ra-Ra_c]_+/(Ra+\epsilon)$，并限制速度不超过 $0.2\Delta z_k/\Delta t$。

**梯度。** 液相线两段的斜率各自计算，分界处可能换斜率。盐度下限、$\phi$ 饱和、排盐启停、积雪厚度阈值，以及冷表面／融化表面重试都是状态分支。表面融点有雪取 $0\,^\circ\mathrm C$，裸冰取顶层盐度对应的 $T_f(S_1)$。$[\phi-0.05]_+^3$ 在开关点的一阶导数为零，$[Ra-Ra_c]_+$ 则有一阶折点。当前 Picard 主循环和分组检查采用静态上界，收敛后冻结状态。[液相线与体积焓](../icepack/columnphysics/icepack_mushy_physics.py) · [排盐与 Picard 求解](../icepack/columnphysics/icepack_therm_mushy.py) · [Icepack 热力学说明](https://github.com/CICE-Consortium/Icepack/blob/daa41638c6cef298583f35ee4dec5ab1bb077aea/doc/source/science_guide/sg_thermo.rst)

### BL99 海冰导热 `conduct`

令 $T_e=\min(-\epsilon,T)$。`MU71` 的 $K_i=\max(0.10,k_{\rm ice}+0.13S/T_e)$，`bubbly` 的 $K_i=\max(0.10,(\rho_i/917)(2.11-0.011T+0.09S/T_e))$。相邻层界面用串联热阻，例如雪–冰界面的导热系数除以有效距离为 $G_{si}=2K_sK_i/(h_{i,\rm layer}K_s+h_{s,\rm layer}K_i)$。导热下限和温度除数保护均有折点，进入下限区间时被钳制量的局部梯度为零。[BL99 导热](../icepack/columnphysics/icepack_therm_bl99.py)

### 底部凝结冰冻结 `congel_freeze`

这两个选项用于 mushy-layer。令 $E_g$ 为冰底生长的有符号能量，$\phi_0$ 为 `phi_i_mushy`，$\Delta h=E_g/q_p$。

- `one-step` 取 $q_m=q(T_{\rm bot},\phi_0)$，$q_w=q_b(T_{\rm sst})$，$q_p=q_m-q_w$，加入的单位新冰体积盐度为 $\phi_0S_{\rm sss}$。
- `two-step` 取 $q_m=q(T_{\rm bot},S_{\rm sss})$，$q_p=-\rho_i L_f(1-\phi_0)$，$q_w=q_m-q_p$，加入的单位新冰体积盐度为 $S_{\rm sss}$。

底层增加的面焓为 $\Delta h\,q_m$，相应海洋能量项增量为 $-\Delta h\,q_w$。生长／底融切换由能量通量决定，`one-step` 还要关注 $q_p$ 接近零时的条件数。[底部质量与能量收支](../icepack/columnphysics/icepack_therm_vertical.py)

### 海水冰点 `tfrz_option`

`constant` 取配置常数 $T_{\rm ocnfrz}$，`minus1p8` 取 $-1.8\,^\circ\mathrm C$，两者对海表盐度的导数为零。`linear_salt` 取 $-\mu S_{\rm sss}$，导数为 $-\mu$。`mushy` 取上文的逆 Assur 液相线，段内导数为 $a_j/(a_j-a_jS_{\rm sss}/1000)^2$，在盐度分段点切换。[冰点分派](../icepack/columnphysics/icepack_therm_shared.py) · [液相线](../icepack/columnphysics/icepack_mushy_physics.py)

### 冰–海盐通量 `saltflux_option`

垂向热力学以向海洋为正。`constant` 为 $F_s=-10^{-3}\rho_i S_{\rm ref}\Delta h_i/\Delta t$。`prognostic` 为 $F_s=-10^{-3}\rho_i(h_i^{\rm new}\bar S^{\rm new}-h_i^{\rm old}\bar S^{\rm old})/\Delta t$，其中 $\bar S$ 为等厚冰层的盐度平均。固定参考盐度支路对冰内盐度的直接导数为零，预报盐度支路保留该导数。两支都承接结冰、融化和类别清理的分段。[垂向盐收支](../icepack/columnphysics/icepack_therm_vertical.py) · [新冰与侧融](../icepack/columnphysics/icepack_therm_itd.py)

### Frazil 淡水／盐通量 `cpl_frazil`

令 $F_+=[F_{\rm frzmlt}]_+$、$V_f=-F_+\Delta t/q_{\rm new}$、$V_{\rm pure}=F_+\Delta t/(\rho_iL_f)$。BL99 的 $q_{\rm new}=-\rho_iL_f$。Mushy-layer 先用 `dSin0_frazil`（记为 $d$）给新冰赋盐度，$S_0=S_{\rm sss}-d$ 当 $S_{\rm sss}>2d$，否则 $S_0=S_{\rm sss}^2/(4d)$，再用 $T_{\rm new}=\min(T_f(S_0/\phi_{\rm init}),T_{\rm liquidus,max})$ 计算 $q_{\rm new}$。

- `external` 跳过本地 frazil 通量增量。
- `fresh_ice_correction` 在 `update_ocn_f=false` 且 `ktherm=2` 时取 $\Delta F_{\rm fresh}=-\rho_i(V_f-V_{\rm pure})/\Delta t$。同一设置下 BL99 的本地增量为零。
- `internal` 与 `fresh_ice_correction` 在 `update_ocn_f=true` 时均取 $\Delta F_{\rm fresh}=-\rho_iV_f/\Delta t$。`internal` 且 `update_ocn_f=false` 时本地增量为零。盐通量增量为 $10^{-3}S_*\Delta F_{\rm fresh}$，$S_*$ 按盐通量配置取 $S_0$ 或 $S_{\rm ref}$。

$F_{\rm frzmlt}=0$ 和 $T_{\rm liquidus,max}$ 产生硬折点。新冰盐度的线性段与二次段在 $2d$ 处值和一阶导数匹配。[Frazil 体积与通量](../icepack/columnphysics/icepack_therm_itd.py)

### 短波辐射 `shortwave`

- **`ccsm3`。** 令 $f_s$ 为雪覆盖率，$\alpha_{i,v}$ 为裸冰可见光反照率，$I_v^\downarrow$ 为直射与漫射可见光之和。穿入冰顶的通量为 $I_{\rm pen}=0.70(1-\alpha_{i,v})(1-f_s)I_v^\downarrow$。深度 $z$ 处 $I(z)=I_{\rm pen}e^{-\kappa_v z}$，层吸收为 $I(z_k)-I(z_{k+1})$。剩余可见光吸收和全部近红外吸收分配到表面。[CCSM3 辐射](../icepack/columnphysics/icepack_shortwave.py)
- **`dEdd` 与 `dEdd_snicar_ad`。** 两者均用 Delta-Eddington 两流求解。单层光学厚度、单次散射反照率和不对称因子为 $(\tau,\omega,g)$，各层设 $f=g^2$，再取 $(\tau',\omega',g')=((1-\omega f)\tau,\,(1-f)\omega/(1-\omega f),\,(g-f)/(1-f))$。$\lambda=\sqrt{3(1-\omega')(1-\omega'g')}$。直射穿透为 $\exp[-\min(10,\tau'/\mu_0)]$，入射余弦下限为 $0.01$，折射界面使用折射后的余弦及 Fresnel 反射。求得各层 $R,T$ 后，漫射层叠的典型一项为 $R_{\rm top}=R_a+T_aR_{\rm below}T_b/(1-R_bR_{\rm below})$，层吸收取界面净向下通量之差。`dEdd` 用三波段雪光学表，`dEdd_snicar_ad` 用五波段 SNICAR 雪光学表，并区分直射与漫射条目。给定相邻粒径 $r_j,r_{j+1}$，表量按 $X(r)=X_j+(X_{j+1}-X_j)(r-r_j)/(r_{j+1}-r_j)$ 插值，区间由 `searchsorted` 与边界钳制确定。[Delta-Eddington 求解与雪光学表](../icepack/columnphysics/icepack_shortwave_jax.py)

**梯度。** 夜间或无冰支路、雪／冰／融池表面选择、余弦和指数上限、透过率 $0.001$ 门槛均会切换。光学表内的线性插值对粒径有分段斜率，选取区间的整数索引没有梯度。过暗时被跳过的层贡献失去对该层输入的直接敏感性。

### CCSM3 反照率 `albedo_type`

`constant` 按温度和有雪状态选四个固定值。温暖条件为 $T_s\ge-2\epsilon$，有雪条件为 $h_s>\epsilon$。有雪时温暖取 $0.77$、寒冷取 $0.81$，裸冰时温暖取 $0.68$、寒冷取 $0.70$，可见光与近红外相同。每段内对温度和雪厚的反照率梯度为零，跨阈值可跳变。

`ccsm3` 采用 $f_h=\min(\arctan(4h_i)/\arctan(4h_{\rm ref}),1)$，$f_T=\min(T_{\rm melt}-T_s-1,0)$，其中 $h_{\rm ref}$ 对应 `ahmax`。裸冰在波段 $b$ 的反照率为 $\alpha_{i,b}=\max(\alpha_{\rm ocn},\alpha_{i,b}^{0}f_h+\alpha_{\rm ocn}(1-f_h)+0.075f_T)$。有雪时 $f_s=h_s/(h_s+h_{\rm patch})$，雪反照率为 $\alpha_{s,b}=\alpha_{s,b}^{0}+c_bf_T$，可见光 $c_b=0.10$、近红外 $c_b=0.15$。无雪时令 $f_s=0$。类别反照率为 $(1-f_s)\alpha_{i,b}+f_s\alpha_{s,b}$，无冰时回退到海洋反照率。$\min/\max$ 以及有雪、无冰的门槛形成分段。[CCSM3 反照率实现](../icepack/columnphysics/icepack_shortwave.py)

### 融池几何 `tr_pond_lvl`／`tr_pond_topo`／`tr_pond_sealvl`

三种模型分别根据平整冰面积、地形蓄水或海平面几何更新 $V_p=A_ph_p$。基本水源是 $M=(\rho_i\Delta h_{\rm melt,i}+\rho_s\Delta h_{\rm melt,s}+F_{\rm rain}\Delta t)/\rho_f$，启用 `use_smliq_pnd` 时用雪层排出的液水质量替代相应雪融与降雨输入。

- **平整冰。** 以类别面积 $a_n$ 和留存率 $r$ 得到单位网格面积增量 $\Delta V_p=rMa_n$，之后再扣除冻结和排水。设 $\gamma$ 为 `pndaspect`、$a_{\rm lvl}$ 为类别内平整冰比例。新池的类别内面积比例 $\hat a_p=\min(a_{\rm lvl},\sqrt{[V_p/(\gamma a_n)]_+})$，$h_p=\gamma\hat a_p$。已有池先用 $\hat a'_p=\operatorname{clip}(\hat a_p+\Delta V_p/(2\gamma\hat a_pa_n),0,a_{\rm lvl})$ 更新面积，再按体积恢复深度。浮力约束把深度限制为 $((\rho_w-\rho_i)h_i-\rho_sh_s)/\rho_f$。[平整冰融池](../icepack/columnphysics/icepack_meltpond_lvl.py)
- **地形融池。** 类别台阶高度为 $\alpha_n=0.6h_{i,n}$，有效蓄水面积为 $A_n^*=a_n\max(0.2,0.832-0.024h_{i,n})$，最厚类的有效面积按代码另设。给定水位 $H$，各淹没台阶的蓄水量按 $A_n^*\big([H-\alpha_n]_+-(\rho_s/\rho_w)\min(h_{s,n},[H-\alpha_n]_+)\big)$ 累加。代码先确定淹没类别，再在对应区间反解水深，并排出超出容量的水。BL99 渗排按 $\Delta V\propto\Pi A_p\rho_wg[H-H_{\rm sea}]_+\Delta t/(\nu h_i)$，其中 $\nu$ 取实现的动力黏度。水位跨台阶会改变淹没面积及导数。[地形融池](../icepack/columnphysics/icepack_meltpond_topo.py)
- **海平面融池。** 以类别单位面积体积 $v_p$ 计算 $a_p=\min(1,\sqrt{[v_p]_+/\gamma})$。未饱和时 $h_p=\gamma a_p$，面积饱和时 $h_p=v_p$，空池归零。`pndhyps=sealevel` 的 $\gamma=h_i(\rho_w-\rho_{si})/(\rho_f a_{\rm sl}^2-2\rho_wa_{\rm sl}+\rho_w)$，`fixed` 取固定 `pndaspect`。`pndhead=hyps` 且 $a_p<1$ 时水面高度为 $h_i-\gamma+2\gamma a_p$，`perched` 或面积饱和时为 $h_i+h_p$。`pndfrbd=floor` 直接用浮力深度上限，`category` 将该上限除以 $a_p$。Mushy-layer 的宏裂隙排水采用 `pndmacr`，见热力学中的融池冲洗函数。[海平面融池](../icepack/columnphysics/icepack_meltpond_sealvl.py) · [糊状层冲洗](../icepack/columnphysics/icepack_therm_mushy.py)

**Mushy-layer 排水。** Darcy 速度的基本形式为 $w_f=\bar\Pi_{\rm harm}\rho_wg[H_{\rm head}]_+/(\nu h_i)$，$H_{\rm head}$ 为池水面和浮力海平面之差。速度受 $h_pa_p/\Delta t$ 和 $0.005\,\phi_{\min}\Delta z/\Delta t$ 限制。扣除渗透排水后令剩余池深为 $h_d$，$\lambda=1/({\tt tscale\_pnd\_drain}\times86400)$。宏裂隙选项 `pndmacr=lambda` 取 $\Delta h=\max[-\lambda\Delta t(h_d+0.01),-h_d]$。`head` 根据剩余池水的水头差取 $\Delta h=\max[-\lambda\Delta t[H_{\rm head}]_+,-h_d]$，供海平面融池使用。

**梯度。** 新池出现、薄冰或空池清除、面积饱和、地形类别切换和浮力排水都是分段。$\sqrt{V_p}$ 在接近零的有池支路斜率可能很大。[宏裂隙排水求解](../icepack/columnphysics/icepack_therm_mushy.py)

### 融池再冻结 `frzpnd`

`cesm` 设 $T_p=T_{\rm melt}-2\,^\circ\mathrm C$，将水量乘以 $\exp(0.01[T_p-T_s]_+/T_p)$，再叠加当前水源。`hlid` 在本步无新液水且近地面气温 $T_a<0$ 时令 $B=-2T_aK_i\Delta t/(\rho_iL_f)$。现有冰盖厚度 $h_l$ 超过 $\sqrt B/2$ 时，增长量取 $B/(2h_l)$，否则取 $\sqrt B/2$，并限制在可冻结水量 $h_p\rho_f/\rho_i$ 内。有新液水时取融盖量 $-\min(h_l,[F_s\Delta t/(\rho_iL_f)]_+)$。水量变化为 $-\Delta h_l A_p\rho_i/\rho_f$。`hlid` 的零入水等值判定、零度条件和冰盖厚薄切换可改变整条反传路径。[平整冰再冻结](../icepack/columnphysics/icepack_meltpond_lvl.py) · [海平面再冻结](../icepack/columnphysics/icepack_meltpond_sealvl.py)

地形融池使用自己的冰盖更新。已有冰盖时，令 $h_l$ 为类别面积归一化的冰盖体积，$\Omega=K_i[-T_s-0.15]_+/(\rho_iL_f)$，冰盖生长厚度取 $\sqrt{h_l^2+2\Omega\Delta t}-h_l$。新冰盖由 $[-F_s\Delta t/(\rho_iL_f)]_+$ 决定，两者冻结体积均受可用水量限制。表面温度越过 $T_{\rm melt}-0.15$ 时已有冰盖可融化。[地形融池冰盖](../icepack/columnphysics/icepack_meltpond_topo.py)

### 积雪再分配 `snwredist`

- `bulk` 令 $p$ 为 `snwlvlfac`，$A=\sum a_n$。模型把落在冰上的降雪乘以 $1-r_s$，$r_s=p\sum_n(a_{{\rm lvl},n}a_n)/((1+p)A)$，并把削减的量计入雪损失。$A\le\epsilon$ 时 $r_s=0$。
- `ITDsd` 当前实现令方差宽度 $s_h=0$，落入冰间水道的比例 $f_{\rm lost}=(1-A)e^{-s_h}=1-A$。基于 $1/s_h$ 的旧雪悬浮项在 $s_h\le\epsilon$ 时关闭，仍有新雪输送路径。
- `ITDrdg` 以每类平整面和脊冰面积 $a_{l,n},a_{r,n}$、厚度 $h_{l,n},h_{r,n}$ 计算 $s_h=\sqrt{\sum_n[a_{l,n}(h_{l,n}-V)^2+a_{r,n}(h_{r,n}-V)^2]}$，其中 $V=\sum_n v_n$。沿用 $f_{\rm lost}=(1-A)e^{-s_h}$，类别内雪分配系数受 $\min(p,a_{{\rm lvl},n}/(1-a_{{\rm lvl},n}))$ 限制。风速超过 `windmin` 时启用相应高风速处理，雪质量、层密度和能量收支均有限制。

**梯度。** 风速阈值、零冰量、零方差、雪显热焓上限和压实限幅均是分段。`ITDsd` 的厚度方差路径在当前实现中恒为零。[bulk 雪通量](../icepack/columnphysics/icepack_therm_vertical.py) · [ITD 雪再分配](../icepack/columnphysics/icepack_snow.py)

`ITDrdg` 的旧雪潜在悬浮量还取决于顶层雪密度 $\rho_{s,n}$。当 $s_h>\epsilon$ 时，$M_{\rm susp}=10^{-5}\Delta t\sum_n a_n[U-[(\rho_{s,n}-44.6)/174]_+]_+(\rho_{s,\max}-\rho_{s,n})/(\rho_{s,\max}s_h)$。实际侵蚀按类别限制在原雪储量内，从表层开始取雪。

### 大气边界层 `atmbndy`

定义 $F_H=H_s(\theta_a-T_{s,K})$、$F_L=H_l(Q_a-Q_s)$。

- `constant` 取 $\boldsymbol\tau_a=0.0012\,\rho_a U\mathbf u_a$，$H_s=C_Hc_{p,a}\rho_a U$，$H_l=C_LL_v^*\rho_a U$，其中冰面 $L_v^*$ 取升华潜热。这个支路的 $Q_s$ 使用海面饱和水汽系数。
- `similarity` 取中性传输量 $r_n$（裸冰默认 $\kappa/\ln(z_r/z_0)$），然后迭代 $r_x=r_n/[1+(r_n/\kappa)(\ln(z_x/z_r)-\psi_x)]$，$u_*=r_dU_{\rm eff}$，$t_*=r_h(\theta_a-T_{s,K})$，$q_*=r_e(Q_a-Q_s)$。稳定度参数 $\xi=\operatorname{clip}(\kappa gz_x[t_*/\theta_{va}+q_*/(1/z_{\rm vir}+Q_a)]/u_*^2,-10,10)$。$\xi\ge0$ 时 $\psi=-[0.7\xi+0.75(\xi-14.3)e^{-0.35\xi}+10.7]$。不稳定时令 $x=(1-16\xi)^{1/4}$，$\psi_m=\ln((1+x)^2(1+x^2)/8)-2\arctan x+\pi/2$，$\psi_h=2\ln((1+x^2)/2)$。代码取 $H_s=\rho_a u_*c_p r_h+1$、$H_l=\rho_a u_*L_v^* r_e$。风应力常规用 $\rho_a u_*r_d\mathbf u_a$，高频冰面用 $\rho_a r_d^2|\mathbf u_a-\mathbf u_i|(\mathbf u_a-\mathbf u_i)$。
- `mixed` 沿用相似理论风应力，感热和潜热系数使用 `constant` 的形式并以 $U_{\rm eff}$ 代替 $U$。

低风速保护、稳定／不稳定切换、$\xi$ 限幅及收敛冻结会改变导数。[相似理论与交换系数](../icepack/columnphysics/icepack_atmo.py)

### 冰底热交换 `fbot_xfer_type`

当 $A>\epsilon$ 且 $F_{\rm frzmlt}<0$ 时，
$F_{\rm bot}=\max(F_{\rm frzmlt},-\rho_wc_wC_b[T_{\rm sst}-T_f]_+u_*)$，
$u_*=\max(u_{*,\min},\sqrt{\|\boldsymbol\tau_{io}\|_2})$，其中应力取源码输入的 T 格点分量。`constant` 取 $C_b=0.006$，`Cdn_ocn` 取形状拖曳计算的中性冰海系数。其他状态 $F_{\rm bot}=0$。融冰势、过热温差、速度下限、热通量下限各自形成状态分段。[冰底热交换](../icepack/columnphysics/icepack_therm_vertical.py)

### 海冰强度与冰脊 `kstrength`、`krdg_partic`、`krdg_redist`

**`kstrength=0` · Hibler。** $P=P^* V\exp[-C^*(1-A)]$，对 $A,V,P^*,C^*$ 的显式公式平滑。外层冰面积和质量掩码会切换动力调用。

**`kstrength=1` · Rothrock。** 设 $p_n$ 为参与比例，$p_0$ 为开阔水参与比例，$\kappa_n=\mathbb E[H_n]/h_n$ 为面积缩减比的倒数。模型计算

$$
P=C_fC_p\frac{\sum_{n\ge1}p_n(-h_n^2+\mathbb E[H_n^2]/\kappa_n)}
{p_0+\sum_{n\ge1}p_n(1-1/\kappa_n)} .
$$

仅累积有效且有参与的冰类，分母绝对值过小时强度归零。

**`krdg_partic`。** 将开阔水及各有效类别面积依次归一化累加成 $G_n$。`0` 取 $G^*=0.15$，$p_n=B(G_n)-B(G_{n-1})$，其中 $B(G)=1-(1-\min(G,G^*)/G^*)^2$。$B$ 在截点一阶斜率匹配，参与率的支撑区间在此截止。`1` 取 $a^*=0.05$，$p_n=(e^{-G_{n-1}/a^*}-e^{-G_n/a^*})/(1-e^{-1/a^*})$，对固定有效类别集是平滑的。小面积剔除会改变两种方案的累积面积。

**`krdg_redist`。** $H_{\min}=\min(2h_n,h_n+1\,{\rm m})$。`0` 在 $[H_{\min},H_{\max}]$ 上取均匀分布，$H_{\max}=\max(2\sqrt{25\,{\rm m}\,h_n},H_{\min}+\epsilon)$，$\mathbb E[H]=(H_{\min}+H_{\max})/2$，$\mathbb E[H^2]=(H_{\max}^3-H_{\min}^3)/(3(H_{\max}-H_{\min}))$。`1` 取平移指数分布 $p(H)=e^{-(H-H_{\min})/s}/s$（$H\ge H_{\min}$），$s=\mu_{\rm rdg}\sqrt{h_n}$，$\mathbb E[H]=H_{\min}+s$，$\mathbb E[H^2]=H_{\min}^2+2H_{\min}s+2s^2$。厚度下限、$h_n=1\,{\rm m}$ 处的最小厚度公式切换、筏叠判据和按冰厚类边界积分均影响梯度。[参与率、再分配与强度](../icepack/columnphysics/icepack_mechred.py)

### 海床应力 `seabed_stress_method`

`LKD` 在速度格点邻域用最小水深 $D$、最大冰面积 $A$、最大单位网格面积冰体积 $V$。当 $D<D_{\rm lim}$ 时取 $T_b=k_2[V-AD/k_1]_+e^{-\alpha_b(1-A)}$，较深时取零。动力求解使用底拖系数 $T_b/(|\mathbf u|+5\times10^{-5})$。

`probabilistic` 将冰厚 $X$ 离散成对数正态分箱、水深 $Y$ 离散成以地形深度为均值的正态分箱。令 $m=\sum_n v_n$，$s^2=\max(\epsilon,\sum_n v_n^2/\max(a_n,\epsilon)-m^2)$，则 $\sigma_X^2=\ln(1+s^2/m^2)$，$\mu_X=\ln m-\sigma_X^2/2$。底力为 $T_b=e^{-\alpha_b(1-A)}\mu_sg\sum_{ij}P(X=x_i)P(Y=y_j)[\rho_i x_i-\rho_w y_j]_+$，代码另有限制冰厚分箱上界、冰面积和水深的掩码。两种方案都在接地条件上分段，概率积分中的过盈正部仍有折点，分箱上界切换也可改变梯度。[海床应力](../cicecore/cicedyn/dynamics/ice_dyn_shared.py)

## 动力与数值方案公式与梯度

### 海冰动力 `kdyn`

共同的动量平衡可写为 $m(\partial_t\mathbf u+f\hat{\mathbf k}\times\mathbf u)=\nabla\cdot\boldsymbol\sigma+\boldsymbol\tau_a+\boldsymbol\tau_o+\boldsymbol\tau_b-mg\nabla H_{\rm sea}$。$\boldsymbol\tau_o=A\rho_w C_w|\mathbf u_o-\mathbf u|(\mathbf u_o-\mathbf u)$，$\boldsymbol\tau_b$ 用上一节的海床底拖。应变率张量记作 $\mathbf D$，$d=D_{11}+D_{22}$，$t=D_{11}-D_{22}$，$s=2D_{12}$。椭圆律的有效形变量为 $\Delta=\sqrt{d^2+(e_y^2/e_p^4)(t^2+s^2)}$，$e_y,e_p$ 分别为屈服曲线和塑性势椭圆的轴比。

- **`1` · EVP。** 令 $\sigma_p=\sigma_{11}+\sigma_{22}$、$\sigma_m=\sigma_{11}-\sigma_{22}$。黏塑性目标应力为 $(2\zeta d-P_{\rm rep},\,2\eta t,\,\eta s)$，每个弹性子步将旧应力向这些目标松弛，再用更新后的应力散度推进动量。具体松弛见 `revised_evp`。[EVP 应力与子步](../cicecore/cicedyn/dynamics/ice_dyn_evp.py)
- **`2` · EAP。** 用结构张量 $\mathbf A$（$\operatorname{tr}\mathbf A=1$）描述方向性。在主轴坐标下，目标应力为 $P(\mathbf R+k_f\mathbf S)/[(1+k_f^2)\sin(2\pi/12)]$，$\mathbf R,\mathbf S$ 为脊化和滑移响应张量，转换回网格坐标后推进动量。两个变形权重为 $\mathbf R:\mathbf D$ 与 $\mathbf S:\mathbf D$。查表输入为应变主轴角、与结构张量主轴的相对角及结构张量主特征值。当前代码把它们转换为整数索引直接读取应力表，表值对查表坐标段内无梯度，跨表格边界可跳变。旋转和强度乘积仍保留直接梯度。[EAP 应力与查表](../cicecore/cicedyn/dynamics/ice_dyn_eap.py)
- **`3` · VP。** 椭圆律应力写为 $\boldsymbol\sigma=2\eta\mathbf D+[(\zeta-\eta)d-P_{\rm rep}/2]\mathbf I$。每次非线性迭代冻结应变相关黏性与拖曳系数，求解 $A(\mathbf u^k)\mathbf u^{k+1}=b(\mathbf u^k)$。线性求解使用 FGMRES，外层使用 Picard 或 Anderson 加速。残差达标后冻结迭代结果，停止判据、冰区掩码、零形变附近的范数和黏性阈值均影响梯度。[VP 求解器](../cicecore/cicedyn/dynamics/ice_dyn_vp.py) · [CICE 动力说明](https://github.com/CICE-Consortium/CICE/blob/c734c12bfb19632cd700cb06b22c3ea62b4adeae/doc/source/science_guide/sg_dynamics.rst)

### EVP 求解器 `evp_algorithm` 与公式 `revised_evp`

- `standard_2d` 在水平网格上计算离散应变和应力散度。`shared_mem_1d` 在 B 网格用展平位置与预先生成的邻居索引计算同类离散算子。两者均采用上述应力目标和下式松弛。B 网格动量子步可写为 $\left(\begin{smallmatrix}a&-b\\b&a\end{smallmatrix}\right)(u,v)^{k+1}=(r_x,r_y)$，其中 $a=(\beta+r)m/\Delta t+D_o+D_b$，$b=fm$，右端含外力、内应力和 $(m/\Delta t)(\beta\mathbf u^k+r\mathbf u^{\rm old})$。$D_o,D_b$ 是本子步线性化拖曳系数，$\beta$ 对应 `brlx`，$r$ 取下述配置值。[二维 EVP](../cicecore/cicedyn/dynamics/ice_dyn_evp.py) · [一维 EVP](../cicecore/cicedyn/dynamics/ice_dyn_evp1d.py) · [动量更新](../cicecore/cicedyn/dynamics/ice_dyn_shared.py)
- `revised_evp=.false.` 时 $r=0$，$\alpha=2\,{\tt elasticDamp}\,{\tt ndte}$、$\beta={\tt ndte}$，应力更新为 $\sigma^{k+1}=(\sigma^k+\sigma_{\rm target}/\alpha)/(1+1/\alpha)$。`.true.` 时 $r=1$，$\alpha,\beta$ 取配置值，应力更新为 $\sigma^{k+1}=(1-1/\alpha)\sigma^k+\sigma_{\rm target}/\alpha$。子步数 `ndte`、求解器和配置分支均为静态选择。固定子步可反传，冰区掩码和应变限幅仍会影响连续变量的梯度。[EVP 松弛参数](../cicecore/cicedyn/dynamics/ice_dyn_shared.py)

### 水平输运 `advection`

- `upwind` 的东面通量为 $F_E=L_E([u_E]_+q_C+\min(u_E,0)q_E)$，北面同理。$q^{\rm new}=q-\Delta t(F_E-F_W+F_N-F_S)/A_{\rm cell}$。$u_E=0$ 处的左右斜率分别由两侧格点值确定，速度换号改变供体。[迎风输运](../cicecore/cicedyn/dynamics/ice_transport_driver.py)
- `remap` 对守恒量重构 $q(x,y)=q_0+g_x(x-x_c)+g_y(y-y_c)$。中心差分给出初始斜率，按重构角点与邻域最小／最大值之比乘以限幅系数。面通量通过回溯离开点，在扫掠三角形上积分重构量，示踪通量按质量场与示踪重构的乘积积分。斜率限幅、供体形状分类、三角形方向、空类别恢复和有效面积阈值均可改变反传路径。[重映射重构、几何与积分](../cicecore/cicedyn/dynamics/ice_transport_remap.py)

### 冰厚分布近似 `kitd`

- `0` 用 $g(h)=\sum_n a_n\delta(h-\bar h_n)$ 表示类别，$\bar h_n=v_n/a_n$。热力学更新面积、体积和类内均值，随后新冰、侧融和类别清理仍按各自条件执行。空类守卫和类别边界可使导数变化。
- `1` 在类别支持区间 $[h_L,h_R]$ 上重构 $g(h)=g_0+g_1(h-h_L)$。设 $W=h_R-h_L$，$\xi=(\bar h-h_L)/W$，$g_0=(6a/W)(2/3-\xi)$，$g_1=(12a/W^2)(\xi-1/2)$。若均值位于原区间不足 $1/3$ 或超过 $2/3$ 的位置，分别缩短右端为 $3\bar h-2h_L$ 或提高左端为 $3\bar h-2h_R$，再计算系数。跨类转移量为交叠区间的 $\int g\,dh$ 和 $\int hg\,dh$。支撑区间缩放、转移方向和交叠区间为空均形成分段。[ITD 拟合与转移](../icepack/columnphysics/icepack_therm_itd.py) · [类别整理](../icepack/columnphysics/icepack_itd.py)

### 冰厚类别边界 `kcatbound`

设 $N$ 为类别数，$H_n$ 为第 $n$ 个上边界，单位为 m。

- `-1` 单类别取 $(H_0,H_1)=(0,100)$。
- `0` 取 $H_n=H_{n-1}+c_1+c_2[1+\tanh(c_3((n-1)/N-1))]$。`kitd=1` 时 $H_0=0$，$(c_1,c_2,c_3)=(3/N,15c_1,3)$。`kitd=0` 时 $H_0=h_{\min}$，$c_1=\max(1.1/N,h_{\min})$，$c_2=25c_1$，$c_3=2.25$。
- `1` 取 $H_0=0$，$H_n=n[3/N+(n-1)0.5/N]$。
- `2` 取 $H_0=0$。五类采用 $0.30,0.70,1.20,2.00,999$，六类前加 $0.15$，七类前加 $0.10,0.15$。
- `3` 取 $H_0=0$，$H_n=b_1[n+b_3 n(n+1)/(2N(N-1))]$，$b_1=0.1$，$b_3=\max(N(N-1),6/b_1)$。

`kitd=1` 初始化统一把最厚类上界设为 $999.9$ m，冰脊准备阶段再扩大最厚类边界。这些边界由主机初始化，类别数和方案索引为离散量。气候态的冰厚跨边界时，类别分配仍可能改变梯度。[类别边界初始化](../icepack/columnphysics/icepack_itd.py) · [冰脊准备](../icepack/columnphysics/icepack_mechred.py)

### 黏性上限 `capping_method` 与 C／CD 插值 `visc_method`

令 $D_{\min}$ 为和 $\Delta$ 使用相同面积约定的应变阈值，$P$ 为冰强度。`max` 取 $X=P/\max(\Delta,D_{\min})$，`sum` 取 $X=P/(\Delta+D_{\min})$。两支均取 $2\zeta=(1+K_{\rm tens})X$、$2\eta=2\zeta/e_p^2$、$P_{\rm rep}=(1-K_{\rm tens})X\Delta$。`max` 在 $\Delta=D_{\min}$ 有折点，阈值以下黏性对 $\Delta$ 的直接导数为零。`sum` 在正分母区间保留连续斜率。两者均使用有效应变范数，零应变处应单独检查。

`avg_zeta` 先在 T 格点算黏性，再插值到 U 格点，U 点剪切黏性为 $\eta_U=\operatorname{avg}_{T\to U}(\eta_T)$。CD 网格的体黏性同样插值，替代压力用 $P_{{\rm rep},U}=(1-K_{\rm tens})\,2\zeta_U\Delta_U/(1+K_{\rm tens})$。`avg_strength` 先计算 $P_U=\operatorname{avg}_{T\to U}(P_T)$，再用 $P_U$ 和 $\Delta_U$ 直接代入黏性公式。固定权重下网格插值为线性操作，两条路径的黏性折点可以出现在不同位置。C 网格 U 点分支更新剪切应力，其他应力布置见源码。[黏性和替代压力](../cicecore/cicedyn/dynamics/ice_dyn_shared.py) · [C／CD 应力更新](../cicecore/cicedyn/dynamics/ice_dyn_evp_cgrid.py)

### VP 不动点函数 `fpfunc_andacc`

`1` 定义 $g_1(x)=\operatorname{FGMRES}(A(x),b(x);x)$，不动点残差 $f(x)=g_1(x)-x$。Picard 令 $x_{k+1}=g_1(x_k)$。Anderson 在满足加速条件后，根据最近的残差差分矩阵 $\Delta F$ 解最小二乘 $\gamma=\arg\min_\gamma\|f_k-\Delta F\gamma\|_2$，再用 $\Delta G$ 修正 $g_1(x_k)$，并按配置阻尼。收敛、Krylov 基向量近零和加速启用条件都会改变路径。`2` 在本项目和 Fortran 基线中均为显式异常分支，公式和反传路径尚未实现。[JAX VP](../cicecore/cicedyn/dynamics/ice_dyn_vp.py) · [Fortran VP](https://github.com/CICE-Consortium/CICE/blob/c734c12bfb19632cd700cb06b22c3ea62b4adeae/cicecore/cicedyn/dynamics/ice_dyn_vp.F90)

## 可选物理过程与示踪模块公式与梯度

### 形状拖曳 `formdrag`

设 $A$ 为冰面积，静水吃水 $h_d=(\rho_i V+\rho_sV_s)/(\rho_w A)$，简单干舷 $h_f=(V+V_s)/A-h_d$。雪压至海面时按雪载浮力公式另算干舷。浮冰长度 $L_f=8\sqrt{A^*/(A^*-A)}$，$A^*=[1-(8/300)^2]^{-1}$，屏蔽因子 $s_c=1-e^{-11(1-A)}$。浮冰边缘拖曳基本形为 $0.1[\ln(h/z_0)/\ln(z_r/z_0)]^2s_ch/L_f$，空气侧取 $h=h_f$，海洋侧取 $h=h_d$。冰脊和龙骨给出类似的几何项，例如空气侧脊高 $h_r^*=[h_r-h_f]_+$ 时，项为 $0.1(h_r^*/D_r)(1-e^{-0.18D_r/h_r^*})[\ln(h_r^*/z_0)/\ln(z_r/z_0)]^2$。融池特征长度为 $2.26(1-A_p)+24.63A_p$。总系数分别为

$$
C_{dn,a}=\min(0.02,C_{a,\rm skin}+C_{a,\rm floe}+C_{a,\rm pond}+C_{a,\rm ridge}),\qquad
C_{dn,o}=\min(0.06,C_{o,\rm skin}+C_{o,\rm floe}+C_{o,\rm keel}).
$$

冰面积和脊冰面积阈值、干舷雪载判据、几何正部以及各项上下限均为分段。低冰面积支路回退到默认中性拖曳系数。[形状拖曳分量](../icepack/columnphysics/icepack_atmo.py)

融池边缘项在干舷为正且有效时取 $\min(0.02,0.1\,A_p^{1+2/z_r}(h_f/L_p)[\ln(h_f/z_0')/\ln(z_r/z_0')]^2)$，$L_p=2.26(1-A_p)+24.63A_p$、$z_0'=0.000327$ m。发生脊化时，空气皮肤项为 $\operatorname{clip}(0.0005(1-20h_r^*/D_r),0,0.02)$，海洋皮肤项为 $\operatorname{clip}(0.002(1-10h_k^*/D_k),0,0.06)$，$h_k^*=[h_{\rm keel}-h_d]_+$。未启用脊化几何时皮肤项分别取 $0.0005$ 和 $0.002$。

### 海洋混合层 `oceanmixed_ice`

海表吸收短波 $F_{\rm sw}=\sum_b(1-\alpha_b)I_b$。定义 $C=\rho_wc_wh_{\rm mix}$ 并依次计算

$$
T_1=T+\frac{\Delta t}{C}\big[(1-A)(F_H+F_L-\sigma T_K^4+F_{\rm lw,in}+F_{\rm sw})+F_{\rm hocn}+F_{\rm sw,trans}\big],
\quad T_2=T_1-\frac{\Delta t}{C}Q_{\rm dp}^{*}.
$$

当 $T_1\le T_f$ 且深海热通量 $Q_{\rm dp}>0$ 时令 $Q_{\rm dp}^{*}=0$，其余取 $Q_{\rm dp}$。输出 $F_{\rm frzmlt}=\operatorname{clip}(C(T_f-T_2)/\Delta t,-1000,1000)$，$T^{\rm new}=\max(T_f,T_2)$。冰点分支、深海冷却门槛和热通量饱和形成分段，冰点钳制后 SST 对 $T_2$ 的局部导数为零。[混合层热收支](../icepack/columnphysics/icepack_ocean.py)

### 雪粒变质 `snwgrain`

设 $r$ 为粒径，$\Delta r_f=[r-r_{\rm fall}]_+$。干雪增长量为 $\Delta r_d=\dot r_0[\tau/(\Delta r_f+\tau)]^{1/\kappa}\Delta t/3600$。$(\dot r_0,\tau,\kappa)$ 按雪密度、垂向温度梯度和温度离散查表，`test`、`snicar`、`file` 决定表来源。湿雪增长量为 $\Delta r_w=k_w f_l^3\Delta t/(4\pi r^2)$，$f_l=\min(0.1,m_l/(m_i+m_l))$，无有效雪粒或雪质量时此项归零。有雪有冰时 $r'=\min(r_{\max},r+\max(\Delta r_d,\Delta r_{\min})+\Delta r_w)$，其中 $\Delta r_{\min}\propto\Delta t/r^2$。查表索引对温度、梯度和密度不提供导数，选定表项后仍存在对粒径和其他连续量的导数。粒径、湿度上下限及无雪回退均为分段。[雪粒变质和查表](../icepack/columnphysics/icepack_snow.py)

### 气溶胶示踪 `tr_aero`

雪和冰分别维护表层与内部储库。以融雪厚度 $d\ge0$、表层厚度 $z_s$、内部厚度 $z_i$、储量 $M_s,M_i$ 为例，扫除量为 $\Delta M_s=k_{\rm scav}M_s\min(d,z_s)/z_s$ 与 $\Delta M_i=k_{\rm scav}M_i[d-z_s]_+/z_i$，有效厚度不足时相应项归零。两项从储库扣除并以 $(\Delta M_s+\Delta M_i)/\Delta t$ 加到向海通量。气溶胶进入短波光学时，令其光学厚度为 $\tau_j$，则 $\tau'=\tau+\sum_j\tau_j$、$\omega'=(\omega\tau+\sum_j\omega_j\tau_j)/\tau'$、$g'=(g\omega\tau+\sum_jg_j\omega_j\tau_j)/(\omega'\tau')$。表层耗尽、雪冰耗尽、新生雪冰以及首个气溶胶负值清理是状态分支。[气溶胶质量收支](../icepack/columnphysics/icepack_aerosol.py) · [气溶胶光学混合](../icepack/columnphysics/icepack_shortwave_jax.py)

### 水同位素示踪 `tr_iso`

对物种 $j$，结冰时加入冰内的同位素质量为 $\Delta M_j=\alpha_j C_{{\rm ocn},j}\rho_i a_n\Delta h_{\rm congel}$。`nfrac` 取 $\alpha_j=1$，`cfrac` 对 HDO、H₂¹⁸O 分别取 $1.02120$、$1.00291$，H₂¹⁶O 取 $1$。`gfrac` 对 HDO、H₂¹⁸O 取 $\alpha_j=1+c_j(1.2280\times10^{-3})+0.7311\times10^{-3}e^{-v_g/(8.0100\times10^8)}+0.8441\times10^{-3}e^{-v_g/(0.7800\times10^6)}$，其中 $v_g=\Delta h_{\rm congel}/\Delta t$，$c_j$ 分别为 $7.2852$ 和 $1$，H₂¹⁶O 仍取 $1$。凝结时冰–汽系数分别为 $\exp(16289/T_K^2-0.0945)$、$\exp(11.839/T_K-0.028224)$，并乘空气同位素湿度比。凝结和升华按质量增量符号切换，冻融厚度和储库余量通过硬阈值或限幅控制。[水同位素与分馏](../icepack/columnphysics/icepack_isotope.py)

### 浮冰尺寸分布与波浪破碎 `tr_fsd`、`wave_spec_type`、`wave_height_type`

内部波高为 $H_s=4\sqrt{\sum_j E_j\Delta f_j}$。在深水色散式下，$\lambda_j=g/(2\pi f_j^2)$，波面序列为 $\eta(x)=\sum_j\sqrt{2E_j\Delta f_j}\cos(2\pi x/\lambda_j+\varphi_j)$。`constant` 读取波谱并使用固定相位 $\pi$，`profile` 使用内置谱并取相同固定相位，`random` 读取波谱并抽样 $\varphi_j\sim U(0,2\pi)$。由相邻的三个交替极值估算弯曲应变 $|\bar h\,\hat\eta''/2|$，超过 $3\times10^{-5}$ 触发破碎。相邻破碎点的间距除以二后进半径直方图。设 $b_j$ 为破碎直方图权重、$p_{jk}$ 为从半径类 $j$ 分到 $k$ 的比例，破碎倾向为 $\dot a_k=\sum_j p_{jk}\Omega_j-\Omega_k$，其中 $\Omega_j=a_j\sum_{i<j}b_i$。随后用受限子步更新和归一化各类面积。`wave_spec_type=none` 跳过波谱过程，耦合波高路径在此版本尚未实现。

**梯度。** 波面合成对固定相位和正谱能量存在局部导数。极值定位、触发阈值和直方图整数分箱没有可用于学习破碎位置的连续梯度。固定长度扫描允许反传到执行的连续输运运算。浮冰尺寸类的热力侧向融生和焊接也有分箱与时间步限幅。[波破碎与面积转移](../icepack/columnphysics/icepack_wavefracspec.py) · [FSD 热力过程](../icepack/columnphysics/icepack_fsd.py) · [波高计算](../cicecore/cicedyn/general/ice_step_mod.py) · [波谱输入](../cicecore/cicedyn/general/ice_forcing.py)

### 骨架层生物地球化学 `skl_bgc`

以底部骨架层为反应储库。代表性的藻类增殖为 $G=G_{\max}\min(L_{\rm lim},N_{\rm lim},Si_{\rm lim},Fe_{\rm lim})$（只计启用的限制项），其中

$$
G_{\max}=\frac{\mu_{\max}}{86400}N_{\rm alg}f_{\rm sal}
  e^{k_T\min(T_{\rm bot}-T_{\max},0)},\quad
L_{\rm lim}=(1-e^{-\alpha I})e^{-\beta I},\quad
N_{\rm lim}=\min\!\left(1,\frac{N_{\rm it}}{N_{\rm it}+K_N}+\frac{N_{\rm am}}{N_{\rm am}+K_{\rm am}}\right).
$$

禁用铵时只取硝酸盐项，硅、铁采用相应的饱和比。藻类反应净增量包括 $(G-R-G_{\rm graze}-M)\Delta t$，呼吸 $R=f_{\rm resp}G$，摄食与死亡分别受库存损失上限约束。骨架层交换以净冰生长速率 $v=(h_{\rm congel}-h_{\rm melt,b})/\Delta t$ 选择活塞速度。`Jin2006` 的生长支路取 $v'=\min(v,1.85\times10^{-5})$，$P_v=-\min(|0.5(9.667\times10^{-9}+38.8v'-1.04\times10^7v'^2)|,0.9h_{\rm sk}/\Delta t)$。融化支路取 $P_v=\min(|0.05(38.8v-1.04\times10^7v^2)|,0.9h_{\rm sk}/\Delta t)$。另一支路取 $P_v=-10^{-6}$ 当 $v>0$，其余为零。界面通量由移动示踪物浓度、海洋浓度和融化释放／凝结补给组成，再限制为可用库存。限制因子切换、浓度截断和冻融分支都会改变梯度。仅开启骨架层的 therm2 整步路径在当前项目中仍会显式停止。[骨架层反应与通量](../icepack/columnphysics/icepack_algae.py) · [therm2 配置限制](../cicecore/cicedyn/general/ice_step_mod.py)

### 垂向生物地球化学 `z_tracers`

藻类沿用上节反应律。垂向输运以盐水体积分数和层厚计算容量，并以 Darcy 流、冻融界面移动及扩散构成垂向通量。代码先解低阶三对角系统

$$
[M_L-\Delta t(D+K+S)]\,C^{\rm low}
   =M_L C^{\rm old}+\Delta t\,Q_{\rm boundary},
$$

其中 $M_L$ 为层容量对角矩阵，$K,S$ 为输运与扩散算子，$D$ 是低阶稳定扩散。层间系数按 $D_{k,k+1}=\max(0,-K_{k,k+1},-K_{k+1,k})$ 设置，再通过 FCT（通量修正输运）对低阶浓度施加受限反扩散。封装函数另有薄层收缩／生长路径。薄层阈值、通量方向、正浓度守卫和 FCT 限制器都会改变导数。[垂向输运与 FCT](../icepack/columnphysics/icepack_algae.py) · [示踪物调度](../icepack/columnphysics/icepack_zbgc.py)

## 梯度判读

- **静态方案选择。** `ktherm`、`conduct`、`shortwave`、`kdyn` 等离散设置决定执行公式。固定配置后，可考察连续状态与数值参数的梯度。跨方案的敏感性可用分别运行各配置得到的有限差值描述。
- **连续折点与饱和。** 常见于冰点、热通量、融池深度、黏性和雪粒上下限。折点两侧的导数可不同，饱和支路对被钳制方向的直接梯度常为零。源码在折点返回的 AD 值由具体原语和条件决定。
- **硬判定与离散索引。** 冰／雪出现、冷融切换、EAP 整数查表、波浪破碎分箱、ITD 类别转移和限幅器值得优先核查。固定选中分支时，JAX 可以对分支内的浮点运算求导。布尔条件和整数索引提供的是选择结果，反传梯度里没有分支位置的变化率。线性查表插值仍可对查询坐标求得段内斜率。
- **迭代与数值保护。** BL99、糊状层和 VP 使用有上界的迭代并按收敛冻结。梯度对应实际执行的离散迭代。尽管物理支路有限，$x\to0$ 的 $\sqrt{x}$、比值、范数或对数仍可能出现无穷斜率或非有限梯度。`where` 中未选表达式也应保持有限，尤其是在 `vmap` 把条件转换成逐元素选择时。

以上梯度判读基于公式和源码控制流。各配置的端到端反传及阈值两侧的梯度数值仍待逐项验证。[JAX 控制流与自动微分](https://docs.jax.dev/en/latest/control-flow.html) · [JAX 关于条件分支与非有限梯度的说明](https://docs.jax.dev/en/latest/faq.html#gradients-contain-nan-where-using-where)
