# Snowform · 雪与冰的物理仿真

Snowform 是一个计算机图形学项目，研究雪受到挤压、撞击、风和热量作用时，形状与外观如何改变。它从山坡上的整层积雪模拟到毫米尺度的雪晶。项目自行实现了雪的力学、冰水相变和流体耦合求解器，部分计算用 CUDA 加速。画面主要由 Blender Cycles 渲染。

## 实验画廊

| | |
| --- | --- |
| [![雪面上完整的靴印，鞋跟及前掌的凸纹清晰可辨](docs/gallery/footprint.jpg)](docs/gallery/footprint.jpg)<br>**[脚印压实](demos/demo1_footprint)** · 靴底抬起后，前掌和鞋跟的纹路留在雪里。 | [![透明水滴刚刚落上雪丘，接触处已形成一小片湿润雪面](docs/gallery/droplets.jpg)](docs/gallery/droplets.jpg)<br>**[水滴遇雪](demos/demo2_snow_phase_transition)** · 水滴触到冷雪，透明水膜沿凹陷处铺开。 |
| [![雪球撞墙后裂成数块，细小雪粒向四周飞散](docs/gallery/snowball.jpg)](docs/gallery/snowball.jpg)<br>**[雪球撞击](demos/demo3_snowball_impact)** · 雪球撞墙后裂成大块，周围飞散出细雪粒。 | [![日照下的雪晶落在褐色叶片上，枝端逐渐融化](docs/gallery/snowflake.jpg)](docs/gallery/snowflake.jpg)<br>**[雪晶融化](demos/demo4_snowflake_melting)** · 日光照到叶面，晶枝与融水在同一片叶子上共存。 |
| [![单板横切山坡，板刃从弧形雪痕中推出一扇粉雪](docs/gallery/ski-cut.jpg)](docs/gallery/ski-cut.jpg)<br>**[滑雪切削](demos/demo5_ski_cutting)** · 单板沿弧线切入粉雪，板刃把雪推向弯道外侧。 | [![透明水槽中的冰块改变光路，在下方投出明亮的焦散光斑](docs/gallery/ice-prism.jpg)](docs/gallery/ice-prism.jpg)<br>**[浮冰棱镜](demos/demo6_frozen_prism)** · 透过冰和水的光在槽底及下方形成亮斑。 |

## 物理求解与渲染

Snowform 没有使用 Taichi。各实验的材料响应、接触规则、热量与质量更新由项目代码实现。Python 负责设置工况、调用内核和保存结果，也承担部分数值求解。NumPy、SciPy 和 Eigen 提供数组运算与线性代数，计算量较大的环节使用 C++ 或 CUDA。

| 实验 | 项目自己实现了什么 | 在哪里计算 |
| --- | --- | --- |
| 脚印压实 | 用物质点法（MPM）在材料点和背景网格之间传递质量与动量，计算鞋底加载时的压密、接触和开裂。 | 高分辨率版用 PyTorch 管理 GPU 张量，由自写 CUDA 内核完成粒子与网格间的传递、材料更新和鞋底接触。[GPU 接口](demos/demo1_footprint/source/device.py) · [CUDA 内核](demos/demo1_footprint/source/kernels.cu) |
| 水滴遇雪 | 用有限体积法逐格追踪水的质量和焓，计算渗入、传热和冻结。扩展模型还计算液膜铺展与接触线运动。 | 仓库里的基础相变求解器在 CPU 上运行。原工程的 RTX 4060 版本用 CUDA 推进物理状态，公开源码中的接触线与表面计算支持 CuPy GPU 数组。[相变求解器](demos/demo2_snow_phase_transition/solver.cpp) · [接触线](demos/demo2_snow_phase_transition/droplets/contact_line.py) · [数组后端](demos/demo2_snow_phase_transition/droplets/array_backend.py) |
| 雪球撞击 | 用黏结离散元把雪球表示成由冰颈相连的颗粒。冰颈受拉或受剪后断裂，碎块继续碰撞、飞行和落地。 | C++ 后端可在 CPU 上运行。CUDA 版本将颗粒和连接状态保留在显存，并行计算冰颈力和碰撞接触力。[CPU 撞击内核](demos/demo3_snowball_impact/source/impact_kernel.cpp) · [CUDA 离散元](demos/demo3_snowball_impact/cuda/resident.cu) |
| 雪晶融化 | 在带分枝和气孔的雪晶网格上计算辐照吸收、传热和融化，再根据剩余冰量更新冰面，追踪融水沿晶枝的迁移。 | 这里的物理计算使用 CPU。Python 和 SciPy 求解热传导与融水输运，C++ 辅助计算辐照遮挡和几何。[热传导](demos/demo4_snowflake_melting/stage2/thermal/solve.py) · [辐照吸收](demos/demo4_snowflake_melting/stage2/thermal/radiation.py) · [融水输运](demos/demo4_snowflake_melting/stage3/transport/solve.py) |
| 滑雪切削 | 用有限体积模型描述分层雪床，用局部 MPM 计算板刃附近雪的变形，并追踪离开雪床的雪团。 | 双板预览由 Python 调用 C++ CPU 内核。高分辨率单板版本用 CUDA 并行计算活动雪区的粒子与网格传递，以及雪板接触。[双板预览](demos/demo5_ski_cutting/simulate.py) · [单板 CUDA 内核](demos/demo5_ski_cutting/snowboard/native/cut_cuda.cu) |
| 浮冰棱镜 | 在交错网格（MAC）上耦合水体压力与冰块刚体运动。另行计算融化，并按波长追踪光线穿过空气、玻璃、水和冰后形成的焦散。 | 基础流体求解器使用 C++ 和 Eigen。细化版本有 CUDA 内核，用于粒子输运、压力方程迭代和热传导。[流体与刚体](demos/demo6_frozen_prism/mac.cpp) · [CUDA 流体](demos/demo6_frozen_prism/resident_mac_kernels.cu) · [CUDA 压力迭代](demos/demo6_frozen_prism/resident_pcg.cu) · [CUDA 热传导](demos/demo6_frozen_prism/refined_conduction.cu) |

**Blender 负责把求解出的状态拍成画面。** 例如，雪晶求解器先输出顶点、三角面和气孔编号，Blender 的 Python 接口 `bpy` 再用这些数据建立网格、赋予冰材质、布置相机和灯光，由 Cycles 渲染。浮冰棱镜还会读取项目光学模型算出的焦散照度，把水槽底部随冰块运动而变化的亮斑带进画面。物理求解和 Cycles 渲染可以分别选择计算设备。[雪晶场景构建](demos/demo4_snowflake_melting/source/studio.py) · [光谱模型](demos/demo6_frozen_prism/spectral_caustics.py) · [冰棱镜逐帧渲染](demos/demo6_frozen_prism/frame_scene.py)

## 先跑一个雪崩

这个算例在斜坡上放置一层雪板和一层较软的底雪。底层下端预设缺口，重力加载后可以观察哪些材料点失去黏结。下面用较粗的网格计算三帧。Python 会编译并调用项目的 C++ MPM 内核，普通 CPU 即可运行。[雪崩入口](avalanche.py) · [MPM 内核](mpm_kernel.cpp)

需要 Python 3.11 或 3.12、支持 C++17 的编译器和 Eigen 3 头文件。macOS 可用 Xcode Command Line Tools 和 Homebrew 的 `eigen`，Debian 或 Ubuntu 可安装 `g++` 和 `libeigen3-dev`。如果 Eigen 位于自定义目录，将 `EIGEN3_INCLUDE_DIR` 设为包含 `Eigen/Dense` 的目录。

```sh
git clone https://github.com/ZZZy-cyber/Snowform.git
cd Snowform
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python avalanche.py outputs/avalanche.npz --dx 0.10 --frames 3
```

本次验证的输出包含 3 帧、每帧 8,820 个材料点，总质量为 188.2368 kg。这三帧覆盖释放后的约 0.083 秒。从侧面看，雪板仍保持大致完整，质心水平向坡脚移动约 6 毫米、下降约 8 毫米。原有缺口之外，32 个材料点新失去黏结。命令生成的 NPZ 保存粒子状态，可用相同编号跨帧追踪。用下面的命令读取坐标数组的形状、帧率和总质量。

```sh
python -c "from motion_cache import load_motion; q=load_motion('outputs/avalanche.npz'); print(q['xyz'].shape, q['meta']['fps'], q['mass'].sum())"
```

`xyz[帧, 粒子, 坐标]` 以米为单位，Z 轴向上。`density` 记录局部压密，`cohesion_lost` 标记失去黏结的材料点。把输出文件名改为 `outputs/intact.npz`，并追加 `--intact`，即可得到同一斜坡去掉初始缺口的对照组。坡形、两层雪的厚度、材料参数和默认时间步都在 [avalanche.toml](avalanche.toml)。

## 如何验证

以下命令从仓库根目录运行。核心单元测试检查材料响应、断裂、颗粒黏附、风洞边界和运动缓存。三个小实验分别检验潜热平台与守恒、单根冰颈受力断裂，以及介质光学与一维融化前沿。

```sh
python -m unittest discover -s tests
python demos/demo2_snow_phase_transition/validation.py --operators-only
python demos/demo3_snowball_impact/source/neck_coupon.py
python demos/demo6_frozen_prism/run.py bench
```

雪球试验将结果写入 `demos/demo3_snowball_impact/review/neck_coupon.json`。光学与热学结果位于 `demos/demo6_frozen_prism/run/`。如果想查看几何，可以从零生成雪晶，再检查网格是否闭合、气孔体积与初始焓是否一致。本次计算得到 338,168 个顶点和 92 个封闭气孔。

```sh
python demos/demo4_snowflake_melting/source/build.py
python demos/demo4_snowflake_melting/source/check_cache.py --geometry-only
```

## 源码与输入

- **雪的力学。** 三维物质点法（MPM）在粒子和背景网格之间传递质量与动量，用材料状态描述压密与失黏。逐粒模型单独跟踪碰撞、冰颈断裂和再次黏附。 [MPM 内核](mpm_kernel.cpp) · [逐粒求解器](grain_drop_kernel.cpp) · [材料参数](materials)
- **风雪输运。** 风洞算例跟踪雪床侵蚀、雪粒起跳、触床碰撞和再沉积，并按来源记录质量收支。 [风洞求解器](wind_tunnel.py) · [边界条件](wind_boundary.py)
- **初始条件。** 水滴遇雪算例随附一个约 1.5 MB 的初始网格，记录雪层高度、密度和固体质量，运行 `python demos/demo2_snow_phase_transition/solve.py` 会据此生成各时刻的冰水状态。其余快速示例从参数或几何轮廓生成初态。 [初始网格](demos/demo2_snow_phase_transition/inputs/grid.npz) · [热学参数](demos/demo2_snow_phase_transition/config.json)
- **计算与渲染。** 上述验证命令使用 CPU。脚印 GPU 后端另需 NVIDIA CUDA Toolkit 与支持 CUDA 的 PyTorch。冰棱镜的完整几何和渲染流程还会使用 Blender/Cycles、manifold3d、embreex 和视频编码工具。仓库收录求解器、场景构建代码和小型输入。历史成片、逐帧缓存及制作工程保存在原工作区。

## 材料与光学数据

实测雪材料卡保留了试验来源，探索性的弱层参数单独存放。材料强度、粒间黏结和加载条件对应各自算例，比较跨场景结果时应先核对相应配置。 [实测材料卡](materials/measured_snow_borstad2011.toml) · [弱层材料卡](materials/exploratory_weak_layer.toml)

光谱计算使用冰、水和玻璃的光学常数，结合 CIE 色匹配函数与 D65 日光谱转换为可见颜色。 [Warren 与 Brandt 的冰光学常数](https://doi.org/10.1029/2007JD009744) · [Hale 与 Querry 的水光学常数](https://doi.org/10.1364/AO.12.000555) · [SCHOTT 光学玻璃目录](https://www.schott.com/en-us/products/optical-glass-p1000267/downloads/) · [CIE 色匹配函数](https://github.com/colour-science/colour/blob/develop/colour/colorimetry/datasets/cmfs.py) · [D65 数据](https://github.com/colour-science/colour/blob/develop/colour/colorimetry/datasets/illuminants/sds.py)
