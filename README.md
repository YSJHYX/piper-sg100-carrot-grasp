# PiPER + SG100 胡萝卜抓取原型

当前完成了使用**真实 PiPER 与 SG100 STL 网格、正运动学和 CPU 软件渲染**的静态预览，以及独立的场景配置与复现入口。**CPU 静态预览，物理抓取尚未验证。Isaac Sim 从未在本项目中启动。**

![CPU 静态预览，物理抓取尚未验证](previews/scene_preview.png)

[腕部连接近景](previews/wrist_closeup.png)展示法兰、紫色临时转接柱和手腕的同轴安装。桌面、胡萝卜、转接柱为程序生成的临时几何体，已在图中标注。机器人没有使用示意模型替代。转接柱尺寸用于当前静态方案，**没有通过厂商螺孔、承载或装配校核**。

## 复现

以下命令从仓库根目录执行。已有现场 `.venv` 可直接运行最后一条命令。依赖只安装在本项目虚拟环境中，不改变已有 SG100、RBench 或公共环境。

```bash
# 通用 Python 3.11 环境
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp config/local.example.json config/local.json
.venv/bin/python scripts/fetch_piper.py --direct
.venv/bin/python scripts/preview.py
```

在当前 EVA 目录布局下，若 `python3.11` 不在 PATH，可用现有解释器只创建虚拟环境：

```bash
../../envs/rbench-isaac-native/bin/python -m venv .venv
```

这条命令仅使用该环境的 Python 解释器，不导入或启动 Isaac。渲染器用 NumPy、SciPy、Trimesh、Numba 的 **CPU JIT** 和 Pillow；不使用 OpenGL、Vulkan、CUDA、GPU 渲染或物理仿真。

PiPER 下载器固定版本并检查 SHA256 和 Git blob SHA1。直连不可用时，可显式指定镜像传输，校验条件保持相同：

```bash
.venv/bin/python scripts/fetch_piper.py --direct --mirror https://gh-proxy.com/
# 已准备资产的纯离线检查
.venv/bin/python scripts/fetch_piper.py --offline
```

SG100 文件须由已有的授权本地副本提供，在 [本地配置示例](config/local.example.json) 中填写 `sg100_right`；默认相对路径指向相邻已有工程的右手模型目录。只读取其中 `hand.xml` 和 12 个 `meshes/*.STL`，不运行或复制旧工程控制源码。来源、固定版本、逐文件哈希和许可核对见 [资产说明](docs/ASSETS.md) 与 [来源清单](assets/sources.json)。没有授权副本时脚本明确报缺文件，不生成替代机器人。

中文标注需要字体。在 Linux 上可只下载和解包文泉驿字体到本地缓存，不安装系统包：

```bash
mkdir -p .cache/fonts
(cd .cache/fonts && apt-get download fonts-wqy-microhei && dpkg-deb -x fonts-wqy-microhei_*.deb root)
```

也可将 `config/local.json` 的 `font` 设置为自己已有的中文 TTF/TTC。字体文件、模型和虚拟环境均不提交。

生成主视图和腕部近景：

```bash
.venv/bin/python scripts/preview.py
```

输出为 `previews/scene_preview.png`、`previews/wrist_closeup.png` 和本地 `previews/geometry_check.json`。用 `--copy-to PATH` 可另存主图；场景参数固定时图像可重复生成。

## 场景与安装约定

所有长度以米、角度以弧度表示，世界 `+Z` 向上。[scene.json](config/scene.json) 保存桌面、胡萝卜、全部机器人关节、世界基座姿态、腕部变换与相机，可供下一阶段 Isaac 场景构建复用。

| 项目 | 当前配置 |
|---|---|
| 桌面 | 1.10 × 0.85 m，厚 0.04 m，上表面 z=0.72 m |
| PiPER 基座 | 世界 xyz=(0,0,0.72)，rpy=(0,0,0) |
| PiPER q1…q6 | (0,1.70,-1.65,0,1.15,π/2)，均在原 URDF 限位内 |
| 法兰 | 官方 URDF 的 `link6`；原夹爪三链节省略 |
| SG100 | 原始右手 STL；修正后的右手 MJCF 关节和几何坐标；11 个关节均为 0，张手 |
| `T_flange_hand` | xyz=(0,0,0.08087)，rpy=(0,0,0)；将手坐标映射到法兰坐标 |
| 临时转接柱 | 同轴圆柱，长 80.87 mm，半径 23 mm；不是实际转接件设计 |
| 胡萝卜 | 临时凸包，长 0.18 m，最大直径 0.036 m，轴沿世界 +Y；最低顶点精确放到桌面 |

PiPER 与 SG100 STL 本身无单位标签；按原 URDF/MJCF 的米制平移以及网格尺寸交叉核对后，均采用缩放 1，不额外乘 0.001。PiPER 肩部偏移 0.123 m、主要连杆约 0.285/0.251 m；SG100 从后伸部件到指尖约 0.291 m。网格没有为画面任意缩放。

SG100 手指沿局部 `+Z` 延伸，掌面大致在 `XZ` 平面。当前变换后手指指向世界约 `(0.4422,−0.00001,−0.8969)`，即向下并前倾。SG100 `base_link` 圆形腕截面在 z≈0，细长后伸部件到 z≈−0.07087 m；80.87 mm 转接柱让它在法兰前方留约 10 mm 轴向余量。这是视觉原型选择，不是厂家确认的安装变换。

## 已完成的检查与边界

- 已实际打开主图和近景：连接处连续、转接柱同轴，胡萝卜留在桌面；原始机器人细节可见。
- 加载 7 个 PiPER 和 12 个 SG100 STL，原始机器人合计 495,728 个三角面；没有降采样或替代网格。
- 胡萝卜底部与桌面高度差为 0；最低手部网格距桌面约 53.3 mm，高于胡萝卜顶部约 17.3 mm。这个全局高度间隔保证当前张手姿态没有碰到胡萝卜。
- 腕部变换闭合位置误差约 1.6e−16 m。此项只检查坐标计算，不证明真实装配或碰撞安全。
- 具体度量与当前配置见 [静态检查记录](docs/PREVIEW_CHECK.md)。

尚未验证实际接触、碰撞体、摩擦、驱动力、重力下保持、轨迹可达性或 5 次抓取验收。保存的未来物理候选参数没有被实例化；本项目当前没有可宣称通过抓取的运行命令。不包含托盘放置、数据采集或模型训练。

首次推送仅包含本项目新写的脚本、配置、说明、资产来源信息和静态审阅 PNG。模型文件、实验室总则、内部检查日志、旧工程源码、凭据、缓存与环境均不提交。
