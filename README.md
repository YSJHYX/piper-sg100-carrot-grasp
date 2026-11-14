# PiPER + SG100 / PiperX 双臂 胡萝卜抓取原型

当前完成了使用**真实 PiPER 与 SG100 STL 网格、正运动学和 CPU 软件渲染**的静态预览、双观测相机配置，以及独立的复现入口。**CPU 静态预览，物理抓取和 Isaac 相机出帧尚未验证。Isaac Sim 从未在本项目中启动。**

![CPU 静态预览，物理抓取尚未验证](previews/scene_preview.png)

[腕部连接近景](previews/wrist_closeup.png)展示法兰、紫色临时转接柱和手腕的同轴安装。桌面、胡萝卜、转接柱为程序生成的临时几何体，已在图中标注。机器人没有使用示意模型替代。转接柱尺寸用于当前静态方案，**没有通过厂商螺孔、承载或装配校核**。

## PiperX 双臂预抓取场景（2026-11-14 新增）

在保留原单臂方案的情况下，新增双 PiperX 场景：桌面长边一侧放置两台 PiperX，基座世界坐标 (±0.20, −0.28, 0.72)，朝向桌面内部，基座间隔 0.40 m，桌面仍为 1.10 × 0.85 m、上表面 z=0.72 m。初始任务为右臂抓起胡萝卜放入收纳篮：右臂处于预抓取姿态，悬停胡萝卜上方约 4.8 cm、爪心距胡萝卜轴线约 4.8 cm；左臂为停泊待命姿态，位于自身半侧高处，不进入胡萝卜工作区。收纳篮为程序化条板开口篮（0.22 × 0.16 × 0.09 m，置于 (0, +0.16)），与胡萝卜一样属于临时几何体。

![双臂预抓取场景](previews/scene_preview_dual.png)

### PiperX 资产来源

PiperX 模型取自 orcabotics/piperx-mjlab-public（MIT 许可），固定 commit e5ea1f5bda871ce23b4a12d5a1742e40988b5d02，包含 URDF 与 11 个 STL（base_link、link1–6、flange、gripper_base、gripper_link1/2）。每个文件校验 SHA256 与 git blob SHA1，并与 GitHub 官方 tree 的 blob SHA1 逐项对照，防止镜像传输篡改。逐文件哈希见 [资产来源](assets/sources.json) 的 piperx 条目。

### 左臂镜像约定

左臂不是厂商左臂模型：它由同一右侧基座坐标系下的"镜像源姿态"（停泊姿态关节值）经 x=0 竖直平面精确反射得到，顶点反射后翻转三角形绕向以保持法线朝外，镜面对合误差为 0。此为静态预览约定，接入 Isaac 前必须换成厂商左臂模型并重新核对外参。

### 三路观测相机

| 观测相机 | 安装与参数 | 画面 |
|---|---|---|
| 头部相机 head | 世界系 xyz=(0, 0.52, 1.28)，水平视场角 68°，1280×960，置于机械臂对面俯瞰桌面 | [头部画面](previews/head_camera_view.png) |
| 右腕相机 wrist_R | 活动臂法兰系，xyz=(0, −0.24, 0.08)，rpy=(−1.3425, −0.023, 0.0987)，75°，1280×960；安装角经数值解算精确对准胡萝卜 | [右腕画面](previews/wrist_right_camera_view.png) |
| 左腕相机 wrist_L | 停泊臂镜像法兰系，同侧移量，rpy=(−1.7814, −0.6278, −1.2217)，朝向自身前方桌面区域 | [左腕画面](previews/wrist_left_camera_view.png) |

[三路相机与视锥总览](previews/camera_overview_dual.png)。腕部相机 24 cm 侧移量与支架为预览示意，不是实物器件设计；支架只在总览图渲染，不进入传感器画面的遮挡统计。腕部相机会看到自身夹爪，属于真实腕部安装的固有现象。

### 检查结果

基线姿态胡萝卜可见率：head 90.1%、wrist_R 89.1%、wrist_L 98.5%；验证姿态（joint1 +0.14、joint5 −0.16 扰动）为 90.1% / 64.6% / 97.7%，右腕下降主因是自身夹爪入画。跟随检查：head 世界固定位姿不变，wrist_R 随臂平移 7.9 cm、旋转 0.287 rad，腕相机相对法兰外参最大矩阵元素误差 0；左臂停泊不动。双臂合计 959,196 个原始三角面；夹爪张开 4 cm，对 3.6 cm 胡萝卜直径留 4 mm 总裕量。逐项数值见 [相机检查记录](docs/CAMERA_DUAL_CHECK.json)。

### 复现

```bash
.venv/bin/python scripts/fetch_piperx.py --offline   # 校验已有资产；首跑用 --direct 或 --mirror 下载
.venv/bin/python scripts/dual_preview.py             # 出全部六张图并写检查记录
```

输出为 previews/scene_preview_dual.png、wrist_closeup_dual.png、camera_overview_dual.png、head_camera_view.png、wrist_right_camera_view.png、wrist_left_camera_view.png 与 docs/CAMERA_DUAL_CHECK.json。断言策略：head 与 wrist_R 在基线要求胡萝卜完整位于视锥且可见率 > 0.75，验证姿态放宽到 > 0.5（腕部自遮挡属正常现象）；wrist_L 停泊不要求看到胡萝卜，仅要求画面非空。

### 边界

物理抓取、接触、摩擦与重力保持均未验证；Isaac Sim 从未在本项目中启动。左臂镜像约定未换厂商左臂模型；腕部相机安装角为数值解算的预览选择，未做厂商装配校核；篮筐为临时几何体。以上均不构成真实装配、数据采集或训练就绪的声明。

## 双观测相机

原有主图和腕部近景保留为**展示视角**，配置位于 `display_views`，使用正交投影。新增的 `observation_cameras` 是独立的透视针孔相机；固定相机位姿在世界系中定义，腕部相机位姿只在 PiPER `link6` 法兰系中定义。

![两台相机与视锥总览](previews/camera_overview.png)

| 观测相机 | 安装与参数 | 画面 |
|---|---|---|
| 固定头部相机 `fixed_head` | 世界 xyz=(0.90,−0.50,1.27) m；水平视场角 68°；1280×960；near/far=0.01/3 m | [固定相机透视画面](previews/fixed_camera_view.png) |
| 腕部相机 `wrist` | 相对法兰 xyz=(0,−0.105,0.035) m，rpy≈(−0.061990,0,0) rad；水平视场角 75°；1280×960；near/far=0.01/2 m | [腕部相机透视画面](previews/wrist_camera_view.png) |

固定相机从斜上方覆盖机械臂抓取区域。腕部相机装在简化的侧向支架上，从手掌前侧看向指尖前方；其外参不会随关节变化重新瞄准世界目标。相机外壳、镜头外形和支架只用于安装示意，不是实物器件设计。

外参记为 `T_parent_optical`，把相机光学坐标变到父坐标系；光学 **+X 向图像右、+Y 向图像下、+Z 向前**。因此 `T_world_wrist = T_world_link6(q) × T_link6_optical`。欧拉角使用 `Rz(yaw)Ry(pitch)Rx(roll)`。配置保存的外参为常量，渲染时只通过 FK 更新父链节。

两路观测均采用正方形像素、零畸变针孔透视投影，正确处理 near/far 裁剪及透视深度遮挡；光学画幅为完整 1280×960，图上方仅叠加文字，不缩放或裁切成展示视角。视锥辅助线只出现在总览，不加入观测画面。机器人、手掌、转接柱及相机实体均参与观测画面的深度遮挡，没有为看清胡萝卜而隐藏它们。

未来接入 Isaac 时须显式核对并转换到所用相机 API 的坐标约定，不能直接把本项目光学帧的欧拉角当作另一种相机帧姿态。

复现三张新图，并实际计算另一组腕部姿态：

```bash
.venv/bin/python scripts/camera_preview.py
```

透视深度顺序、近裁剪面交叉及远裁剪的 CPU 检查命令：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

输出为 `previews/camera_overview.png`、`previews/fixed_camera_view.png`、`previews/wrist_camera_view.png`。当前 `validation_pose` 将 joint6 从 π/2 调到 π/2+0.25 rad，保留同一桌面和胡萝卜位置。脚本还对第二姿态实际进行两路 CPU 渲染和遮挡检查，但不额外输出展示 PNG；数值记录到 [CAMERA_CHECK.json](docs/CAMERA_CHECK.json)。

| 检查 | 初始姿态 | 第二腕姿 |
|---|---:|---:|
| 固定相机中胡萝卜主体可见比例 | 96.53% | 96.91% |
| 腕部相机中胡萝卜主体可见比例 | 100% | 100% |
| 胡萝卜主体是否完整位于两路视锥内 | 是 | 是 |

可见比例以同一相机中“仅渲染胡萝卜主体”的像素为分母；固定画面残余遮挡包含绿色茎帽（128 像素）及少量中指末节（初始 55 像素，第二姿态 35 像素）。腕部画面的手掌和转接柱没有挡住目标。固定相机世界位姿变化为零；腕部相机移动约 26.18 mm、旋转 0.25 rad，且两姿态的法兰相对外参均保持不变，最大矩阵元素误差约 1.1e−16。

三张新图已实际打开检查；原有两张展示 PNG 保持原文件内容。上述结果仅覆盖这两组静态姿态，不保证完整运动过程中始终可见。**CPU 静态预览，Isaac 相机出帧尚未验证。**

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

版本控制仅包含本项目新写的脚本、配置、说明、资产来源信息和静态审阅 PNG。模型文件、实验室总则、内部检查日志、旧工程源码、凭据、缓存与环境均不提交。
