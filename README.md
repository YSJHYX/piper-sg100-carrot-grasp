# PiperX 双臂 胡萝卜抓取原型

**本项目只保留双 PiperX 场景**；单臂 PiPER + SG100 场景已删除。当前为使用**真实 PiperX STL 网格、正运动学和 CPU 软件渲染**的静态预览、三观测相机配置与独立复现入口。第一版任务只用右臂抓胡萝卜放入收纳盒，左臂停泊待命。**CPU 静态预览，物理抓取尚未验证。物理仿真（MuJoCo）环境为下一阶段工作。**

![双臂预抓取场景](previews/scene_preview_dual.png)

桌面长边一侧放置两台 PiperX，基座世界坐标 (±0.20, −0.28, 0.72)，朝向桌面内部，基座间隔 0.40 m，桌面 1.10 × 0.85 m、上表面 z=0.72 m（Isaac 场景贴 CC0 木纹）。胡萝卜为 CC0 模型（poly.pizza 59muuwqSsq，带叶），身体约 0.16 m，位于 Piper 右手侧 (0.18, -0.06)，右臂处于预抓取姿态（IK 重解于 2026-11-16），悬停其上方约 4.8 cm、爪心距胡萝卜轴线约 4.8 cm；左臂为停泊待命姿态（Isaac 端双臂末端挂 SG100，CPU 预览仍为 PiperX 夹爪），位于自身半侧高处，不进入胡萝卜工作区。收纳盒为 CC0 开口纸箱模型（poly.pizza i1lr4yJFY0，带翻开上盖），缩放至 0.22 × 0.16 × 0.09 m，置于 Piper 左手侧 (-0.22, +0.16)，与胡萝卜一样属于临时几何体。

[腕部近景](previews/wrist_closeup_dual.png)展示法兰、夹爪与手腕的安装关系。

## PiperX 资产来源

PiperX 模型取自 orcabotics/piperx-mjlab-public（MIT 许可），固定 commit e5ea1f5bda871ce23b4a12d5a1742e40988b5d02，包含 URDF 与 11 个 STL。每个文件校验 SHA256 与 git blob SHA1，并与 GitHub 官方 tree 的 blob SHA1 逐项对照，防止镜像传输篡改。逐文件哈希见 [资产来源](assets/sources.json) 与 [资产说明](docs/ASSETS.md)。

## 左臂镜像约定

左臂不是厂商左臂模型：它由同一右侧基座坐标系下的"镜像源姿态"（停泊姿态关节值）经 x=0 竖直平面精确反射得到，顶点反射后翻转三角形绕向以保持法线朝外，镜面对合误差为 0。此为静态预览约定，接入物理仿真前必须换成厂商左臂模型并重新核对外参。

## 三路观测相机

| 观测相机 | 安装与参数 | 画面 |
|---|---|---|
| 头部相机 head | 世界系 xyz=(0, 0.85, 1.05)，水平视场角 68°，1280×960，置于机械臂对面俯瞰桌面 | [头部画面](previews/head_camera_view.png) |
| 右腕相机 wrist_R | 活动臂法兰系，xyz=(0, −0.24, 0.08)，rpy=(−1.3425, −0.023, 0.0987)，75°，1280×960；安装角经数值解算精确对准胡萝卜 | [右腕画面](previews/wrist_right_camera_view.png) |
| 左腕相机 wrist_L | 停泊臂镜像法兰系，同侧移量，rpy=(−1.7814, −0.6278, −1.2217)，朝向自身前方桌面区域 | [左腕画面](previews/wrist_left_camera_view.png) |

[三路相机与视锥总览](previews/camera_overview_dual.png)。腕部相机 24 cm 侧移量与支架为预览示意，不是实物器件设计；支架只在总览图渲染，不进入传感器画面的遮挡统计。腕部相机会看到自身夹爪，属于真实腕部安装的固有现象。

外参记为 `T_parent_optical`，把相机光学坐标变到父坐标系；光学 **+X 向图像右、+Y 向图像下、+Z 向前**。因此 `T_world_wrist = T_world_link6(q) × T_link6_optical`。欧拉角使用 `Rz(yaw)Ry(pitch)Rx(roll)`。配置保存的外参为常量，渲染时只通过 FK 更新父链节。

两路腕部观测均采用正方形像素、零畸变针孔透视投影，正确处理 near/far 裁剪及透视深度遮挡；光学画幅为完整 1280×960，图上方仅叠加文字，不缩放或裁切。机器人、夹爪及相机实体均参与观测画面的深度遮挡，没有为看清胡萝卜而隐藏它们。未来接入物理仿真时须显式核对并转换到所用相机 API 的坐标约定，不能直接把本项目光学帧的欧拉角当作另一种相机帧姿态。

### 检查结果

基线姿态胡萝卜可见率：head 90.1%、wrist_R 89.1%、wrist_L 98.5%；验证姿态（joint1 +0.14、joint5 −0.16 扰动）为 90.1% / 64.6% / 97.7%，右腕下降主因是自身夹爪入画。跟随检查：head 世界固定位姿不变，wrist_R 随臂平移 7.9 cm、旋转 0.287 rad，腕相机相对法兰外参最大矩阵元素误差 0；左臂停泊不动。双臂合计 959,196 个原始三角面；夹爪张开 4 cm，对 3.6 cm 胡萝卜直径留 4 mm 总裕量。逐项数值见 [相机检查记录](docs/CAMERA_DUAL_CHECK.json)。

## 复现

以下命令从仓库根目录执行。依赖只安装在本项目虚拟环境中。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp config/local.example.json config/local.json
.venv/bin/python scripts/fetch_piperx.py --direct   # 或 --mirror 镜像下载；--offline 纯离线校验
.venv/bin/python scripts/dual_preview.py            # 出全部六张图并写检查记录
.venv/bin/python -m unittest discover -s tests -v   # CPU 投影正确性检查
```

输出为 previews/ 下六张 PNG 与 docs/CAMERA_DUAL_CHECK.json。断言策略：head 与 wrist_R 在基线要求胡萝卜完整位于视锥且可见率 > 0.75，验证姿态放宽到 > 0.5（腕部自遮挡属正常现象）；wrist_L 停泊不要求看到胡萝卜，仅要求画面非空。

中文标注需要字体。在 Linux 上可只下载和解包文泉驿字体到本地缓存，不安装系统包：

```bash
mkdir -p .cache/fonts
(cd .cache/fonts && apt-get download fonts-wqy-microhei && dpkg-deb -x fonts-wqy-microhei_*.deb root)
```

也可将 `config/local.json` 的 `font` 设置为自己已有的中文 TTF/TTC。字体文件、模型和虚拟环境均不提交。

## 场景与安装约定

场景全部参数（桌面、胡萝卜、双臂关节、基座姿态、相机）见 [scene_dual.json](config/scene_dual.json)，可供下一阶段 MuJoCo 物理环境构建复用。所有长度以米、角度以弧度表示，世界 `+Z` 向上。

## 边界

物理抓取、接触、摩擦与重力保持均未验证；没有物理仿真在本项目中启动过。左臂镜像约定未换厂商左臂模型；腕部相机安装角为数值解算的预览选择，未做厂商装配校核；收纳盒为临时几何体。以上均不构成真实装配、数据采集或训练就绪的声明。
