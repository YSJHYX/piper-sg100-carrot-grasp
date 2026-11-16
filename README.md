# PiperX 双臂 胡萝卜抓取 — Isaac Sim 场景

**双 PiperX + 双 SG100 手爪**的胡萝卜→托盘抓放任务场景。CPU 静态预览（几何/相机回归）与 **Isaac Sim 6.2 GPU 渲染场景**双轨维护，配置单一事实源 `config/scene_dual.json`。

![Isaac 全景](previews/isaac_full_scene_v2.png)

![老师视角](previews/isaac_teacher_view.png)

## 当前状态（2026-11-16）

| 项 | 状态 |
|---|---|
| 双臂 PiperX | ✅ 关节全零初始位（URDF 零位），真实 STL + FK 直写位姿 |
| 双 SG100 手爪 | ✅ 右手修正版（底座平面切割）+ 左手 sg100_left.xml，全零张手位；转接件 Rz(180°) 安装 → **手指朝前、掌心向下**（臂保持零位） |
| 转接法兰 | ✅ 40mm 短柱（紫色临时几何体，未做厂商校核） |
| 胡萝卜 | ✅ Sketchfab CC-BY「Realistic Carrot」(Ati/azripxd)，30k 顶点，纯橙渲染 + 顶端 20% 染绿缨 |
| 收纳托盘 | ✅ Sketchfab CC-BY「Storage Tray」(Saandy)，开口朝上，PBR 贴图 |
| 桌面 | ✅ ambientCG CC0 木纹（UV 平面映射） |
| 三机位相机 | ✅ head 老师视角 + 双腕相机（法兰系局部外参，光学约定转换） |
| CPU 回归 | ✅ dual_preview.py 全部断言（可见率/几何/镜像一致性） |
| Isaac 渲染 | ✅ 4090 GPU 验证（SCENE_OK，双视角 + 特写） |

## 世界坐标系与布局

原点 = 桌面中心正下方地面点，+Z 向上，+Y 指向观察者（老师）一侧，单位米。

| 物体 | 坐标/尺寸 |
|---|---|
| 桌面 | 中心 (0, 0, 0.72)，1.10(X) × 0.85(Y) |
| 右臂基座 | (0.20, −0.28, 0.72)，零位法兰 (0.20, −0.183, 0.937) |
| 左臂基座 | (−0.20, −0.28, 0.72) |
| 胡萝卜 | (0.18, 0.25)，总长 0.22 沿 +Y，托盘右前方近桌边 |
| 托盘 | (−0.22, 0.16)，0.26 × 0.30 × 0.09 开口朝上，Piper 左手侧 |
| head 相机 | (0, 1.5, 1.5)，俯角 25.5°，FOV 68°，1280×960 |
| 腕相机 ×2 | 右：法兰系 (0, −0.24, 0.08) 瞄准胡萝卜；左：镜像停泊 |

## Isaac 场景（isaac/）

- `build_scene.py`：从 scene_dual.json 构建 USD——臂网格 STL+FK 直写（URDF 转换器会静默丢网格，不可用）、SG100 经 hand_fk 挂载、物体资产加载缩放、贴图材质、灯光+地面烘焙
- `run_env.sh`：运行环境变量（root/Vulkan loader/NVIDIA ICD）
- `setup_env.sh`：AutoDL 容器一次性环境修复（GLVND→Vulkan loader 编译，幂等）
- `ENV_NOTES.md`：踩坑记录（Vulkan 三层根因、USD prim 命名/材质/会话层陷阱）

运行：

```bash
source isaac/run_env.sh
$ENV_PYTHON isaac/build_scene.py   # 重建 scene_dual.usd + 双视角验证渲染
```

## 相机约定（重要）

外参为 `T_parent_optical`（光学 +X 右 / +Y 下 / +Z 前），欧拉 `Rz(yaw)Ry(pitch)Rx(roll)`。腕相机 rpy 为**法兰系局部值**（瞄准解算须先左乘法兰旋转的逆再分解）。历史版本存在绕视轴 180° 滚转错误，2026-11-16 已修复并回归锁定。

## 资产来源

| 资产 | 来源 | 许可 |
|---|---|---|
| PiperX URDF+STL | orcabotics/piperx-mjlab-public @ e5ea1f5（逐文件哈希校验） | MIT |
| SG100 右手 | ZhuWeiwen315/manus-sg100-teleop @ 4873f8d（私有，token 拉取，网格不入库） | 授权本地副本 |
| SG100 左手 | 同上 sg100_left.xml + meshes | 授权本地副本 |
| 胡萝卜 | Sketchfab [Realistic Carrot](https://sketchfab.com/3d-models/realistic-carrot-3d-model-344568d6719242b9ad90030cbf58ace4) by Ati | CC-BY 4.0 |
| 托盘 | Sketchfab [Storage Tray](https://sketchfab.com/3d-models/storage-tray-7e4d5f924ebb48658380fddf47758809) by Saandy | CC-BY 4.0 |
| 木纹/纸板贴图 | ambientCG（已弃用纸板改托盘） | CC0 |

详见 [assets/sources.json](assets/sources.json) 与 [资产说明](docs/ASSETS.md)。

## CPU 静态预览（回归工具）

```bash
.venv/bin/python scripts/dual_preview.py
.venv/bin/python -m unittest discover -s tests -v
```

![CPU 预览](previews/scene_preview_dual.png)

## 已知边界

- 物理抓取/接触/摩擦未验证；左臂为几何镜像约定（CPU 端），Isaac 端左手暂用右手模型同款处理
- 转接法兰为视觉原型；SG100 拇指轴修正非厂家确认
- 腕相机在零位姿态下被手指部分遮挡（物理事实，预抓取位恢复全视野）

## 路线

场景 → gym 封装（reset 随机化/step/成功判定）→ 遥操作采数据（LeRobot）→ openpi 训练 π0.5 → 真机部署。当前处于「场景完成、gym 封装待启动」。
