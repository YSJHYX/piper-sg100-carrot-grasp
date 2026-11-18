# PiperX 双臂 胡萝卜抓取 — Isaac Sim 场景

**双 PiperX + 双 SG100 手爪**的胡萝卜→托盘抓放任务场景。CPU 静态预览（几何/相机回归）与 **Isaac Sim 6.2 GPU 渲染场景**双轨维护，配置单一事实源 `config/scene_dual.json`。

![Isaac 全景](previews/isaac_full_scene_v2.png)

![老师视角](previews/isaac_teacher_view.png)

## 当前状态（2026-11-17）

| 项 | 状态 |
|---|---|
| 双臂 PiperX | ✅ 关节全零初始位（URDF 零位），真实 STL + FK 直写位姿 |
| gym 环境 | ✅ `PiperVLAEnv`（isaac/env.py）：reset 带种子随机化、step=末端位姿增量+夹爪、URDF 限位 IK、成功判定；冒烟全绿（`6b62eb4`） |
| SG100 挂进 env | ✅ 视觉层：臂 STL + 手 photo OBJ 烘焙显示、关节帧修复（活体 <1mm 对齐 FK）、右手夹爪化姿态演示（J1/J9 冻结两爪开合，运动学驱动）；**动力学抓取未通**（Newton 驱动在渲染环境步进受限，见 probes/FINDINGS 2026-11-18 下午） |
| 双 SG100 手爪 | ✅ 右手修正版（底座平面切割）+ 左手 sg100_left.xml，全零张手位；转接件 Rz(180°) 安装 → **手指朝前、掌心向下**（臂保持零位） |
| 转接法兰 | ✅ 40mm 短柱（紫色临时几何体，未做厂商校核） |
| 胡萝卜 | ✅ Sketchfab CC-BY「Realistic Carrot」(Ati/azripxd)，30k 顶点，纯橙渲染 + 顶端 20% 染绿缨 |
| 收纳托盘 | ✅ Sketchfab CC-BY「Storage Tray」(Saandy)，开口朝上，PBR 贴图 |
| 桌面 | ✅ ambientCG CC0 木纹（UV 平面映射） |
| 三机位相机 | ✅ head 老师视角 + 双腕相机（法兰系局部外参，光学约定转换） |
| CPU 回归 | ✅ dual_preview.py 全部断言（可见率/几何/镜像一致性） |
| Isaac 渲染 | ✅ 4090 GPU 验证（SCENE_OK，双视角 + 特写） |
| 实时观看 | ✅ HTTP/JPEG 流（isaac/stream_view.py，容器 127.0.0.1:8093 + SSH 隧道，~3.5fps@960x540） |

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
- `env.py`：`PiperVLAEnv` gym 环境（Isaac 6.2 Newton）。reset(randomize, seed) 双臂回零 + 萝卜/托盘随机摆放；step(7 维动作) = 末端位姿增量 + 夹爪开合 → IK（URDF 真实限位、warm start）→ 关节位置驱动；观测 head 224×224 RGB + qpos(7=6 关节+夹爪) + 法兰位姿；success=萝卜包围盒中心入托盘
- `import_arm_usd.py`：从 URDF 重建 `isaac/assets/piperx_*.usd`（Isaac 6.2 URDFImporter API；`isaac/assets/` 不进 git，丢了随时重建）
- `bake_hand_usd.py`：把 SG100 烘焙进臂 USD（掌基并入 flange_link、指节嵌套 link + RevoluteJoint，apiSchemas 补 NewtonJointAPI/NewtonMassAPI；产出 right/left 两版）
- `test_env_hand.py`：SG100 集成冒烟测试（夹爪驱动跟踪 / 臂动作回归 / 抓取尝试）
- `ENV_NOTES.md`：踩坑记录（Vulkan 三层根因、USD prim 命名/材质/会话层陷阱）

运行：

```bash
source isaac/run_env.sh
$ENV_PYTHON isaac/build_scene.py       # 重建 scene_dual.usd + 双视角验证渲染
$ENV_PYTHON isaac/import_arm_usd.py    # 重建臂 USD（含 Physics variant payloads）
$ENV_PYTHON isaac/bake_hand_usd.py     # SG100 烘进臂 USD（纯 CPU，无需 Isaac）
$ENV_PYTHON /tmp/test_env_hand.py      # 冒烟（渲染不可用时自动物理-only 降级）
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

场景 ✅ → gym 封装 ✅ → SG100 挂进 env ✅（视觉/夹爪演示） → **Newton 驱动步进修复 + 动力学抓取（当前）** → wrist 相机观测 → 键盘遥操作 → LeRobot 录制 → openpi 训练 π0.5 → 真机部署。

### 已知边界（2026-11-17）

- Isaac 6.2 用 Newton 求解器：关节需 `NewtonJointAPI`、link 需 `NewtonMassAPI`（apiSchemas）；普通 UsdPhysics 极大坐标关节（不在 articulation 内）会被 `sim.stop()/play()` 与任何物理重置**静默丢弃**——SG100 必须烘焙进臂 USD 成为 articulation 一部分
- 引用 USD 内部 prim 的普通 USD 位姿读取是静态快照（文件值），动没动要以 `state:angular:physics:position`（关节角）或 tensor API 读物理态
- 宿主驱动 570.124（AutoDL 新实例）下 RTX 渲染器初始化失败（老实例 595.71 正常）；env 已做物理-only 降级，渲染采数据需换 595+ 驱动主机
- 手指动力学驱动未通：烘焙链路/关节帧/限位/驱动属性均已验证，渲染环境下 Newton 驱动力步进受限（见 probes/FINDINGS），演示层用运动学位姿直写
