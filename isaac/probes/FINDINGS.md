# joint2"重力垂"诊断记录（2026-11-18）

背景：11-17 收工结论是 force 驱动下 joint2 有 ~0.19 rad 稳态重力垂 → 法兰悬高 4cm → 捏空。
今天的四个实验把"重力垂"假设**推翻**了：joint2 不是被重力拉垂的，是被桌面顶住的。

## 实验与数据（k=4000 / d=400, max_eff=100, 右臂, 其余关节目标 0）

### 1. probe_bias.py — 目标偏置扫描（否定"抬高目标能补偿"）

| 目标 j2 | 实际 | 垂差 |
|---|---|---|
| 1.00 | 0.932 | 0.068 |
| 1.50 | 0.921 | 0.579 |
| 2.00 | 0.761 | 1.239 |
| 2.50 | 0.735 | 1.765 |
| 2.96 | 0.722 | 2.238 |

高目标下实际值饱和在 ~0.72-0.76，且目标越高实际反而越低——线性"垂"解释不了，
倒像被实体挡住后越压越陷。

### 2. probe_drive.py — 驱动状态读回（排除饱和/摩擦/增益未生效）

- gains 读回 4000/400 全 DOF 生效；臂 max_effort=100、指 3/10；
  joint friction 全 0（Newton 求解器本来就忽略 joint friction）；armature 全 0；drive type 全 force
- **max_effort 100→1000→10000：j2 平衡位分毫不动** → 不是力矩饱和
- 该姿态 gcomp(joint2)=0（重力负载在 joint3 = 53.2 N·m）→ joint2 本身无重力矩
- 但 proj_force(joint2) = +62 N·m → 存在 62 N·m 的外部约束力 = 接触力
- 显式 effort PD（零增益+手动力矩, probe_drive 实验 B）能把 j2 从 0.758 推到 1.149，
  仍到不了 1.5 → 被实体顶住，力再大也翻不过去

### 3. 几何事实（config/scene_dual.json）

- 双臂基座 z = 0.72 == 桌面 top_z_m；桌面 1.1×0.85 m 居中
- j2 折叠角度大时，肘/前臂/手指不可避免压向基座所在的桌面

### 4. probe_lift.py — 决定性对照实验（已写好，**未跑**）

基座抬高 0.4 m 后重扫 j2。若 j2 全程跟到位 → 桌面接触实锤。
（运行：`/root/autodl-tmp/env_isaaclab/bin/python /root/autodl-tmp/probe_lift.py`，
输出尾行 `LIFT_DONE`。）

## 推论

11-17 记录的"joint2 垂 0.19 rad → 法兰悬高 4cm 捏空"实为**手指/前臂先触桌面、降不下去**。
抓取包络偏移 (0.02, 0.13, 0.05) 与俯仰 -75° 的标定本身没坏，是下探路径被桌面截断。

## 修复方向（等 probe_lift 验证后选一）

1. 碰撞过滤：臂 link ↔ 桌 关闭碰撞，保留指尖 ↔ 桌（采数仿真的标准做法，改动最小）
2. 专家脚本 IK 加桌面避障（选不触桌的关节解，通用但工作量在 IK 侧）
3. 基座垫高 / 桌面开槽（要重调全部标定，最不优先）

## 附注（API 层，踩坑记录）

- `set_dof_efforts` 是**替换**驱动输出而非叠加；effort 控制必须先把该 DOF 增益清零，
  否则 PD 与显式力矩互相打架
- `RigidPrim` 不可包装 articulation 内 link 的猜测路径（`/World/Arm_right/<link>` 不存在，
  引用后真实路径嵌套更深层）；静态体（桌）的 contact view 不可用 → 接触检测改走
  基座抬高的对照实验，别在 contact API 上耗时间
- `isaacsim.core.experimental.prims`（prims, 不是 prisms）；RigidPrim 导入必须在
  `PiperVLAEnv(render=False)` 构造之后（SimulationApp 先启动）


## 手爪夹爪化调试记录（2026-11-18 下午）

### 1. 关节帧 bug（手指整体 X 镜像 + 翻转 180°）

活体探针（probe_hand_axes.py）对比 CPU 参考管线（hand_fk）：法兰/掌基对齐
0.3mm，但 thumb_link3 偏 172mm、旋转 180°。根因：bake_hand_usd 写关节帧时
base_link 父关节 body0=法兰却按掌基系（Rz180+垫高）算 localPos/Rot0，链上
关节又丢父级 body 旋转。fix_hand_joints.py 重算 11×2 关节帧后活体对齐
<1mm / 0.1°。**教训：body0 挂谁就用谁的系；链式累积必须含旋转。**

### 2. 视觉层补全

- bake_arm_visuals.py：URDF importer 产物 0 个视觉网格（静默丢失），按
  URDF visual origin 烘 8 个 STL/臂进 physics.usda（随关节运动）
- bake_hand_visuals.py：照片级手（teleop 仓 visuals/右手、sg100_photo_visuals/
  左手，各 38 OBJ，质心符号验证左右手匹配）烘进各指节，粗碰撞壳隐藏、碰撞保留

### 3. 屈指卡 ~7° 三层排查（probe_finger*.py）

1. 自碰撞：粗碰撞壳互相顶死 → fix_hand_selfcoll.py 关闭（没解决）
2. maxForce=3 → fix_maxforce.py 提到 1e4（没解决）
3. **真因：渲染激活时，烘焙 Newton 关节的驱动力只在 orchestrator/update
   调用时生效且速率受限 ~0.34°/次**。对照实验：render=False 环境 index_j2
   1.5s 收敛 50°；同一 env 开渲染后纯 sim.step 完全不动、每次渲染调用 +0.34°。
   臂的 URDF 关节不受影响（4000/400 tensor 增益正常工作）。

### 4. 当前方案与下一步

- 夹爪姿态演示用运动学 set_dof_positions 斜坡（视觉平滑、数值精确）
- **真动力学抓取前必须解决驱动步进问题**（候选：Newton sim 节流配置、
  渲染/物理解耦、或手爪改 PhysX 关节）
- 另发现：手爪粗碰撞壳自碰撞曾把屈指顶死 7°，抓取时需按
  "掌/柱对指关、指对物保留"精细化过滤，不能全关

### 5. 符号约定（踩坑）

右手 hand.xml 是物理真源：little_j1 [0, 3.14]（正=外摆）、middle_j1
[0, 2.18]（正=屈指）。语义 yaml 的负号是左手/换算约定，pose 表按 xml 写。
J1..J11 = joint_order 顺序 = thumb_j1..little_j3。


## 动力学抓取 session（2026-11-18 晚）

背景：切换主线到真实物理抓取。渲染环境手指驱动步进异常归档为已知限制，
物理实验统一用 render=False（驱动完全正常），RGB 用确定性重放渲染补录。

### 尝试与结论

1. schema 补齐（+PhysxJointAPI/IsaacJointAPI 对齐臂关节）：无效果
2. 显式 effort PD（清零增益+set_dof_efforts）：手指 DOF 依然 0 力矩（渲染环境）
3. **render=False 环境一切正常**——驱动步进问题与渲染产品强相关，物理采集与
   渲染彻底解耦是正确架构
4. 指节碰撞恢复（掌壳关/指节开）：屈指不再被卡（此前 7° 卡死是驱动问题非碰撞）
5. 关节限位：thumb_j3 实测可被顶到 147.8°（USD limit 89.95°）——Newton 未执行
   USD 限位，手指防反折需靠目标+力限约束
6. selfCollision=false（真根 /piper_x/Geometry/world/base_link）：行为无变化；
   曾误加 ArticulationRootAPI 到 /piper_x 造成双重根 → joint6 NaN 崩溃（已回滚）

### 抓取几何发现

- 张爪顺序（用户确认）：起始位切开爪 → 平移 → 闭合。小指 0→179° 外旋弧线
  会扫过桌面区域，必须先完成再接近；瞄准须用活体 carrot_pos()（胡萝卜可被碰走）
- 食指尖伸出法兰前方 ~20cm（自适应偏移探针实测 (-0.058, 0.163)），已用
  短降测偏移反解法兰目标
- **掌心朝下时捏合轴沿 +Y，与胡萝卜长轴（+Y 0.22m）平行**——闭合压的是
  萝卜端部，物体从 ±X 溜走（挤压位移 1.5-2.3cm 实证）。下一步：起始位先
  转腕 90° 使捏合轴 ⊥ 胡萝卜长轴
- 深闭合策略有效：目标超过接触角，接触后由胡萝卜挡住，maxForce=1.0 N·m
  持续施压（index_j2 实测被顶在 93° 未爆）
- 预弯 35° 钩取未能改善（拇指仍高于萝卜顶），根因同上（捏合轴平行）

### 捏取实验脚本

isaac/experiments/expert_pinch_test.py（基线）→ v2（活体瞄准）→ v3（自适应
偏移）→ v4（深闭合+力限）→ v5（预弯钩取）。判定：抬升后 carrot dz>3cm。
