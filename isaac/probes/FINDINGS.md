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
