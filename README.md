# PiperX + SG100：Manus 自然手遥操

当前开发目标：复用现有双臂、桌面、胡萝卜和托盘场景；右侧 SG100 由 Manus 手套控制，
右侧 PiperX 接受末端目标位姿并通过 IK 运动。左臂保持停泊。仅仿真，不连接真实机器人。
不执行自动抓放示例，不切换 gripper，不固定 J1/J4/J9，不自动闭合、收紧、释放或回位。

## 本机运行

已有本机资产与现有 `~/manus-sg100-teleop` 项目时，从桌面终端执行：

```bash
cd ~/piper-sg100-carrot-grasp
bash isaac/run_local.sh teleop-check
bash isaac/run_local.sh teleop
```

`run --gui` 也已改为同一个交互入口，不再调用 `record_attempt.py`。
复用 `isaaclab-heyman` 和 Manus 的 `linux/.venv`，无需安装新环境。
启动前退出 MANUS Dashboard 和其他占用 dongle/UDP 的遥操程序。

窗口出现后：

1. 等待 `Glove input: LIVE`，按 **Enable hand** 接入自然手控制。启动时手部控制关闭。
2. **Current pose** 填入当前法兰位姿。输入世界坐标 XYZ（米）和 XYZ 顺序 RPY（度），
   按 **Fields -> marker**，再按 **1. Preview IK**、**2. Move arm**。
3. 也可按 **Select marker**，用 Isaac 视口的平移/旋转工具拖动青色目标，再预览、执行。
   只拖标记不会移动机械臂；输入框编辑后需提交到 marker。缩放标记会被拒绝。
4. **STOP ARM** 保持当前关节目标；**Hold hand + arm** 停止手套接管并保持当前姿态目标。
   保持位置目标不等于物理锁死。接触和外力仍会影响实际关节。
5. 关闭窗口、按 **Close session** 或 Ctrl+C，启动器回收本次 SDK、IK 和 Isaac 进程。

目标点是 **PiperX flange_link**，不是指尖或掌心 TCP。接触物体附近先用小幅位姿变化。
IK 检查可达性与关节限位，使用连续六维关节目标及速度/加速度受限插值；尚无避障规划。
场景重力与 PhysX 接触保持启用，跟踪误差持续过大时停止路径推进。
手套 STALE/UNSYNCED/断流会保持最后有效手部目标、暂停机械臂并取消手套使能；
恢复 LIVE 后需重新使能和重新预览机械臂目标，不会自动恢复路径。

## Manus 算法与参数

直接启动既有 `manus-sg100-teleop/linux/isaac_worker.py` 与 `linux/manus_sender.py`。
worker 使用现有 Hand、DirectMapper、HandIK、CollisionGuard，右手默认 coordinated pinch；
不改写重定向算法，不重复执行 SDK 电机角转换。人体无名指对应模型 `little` 链。
11 维具名弧度目标送入本场景的 PhysX 位置驱动，不经过标量 closure。
异构手的自由度、限位与保护决定姿态差异；同一算法输出不保证真实接触下关节角完全重合。

```bash
# 保持 Linux 默认对指协调
bash isaac/run_local.sh teleop --pinch-mode coordinated
# 使用 Linux 自身的 original 映射分支
bash isaac/run_local.sh teleop --pinch-mode original
# 已有 sender 时，只启动原 IK worker 和本项目场景；不要同时运行第二个接收端
bash isaac/run_local.sh teleop --sim-only
# 修改项目位置或统一换通信端口
bash isaac/run_local.sh teleop --manus-root /path/to/manus-sg100-teleop \
  --angle-port 5105 --skeleton-port 5106 --command-port 5110
```

默认同机回环 UDP 5005/5006 接收原角度/骨架，5010 传具名关节目标。
`teleop-check` 只验证 CPU 模型/FK/SDK ABI，不连接 USB/GPU；`teleop-dry-run` 只打印进程计划。
`--headless --seconds 15` 可检查进程联通，保持默认关闭手控制，不自动生成动作。

## 验证与记录

```bash
bash isaac/run_local.sh test
```

输出为 `outputs/teleop_*/`：`simulation.log`、`worker.log`、`sender.log`、
`launch.json`（源码哈希）、`teleop_numeric.jsonl`（约20Hz命令/实测关节/时序/状态）。
这是遥操诊断，未做同步 RGB、正式数采或训练格式导出；不会将未抓稳的尝试标记成成功。
原始24/240Hz专家数据与已有RGB不被修改。本入口不调用原夹爪专家的14维闭合度导出。

## 历史资产与数据

资产构建仍使用 `bash isaac/run_local.sh build` 与 `isaac/rebuild_assets.py`。
原夹爪隐藏且禁用其子树碰撞，SG100/物体/环境碰撞保留。5.1 使用已修复的 v2 刚体布局。

历史自动抓放、50条追加计划和离线 RGB 的说明保留在以下文档中，不是本轮运行入口：

- [本机环境](docs/LOCAL_UBUNTU.md)
- [原审查记录](docs/REVIEW_20261119.md)
- [历史专家数据](docs/EXPERT_000000.md)
- [历史追加计划](docs/COLLECTION50_TRANSPORT.md)
- [历史离线RGB](docs/OFFLINE_RGB2.md)
