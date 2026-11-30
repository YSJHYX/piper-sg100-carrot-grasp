# Vision Pro 遥操数采

本机统一入口为 `../run_visionpro.sh`，支持左/右/双臂、Biyi 四种手型和原始物理录制。
保留现有 Isaac Sim 5.1、AVP 和数值写入环境，不安装或升级依赖，不下载策略模型。

## 启动

先在 Vision Pro 的 Tracking Streamer 按 START，保持前台。电脑新终端执行：

```bash
cd /home/khan/piper-carrot
./run_visionpro.sh --ip 192.168.2.3 --arms both --ik piperx \
  --pose-transport grpc --preview-pose 0 1.4 0 0 --hand-mode 1 \
  2>&1 | tee local_diagnostics/visionpro_latest.log
```

每次用头显当前 IPv4 替换 `--ip`。`--arms left/right/both` 选择对应跟踪手和机械臂。
启动时双臂通过位置目标到达相同的基座相对准备姿态，双手平滑进入选定模式；准备过程不录制。
所选侧跟随对应手；未选中的臂停泊，数字键切换时其 SG100 进入该模式的中立手形。

确认场景可见后，在电脑启动终端中按键，无需回车：

| 按键 | 行为 |
|---|---|
| 1 | FREE：Biyi 标定后的完整手指重定向 |
| 2 | HAND：手指重定向，食指和第四指侧摆固定在中立 |
| 3 | CLAW：四指夹爪，用食指屈曲程度控制开合 |
| 5 | PINCH：拇指/食指捏合，用食指屈曲程度控制开合 |
| C | 用当前手腕与实测法兰重新建立零点，开始/恢复遥操 |
| L | 暂停手部控制并归位机械臂和胡萝卜；继续录制 |
| Enter | 暂停/重新锚定；暂停不会结束正在进行的录制 |
| R | 开始新 episode；尚未锚定时同时建立零点，需要有效跟踪 |
| S | 停止并保存当前 episode（归位中也可用），编号递增；下一次 R 再录 |
| Q | 退出；正在录制时保存已有非空轨迹 |

L 只归位 `--arms` 所选侧的机械臂，目标为本次启动准备完成后的关节姿态；
保留当前手型，所选 SG100 回到该模式的中立态。使用平滑的位置目标，保持物理和头显预览更新。
机械臂归位完成后，将胡萝卜恢复到本次启动准备完成时的位置和朝向，并清零线速度与角速度。
若正在录制，L 不保存也不停止录制：机械臂归位、胡萝卜复位和归位后的等待均保留到同一条轨迹，直到按 S。
轨迹阶段分别标为 `return_home`、`scene_reset` 和 `paused`；胡萝卜复位是显式场景重置，不属于物理抓取动作。
成功判定仍检查保存时的最终状态：若胡萝卜已复位，最终 `task_success` 不表示此前是否成功入筐。
归位中不接收重新锚定或手型切换；显示 `HOME_READY` 后保持暂停，按 Enter 用当前手腕重设零点，
再继续遥操；若还未按 S，继续写入同一条轨迹。按 S 保存后，需要录制下一条时按 R。若归位受阻，显示 `HOME_BLOCKED` 并保持实测关节，
不会报告归位成功或自动恢复；L 可重试，Enter 可从当前位置重新锚定。

默认模式为 1，可用 `--hand-mode 3` 从爪形开始。四种模式的关节目标均有限速，
不会直接改写物理关节位置。模式 3/5 使用 Biyi 标定后的食指屈曲信号，已经替换旧的指尖距离开合。
`--hand-calibration /绝对路径/标定.yaml` 可使用操作者自己的 Biyi schema-v3 标定；
省略时使用源码内的右手参考标定，目前两侧共用这份参考。

默认数据目录为 `datasets/piper_sg100_visionpro/raw/`，自动选择下一个未占用编号，
不会覆盖已有 episode。可通过 `--dataset` 和 `--episode-index` 指定。
交互录制没有自动时限，正常操作仅 S 停止并保存；`--max-seconds` 仅保留参数兼容。
Q、Ctrl+C、关闭窗口或运行异常退出时仍会尝试保存已有记录，防止数据丢失。
每条轨迹包含两侧完整关节、实测刚体位姿、240 Hz 子步、最终下发目标、手型与标定/源码哈希。
还记录按 left/right 排列的每侧控制有效标记，未选择或失效侧标记为 false。

## 追踪、同步和诊断

没有添加摄像头视场或手部空间范围限制。手部有效性来自 AVP；旧版头显应用不提供
显式跟踪有效标记时，AVP 会根据手腕矩阵推断，无法可靠识别旧应用保留的冻结手腕。
每只手独立处理失效：立即保持该侧实测臂/手关节，另一侧继续。
默认有效包年龄上限 0.75 秒，失效后 2 秒内恢复自动重设零点避免跳变；超过则按 C 重设。
参数为 `--tracking-timeout` / `--tracking-grace`。录制保留保持阶段，并写控制有效标记。

默认通过局域网 gRPC 同步最新的 PhysX 实测位姿。运动实体采用唯一名称和单位初始变换，
桌面与托盘同步接受相同的 AVP 摆放变换。发送线程只保留最新帧，避免网络阻塞控制。
`AVP_SCENE_SENT` 表示资产已传输，`AVP_POSES_ACK bodies=…` 表示头显服务收到位姿，
均不能代替实际画面核验。`--preview-pose X Y Z YAW_DEG` 使用 Isaac Z 向上坐标：
默认 `0 1.4 0 0` 表示前方 1.4 米、保留仿真地面高度；+Y 向前，+Z 向上。

IK 是项目自编的数值求解器，基于固定版本第三方 PiperX URDF，不是厂商 SDK 逆解。
使用 SO(3) 姿态残差、连续性正则化和每步关节范围，默认 `--joint-step 0.08` 弧度。
不能保证所有手腕目标都可达，遇到限位时会保留受限解并记录误差。
Isaac 5.1 原生导入器的加速度驱动在运行场景中、play 之前改为与控制增益一致的力驱动，
保留原有质量、重力、碰撞、有限关节范围和 URDF 力矩上限。

`outputs/visionpro_live/live_status.json` 每秒更新模式、记录状态、每侧追踪、IK 误差、
驱动跟随误差、URDF FK 与 PhysX 的差异，以及头显位姿接收确认数。
`control_diagnostics.jsonl` 追加保存这些诊断；`session.json` 保存会话参数和手部映射来源。

## 现有环境与本机验证

PhysX 在 `isaaclab` Python 运行；跟踪和 Biyi 映射在 `avp_sg100` Python 运行；
HDF5 由已有 `pi05` Python 中的 NumPy/h5py 写入，该进程不加载模型。
进程间只交换 JSON/数值文件，不混用不同 Python 版本的 site-packages 或动态库路径。
可用 `--avp-python`、`--avp-root`、`--writer-python` 指定其他已有解释器或源码。

无头物理验证（不连接头显，数据显式标为 simulation_smoke，写入独立测试目录）：

```bash
cd /home/khan/piper-carrot
./run_visionpro.sh --arms both --headless --smoke-test \
  --output outputs/visionpro_integration_check \
  --dataset outputs/visionpro_integration_check/test_dataset
```

该验证包含双臂位置目标、笛卡尔 IK 小步跟随、四种手型的实测反馈、原始录制保存和归位后暂停。
它不能替代头显手感与实际抓取稳定性验收。

最新跨机器回放入口、完整 episode 和相机配置见 [EPISODE4_PORTABLE_REPLAY.md](EPISODE4_PORTABLE_REPLAY.md)。

## 保存内容

采集端不创建相机或编码 RGB，不启动离线渲染进程。--render-output 已移除。启动时将低面数、纯色材质 USDZ 传给头显；每个控制步发送同一份实测刚体位姿用于预览。

数据写入独立目录 datasets/piper_sg100_visionpro/raw/episode_XXXXXX/：

- scene.usdc：原始高精度场景快照。
- scene_config.json：场景及离线相机配置。
- trace.npz：24 Hz 全部关节反馈、最终下发目标、全部刚体位置/四元数、任务阶段、手部模式，以及完整末帧。
- episode_XXXXXX.hdf5：上述数值及完整 240 Hz 物理子步的关节、速度、力和全部刚体位姿。
- manifest.json、result.json：频率、关节顺序、结束原因、模式切换所在转移、映射与源码哈希。
- control_config/：本次实际加载的手部标定与语义配置副本。

记录维持 s_t → u_t → 10 个物理子步 → s_(t+1) 的顺序。手形切换发生在录制中时，转换运动也完整保留。

历史 14D state/action 只保留为原夹爪流形的有损投影，无法完整表达 FREE/HAND 或新的 CLAW/PINCH。后续数据处理应使用 raw/observations/qpos、raw/actions/commanded_qpos 的完整模型关节值与每动作 hand_mode；关节顺序见 manifest。文件已显式标注这个限制，不应直接把旧 14D 投影当成完整的新模式训练动作。

## 后续离线 RGB 渲染

先快速检查单条轨迹时，可生成低画质双视角 replay（640×360、6 fps、实时渲染）：

```bash
cd /home/khan/piper-carrot/piper-sg100-carrot-grasp
ISAAC_RTX_BYPASS_DRIVER_CHECK=1 /home/khan/miniconda3/envs/isaaclab/bin/python -u isaac/render_attempt.py \
  --input datasets/piper_sg100_visionpro/raw/episode_000004 \
  --output outputs/visionpro_replay_000004_draft --draft --stride 4 --samples 1
```

视频为输出目录内的 `gripper_attempt.mp4`，按仿真时间播放，并保留末帧。该预览抽帧仅用于快速查看，
不会改动原始记录；画面由实测刚体位姿回放生成，禁用物理重算，不能作为新的抓取稳定性证据。


可以根据保存的物理轨迹重新渲染，不需要重新执行抓取或再运行 IK。必须一起保留 scene、trace、HDF5、scene_config 和 manifest，不能只留下臂关节角；场景引用的材质和贴图也需可访问，请保留原项目资产目录。

例如已保存 episode 0 和 1：

```bash
"$ENV_PYTHON" -u isaac/render_offline20.py --visionpro \
  --input datasets/piper_sg100_visionpro \
  --output outputs/visionpro_rgb_000000_000001 \
  --start 0 --stop 2 --workers 1 --resume
```

渲染进程关闭物理，按记录的全部刚体位姿回放高精度场景，沿用 PathTracing 32 SPP，导出 cam_high 与 cam_right_wrist 两路 RGB 和预览视频。它是物理轨迹的离线回放，不是重新求解接触。数值轨迹不会被重算或修改。

## 验证边界

CPU 回归覆盖双侧准备目标、模式映射与关节符号、手形切换限速、连续 R/S 录制、追踪中断保存、240 Hz 数值完整性和现有离线渲染输入检查。手部输入还以固定 Biyi 源码及其合成骨架检查特征提取→标定→重定向→模式映射链路。

当前开发机没有 Isaac Sim/头显，尚未验证实际物理准备、关节跟随、完整工作区净空、头显交互帧率和最终 RGB；这些需在仿真主机恢复后联调。机械臂的位姿 IK 本轮未改动，前述抬升异常仍需运行时数据定位。

## 厨房外观单帧预览

`isaac/appearance.py` 提供可选的 `--appearance kitchen` 外观覆盖，仅修改回放内存场景。
银色金属骨架和黑色橡胶区域使用原网格的材质分区，白木桌面派生自现有木纹，托盘改为橙色。
厨房采用 Poly Haven / Greg Zaal 的 Blinds CC0 全景环境（背景和照明，不是带碰撞的三维厨房）。
来源与校验信息在 `assets/environments/kitchen_preview/source.json`。
不改写历史 episode，不改变模型关节、碰撞或物理参数；尚不自动应用到实时数采。

```bash
cd /home/khan/piper-carrot/piper-sg100-carrot-grasp
ISAAC_RTX_BYPASS_DRIVER_CHECK=1 /home/khan/miniconda3/envs/isaaclab/bin/python -u isaac/render_attempt.py \
  --input datasets/piper_sg100_visionpro/raw/episode_000004 \
  --output outputs/appearance_kitchen_v3 --appearance kitchen --preview-frame 0 --samples 128
```

查看 `appearance_preview.png`（全景加手部特写）、`scene_preview.png` 和 `hand_preview.png`。

### 按米制尺寸搭建的三维厨房预览

当前 `--appearance kitchen` 使用共用相机、光照和坐标的三维厨房，替代旧的 HDRI 照片背景。
房间 5.0×5.2×2.7 m，桌面 1.40×0.95 m，桌面顶高保持原轨迹 0.72 m，四腿从地板 z=0 支撑至桌面底部。
增加桌下围板连接桌腿；后方操作台高 0.90 m、柜深 0.60 m，桌后通道约 1.08 m。
厨房墙地面、橱柜、冰箱、水槽和灶具均为按米制尺寸生成的三维视觉模型。
这仍是历史轨迹的视觉预览；未重算物理，也未将新增视觉网格冒充为已验证的碰撞资产。

```bash
cd /home/khan/piper-carrot/piper-sg100-carrot-grasp
ISAAC_RTX_BYPASS_DRIVER_CHECK=1 /home/khan/miniconda3/envs/isaaclab/bin/python -u isaac/render_attempt.py \
  --input datasets/piper_sg100_visionpro/raw/episode_000004 \
  --output outputs/appearance_kitchen_v7_metric --appearance kitchen --preview-frame 0 --samples 128
```

单帧额外导出 `appearance_scene.usdc`，为独立的物理禁用回放场景，方便在 Isaac Sim 中检查比例。
原始 `scene.usdc`、关节/物体轨迹以及安装依赖不变。

当前外观微调使用 `--scene-scale 1.10`，以地面原点为中心，将桌面、桌腿、围板、两臂、SG100、
托盘和胡萝卜作为一个视觉整体放大 10%，房间尺寸不变。预览桌面为 1.54×1.045 m、顶高 0.792 m。
该参数仅作用于独立回放外观；不改变 PiperX 真实模型标定、IK、原始数值轨迹或实时采集。
输出示例：`outputs/appearance_kitchen_v8_scale110`。

### 固定的前方相机与腕部相机

回放默认使用 `--camera-rig front-wrist`，参数固定在 `config/replay_front_wrist.json`。
前方相机位于世界坐标 (0,1.85,1.85) m，正对桌面中心，不随机械臂运动，水平视场角 60°、无侧倾。
右腕相机使用虚拟内侧支架，安装于右臂朝向双臂中间的一侧；初始帧调整一次固定安装位姿以完整拍摄手部（光学轴 X 向右、Y 向下、Z 向前），
水平视场角 78°，每帧由实测法兰位姿合成相机位姿；不再使用围绕手部的外部特写相机。
两路均为 800×600，相机内参/当前外参及桌面四角投影保存在输出 `camera_rig.json`。
单帧输出为 `cam_front.png` 和 `cam_right_wrist.png`，旧的展示构图可显式选择 `--camera-rig overview-hand`。

```bash
cd /home/khan/piper-carrot/piper-sg100-carrot-grasp
ISAAC_RTX_BYPASS_DRIVER_CHECK=1 /home/khan/miniconda3/envs/isaaclab/bin/python -u isaac/render_attempt.py \
  --input datasets/piper_sg100_visionpro/raw/episode_000004 \
  --output outputs/appearance_kitchen_v11_inner_wrist --appearance kitchen --scene-scale 1.10 \
  --camera-rig front-wrist --preview-frame 0 --samples 128
```

腕部相机当前采用内侧前方侧视支架，参考姿态向下约 28°，避开停泊左手遮挡。
`isaac/hand_appearance.py` 为原 SG100 STL 提供连续 UV 银黑分区与细织纹橡胶，
并在临时焊接的副本上计算保留 40° 锐边的平滑法线；写回的只有材质、UV 和法线，
原始顶点位置、三角形拓扑、关节及碰撞均不改写。旧的按三角面分配材质方式已替换，避免锯齿色块。
交互帧预览示例使用 `--preview-frame 544`，输出 `outputs/appearance_kitchen_v13_side_contact`；
图像为 episode 000004 记录状态的回放，不是重新求解或新造的抓取。

当前腕部构图在上述 v13 基础上沿法兰负 Z 方向向机械臂后移 5 cm（当前 1.10 倍外观空间），
保持镜头固定朝向、78° 水平视场角和头部相机参数不变。同一交互帧对照位于
`outputs/appearance_kitchen_v14_wrist_back`，当前配置已保存至 `config/replay_front_wrist.json`。

### 清晰度预览

原始相机 PNG 支持 `--resolution 1600 1200 --samples 256`，提高像素数量和路径追踪采样。
镜头明确关闭景深，关闭运动模糊，仍禁用降噪；无需安装或更换现有依赖。
高清交互帧位于 `outputs/appearance_kitchen_v15_hq1600`。请查看 `cam_front.png`、
`cam_right_wrist.png` 原图；`appearance_preview.png` 及短 MP4 是缩小的双视角排版预览。
输出 `camera_rig.json` 保存原生分辨率对应的 K 和渲染参数，不更改固定外参或镜头视场角。

当前相机预设已经锁定：新录制会保存机位及 SHA256，回放优先读取 episode 快照，
已保存 episode 不受随后仓库配置编辑影响。参见 EPISODE4_PORTABLE_REPLAY.md 的“已锁定的相机预设”。
