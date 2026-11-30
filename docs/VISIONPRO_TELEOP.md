# Vision Pro 遥操数采

适用于 PiperX + SG100 胡萝卜抓放仿真。机械臂仍由右手手腕相对起始位姿控制；右手手指按照 AVP-SG100 Biyi 的 1/2/3/5 模式映射。左臂停泊。

手部语义参考 [AVP-SG100 Biyi @ fc81a48](https://github.com/YSJHYX/AVP-SG100/tree/fc81a48a1812a32f89be146a791aaa1b19507c87)。这四个数字是手部形态模式，不是四套 PiperX 臂关节角。

## 启动与双侧起始姿态

在能直连头显的 Isaac Sim Linux 主机运行。准备和现有专家采集相同的 [PiperX、SG100 资产及 Isaac 环境](ASSETS.md)，并在 Vision Pro 的 Tracking Streamer 中按 START。

需要 Biyi 版本的 AVP-SG100 源码，其中既包含 avp_stream，也包含手指特征提取、标定和重定向模块。保留源码目录中的 YAML；上游 wheel 没有完整打包这些配置。

```bash
source isaac/run_env.sh
"$ENV_PYTHON" -m pip install -e /path/to/AVP-SG100 fast-simplification==0.2.0
"$ENV_PYTHON" -m pip install h5py

"$ENV_PYTHON" -u isaac/record_visionpro.py \
  --ip 192.168.1.100 --episode-index 0 \
  --avp-sg100-root /path/to/AVP-SG100 \
  --hand-calibration /path/to/your_avp_right_calibration.yaml \
  --hand-mode 1
```

IP 替换成头显显示的地址。标定文件使用 Biyi 当前的 schema v3；省略 --hand-calibration 时使用 Biyi 源码附带的 avp_right_calibration.yaml，建议替换为操作者自己的标定。

启动时先通过位置目标让双臂到达同一套基座相对关节姿态，再让双手平滑到达选定模式的中立手形。两侧基座仍位于各自安装位置。原版只抬高右臂、转换右手，导致左侧保留零位；这个准备差异已消除。准备过程不录入 episode。

之后数字键同时改变两只 SG100 的模式：右手实时跟随输入，左手保持该模式的中立手形，左臂保持停泊。手形切换经过关节目标限速，不直接改写物理关节位置。

## 按键

按键在启动采集程序的终端中生效，无需 Enter；大小写均可。

| 按键 | 行为 |
|---|---|
| 1 | FREE：11 个关节使用 Biyi 标定后的手指重定向 |
| 2 | HAND：继续重定向，食指和第四指的侧摆轴固定为中立 |
| 3 | CLAW：四个近端关节由同一个食指屈曲进度联动，四个远端保持 50° |
| 5 | PINCH：拇指与食指近端同步开合，两指远端保持 50°，其余手指中立 |
| C | 将当前右手腕与当前实测法兰重新锚定，开始/恢复臂遥操 |
| R | 开始记录新 episode；尚未锚定时同时建立锚点 |
| S | 停止并保存当前 episode，编号前进，返回 READY |
| Q | 退出；若正在录制，保留已有轨迹并标记 operator_quit |

R/S 控制数据记录。READY 状态也可以遥操、切换手形和调整物体；只有按 R 后的控制转移进入 episode。S 不重置机械臂或物体，下一次 R 从当前物理状态开始。重复按 R 不会清空正在记录的数据；重复按 S 不生成空轨迹，也不覆盖已有编号。

CLAW/PINCH 使用 Biyi 标定后的 canonical.index_flexion，经其闭合信号滤波得到共享进度。已经替换旧版“拇指与食指间距 7 cm/2 cm”的开合输入。两指同步的角度行程与 Biyi 保持一致。

本项目原始 MJCF 与 Biyi 在 index_j1、middle_j1、little_j1 的轴符号不同；转换集中在 isaac/gripper.py，按安装模型的有限关节范围处理。这里没有套用 SDK 电机协议转换。原有专家采集的 pose(closure) 与冻结约束不变。

手部追踪超过 250 ms 无有效更新时，保存已有非空轨迹、保持臂目标并解除手腕锚点。恢复后按 C 或 R 重新锚定。预览通道断开时保存并退出。--max-seconds 限制每条轨迹的仿真时长，达到上限后保存并返回 READY。退出原因会写入 result.json，未放入托盘的手工轨迹也会保存，不自动当成成功示范。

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
