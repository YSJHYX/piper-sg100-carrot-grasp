# Vision Pro 遥操数采

适用于 PiperX + SG100 胡萝卜抓放仿真。右手手腕相对起始位姿控制右臂，拇指和食指间距控制 SG100 开合。左臂停泊。

- 启动时从原场景生成一份低面数 USDZ，通过局域网传到 Vision Pro。默认每个源网格压到最多 300 个三角面，使用纯色材质。RealityKit 在头显上显示这份场景，Isaac 每个控制步只发送同一帧的实测刚体位姿。采集端跳过相机、视口和图像编码。
- 以 24 Hz 记录观测和关节目标，每步执行 10 个不渲染的 PhysX 子步。原始记录包括完整的 240 Hz 关节、力和刚体位姿，以及末帧观测和原始高精度 USD 场景。数据写入独立的 `datasets/piper_sg100_visionpro/raw/`。
- 采集进程退出后，独立进程用原始高精度场景、相机标定和已记录位姿回放。沿用 PathTracing 32 SPP，输出 `cam_high` 和 `cam_right_wrist` 两路 RGB 与预览视频。回放期间关闭 PhysX。

## 启动

在能直连头显的 Isaac Sim Linux 主机上运行。准备和现有专家采集相同的 [PiperX、SG100 资产及 Isaac 环境](ASSETS.md)，并在 Vision Pro 上打开 **Tracking Streamer**、按 **START**。Python 端使用现有 AVP-SG100 仓库中已提供跟踪有效标志、接收时间戳和 Isaac 场景传输 API 的版本，已核对 `f7fcc5c`。若当前 Isaac Python 环境缺这部分依赖，按下面的方式安装，替换本机 AVP-SG100 路径。

```bash
source isaac/run_env.sh
"$ENV_PYTHON" -m pip install /path/to/AVP-SG100 fast-simplification==0.2.0
"$ENV_PYTHON" -m pip install -r requirements-video.txt
```

把 `192.168.1.100` 换成头显显示的 IPv4 地址。

```bash
"$ENV_PYTHON" -u isaac/record_visionpro.py \
  --ip 192.168.1.100 --episode-index 0 \
  --render-output outputs/visionpro_rgb_000000
```

1. 确认头显已显示桌面、机械臂和胡萝卜。保持右手张开、手腕静止，在终端按 **Enter** 建立手腕零点并开始录制。
2. 移动或转动手腕，捏合拇指和食指以闭合夹爪。默认 7 cm 张开、2 cm 完全闭合。用 `--preview-pose X Y Z YAW_DEG` 调整头显内的摆放，默认 `0 0.65 -1.15 0`，位置单位为米。用 `--translation-gain` 调整手腕平移倍率，用 `--axis-yaw-deg` 调整额外的水平轴旋转。
3. 操作结束后，再按 **Enter** 停止并保存。手部追踪持续丢失 250 ms 或预览通道断开时会提前结束，已有轨迹仍可用于检查。JSON 中分别记录结束原因、是否放入托盘并保持，以及采集耗时和控制超时次数。

每条轨迹使用独立编号，自动回放时为每条轨迹指定一个新的输出目录。省略 `--render-output` 可以先集中录制，之后从同一数据根目录批量渲染。若自动渲染中断，可用相同的输出路径断点续跑，例如重新渲染第 0 条。

```bash
"$ENV_PYTHON" -u isaac/render_offline20.py --visionpro \
  --input datasets/piper_sg100_visionpro --output outputs/visionpro_rgb_000000 \
  --start 0 --stop 1 --workers 1 --resume
```

首次联调时，核对终端上的预览三角面统计和 `result.json` 中的 `recording_wall_seconds`、`control_deadline_overruns`。实际头显画面帧率和端到端延迟需在操作现场测量。
