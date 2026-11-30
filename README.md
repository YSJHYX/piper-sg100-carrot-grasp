# PiperX + SG100 胡萝卜抓放仿真

当前跨机器交付：**[Episode 000004 厨房双相机回放完整命令](docs/EPISODE4_PORTABLE_REPLAY.md)**。本分支携带完整原始轨迹、三维厨房资产与贴图，支持高清 PNG 和断点续渲染，机位按 episode 快照与哈希锁定，无需策略模型或重新采集。

目标：右侧 PiperX 配 SG100 夹爪形态，抓取胡萝卜放入托盘并回位。左臂停泊。
历史20条成功轨迹及两路32 SPP RGB均已完成，保留完整原始物理数据。当前按用户指定的新范围追加30条（编号000020～000049），采用0.98夹紧命令、试提和搬运滑移/转动监测，保持原放置高度；物理验收与图像导出完成分别记录。此前低位释放试验已排除并归档。训练格式转换由独立的piper-pi05-data-cleaning项目负责，π0.5训练尚未开始。

当前追加批次见 [COLLECTION50_TRANSPORT](docs/COLLECTION50_TRANSPORT.md)：独立配置 `config/collection50.json`，X=[0.155,0.355]、Y=[0.150,0.350]米，朝向在±45°内。入口为 `isaac/collect_expanded30.py`，策略 `secure_transport_v3`；新RGB/视频输出为 `outputs/offline_rgb2_32spp_000020_000049_transport_v3`，历史20条输出保持在 `outputs/offline_rgb2_32spp_20`。首条完整流水线的实际耗时和北京时间关机余量写入新输出目录的 `first_episode_time_estimate.json`，不会自动关机。

本次场景、数据字段、频率和复现命令见 [第一条专家轨迹](docs/EXPERT_000000.md)。
追加五条的采集、核验和归档流程见 [批量采集](docs/EXPERT_BATCH_000001_000005.md)。

## 当前入口

- 本机遥操：`../run_visionpro.sh --ip <头显IPv4> --arms left|right|both`，复用现有 Isaac/AVP 两个环境，不安装依赖。1/2/3/5 切换手型，C 建立零点，L 暂停控制并归位（继续录制）、Enter 恢复，R 录制、S 停止保存、Q 退出，全部按键在启动终端生效。

- `isaac/record_visionpro.py`：上游会话和原始 episode 实现，本机通过统一遥操入口复用；高精度 RGB 后续独立回放。见 [Vision Pro 遥操数采](docs/VISIONPRO_TELEOP.md)。
- `isaac/env.py`：PhysX 动力学环境，右臂 7 维动作。
- `isaac/gripper.py`：唯一的右手姿态和开合映射，单位为模型关节弧度。
- `isaac/rebuild_assets.py`：统一重建手爪、关节帧、质量惯量和视觉网格。
- `isaac/record_attempt.py`：物理运行，记录实际刚体世界位姿、手指角和任务阶段。
- `isaac/render_attempt.py`：关闭物理后回放记录，输出 MP4。
- `isaac/build_scene.py`：静态布局预览，不是抓取程序。
- `tests/`：相机投影、夹爪约束、负轴方向和成功判定回归。

旧抓取版本、重复探针、直接改写关节位置的旧直播和一次性补丁脚本已移出当前代码。
历史保存在 Git 和容器 `/root/autodl-tmp/carrot-backups/`。历史实验假设不能当作已证明结论。

## 右手约定

J1～J11：`thumb_j1 thumb_j2 thumb_j3 index_j1 index_j2 index_j3
middle_j1 middle_j2 little_j1 little_j2 little_j3`。
第四根手指沿用资产名 `little`，不按中文名称重新排列。

| 姿态（度） | J1 | J2 | J3 | J4 | J5 | J6 | J7 | J8 | J9 | J10 | J11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 张开 | 90 | -150 | 0 | 0 | 0 | 0 | 0 | 0 | 180 | 0 | 0 |
| 闭合参考 | 90 | -90 | 50 | 0 | 50 | 50 | 50 | 50 | 180 | 50 | 50 |

先抬高获得净空，再缓慢进入夹爪形态。任务期间保持 J1=90°、J9=180°、J4=0°；
释放后仍保持，回到起始工作位才恢复原手形。50°不是最终闭合上限。
`closure=0` 张开，`0.5` 到达闭合参考，`1` 在模型限位内继续闭合。
模型角不是 SDK 电机协议角，不要额外套一遍 SDK 的符号转换。
位置目标固定不代表物理角度绝对不变，必须检查实际反馈。

## 运行

本机 Ubuntu / 现有 Isaac Sim 5.1 的静态场景入口（不安装依赖）：

```bash
../open_isaacsim.sh
```

该入口显示双臂、SG100、胡萝卜和托盘，保持 GUI 打开；这是 FK 静态布局，
不运行抓取控制。也可用 `$ENV_PYTHON isaac/build_scene.py --gui`。
静态验证图片默认输出到 `outputs/static_preview/`，不再依赖容器绝对路径。
下述动力学导入/采集命令仍需另外验证 Isaac 5.1 API 兼容性，不能以静态展示代替抓取验收。

在项目根目录执行。原始资产需在 `assets/local/` 和 `assets/objects/`。

```bash
source isaac/run_env.sh
# 当前主机可显式尝试绕过版本检查；这不保证渲染可用。
export ISAAC_RTX_BYPASS_DRIVER_CHECK=1
$ENV_PYTHON isaac/rebuild_assets.py
.venv/bin/python -m unittest discover -s tests -v
$ENV_PYTHON isaac/record_attempt.py
$ENV_PYTHON isaac/analyze_attempt.py
$ENV_PYTHON isaac/render_attempt.py --stride 3 --samples 8
```

首次缺少臂 USD 时，先运行 `$ENV_PYTHON isaac/import_arm_usd.py`，再统一重建。
视频依赖首次安装：`$ENV_PYTHON -m pip install -r requirements-video.txt`。
输出在 `outputs/review_attempt/`：`scene.usdc`、`trace.npz`、`result.json`、阶段 JPG 和
`gripper_attempt.mp4`。生成文件不进 Git。
视频回放实际物理位姿，不把萝卜附着到手上，也不代表已完成 VLA 同步采集。
失败尝试不能自动作为成功示范。

## API 与边界

`step([dx,dy,dz,droll,dpitch,dyaw,closure])`：米、弧度；24Hz 控制，240Hz 物理，每动作10步。
这是本项目四返回值接口，尚不是完整 Gymnasium Env。
观测：`qpos`（6臂关节＋夹爪命令）、`hand_qpos`（11个实测手关节）、
`flange`（3维实测关节FK）、`head`（RGB，禁用或失败时为None）。腕部观测未接入。
托盘为静态底板＋四壁碰撞体，开口可进入。成功需萝卜实际网格顶点位于实际托盘腔内（2mm接触容差），
连续保持12个动作步。转接柱、碰撞网格为仿真近似；左臂不做本次抓取验收。
本次检查和剩余问题见 `docs/REVIEW_20261119.md`；资产见 `docs/ASSETS.md`。

胡萝卜绿色叶片与六条数据的外观版本更新见 [外观修正](docs/APPEARANCE_GREEN_V2.md)。

当前追加到20条的有界位置/朝向采集流程见 [COLLECTION20](docs/COLLECTION20.md)。本项目只交付未清洗的完整原始数据。

20条物理轨迹的两路RGB、32 SPP离线渲染和断点续跑入口见 [OFFLINE_RGB2](docs/OFFLINE_RGB2.md)。此导出仅生成high和右腕RGB，保留原始数值记录，不改动原采集数据。

旧四视图RGB/深度、256 SPP输出和比较样例已按用户要求清理。原HDF5已原子压缩整理，全部物理数值和标定校验一致；scene、trace、采集manifest保持原字节。旧采集manifest中的传感器完成标记属于历史记录，当前存储状态以各轨迹的storage_manifest.json和registry为准，正式RGB以32 SPP导出目录为准。
