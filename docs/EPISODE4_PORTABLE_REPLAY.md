# Episode 000004：跨机器双相机厨房回放

此分支包含本次 Vision Pro/Isaac 适配、最终厨房外观、固定双相机及完整 episode 000004。
回放不依赖头显、AVP 服务、PiperX 原始 URDF 或单独重建机械臂；已记录的 scene.usdc 自带全部机器人/物体网格。
不需要 pi0.5 权重、不运行 IK、不重算物理，也不安装或更新本机依赖。

## 另一台机器的完整命令

先使用已安装且能正常渲染的 Isaac Sim Python。此机器验证版本为 Isaac Sim 5.1；其他版本尚未实机验证。
该解释器应已有 NumPy、SciPy、Pillow、trimesh 和 Isaac Replicator。仅导出 PNG 不需要 h5py 或 ffmpeg。

```bash
git clone --branch visionpro-teleop https://github.com/ZhuWeiwen315/piper-sg100-carrot-grasp.git
cd piper-sg100-carrot-grasp

# 指向目标机器已有的解释器，按实际安装路径修改；也可以指向 Isaac Sim 的 python.sh。
export ISAAC_PYTHON="$HOME/miniconda3/envs/isaaclab/bin/python"

# 仅用标准库核验提交的 episode 完整性。
python3 scripts/verify_episode4.py

# 先低采样检查第 544 帧的两个视角。
./scripts/render_episode4.sh --preview-frame 544 --samples 32 --resolution 800 600 \
  --output outputs/episode4_check

# 全部 1232 帧，两个视角各一张 1600×1200 PNG，256 SPP，24 Hz 全帧保留。
./scripts/render_episode4.sh
```

默认输出：

```text
outputs/episode4_kitchen_1600/
  render_plan.json
  appearance.json
  progress.json
  frames/
    000000/cam_front.png
    000000/cam_right_wrist.png
    000000/frame.json
    ...
    001231/cam_front.png
    001231/cam_right_wrist.png
    001231/frame.json
  complete_000000_001231.json
```

每张都是原尺寸无损 RGB PNG。frame.json 包含相机内外参、源帧号、仿真时间、任务阶段、图片 SHA256。
相机配置为 config/replay_front_wrist.json：前方相机固定，右腕相机沿机械臂方向后移 5 cm，固定在法兰坐标中。
房间保持米制，桌子/机械臂/SG100/物体按已认可的视觉比例统一 1.10 倍；原始物理数值不缩放、不覆写。
原始 scene 中历史绝对贴图路径会在内存中重定位到当前 checkout。无需 /home/khan 或容器原路径。

中断后执行同一条命令即可恢复。程序校验已完成 PNG 对的哈希，损坏或不完整的帧会重渲染；改变相机、采样、
分辨率或源码时必须换输出目录，避免混入不同标准。全部完成后再次执行只校验，不启动 Isaac。

分段渲染示例（同一输出目录、分段顺序执行，不要让多个进程同时写同一帧）：

```bash
./scripts/render_episode4.sh --frame-start 0 --frame-stop 400
./scripts/render_episode4.sh --frame-start 400 --frame-stop 800
./scripts/render_episode4.sh --frame-start 800 --frame-stop 1232
```

--frame-stop 不包含该帧。--stride 1 默认保留每帧及末帧；改为 2/4 只用于较快观看，不替换原始数据。
本机 1600×1200、256 SPP、小样本估计全帧双视角约 16–20 小时，另一台机器耗时取决于 GPU 和运行负载。
建议预留至少 12 GB 输出空间；启动前先检查一帧，避免长任务结束才发现目标机器渲染异常。

只有驱动检查阻止启动且你明确需要绕过时，才在命令前加 ISAAC_RTX_BYPASS_DRIVER_CHECK=1；默认不绕过。

## 随仓库携带的数据和资产

- replay/episode_000004/：8 个原始文件，约 73 MB，逐字节复制；BUNDLE.json 保存 SHA256 和大小。
- trace.npz：1232 个 24 Hz 观测、1231 次动作，包含 L 后归位、胡萝卜复位与等待阶段。
- episode_000004.hdf5：完整数值与 240 Hz 物理子步；仅回放无需读取 HDF5。
- assets/environments/kitchen_metric/kitchen.usda：可单独打开的三维厨房资产，贴图为相对路径。
- isaac/appearance.py：厨房、白木桌面/桌腿、橙色托盘及照明的可复现布局代码。
- isaac/hand_appearance.py 和 assets/textures/sg100_appearance/：连续银黑配色、织纹及保留锐边的法线修复。
- previews/episode4_kitchen/：第 544 帧的两路高清参考图；相机和场景与本次认可版本一致。

厨房是项目生成的三维视觉布局，不需要旧版 Poly Haven HDRI；未将历史试验环境或整个 assets/local/ 上传。
模型/贴图来源沿用 assets/sources.json 与 assets/objects 内的原许可文件。新增厨房来源说明见其 source.json。
“capture_source=visionpro” 指操控输入；视频与图像来自记录的 Isaac PhysX 刚体位姿回放，不能视为新的物理抓取验收。

原始 source manifest 保留当时 commit 和控制源码哈希，不会为了匹配当前提交而修改历史证据。

## 本次交付检查

在同一台机器的 `/tmp/episode4_portable_checkout` 独立路径中，未复制 assets/local，
成功渲染第 544/545 帧双视角 PNG；再次执行验证并跳过两帧，无需启动 Isaac。
导出的回放场景 39 个贴图引用全部定位到新副本，厨房独立资产的两个贴图均为可解析的相对路径。
原始 8 个文件 SHA256 与本机录制目录一致，HDF5 的 1232 个观测和 12310 个物理子步核验通过。
移植验证使用已有 Isaac 5.1；这是路径独立性检查，不代表已验证目标机器的 GPU/驱动。

## 已锁定的相机预设

最终机位预设 ID 为 `episode4_approved_front_inner_wrist_v1`。头部保持固定世界位姿，右腕使用固定法兰相对位姿。
`config/replay_front_wrist.lock.json` 记录预设 SHA256；默认原图分辨率为 1600×1200，允许低分辨率检查而不改变机位。
新 Vision Pro episode 开始录制时自动保存 `camera_rig.json` 和 `camera_rig.lock.json`。
回放优先读取 episode 自带的快照，并核验其哈希；只有没有快照的历史数据才读取仓库预设。
因此后来修改仓库配置不会改变已保存 episode 的机位。哈希不符会停止，不会静默换成另一组视角。
本次随 episode4 添加的是采集后认可的机位快照，两份附加配置与八份原始文件一起由 BUNDLE.json 校验；
原始 scene、trace、HDF5 和历史结果/manifest 均未修改。
