# 本机 Ubuntu：复用 isaaclab-heyman

> 当前二次开发入口为 `bash isaac/run_local.sh teleop`，`run --gui` 也转入自然手遥操。
> 不运行下文历史自动抓取验收流程。新操作方式见 README.md。
> 原 Manus 算法复用已通过CPU模型/FK/SDK ABI检查，GPU/手套/视口交互尚待桌面验收。

本机入口为 `isaac/run_local.sh`。默认 Python：
`/home/heymandex2025/miniconda3/envs/isaaclab-heyman/bin/python`。
无需创建或激活其他 Conda 环境。`--python` 和 `PIPER_ISAAC_PYTHON` 可显式覆盖。

用户桌面已确认 RTX 5090、驱动 580.178.04。此适配不改变驱动、CUDA、Vulkan、
Isaac 包、NumPy 或 SciPy，也不启用驱动版本检查绕过。

## 首次准备

从本机桌面终端执行。当前执行会话对原项目目录只读时，先执行本次交付的
`install_piper_local.py`；它带源文件校验和备份，不会修改历史采集数据。
使用 `--setup --run --gui` 可以依次完成安装、首次准备、CPU 检查与窗口物理尝试。

完成安装后，项目根目录运行：

```bash
cd /home/heymandex2025/piper-sg100-carrot-grasp
bash isaac/run_local.sh setup
bash isaac/run_local.sh check
bash isaac/run_local.sh run --gui
```

`setup` 会：

1. 验证现有 Isaac 和基础 Python 包可导入。
2. 使用项目独立目录中的 imageio-ffmpeg 0.6.0，以及系统已有 ffmpeg；如果
   独立视频包确实缺失，仅安装该包到项目目录，不升级已有环境的依赖。
3. 从本机 `~/manus-sg100-teleop` 复制 SG100 的左右 MJCF、STL、OBJ。
   原文件逐字节保留，按 MJCF compiler.meshdir 解析路径，记录 SHA-256 来源。
4. 用 `scripts/fetch_piperx.py` 获取锁定提交的真实 URDF/STL，校验
   `assets/sources.json` 中的 SHA-256 和 Git blob SHA1。拒绝覆盖不同内容。
5. 校验原有胡萝卜/托盘 GLTF、二进制缓冲和贴图可读取。
6. 在 Isaac 5.1 下构建标准 PhysX USD，再通过原 `rebuild_assets.py` 烘焙左右 SG100。
7. 执行完整 CPU 回归测试。

若本机的 Manus 项目不在默认位置：

```bash
bash isaac/run_local.sh setup --manus-root /实际路径/manus-sg100-teleop
```

下载默认使用桌面终端已有的代理配置；需要忽略代理时用
`bash isaac/run_local.sh setup --direct-downloads`。
资产和视频包已齐全时可使用 `setup --offline`。

不使用 AutoDL 的 `run_env.sh` / `setup_env.sh`，不依赖 `/root/autodl-tmp`、
`/opt/vulkan-1.4` 或 root 权限。请在新的桌面终端运行，保留你已调试好的本机图形配置。

## 每次运行与结果

```bash
cd /home/heymandex2025/piper-sg100-carrot-grasp
# 带本机窗口，执行一次物理抓取、搬运、原高度释放、回位
bash isaac/run_local.sh run --gui
# 或无窗口物理尝试，仍需有效 NVIDIA 设备
bash isaac/run_local.sh run
```

入口使用现有 `secure_transport_v3`，0.98 初始夹紧与最多 1.0 的有界增紧。
保持有限关节限位、原力矩上限、指间/物体碰撞和原释放高度，不附着或瞬移物体。
控制 24 Hz、物理 240 Hz；实际墙钟速度另受 GPU/CPU 影响。

本机窗口每四个物理步刷新一次。关闭窗口或 Ctrl+C 停止本次自有进程组。
这次运行使用独立的 `outputs/local_run_时间戳/`，不启动当前30条追加批次协调器，
不更新正式 raw、registry 或 LeRobot 数据。

终端输出 `LOCAL_RUN_OUTPUT` 给出本次目录。主要文件：

- `local_runtime.json`：本次 Python 与 Isaac 版本；
- `scene.usdc`：实际物理场景；
- `trace.npz`：真实仿真刚体位姿、手关节反馈与阶段；
- `result.json`：抬升、滑移、托盘占据与冻结关节误差。

物理尝试后自动执行原分析脚本。只有 `task_success=true` 且数值检查通过，
才打印 `LOCAL_PHYSICS_ACCEPTED`。失败保留记录并以非零状态退出。
成功标准继承原项目：真实物体网格在实际托盘腔内保持、有限状态和实际抬升，
不是只检查脚本是否退出。此过程不等同于正式专家数据验收。

## 视频与其他入口

使用终端实际打印的输出目录替换下面的示例路径：

```bash
bash isaac/run_local.sh render --input outputs/local_run_你的时间戳
```

生成 `gripper_attempt.mp4`，默认32 SPP。此视频是**已记录物理位姿的无物理回放**，
不是重新运行物理，也不是正式两视角训练 RGB 导出。

```bash
# 仅 CPU 测试
bash isaac/run_local.sh test
# 已有全部原始资产时统一重建
bash isaac/run_local.sh build
```

正式50条采集流程仍以 `docs/COLLECTION50_TRANSPORT.md` 为准。本机未同步历史
20条、registry、冻结追加计划及其原始场景时，不启动该批量入口。

## 兼容范围与验证记录

- 2026-11-21 刚体层级修复：5.1 自建资产升级为 `canonical_physx_v2`。
  独立嵌套刚体使用 resetXformStack 与等价世界位姿，左右臂安装时同步转换这些刚体
  和固定世界锚点。已有 v1 资产可通过 `bash isaac/run_local.sh build` 原位迁移，
  无须删除整个资产目录或重新下载网格。新代码遇到未迁移 v1 会在开始物理前明确报错。
  6.2 原生导入器的分层资产不使用此次 v1→v2 迁移。
- 此修复的工作副本已通过49项CPU测试，并用本机真实网格重建左右臂：每侧22个刚体、
  19个可动关节（包含2个保留的原夹爪关节），17个必需臂手关节齐全；迁移前后所有
  刚体初始世界矩阵最大误差为0，左右安装、重复安装和导出重载后的关节两侧帧均一致。
  这些是资产和CPU验证；本会话无法访问NVIDIA设备，尚未验证本机GPU物理抓取。

- 5.1 本身使用 PhysX；不能将其 numpy/torch/warp 张量 backend 当成物理引擎。
  6.2 继续使用真实后端查询与切换接口。
- 5.1 的原生 URDF importer 与6.2的API/层级不同。本地转换器按同一锁定 URDF
  写入原烘焙器需要的 Geometry/Physics 结构，保留全惯量、COM、带符号轴、
  关节原点、有限限位和质量。固定世界锚点随桌面上的机械臂安装位姿一起移动。
- 这是新的本机资产构建。Isaac 版本、碰撞求解器与导入路径不同，因此不能将
  AutoDL 6.2 的抓取成功率直接当成本机5.1的实测成功率。
- CPU 工具复用当前 Isaac 自带 USD 原生库，不往环境里混装另一个 usd-core。
- 5.1 的 `SimulationApp.close` 不接受 `exit_code`，已做兼容，异常不标记成功。
- 本机 trimesh 4.5.1 的开口切片入口会提前导入不需要的 Shapely 封口依赖。
  本项目的无封口掌基裁切直接使用同一 `slice_faces_plane` 原语，不需要安装 Shapely。
- 2026-11-21：46项 CPU 回归全部通过，包含左右手真实 SG100 模型烘焙、
  固定基座、URDF FK/惯量、控制约束与视频编码/逐帧解码。
  其中 PiperX 层级集成测试使用临时小网格夹具，不能当作真实臂网格或接触测试。
- SG100 102个源文件已在工作副本逐字节校验；胡萝卜绿色叶片划分为5808/10000面，
  原对象几何未被替换。PiperX 下载器要求全部真实 STL 通过锁定哈希后才允许构建。
- 当前代理执行会话不能访问桌面 GPU、直接下载 PiperX 大型二进制或写回原项目。
  桌面 NVIDIA 已由用户确认正常；最终 `setup` 与 GPU 抓取验收需在桌面终端运行。
  尚未宣称本机物理抓取、渲染或完整运行已经验收通过。
