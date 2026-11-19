# 容器运行环境

当前使用 `/root/autodl-tmp/env_isaaclab/bin/python`，Isaac Sim 6.2，RTX 4090。
`run_env.sh` 设置root运行、NVIDIA Vulkan ICD、自编译loader和ENV_PYTHON。
`setup_env.sh` 是环境修复脚本，不需要每次运行。

宿主驱动以 `nvidia-smi` 和实际帧检查为准，不以旧实例记录推定当前渲染正常或失效。
绕过版本检查不修复驱动。NGX错误也不能单独证明RGB渲染完全失效。

当前物理尝试与视频渲染分进程：先记录实际刚体位姿，再移除物理API后回放。
这不是已验收的VLA同步采集管线。不要在物理录制中直接设置手指关节位置、
附着萝卜或关闭桌面碰撞来制造成功。
