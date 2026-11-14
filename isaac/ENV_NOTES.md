# Isaac Sim 6.2 环境说明（AutoDL Ubuntu 22.04 容器）

## 安装布局

- Isaac Sim 6.2.0（pip，含 extscache 全量扩展）：`/root/autodl-tmp/env_isaaclab`（数据盘）
- Vulkan-Loader 1.4.363（源码编译）：`/opt/vulkan-1.4`（系统盘，重置实例后需重跑 setup_env.sh）
- NVIDIA 驱动 595.71.05（宿主机挂载），RTX 4090 24G，Vulkan 1.4.329

## 踩坑记录（2026-11-14，按发现顺序）

1. **扩展注册表同步失败**（`dependency solver failure`）：容器网络访问 NVIDIA 扩展注册表不稳。
   解决：安装 `isaacsim[all,extscache]==6.2.0.0`，扩展全部本地化，绕开运行时拉取。
2. **root 运行被拒**：`OMNI_KIT_ALLOW_ROOT=1`。
3. **Vulkan 完全不可用**（`vkCreateInstance failed / ERROR_INCOMPATIBLE_DRIVER`），三层原因：
   - 容器缺 GLVND `libEGL.so.1` → NVIDIA ICD `vk_icdNegotiateLoaderICDInterfaceVersion`
     直接返回 -3（VK_ERROR_INITIALIZATION_FAILED）。装 `libegl1 libglvnd0` 解决。
   - 系统 loader 1.3.204 太旧，而 Ubuntu noble 的新版预编译包要求 glibc>=2.38（jammy 是 2.35）
     → 从 KhronosGroup 源码编译 Vulkan-Loader 1.4.363。
   - mesa-vulkan-drivers（llvmpipe 软件 ICD）与 NVIDIA ICD 并存 → Isaac 报
     "Multiple Installable Client Drivers" 且可能选错设备 → `VK_DRIVER_FILES` 限定 NVIDIA。
4. **pip 下载慢/超时**：`source /etc/network_turbo` 只加速 GitHub/HF；pypi 走清华源
   `-i https://pypi.tuna.tsinghua.edu.cn/simple` + `--extra-index-url https://pypi.nvidia.com`。

## 已验证

- `vulkaninfo`：RTX 4090，apiVersion 1.4.329，driverName=NVIDIA
- 冒烟渲染（纯 Replicator API）：640×480 三通道输出，含真实阴影渐变与边缘结构（程序化验证）
- 相关脚本：`isaac/setup_env.sh`（环境修复，幂等）、`isaac/run_env.sh`（运行环境变量）
