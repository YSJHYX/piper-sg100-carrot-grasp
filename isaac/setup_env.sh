#!/bin/bash
# AutoDL Ubuntu 22.04 容器上 Isaac Sim 6.2 (pip) 环境修复脚本
# 根因：容器缺 GLVND (libEGL.so.1) → NVIDIA Vulkan ICD negotiate 返回 -3；
#      系统 libvulkan1 1.3.204 过旧且新版预编译包要求 glibc>=2.38 → 源码编译 loader。
# 用法：bash isaac/setup_env.sh   （幂等，可重复执行）
set -e

echo "[1/5] 安装系统依赖（Vulkan loader/GLVND/X 库/编译工具）"
apt-get update -qq
apt-get install -y -qq libvulkan1 libegl1 libglvnd0 libglx0 libgl1 \
    libxt6 libxext6 libx11-6 vulkan-tools \
    cmake build-essential libxcb1-dev libxrandr-dev \
    libx11-xcb-dev libxkbcommon-dev libwayland-dev

echo "[2/5] 清理 mesa 软件 ICD（避免与 NVIDIA ICD 冲突导致选错渲染设备）"
mkdir -p /etc/vulkan/icd.d
cat > /etc/vulkan/icd.d/nvidia_icd.json << 'JSON'
{
    "file_format_version" : "1.0.1",
    "ICD": {
        "library_path": "libGLX_nvidia.so.0",
        "api_version" : "1.4.329"
    }
}
JSON
# 用 VK_DRIVER_FILES 只指向 NVIDIA ICD（运行时设置，见 run_env.sh）

echo "[3/5] 编译 Vulkan-Loader 1.4.363 到 /opt/vulkan-1.4（需 5 分钟，若已存在则跳过）"
if [ ! -f /opt/vulkan-1.4/lib/libvulkan.so.1 ]; then
    cd /tmp
    for pkg in Vulkan-Loader Vulkan-Headers; do
        curl -fsSL --retry 3 -o $pkg.tar.gz \
            https://codeload.github.com/KhronosGroup/$pkg/tar.gz/refs/tags/v1.4.363 \
        || echo "直连失败，请配置镜像后重试: ghfast.top/https://github.com/..."
        tar xzf $pkg.tar.gz
    done
    (cd Vulkan-Headers-1.4.363 && mkdir -p build && cd build \
     && cmake .. -DCMAKE_INSTALL_PREFIX=/opt/vulkan-1.4 > /dev/null \
     && make install > /dev/null)
    (cd Vulkan-Loader-1.4.363 && mkdir -p build && cd build \
     && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vulkan-1.4 \
        -DVULKAN_HEADERS_INSTALL_DIR=/opt/vulkan-1.4 > /dev/null \
     && make -j8 > /dev/null && make install > /dev/null)
fi
ls /opt/vulkan-1.4/lib/libvulkan.so.1 > /dev/null && echo "  loader 就绪"

echo "[4/5] 验证 Vulkan"
LD_LIBRARY_PATH=/opt/vulkan-1.4/lib VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|NVIDIA" | head -2

echo "[5/5] 完成。运行 Isaac 时的环境变量见 isaac/run_env.sh"
