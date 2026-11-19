# Isaac Sim 运行环境（source 本文件或逐条 export）
export OMNI_KIT_ALLOW_ROOT=1                                # AutoDL 容器为 root
export LD_LIBRARY_PATH=/opt/vulkan-1.4/lib:$LD_LIBRARY_PATH # 自编译 Vulkan loader 1.4.363
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json    # 只用 NVIDIA ICD，排除 mesa
# 用法示例：
#   source isaac/run_env.sh
#   /root/autodl-tmp/env_isaaclab/bin/python your_script.py

# Override ENV_PYTHON to use another Isaac installation.
export ENV_PYTHON="${ENV_PYTHON:-/root/autodl-tmp/env_isaaclab/bin/python}"
