# Isaac Sim 运行环境（source 本文件或逐条 export）
if [[ "$(id -u)" == 0 ]]; then
    export OMNI_KIT_ALLOW_ROOT=1
fi
# Only use the container's custom loader when that installation exists.
if [[ -d /opt/vulkan-1.4/lib && -f /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    export LD_LIBRARY_PATH="/opt/vulkan-1.4/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
fi
# 用法示例：
#   source isaac/run_env.sh
#   /root/autodl-tmp/env_isaaclab/bin/python your_script.py

# Override ENV_PYTHON to use another Isaac installation.
if [[ -z "${ENV_PYTHON:-}" ]]; then
    if [[ -x "$HOME/miniconda3/envs/isaaclab/bin/python" ]]; then
        export ENV_PYTHON="$HOME/miniconda3/envs/isaaclab/bin/python"
    else
        export ENV_PYTHON=/root/autodl-tmp/env_isaaclab/bin/python
    fi
fi
