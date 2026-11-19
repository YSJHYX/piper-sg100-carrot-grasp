set -e
base=/root/autodl-tmp/carrot-export-tools
mkdir -p "$base/lerobot-src"
/root/autodl-tmp/env_isaaclab/bin/python -m venv --system-site-packages "$base/venv"
printf '%s\n' /root/autodl-tmp/env_isaaclab/lib/python3.12/site-packages > "$base/venv/lib/python3.12/site-packages/isaac_shared_packages.pth"
curl -fL --retry 2 --connect-timeout 15 --max-time 180 https://codeload.github.com/huggingface/lerobot/tar.gz/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5 -o "$base/lerobot.tar.gz"
tar -xzf "$base/lerobot.tar.gz" --strip-components=1 -C "$base/lerobot-src"
"$base/venv/bin/python" -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple 'datasets==3.6.0' 'huggingface-hub==0.35.3' 'av==15.1.0' 'einops==0.8.1' 'jsonlines==4.0.0' 'draccus==0.10.0' 'termcolor==2.5.0' 'deepdiff==8.6.1' 'pyserial==3.5'
"$base/venv/bin/python" -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --no-deps -e "$base/lerobot-src"
"$base/venv/bin/python" -c 'from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; print("LEROBOT_IMPORT_OK")'
