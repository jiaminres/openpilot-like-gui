#!/usr/bin/env bash
set -euo pipefail

cd /mnt/c/Users/13642/PycharmProjects/openpilot-like-gui
mkdir -p logs /mnt/c/Users/13642/.cache/huggingface

export HF_HOME=/mnt/c/Users/13642/.cache/huggingface
export http_proxy=http://172.20.32.1:9674
export https_proxy=http://172.20.32.1:9674
export HTTP_PROXY=http://172.20.32.1:9674
export HTTPS_PROXY=http://172.20.32.1:9674
export all_proxy=http://172.20.32.1:9674
export ALL_PROXY=http://172.20.32.1:9674
export no_proxy=localhost,127.0.0.1,::1
export NO_PROXY=localhost,127.0.0.1,::1
export HF_HUB_DISABLE_XET=1
export HF_HUB_ETAG_TIMEOUT=30
export HF_HUB_DOWNLOAD_TIMEOUT=300

python3 scripts/download_qwen36_35b_a3b.py > logs/qwen3_6_35b_a3b_download.log 2>&1
