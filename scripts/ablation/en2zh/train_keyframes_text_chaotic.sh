#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../../../train/train_from_yaml.py \
  --config ../../../../yamls/train_yamls/ablation/en2zh/vatex_train-en2zh-exp06-keyframes-text-chaotic.yaml "$@"
