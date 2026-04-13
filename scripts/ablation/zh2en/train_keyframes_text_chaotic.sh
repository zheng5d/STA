#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../../../train/train_from_yaml.py \
  --config ../../../../yamls/train_yamls/ablation/zh2en/vatex_train-zh2en-exp06-keyframes-text-chaotic.yaml "$@"
