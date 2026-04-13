#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=1
python3 ../../../test/test_from_yaml.py \
  --config ../../../yamls/test_yamls/en2zh/vatex_test-en2zh.yaml "$@"
