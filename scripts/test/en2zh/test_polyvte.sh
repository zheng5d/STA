#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../../test/test_from_yaml.py \
  --config ../../../yamls/test_yamls/en2zh/polyvte_test-en2zh.yaml "$@"
