#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 ../../../test/test_from_yaml.py \
  --config ../../../yamls/test_yamls/zh2en/polyvte_test-zh2en.yaml "$@"
