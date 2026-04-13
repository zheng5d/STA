#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 ../../evaluation/evaluation.py \
  --input path/to/pred.jsonl \
  --src_lang en \
  --tgt_lang zh \
  --sp_model spm_model.model \
  --comet_model comet_model.ckpt "$@"
