#!/usr/bin/env bash

set -e

PROJECT_ROOT="path/to/project"
DATA_ROOT="path/to/dataset"
OUTPUT_ROOT="path/to/output/STA_i3d_Feature"
# download from https://huggingface.co/CarrotBu/I3d/blob/main/rgb_imagenet.pt
WEIGHT_PATH="path/to/checkpoints/rgb_imagenet.pt"

python "./batch_extract_i3d.py" \
  --input_dir "video_dir" \
  --output_dir "i3d_dir" \
  --weight_path "model_path" 

