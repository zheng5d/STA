#!/usr/bin/env bash
set -e

python "./batch_select.py" \
  --video_dir "video_dir" \
  --output_parent "key_frames_dir" 
