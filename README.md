# Seeing Through Ambiguity (STA)

Official codebase for:

**Seeing Through Ambiguity: Effective Video-guided Machine Translation via Chaotic Fusion and Causally Aligned Spatio-temporal Attention**

- Venue: ACM Multimedia 2025 (pp. 4837-4845)
- Paper (DOI): https://doi.org/10.1145/3746027.3755633
- DBLP: https://dblp.org/rec/conf/mm/ZhengL025
- Dataset: PolyVTE (https://github.com/zheng5d/PolyVTE.git)

## Framework

![STA framework](assets/STA_framework.png)

> Original vector/PDF figure: [assets/STA_framework.pdf](assets/STA_framework.pdf)

## Overview

This repository implements a video-guided machine translation framework for resolving semantic ambiguity by jointly modeling:

- text features
- motion features (video / I3D)
- keyframe spatial features (ViT)

Core ideas from the paper reflected in this codebase:

1. **Chaotic Fusion** for robust multimodal integration.
2. **Causally Aligned Spatio-temporal Attention** for better visual-text alignment under ambiguity.

## Quick Start

```bash
conda activate vmt
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Repository Structure

```text
STA/
├── model/               # STA model components (including dataset modules in model/utils)
├── train/               # training entrypoints
├── test/                # inference entrypoints
├── evaluation/          # BLEU / METEOR / COMET evaluation
├── data_process/        # keyframe/I3D/ViT/SPM preprocessing
├── scripts/             # launcher scripts
└── yamls/               # config files (path placeholders)
```

## Data Preparation

- Keyframe extraction: `data_process/keyframe_select/`
- I3D feature extraction: `data_process/extract_i3d/`
- ViT feature extraction: `data_process/extract_vit/`
- SentencePiece corpus/model tools: `data_process/prepare_spm/`

## Train

```bash
python -m STA.train.train_from_yaml \
  --config yamls/train_yamls/en2zh/vatex_train-en2zh.yaml
```

Or use scripts:

```bash
cd scripts/train/en2zh
bash train_vatex.sh
```

## Ablation Experiments

After your directory update, ablation launchers and configs are organized as:

- scripts: `scripts/ablation/en2zh/`, `scripts/ablation/zh2en/`
- yamls: `yamls/ablation_yamls/en2zh/`, `yamls/ablation_yamls/zh2en/`

Example:

```bash
cd scripts/ablation/en2zh
bash train_no_fusion_all.sh
```

## Inference

```bash
python -m STA.test.test_from_yaml \
  --config yamls/test_yamls/en2zh/vatex_test-en2zh.yaml
```

Or use scripts:

```bash
cd scripts/test/en2zh
bash test_vatex.sh
```

## Evaluation

```bash
python evaluation/evaluation.py \
  --input path/to/pred.jsonl \
  --src_lang en \
  --tgt_lang zh \
  --sp_model spm_model.model \
  --comet_model comet_model.ckpt
```

Or use script:

```bash
cd scripts/eval
bash evaluation.sh
```

## Configuration Notes

- YAML files in `yamls/` use placeholder paths. Replace with local paths before running.
- Optional env vars:
  - `STA_QFORMER_MODEL` (default: `bert-base-uncased`)
  - `NLTK_DATA_ROOT` (default: `./nltk_data`)

## Citation

```bibtex
@inproceedings{zheng2025seeing,
  title={Seeing Through Ambiguity: Effective Video-guided Machine Translation via Chaotic Fusion and Causally Aligned Spatio-temporal Attention},
  author={Zheng, Jiawei and Liu, Feiyan and Wang, Xiaoli},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia (ACM MM)},
  pages={4837--4845},
  year={2025},
  doi={10.1145/3746027.3755633}
}
```
