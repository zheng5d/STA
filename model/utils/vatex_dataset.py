import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

PAD = 0


def robust_downsample_to_8(feats: np.ndarray, feat_dim: int = 768) -> np.ndarray:
    if feats is None:
        return np.zeros((8, feat_dim), dtype=np.float32)

    feats = np.asarray(feats, dtype=np.float32)

    if feats.ndim == 3 and feats.shape[0] == 1:
        feats = feats[0]
    if feats.ndim == 1:
        feats = feats[None, :]
    if feats.ndim != 2:
        return np.zeros((8, feat_dim), dtype=np.float32)
    if len(feats) == 0:
        return np.zeros((8, feat_dim), dtype=np.float32)

    n = len(feats)
    if n >= 8:
        idx = np.linspace(0, n - 1, 8, dtype=int)
        return feats[idx].astype(np.float32)

    pad = np.repeat(feats[-1:], 8 - n, axis=0)
    return np.concatenate([feats, pad], axis=0).astype(np.float32)


def _pad_text_sequences(seqs):
    seqs = [
        (s if torch.is_tensor(s) else torch.as_tensor(s, dtype=torch.long))
        for s in seqs
    ]
    lens = [len(s) for s in seqs]
    pad = pad_sequence(seqs, batch_first=True, padding_value=PAD)
    mask = (
        torch.arange(pad.shape[1], device=pad.device)[None, :]
        < torch.tensor(lens, device=pad.device)[:, None]
    )
    return pad, mask


def _pad_video_sequences(videos):
    if videos is None or len(videos) == 0 or videos[0] is None:
        return None, None, None

    sequences = [
        (v if torch.is_tensor(v) else torch.as_tensor(v, dtype=torch.float32))
        for v in videos
    ]
    lens = [len(seq) for seq in sequences]
    pad_videos = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    t_max = pad_videos.size(1)
    padding_mask = (
        torch.arange(t_max, device=pad_videos.device)[None, :]
        < torch.tensor(lens, device=pad_videos.device)[:, None]
    )
    return pad_videos, padding_mask, lens


def _build_i3d_causal_mask(i3d_lens, tgt_lens, device):
    if i3d_lens is None:
        return None

    lens = torch.tensor(i3d_lens, device=device, dtype=torch.long)  # (B,)
    t_max = int(lens.max().item())
    l_max = max(tgt_lens)

    # (L,) -> (B, L)
    time_ratio = torch.linspace(0, 1, l_max, device=device)
    allowed = (time_ratio[None, :] * lens[:, None].float()).floor().long()
    allowed = torch.minimum(allowed, (lens[:, None] - 1).clamp_min(0))

    # Build mask by broadcasting: (B, L, T)
    t_idx = torch.arange(t_max, device=device)[None, None, :]
    causal_mask = t_idx <= allowed[:, :, None]

    # Apply i3d padding validity: (B, 1, T)
    padding_mask = t_idx < lens[:, None, None]
    causal_mask = causal_mask & padding_mask
    return causal_mask


class SPMTokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    def vocab_size(self) -> int:
        return self.sp.vocab_size()

    def bos_id(self) -> int:
        bos = self.sp.bos_id()
        return bos if bos >= 0 else 2

    def eos_id(self) -> int:
        eos = self.sp.eos_id()
        return eos if eos >= 0 else 3

    def pad_id(self) -> int:
        pad = self.sp.pad_id()
        return pad if pad >= 0 else PAD

    def encode(self, texts: Sequence[str]) -> List[List[int]]:
        return self.sp.encode(list(texts), out_type=int)

    def decode_ids(self, ids: Sequence[int]) -> str:
        return self.sp.decode(list(ids))


@dataclass
class VaTeXSample:
    i3d: torch.Tensor
    vit: torch.Tensor
    src_ids: torch.Tensor
    tgt_ids: Optional[torch.Tensor]
    meta: Dict[str, str]


class VaTeXDataset(Dataset):
    """
    通用 VATEX 数据集处理类，兼容训练/验证/推理。

    输出:
    - include_tgt=True: (i3d, vit, src_ids, tgt_ids)
    - include_tgt=False: (i3d, vit, src_ids, meta)
    """

    def __init__(
        self,
        ann_files: Sequence[str],
        tokenizer: SPMTokenizer,
        src_lang: str,
        tgt_lang: Optional[str],
        i3d_dir: str,
        vit_dir: str,
        split: str = "train",
        include_tgt: bool = True,
        max_video_len: int = 300,
        max_text_len: int = 300,
        i3d_stride: int = 4,
        vit_dim: int = 768,
        take_last_n: int = 5,
        allow_missing_vit: bool = True,
        keep_empty_video: bool = False,
        filter_bad_unicode: bool = True,
        verbose: bool = True,
    ):
        self.tokenizer = tokenizer
        self.src_field = "enCap" if src_lang == "en" else "chCap"
        self.tgt_field = ("enCap" if tgt_lang == "en" else "chCap") if tgt_lang else None
        self.i3d_dir = Path(i3d_dir)
        self.vit_dir = Path(vit_dir)
        self.split = split
        self.include_tgt = include_tgt

        self.max_video_len = max_video_len
        self.max_text_len = max_text_len
        self.i3d_stride = i3d_stride
        self.vit_dim = vit_dim
        self.take_last_n = take_last_n
        self.allow_missing_vit = allow_missing_vit
        self.keep_empty_video = keep_empty_video
        self.filter_bad_unicode = filter_bad_unicode

        self.samples: List[VaTeXSample] = []
        self.stats: Dict[str, int] = {
            "items": 0,
            "missing_i3d": 0,
            "bad_i3d": 0,
            "missing_or_bad_vit": 0,
            "empty_after_stride": 0,
            "too_long_video": 0,
            "missing_caps": 0,
            "too_long_text": 0,
            "filtered_bad_unicode": 0,
            "saved": 0,
        }

        for ann_path in ann_files:
            self._load_annotation(Path(ann_path), verbose=verbose)

        if verbose:
            print(f"[VaTeXDataset:{self.split}] loaded {len(self.samples)} samples; stats={self.stats}")

    def _load_annotation(self, ann_path: Path, verbose: bool = True) -> None:
        if not ann_path.exists():
            raise FileNotFoundError(f"annotation file not found: {ann_path}")

        with ann_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)

        iterator = tqdm(raw_data, desc=f"Loading {ann_path.name}") if verbose else raw_data
        for item in iterator:
            self.stats["items"] += 1

            video_id = str(item.get("videoID", "")).strip()
            if not video_id:
                self.stats["missing_i3d"] += 1
                continue

            i3d_path = self.i3d_dir / f"{video_id}.npy"
            if not i3d_path.exists():
                self.stats["missing_i3d"] += 1
                continue

            try:
                i3d_feats = np.load(i3d_path)
            except Exception:
                self.stats["bad_i3d"] += 1
                continue

            i3d_feats = np.asarray(i3d_feats, dtype=np.float32)
            if i3d_feats.ndim == 3 and i3d_feats.shape[0] == 1:
                i3d_feats = i3d_feats[0]
            if i3d_feats.ndim != 2:
                self.stats["bad_i3d"] += 1
                continue

            i3d_feats = i3d_feats[:: self.i3d_stride]
            if len(i3d_feats) == 0:
                self.stats["empty_after_stride"] += 1
                if not self.keep_empty_video:
                    continue
            if len(i3d_feats) > self.max_video_len:
                self.stats["too_long_video"] += 1
                continue

            vit_id = video_id[:11]
            vit_path = self.vit_dir / f"{vit_id}.npy"
            vit_feats = self._load_vit(vit_path)
            if vit_feats is None:
                if self.allow_missing_vit:
                    vit_feats = np.zeros((8, self.vit_dim), dtype=np.float32)
                else:
                    self.stats["missing_or_bad_vit"] += 1
                    continue
            i3d_tensor = torch.from_numpy(i3d_feats.astype(np.float32)).contiguous()
            vit_tensor = torch.from_numpy(vit_feats.astype(np.float32)).contiguous()

            src_texts = self._extract_text_list(item.get(self.src_field))
            if not src_texts:
                self.stats["missing_caps"] += 1
                continue

            if self.include_tgt:
                if self.tgt_field is None:
                    raise ValueError("tgt_lang is required when include_tgt=True")
                tgt_texts = self._extract_text_list(item.get(self.tgt_field))
                if not tgt_texts:
                    self.stats["missing_caps"] += 1
                    continue

                src_texts = src_texts[-self.take_last_n :]
                tgt_texts = tgt_texts[-self.take_last_n :]
                n_pairs = min(len(src_texts), len(tgt_texts))
                src_tok = self.tokenizer.encode(src_texts[:n_pairs])
                tgt_tok = self.tokenizer.encode(tgt_texts[:n_pairs])

                for src_text, tgt_text, src_ids, tgt_ids in zip(src_texts[:n_pairs], tgt_texts[:n_pairs], src_tok, tgt_tok):
                    # Align old code behavior: only filter the Chinese-side sentence containing "⁇".
                    zh_side_text = src_text if self.src_field == "chCap" else (tgt_text if self.tgt_field == "chCap" else "")
                    if self.filter_bad_unicode and "⁇" in zh_side_text:
                        self.stats["filtered_bad_unicode"] += 1
                        continue

                    src_ids = [self.tokenizer.bos_id()] + src_ids + [self.tokenizer.eos_id()]
                    tgt_ids = [self.tokenizer.bos_id()] + tgt_ids + [self.tokenizer.eos_id()]

                    if len(src_ids) > self.max_text_len or len(tgt_ids) > self.max_text_len:
                        self.stats["too_long_text"] += 1
                        continue

                    self.samples.append(
                        VaTeXSample(
                            i3d=i3d_tensor,
                            vit=vit_tensor,
                            src_ids=torch.as_tensor(src_ids, dtype=torch.long),
                            tgt_ids=torch.as_tensor(tgt_ids, dtype=torch.long),
                            meta={"video_id": video_id, "split": self.split},
                        )
                    )
                    self.stats["saved"] += 1
            else:
                src_texts = src_texts[-self.take_last_n :]
                src_tok = self.tokenizer.encode(src_texts)
                for src_text, src_ids in zip(src_texts, src_tok):
                    if self.filter_bad_unicode and self.src_field == "chCap" and "⁇" in src_text:
                        self.stats["filtered_bad_unicode"] += 1
                        continue

                    src_ids = [self.tokenizer.bos_id()] + src_ids + [self.tokenizer.eos_id()]
                    if len(src_ids) > self.max_text_len:
                        self.stats["too_long_text"] += 1
                        continue

                    self.samples.append(
                        VaTeXSample(
                            i3d=i3d_tensor,
                            vit=vit_tensor,
                            src_ids=torch.as_tensor(src_ids, dtype=torch.long),
                            tgt_ids=None,
                            meta={"video_id": video_id, "split": self.split},
                        )
                    )
                    self.stats["saved"] += 1

    def _extract_text_list(self, value) -> List[str]:
        if isinstance(value, list):
            return [str(x).strip() for x in value if isinstance(x, str) and x.strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _load_vit(self, vit_path: Path) -> Optional[np.ndarray]:
        if not vit_path.exists():
            return None
        try:
            vit_feats = np.load(vit_path)
        except Exception:
            return None
        vit_feats = robust_downsample_to_8(vit_feats, feat_dim=self.vit_dim)
        return vit_feats.astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        if self.include_tgt:
            return item.i3d, item.vit, item.src_ids, item.tgt_ids
        return item.i3d, item.vit, item.src_ids, item.meta


def collate_vatex_train(batch):
    i3d_videos, vit_videos, src, tgt = zip(*batch)

    pad_i3d, i3d_padding_mask, i3d_lens = _pad_video_sequences(i3d_videos)
    pad_vit, vit_mask, _ = _pad_video_sequences(vit_videos)
    pad_src, src_mask = _pad_text_sequences(src)
    pad_tgt, tgt_mask = _pad_text_sequences(tgt)

    tgt_lens = [len(s) for s in tgt]
    i3d_causal_mask = None
    if i3d_lens is not None:
        i3d_causal_mask = _build_i3d_causal_mask(i3d_lens, tgt_lens, device=pad_i3d.device)

    return (
        pad_i3d,
        i3d_padding_mask,
        pad_vit,
        vit_mask,
        pad_src,
        src_mask,
        pad_tgt,
        tgt_mask,
        i3d_causal_mask,
    )


def collate_vatex_train_no_causal(batch):
    """
    与 collate_vatex_train 相同，但不构建 i3d causal mask（更快）。
    返回结构保持 9 项，最后一项固定为 None，便于训练脚本复用同一解包逻辑。
    """
    i3d_videos, vit_videos, src, tgt = zip(*batch)

    pad_i3d, i3d_padding_mask, _ = _pad_video_sequences(i3d_videos)
    pad_vit, vit_mask, _ = _pad_video_sequences(vit_videos)
    pad_src, src_mask = _pad_text_sequences(src)
    pad_tgt, tgt_mask = _pad_text_sequences(tgt)

    return (
        pad_i3d,
        i3d_padding_mask,
        pad_vit,
        vit_mask,
        pad_src,
        src_mask,
        pad_tgt,
        tgt_mask,
        None,
    )


def _generate_mask(size: int, lens: List[int]) -> torch.Tensor:
    mask = torch.ones((len(lens), size), dtype=torch.long)
    for i, l in enumerate(lens):
        mask[i, l:] = 0
    return mask


def collate_vatex_infer(batch):
    """
    输入样本格式: (i3d, vit, src_ids, meta)
    输出:
    - pad_i3d, i3d_mask
    - pad_vit, vit_mask
    - pad_src, src_mask
    - metas
    """
    i3d_list, vit_list, src_list, metas = zip(*batch)

    i3d_tensors = [(x if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float32)) for x in i3d_list]
    vit_tensors = [(x if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float32)) for x in vit_list]
    src_tensors = [(x if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.long)) for x in src_list]

    i3d_lens = [x.size(0) for x in i3d_tensors]
    vit_lens = [x.size(0) for x in vit_tensors]
    src_lens = [x.size(0) for x in src_tensors]

    pad_i3d = pad_sequence(i3d_tensors, batch_first=True, padding_value=0.0)
    pad_vit = pad_sequence(vit_tensors, batch_first=True, padding_value=0.0)
    pad_src = pad_sequence(src_tensors, batch_first=True, padding_value=PAD)

    i3d_mask = _generate_mask(pad_i3d.size(1), i3d_lens)
    vit_mask = _generate_mask(pad_vit.size(1), vit_lens)
    src_mask = _generate_mask(pad_src.size(1), src_lens)

    return pad_i3d, i3d_mask, pad_vit, vit_mask, pad_src, src_mask, list(metas)
