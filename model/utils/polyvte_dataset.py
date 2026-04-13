from typing import List, Optional, Sequence, Tuple

from .vatex_dataset import SPMTokenizer, VaTeXDataset


class PolyVTEDataset(VaTeXDataset):
    """
    PolyVTE dataset wrapper.
    Reuses VaTeXDataset parsing/collate behavior while centralizing PolyVTE defaults.
    """

    @classmethod
    def resolve_test_paths(
        cls,
        test_ann: Optional[Sequence[str]],
        i3d_test_dir: str,
        vit_test_dir: str,
    ) -> Tuple[List[str], str, str]:
        ann = list(test_ann) if test_ann else []
        i3d_dir = i3d_test_dir
        vit_dir = vit_test_dir

        if not ann:
            raise ValueError("--test-ann is required")
        if not i3d_dir:
            raise ValueError("--i3d-test-dir is required")
        if not vit_dir:
            raise ValueError("--vit-test-dir is required")
        return ann, i3d_dir, vit_dir

    @classmethod
    def from_test_args(
        cls,
        *,
        test_ann: Optional[Sequence[str]],
        i3d_test_dir: str,
        vit_test_dir: str,
        tokenizer: SPMTokenizer,
        src_lang: str,
        tgt_lang: str,
        max_video_len: int,
        max_text_len: int,
        i3d_stride: int,
        vit_dim: int,
        take_last_n: int,
        allow_missing_vit: bool,
        keep_empty_video: bool,
    ) -> "PolyVTEDataset":
        ann, i3d_dir, vit_dir = cls.resolve_test_paths(test_ann, i3d_test_dir, vit_test_dir)
        return cls(
            ann_files=ann,
            tokenizer=tokenizer,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            i3d_dir=i3d_dir,
            vit_dir=vit_dir,
            split="test",
            include_tgt=True,
            max_video_len=max_video_len,
            max_text_len=max_text_len,
            i3d_stride=i3d_stride,
            vit_dim=vit_dim,
            take_last_n=take_last_n,
            allow_missing_vit=allow_missing_vit,
            keep_empty_video=keep_empty_video,
        )
