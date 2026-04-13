import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BartConfig

from ..model.utils.polyvte_dataset import PolyVTEDataset
from ..model.utils.vatex_dataset import SPMTokenizer, VaTeXDataset, collate_vatex_train_no_causal
from ..model.main import init_sta_for_conditional_generation


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch_tensors: Tuple[Optional[torch.Tensor], ...], device: torch.device):
    non_blocking = device.type == "cuda"
    return [(x.to(device, non_blocking=non_blocking) if torch.is_tensor(x) else None) for x in batch_tensors]


def prep_model_inputs(include_video: bool, include_vit: bool, **kwargs):
    if not include_video:
        kwargs.pop("video_input", None)
        kwargs.pop("video_attention_mask", None)
    if not include_vit:
        kwargs.pop("vit_input", None)
        kwargs.pop("vit_attention_mask", None)
    return kwargs


def resolve_mode(mode: str) -> str:
    aliases = {
        "text_only": "text",
        "video_text": "video",
        "keyframes_text": "vit",
        "all": "both",
    }
    return aliases.get(mode, mode)


def build_config(args: argparse.Namespace, tokenizer: SPMTokenizer) -> BartConfig:
    return BartConfig(
        vocab_size=tokenizer.vocab_size(),
        max_position_embeddings=args.max_position_embeddings,
        encoder_layers=args.encoder_layers,
        encoder_ffn_dim=args.encoder_ffn_dim,
        encoder_attention_heads=args.encoder_attention_heads,
        encoder_layerdrop=args.encoder_layerdrop,
        encoder_input_dim=0,
        video_encoder_layers=args.video_encoder_layers,
        video_encoder_input_dim=args.video_input_dim,
        video_encoder_conformer=args.video_encoder_conformer,
        conv_depthwise_kernel_size=args.conv_depthwise_kernel_size,
        vit_encoder_layers=args.vit_encoder_layers,
        vit_encoder_input_dim=args.vit_input_dim,
        decoder_layers=args.decoder_layers,
        decoder_ffn_dim=args.decoder_ffn_dim,
        decoder_attention_heads=args.decoder_attention_heads,
        decoder_layerdrop=args.decoder_layerdrop,
        activation_function=args.activation_function,
        d_model=args.d_model,
        dropout=args.dropout,
        attention_dropout=args.attention_dropout,
        activation_dropout=args.activation_dropout,
        init_std=args.init_std,
        classifier_dropout=args.classifier_dropout,
        scale_embedding=args.scale_embedding,
        is_encoder_decoder=True,
        use_qformer=args.use_qformer,
        use_gate=args.use_gate,
        use_latent=args.use_latent,
        use_cache=args.use_cache,
        use_hss=args.use_hss,
        fusion_strategy=args.fusion_strategy,
        contrastive_loss_weight=args.contrastive_loss_weight,
        contrastive_temperature=args.contrastive_temperature,
        pad_token_id=tokenizer.pad_id(),
        bos_token_id=tokenizer.bos_id(),
        eos_token_id=tokenizer.eos_id(),
        decoder_start_token_id=tokenizer.bos_id(),
    )


def _strip_special_tokens(seq: Sequence[int], bos_id: int, eos_id: int, pad_id: int) -> List[int]:
    out: List[int] = []
    for tok in seq:
        tok = int(tok)
        if tok == eos_id:
            break
        if tok in (bos_id, pad_id):
            continue
        out.append(tok)
    return out


def _decode_batch(ids_2d: torch.Tensor, tokenizer: SPMTokenizer) -> List[str]:
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    pad_id = tokenizer.pad_id()

    texts: List[str] = []
    for row in ids_2d.tolist():
        clean = _strip_special_tokens(row, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id)
        texts.append(tokenizer.decode_ids(clean))
    return texts


def _maybe_override_from_train_args(args: argparse.Namespace) -> None:
    if not args.train_args_json:
        return

    path = Path(args.train_args_json)
    if not path.exists():
        raise FileNotFoundError(f"train_args_json not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        train_args = json.load(f)

    keys = [
        "max_position_embeddings",
        "d_model",
        "dropout",
        "attention_dropout",
        "activation_dropout",
        "classifier_dropout",
        "init_std",
        "activation_function",
        "scale_embedding",
        "encoder_layers",
        "encoder_ffn_dim",
        "encoder_attention_heads",
        "encoder_layerdrop",
        "video_encoder_layers",
        "video_input_dim",
        "video_encoder_conformer",
        "conv_depthwise_kernel_size",
        "vit_encoder_layers",
        "vit_input_dim",
        "decoder_layers",
        "decoder_ffn_dim",
        "decoder_attention_heads",
        "decoder_layerdrop",
        "use_qformer",
        "use_gate",
        "use_latent",
        "use_cache",
        "use_hss",
        "fusion_strategy",
        "contrastive_loss_weight",
        "contrastive_temperature",
    ]

    for k in keys:
        if k in train_args:
            setattr(args, k, train_args[k])


def infer(args: argparse.Namespace) -> None:
    if args.src_lang == args.tgt_lang:
        raise ValueError("src_lang and tgt_lang must be different")

    set_seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    args.mode = resolve_mode(args.mode)
    include_video = args.mode in {"video", "both"}
    include_vit = args.mode in {"vit", "both"}

    if args.strict_missing_vit:
        args.allow_missing_vit = False

    _maybe_override_from_train_args(args)

    tokenizer = SPMTokenizer(args.spm_model)
    config = build_config(args, tokenizer)
    model = init_sta_for_conditional_generation(config)

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model_path not found: {model_path}")
    sd = torch.load(model_path, map_location="cpu")
    msg = model.load_state_dict(sd, strict=args.strict_model_load)
    print(f"load_state_dict missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")

    model = model.to(device)
    model.eval()

    if args.dataset == "polyvte":
        dataset = PolyVTEDataset.from_test_args(
            test_ann=args.test_ann,
            i3d_test_dir=args.i3d_test_dir,
            vit_test_dir=args.vit_test_dir,
            tokenizer=tokenizer,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            max_video_len=args.max_video_len,
            max_text_len=args.max_text_len,
            i3d_stride=args.i3d_stride,
            vit_dim=args.vit_input_dim,
            take_last_n=args.take_last_n,
            allow_missing_vit=args.allow_missing_vit,
            keep_empty_video=args.keep_empty_video,
        )
    else:
        if not args.test_ann:
            raise ValueError("--test-ann is required")
        if not args.i3d_test_dir:
            raise ValueError("--i3d-test-dir is required")
        if not args.vit_test_dir:
            raise ValueError("--vit-test-dir is required")
        dataset = VaTeXDataset(
            ann_files=args.test_ann,
            tokenizer=tokenizer,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            i3d_dir=args.i3d_test_dir,
            vit_dir=args.vit_test_dir,
            split="test",
            include_tgt=True,
            max_video_len=args.max_video_len,
            max_text_len=args.max_text_len,
            i3d_stride=args.i3d_stride,
            vit_dim=args.vit_input_dim,
            take_last_n=args.take_last_n,
            allow_missing_vit=args.allow_missing_vit,
            keep_empty_video=args.keep_empty_video,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_vatex_train_no_causal,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0 and args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with output_path.open("w", encoding="utf-8") as fw:
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Infer"):
                v, vm, vit, vit_m, s, sm, t, _tm, cm = to_device(batch, device)

                model_inputs = prep_model_inputs(
                    include_video=include_video,
                    include_vit=include_vit,
                    input_ids=s,
                    attention_mask=sm,
                    video_input=v,
                    video_attention_mask=vm,
                    vit_input=vit,
                    vit_attention_mask=vit_m,
                    casual_attention_mask=cm,
                    num_beams=args.gen_num_beams,
                    min_length=args.gen_min_length,
                    max_length=args.gen_max_length,
                )

                out_ids = model.generate(**model_inputs)
                src_texts = _decode_batch(s, tokenizer)
                ref_texts = _decode_batch(t, tokenizer)
                pred_texts = _decode_batch(out_ids, tokenizer)

                for src, ref, pred in zip(src_texts, ref_texts, pred_texts):
                    fw.write(json.dumps({"src": src, "ref": ref, "pred": pred}, ensure_ascii=False) + "\n")
                    written += 1

    print(f"Inference done. samples={written}, output={output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for STA model (supports VATEX / PolyVTE)")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--dataset", type=str, choices=["vatex", "polyvte"], default="vatex")

    parser.add_argument("--spm-model", type=str, required=True)
    parser.add_argument("--src-lang", type=str, choices=["en", "zh"], required=True)
    parser.add_argument("--tgt-lang", type=str, choices=["en", "zh"], required=True)

    parser.add_argument("--test-ann", type=str, nargs="+", default=None)
    parser.add_argument("--i3d-test-dir", type=str, default="")
    parser.add_argument("--vit-test-dir", type=str, default="")

    parser.add_argument(
        "--mode",
        type=str,
        choices=["text", "video", "vit", "both", "text_only", "video_text", "keyframes_text", "all"],
        default="both",
    )
    parser.add_argument(
        "--fusion-strategy",
        type=str,
        choices=["no_fusion", "gate", "contrastive", "chaotic"],
        default="chaotic",
    )
    parser.add_argument("--contrastive-loss-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-temperature", type=float, default=0.07)
    parser.add_argument("--max-video-len", type=int, default=300)
    parser.add_argument("--max-text-len", type=int, default=300)
    parser.add_argument("--i3d-stride", type=int, default=4)
    parser.add_argument("--take-last-n", type=int, default=5)
    parser.add_argument("--allow-missing-vit", action="store_true", default=True)
    parser.add_argument("--strict-missing-vit", action="store_true")
    parser.add_argument("--keep-empty-video", action="store_true")

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_false", dest="pin_memory")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_false", dest="persistent_workers")
    parser.add_argument("--prefetch-factor", type=int, default=2)

    parser.add_argument("--gen-num-beams", type=int, default=5)
    parser.add_argument("--gen-max-length", type=int, default=200)
    parser.add_argument("--gen-min-length", type=int, default=0)

    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--strict-model-load", action="store_true")
    parser.add_argument("--train-args-json", type=str, default="")
    parser.add_argument("--output-jsonl", type=str, required=True)

    parser.add_argument("--max-position-embeddings", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention-dropout", type=float, default=0.0)
    parser.add_argument("--activation-dropout", type=float, default=0.0)
    parser.add_argument("--classifier-dropout", type=float, default=0.0)
    parser.add_argument("--init-std", type=float, default=0.02)
    parser.add_argument("--activation-function", type=str, default="swish")
    parser.add_argument("--scale-embedding", action="store_true")
    parser.add_argument("--no-scale-embedding", action="store_false", dest="scale_embedding")

    parser.add_argument("--encoder-layers", type=int, default=6)
    parser.add_argument("--encoder-ffn-dim", type=int, default=2048)
    parser.add_argument("--encoder-attention-heads", type=int, default=8)
    parser.add_argument("--encoder-layerdrop", type=float, default=0.0)

    parser.add_argument("--video-encoder-layers", type=int, default=6)
    parser.add_argument("--video-input-dim", type=int, default=1024)
    parser.add_argument("--video-encoder-conformer", action="store_true")
    parser.add_argument("--conv-depthwise-kernel-size", type=int, default=31)

    parser.add_argument("--vit-encoder-layers", type=int, default=6)
    parser.add_argument("--vit-input-dim", type=int, default=768)

    parser.add_argument("--decoder-layers", type=int, default=6)
    parser.add_argument("--decoder-ffn-dim", type=int, default=2048)
    parser.add_argument("--decoder-attention-heads", type=int, default=8)
    parser.add_argument("--decoder-layerdrop", type=float, default=0.0)

    parser.add_argument("--use-qformer", action="store_true")
    parser.add_argument("--use-gate", action="store_true")
    parser.add_argument("--use-latent", action="store_true")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--use-hss", action="store_true")
    parser.add_argument("--no-use-hss", action="store_false", dest="use_hss")

    parser.set_defaults(
        pin_memory=False,
        persistent_workers=False,
        use_hss=True,
        scale_embedding=True,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    return args


if __name__ == "__main__":
    infer(parse_args())
