import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BartConfig

from ..model.utils.vatex_dataset import (
    SPMTokenizer,
    VaTeXDataset,
    collate_vatex_train,
    collate_vatex_train_no_causal,
)
from ..model.main import init_sta_for_conditional_generation


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch_tensors: Tuple[Optional[torch.Tensor], ...], device: torch.device):
    non_blocking = (device.type == 'cuda')
    return [(x.to(device, non_blocking=non_blocking) if torch.is_tensor(x) else None) for x in batch_tensors]


def prep_model_inputs(include_video: bool, include_vit: bool, **kwargs):
    if not include_video:
        kwargs.pop('video_input', None)
        kwargs.pop('video_attention_mask', None)
    if not include_vit:
        kwargs.pop('vit_input', None)
        kwargs.pop('vit_attention_mask', None)
    return kwargs


def resolve_mode(mode: str) -> str:
    aliases = {
        'text_only': 'text',
        'video_text': 'video',
        'keyframes_text': 'vit',
        'all': 'both',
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


def evaluate(
    model,
    tokenizer: SPMTokenizer,
    dataloader: DataLoader,
    device: torch.device,
    include_video: bool,
    include_vit: bool,
    gen_num_beams: int,
    gen_max_length: int,
    gen_min_length: int,
    use_causal_mask: bool,
) -> float:
    try:
        from nltk.translate.chrf_score import corpus_chrf
    except Exception as exc:
        raise RuntimeError('nltk is required for validation chrF, please install nltk') from exc

    model.eval()
    total_score = 0.0
    total_segs = 0.0

    with torch.no_grad():
        for data in tqdm(dataloader, desc='Validate', leave=False):
            v, vm, vit, vit_m, s, sm, t, tm, cm = to_device(data, device)

            model_inputs = prep_model_inputs(
                include_video=include_video,
                include_vit=include_vit,
                input_ids=s,
                attention_mask=sm,
                video_input=v,
                video_attention_mask=vm,
                vit_input=vit,
                vit_attention_mask=vit_m,
                casual_attention_mask=cm if use_causal_mask else None,
                num_beams=gen_num_beams,
                min_length=gen_min_length,
                max_length=gen_max_length,
            )

            output_ids = model.generate(**model_inputs)
            pred_texts = tokenizer.sp.decode(output_ids.tolist())
            ref_texts = tokenizer.sp.decode(t.tolist())

            if isinstance(pred_texts, str):
                pred_texts = [pred_texts]
            if isinstance(ref_texts, str):
                ref_texts = [ref_texts]

            total_score += corpus_chrf(pred_texts, ref_texts)
            total_segs += s.shape[0] / dataloader.batch_size

            # Ensure per-batch generation buffers are released promptly.
            del output_ids, model_inputs, pred_texts, ref_texts

    return total_score / max(total_segs, 1e-8)


def train(args: argparse.Namespace) -> None:
    if args.src_lang == args.tgt_lang:
        raise ValueError('src_lang and tgt_lang must be different')

    set_seed(args.seed)

    if torch.cuda.is_available() and args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))

    args.mode = resolve_mode(args.mode)
    include_video = args.mode in {'video', 'both'}
    include_vit = args.mode in {'vit', 'both'}

    if args.legacy_speed_profile:
        # Align with original project behavior: preloaded dataset + single-process dataloader.
        if args.num_workers != 0:
            print(f'[Legacy Speed] override num_workers {args.num_workers} -> 0')
        args.num_workers = 0
        args.pin_memory = False
        args.persistent_workers = False
        if args.amp:
            print('[Legacy Speed] override amp True -> False')
            args.amp = False
        if not args.use_causal_mask:
            print('[Legacy Speed] override use_causal_mask False -> True')
            args.use_causal_mask = True
        if args.grad_accum_steps != 1:
            print(f'[Legacy Speed] override grad_accum_steps {args.grad_accum_steps} -> 1')
        args.grad_accum_steps = 1
        if args.grad_clip != 0.0:
            print(f'[Legacy Speed] override grad_clip {args.grad_clip} -> 0.0')
        args.grad_clip = 0.0
        if args.optimizer != 'adam':
            print(f'[Legacy Speed] override optimizer {args.optimizer} -> adam')
        args.optimizer = 'adam'

    collate_fn = collate_vatex_train if args.use_causal_mask else collate_vatex_train_no_causal

    if args.num_workers > 0:
        print(f'[Perf] DataLoader workers={args.num_workers}, pin_memory={args.pin_memory}, persistent_workers={args.persistent_workers}')
    else:
        print('[Perf] DataLoader workers=0 (single-process loading)')

    tokenizer = SPMTokenizer(args.spm_model)
    config = build_config(args, tokenizer)
    model = init_sta_for_conditional_generation(config)

    if args.load_model and Path(args.load_model).exists():
        print(f'Loading model weights from {args.load_model}')
        sd = torch.load(args.load_model, map_location='cpu')
        msg = model.load_state_dict(sd, strict=False)
        print(f'load_state_dict missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}')

    model = model.to(device)
    if args.compile_model and hasattr(torch, 'compile'):
        model = torch.compile(model)  # type: ignore[assignment]

    train_dataset = VaTeXDataset(
        ann_files=args.train_ann,
        tokenizer=tokenizer,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        i3d_dir=args.i3d_train_dir,
        vit_dir=args.vit_train_dir,
        split='train',
        include_tgt=True,
        max_video_len=args.max_video_len,
        max_text_len=args.max_text_len,
        i3d_stride=args.i3d_stride,
        vit_dim=args.vit_input_dim,
        take_last_n=args.take_last_n,
        allow_missing_vit=args.allow_missing_vit,
        keep_empty_video=args.keep_empty_video,
        filter_bad_unicode=args.filter_bad_unicode,
    )

    val_dataset = VaTeXDataset(
        ann_files=args.val_ann,
        tokenizer=tokenizer,
        src_lang=args.src_lang,
        tgt_lang=args.tgt_lang,
        i3d_dir=args.i3d_val_dir,
        vit_dir=args.vit_val_dir,
        split='val',
        include_tgt=True,
        max_video_len=args.max_video_len,
        max_text_len=args.max_text_len,
        i3d_stride=args.i3d_stride,
        vit_dim=args.vit_input_dim,
        take_last_n=args.take_last_n,
        allow_missing_vit=args.allow_missing_vit,
        keep_empty_video=args.keep_empty_video,
        filter_bad_unicode=args.filter_bad_unicode,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0 and args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=args.drop_last,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0 and args.persistent_workers),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        no_decay = ['bias', 'LayerNorm.weight']
        grouped_params = [
            {
                'params': [p for n, p in model.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)],
                'weight_decay': args.weight_decay,
            },
            {
                'params': [p for n, p in model.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)],
                'weight_decay': 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(
            grouped_params,
            lr=args.lr,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
        )

    scaler = GradScaler('cuda', enabled=(args.amp and device.type == 'cuda'))

    save_dir = Path(args.save_dir) / args.exp_name
    save_dir.mkdir(parents=True, exist_ok=True)

    with (save_dir / 'train_args.json').open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    best_score = -math.inf
    best_state = None
    early_stop_counter = 0
    global_step = 0
    pad_id = tokenizer.pad_id()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')
        if args.legacy_speed_profile:
            optimizer.zero_grad()
        else:
            optimizer.zero_grad(set_to_none=True)

        for step, data in enumerate(pbar, start=1):
            v, vm, vit, vit_m, s, sm, t, tm, cm = to_device(data, device)
            # Old project behavior kept PAD tokens in loss instead of masking them out.
            labels = t if args.legacy_speed_profile else t.masked_fill(t == pad_id, -100)

            model_inputs = prep_model_inputs(
                include_video=include_video,
                include_vit=include_vit,
                input_ids=s,
                attention_mask=sm,
                video_input=v,
                video_attention_mask=vm,
                vit_input=vit,
                vit_attention_mask=vit_m,
                casual_attention_mask=cm if args.use_causal_mask else None,
                labels=labels,
                decoder_attention_mask=tm,
                use_cache=False,
            )

            if args.legacy_speed_profile:
                out = model(**model_inputs)
                loss = out.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                batch_loss = loss.item()
            else:
                with autocast(device_type=device.type, enabled=(args.amp and device.type == 'cuda')):
                    out = model(**model_inputs)
                    loss = out.loss / args.grad_accum_steps

                scaler.scale(loss).backward()

                if step % args.grad_accum_steps == 0:
                    if args.grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                batch_loss = loss.item() * args.grad_accum_steps
            running_loss += batch_loss
            seen += 1

            if seen % args.log_every == 0:
                pbar.set_postfix({'loss': f'{running_loss / seen:.4f}', 'gs': global_step})

        train_loss = running_loss / max(seen, 1)
        print(f'[Epoch {epoch}] train_loss={train_loss:.6f}')

        if epoch % args.val_every == 0:
            val_chrf = evaluate(
                model=model,
                tokenizer=tokenizer,
                dataloader=val_loader,
                device=device,
                include_video=include_video,
                include_vit=include_vit,
                gen_num_beams=args.gen_num_beams,
                gen_max_length=args.gen_max_length,
                gen_min_length=args.gen_min_length,
                use_causal_mask=args.use_causal_mask,
            )
            print(f'[Epoch {epoch}] val_chrF={val_chrf:.6f}')

            if args.save_last:
                torch.save(model.state_dict(), save_dir / 'last_model.pt')

            if val_chrf > best_score:
                best_score = val_chrf
                early_stop_counter = 0
                # Keep best checkpoint on CPU to avoid persistent GPU memory growth.
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ckpt_best = save_dir / 'best_model.pt'
                torch.save(model.state_dict(), ckpt_best)
                print(f'[Epoch {epoch}] New best chrF={best_score:.6f}, saved to {ckpt_best}')
            else:
                early_stop_counter += 1
                print(f'[Epoch {epoch}] No improvement, early_stop_counter={early_stop_counter}/{args.early_stop}')

            if device.type == 'cuda':
                # Release cached blocks after validation/generation phase.
                torch.cuda.empty_cache()

            if args.early_stop > 0 and early_stop_counter >= args.early_stop:
                print('Early stopping triggered')
                break

    if best_state is not None and args.load_best_at_end:
        model.load_state_dict(best_state)

    final_path = save_dir / 'final_model.pt'
    torch.save(model.state_dict(), final_path)
    print(f'Training completed. best_chrF={best_score:.6f}, final_model={final_path}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train STA model for VATEX only')

    parser.add_argument('--exp-name', type=str, default='sta_vatex')
    parser.add_argument('--save-dir', type=str, default='outputs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='')

    parser.add_argument('--spm-model', type=str, required=True)
    parser.add_argument('--src-lang', type=str, choices=['en', 'zh'], default='en')
    parser.add_argument('--tgt-lang', type=str, choices=['en', 'zh'], default='zh')

    parser.add_argument('--train-ann', type=str, nargs='+', required=True)
    parser.add_argument('--val-ann', type=str, nargs='+', required=True)
    parser.add_argument('--i3d-train-dir', type=str, required=True)
    parser.add_argument('--i3d-val-dir', type=str, required=True)
    parser.add_argument('--vit-train-dir', type=str, required=True)
    parser.add_argument('--vit-val-dir', type=str, required=True)

    parser.add_argument('--max-video-len', type=int, default=300)
    parser.add_argument('--max-text-len', type=int, default=300)
    parser.add_argument('--i3d-stride', type=int, default=4)
    parser.add_argument('--take-last-n', type=int, default=5)
    parser.add_argument('--allow-missing-vit', action='store_true', default=True)
    parser.add_argument('--strict-missing-vit', action='store_true')
    parser.add_argument('--keep-empty-video', action='store_true')
    parser.add_argument('--filter-bad-unicode', action='store_true')
    parser.add_argument('--no-filter-bad-unicode', action='store_false', dest='filter_bad_unicode')

    parser.add_argument(
        '--mode',
        type=str,
        choices=['text', 'video', 'vit', 'both', 'text_only', 'video_text', 'keyframes_text', 'all'],
        default='both',
    )
    parser.add_argument(
        '--fusion-strategy',
        type=str,
        choices=['no_fusion', 'gate', 'contrastive', 'chaotic'],
        default='chaotic',
    )
    parser.add_argument('--contrastive-loss-weight', type=float, default=0.1)
    parser.add_argument('--contrastive-temperature', type=float, default=0.07)
    parser.add_argument('--use-causal-mask', action='store_true')
    parser.add_argument('--no-causal-mask', action='store_false', dest='use_causal_mask')

    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--val-batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--adam-beta1', type=float, default=0.9)
    parser.add_argument('--adam-beta2', type=float, default=0.999)
    parser.add_argument('--adam-eps', type=float, default=1e-8)
    parser.add_argument('--optimizer', type=str, choices=['adam', 'adamw'], default='adam')
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--grad-accum-steps', type=int, default=1)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--no-amp', action='store_false', dest='amp')

    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--pin-memory', action='store_true')
    parser.add_argument('--no-pin-memory', action='store_false', dest='pin_memory')
    parser.add_argument('--persistent-workers', action='store_true')
    parser.add_argument('--no-persistent-workers', action='store_false', dest='persistent_workers')
    parser.add_argument('--prefetch-factor', type=int, default=2)
    parser.add_argument('--drop-last', action='store_true')
    parser.add_argument('--cudnn-benchmark', action='store_true')
    parser.add_argument('--allow-tf32', action='store_true')
    parser.add_argument('--compile-model', action='store_true')

    parser.add_argument('--val-every', type=int, default=1)
    parser.add_argument('--early-stop', type=int, default=20)
    parser.add_argument('--gen-num-beams', type=int, default=5)
    parser.add_argument('--gen-max-length', type=int, default=200)
    parser.add_argument('--gen-min-length', type=int, default=0)

    parser.add_argument('--load-model', type=str, default='')
    parser.add_argument('--save-last', action='store_true')
    parser.add_argument('--load-best-at-end', action='store_true')
    parser.add_argument('--log-every', type=int, default=20)

    parser.add_argument('--max-position-embeddings', type=int, default=512)
    parser.add_argument('--d-model', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--attention-dropout', type=float, default=0.0)
    parser.add_argument('--activation-dropout', type=float, default=0.0)
    parser.add_argument('--classifier-dropout', type=float, default=0.0)
    parser.add_argument('--init-std', type=float, default=0.02)
    parser.add_argument('--activation-function', type=str, default='swish')
    parser.add_argument('--scale-embedding', action='store_true')
    parser.add_argument('--no-scale-embedding', action='store_false', dest='scale_embedding')

    parser.add_argument('--encoder-layers', type=int, default=6)
    parser.add_argument('--encoder-ffn-dim', type=int, default=2048)
    parser.add_argument('--encoder-attention-heads', type=int, default=8)
    parser.add_argument('--encoder-layerdrop', type=float, default=0.0)

    parser.add_argument('--video-encoder-layers', type=int, default=6)
    parser.add_argument('--video-input-dim', type=int, default=1024)
    parser.add_argument('--video-encoder-conformer', action='store_true')
    parser.add_argument('--conv-depthwise-kernel-size', type=int, default=31)

    parser.add_argument('--vit-encoder-layers', type=int, default=6)
    parser.add_argument('--vit-input-dim', type=int, default=768)

    parser.add_argument('--decoder-layers', type=int, default=6)
    parser.add_argument('--decoder-ffn-dim', type=int, default=2048)
    parser.add_argument('--decoder-attention-heads', type=int, default=8)
    parser.add_argument('--decoder-layerdrop', type=float, default=0.0)

    parser.add_argument('--use-qformer', action='store_true')
    parser.add_argument('--use-gate', action='store_true')
    parser.add_argument('--use-latent', action='store_true')
    parser.add_argument('--use-cache', action='store_true')
    parser.add_argument('--use-hss', action='store_true')
    parser.add_argument('--no-use-hss', action='store_false', dest='use_hss')
    parser.add_argument('--legacy-speed-profile', action='store_true')
    parser.add_argument('--no-legacy-speed-profile', action='store_false', dest='legacy_speed_profile')

    parser.set_defaults(
        pin_memory=True,
        persistent_workers=True,
        legacy_speed_profile=True,
        use_causal_mask=True,
        amp=False,
        use_hss=True,
        scale_embedding=True,
        filter_bad_unicode=True,
    )

    args = parser.parse_args()

    if args.strict_missing_vit:
        args.allow_missing_vit = False

    if args.grad_accum_steps < 1:
        raise ValueError('--grad-accum-steps must be >= 1')
    if args.batch_size < 1 or args.val_batch_size < 1:
        raise ValueError('batch sizes must be >= 1')

    return args


if __name__ == '__main__':
    train(parse_args())
