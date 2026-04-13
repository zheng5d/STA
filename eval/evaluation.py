#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import traceback
from typing import Any, Dict, List

from metrics.bleu_metrics import evaluate_bleu
from metrics.comet_metrics import evaluate_comet, load_comet_model
from metrics.meteor_metrics import evaluate_meteor


def _norm_text(x: Any) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = str(x)
    return x.strip()


def append_error_log(log_path: str, msg: str) -> None:
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg.rstrip() + "\n")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise ValueError(f"Invalid JSON at {path}:{i}: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(f"Line {i} in {path} is not a JSON object")
            rows.append(obj)
    return rows


def read_eval_jsonl(path: str, pred_key: str, ref_key: str, src_key: str) -> List[Dict[str, str]]:
    raw = read_jsonl(path)

    out: List[Dict[str, str]] = []
    dropped_no_ref = 0
    dropped_no_src = 0

    for row in raw:
        mt = _norm_text(row.get(pred_key))
        ref = _norm_text(row.get(ref_key))
        src = _norm_text(row.get(src_key))

        if ref == "":
            dropped_no_ref += 1
            continue
        if src == "":
            dropped_no_src += 1
            continue

        out.append({"src": src, "mt": mt, "ref": ref})

    if dropped_no_ref or dropped_no_src:
        print(
            f"  [Clean] {os.path.basename(path)}: "
            f"kept={len(out)}, drop_no_ref={dropped_no_ref}, drop_no_src={dropped_no_src}"
        )

    return out


def find_eval_jsonls(root: str, pred_name: str) -> List[str]:
    root = os.path.abspath(root)
    files: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        if pred_name in set(filenames):
            files.append(os.path.join(dirpath, pred_name))
    return sorted(files)


def format_markdown_table(rows: List[Dict[str, object]]) -> str:
    header = (
        "| subset | src_lang | tgt_lang | n | BLEU | BLEU(x100) | METEOR | METEOR(x100) | COMET |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|\n"
    )
    body = []
    for r in rows:
        body.append(
            f"| {r['subset']} | {r['src_lang']} | {r['tgt_lang']} | {r['n']} | "
            f"{float(r['bleu']):.6f} | {float(r['bleu_100']):.2f} | "
            f"{float(r['meteor']):.6f} | {float(r['meteor_100']):.2f} | "
            f"{float(r['comet']):.6f} |"
        )
    return header + "\n".join(body) + "\n"


def write_results_md(
    out_path: str,
    title: str,
    rows: List[Dict[str, object]],
    ok: int,
    bad: int,
) -> None:
    parts: List[str] = []
    parts.append("# Evaluation Results\n")
    parts.append(f"- Target: `{title}`")
    parts.append(f"- Success files: {ok}")
    parts.append(f"- Failed files: {bad}")
    parts.append("- COMET enabled: True\n")

    if rows:
        parts.append("## Per-file Results\n")
        parts.append(format_markdown_table(rows))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def _resolve_inputs(args: argparse.Namespace) -> List[str]:
    inputs: List[str] = []
    if args.input:
        inputs.extend([os.path.abspath(p) for p in args.input])
    if args.dir:
        inputs.extend(find_eval_jsonls(args.dir, args.pred_name))

    uniq = sorted(set(inputs))
    if not uniq:
        raise SystemExit("No input jsonl found. Use --input or --dir.")
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate STA inference jsonl with BLEU/METEOR/COMET")
    ap.add_argument("--input", nargs="*", default=[], help="One or more jsonl files with fields src/ref/pred")
    ap.add_argument("--dir", default="", help="Root dir to recursively find prediction jsonl")
    ap.add_argument("--pred_name", default="vatex_test_pred.jsonl", help="Prediction jsonl file name when using --dir")

    ap.add_argument("--pred_key", default="pred", help="Prediction key in jsonl")
    ap.add_argument("--ref_key", default="ref", help="Reference key in jsonl")
    ap.add_argument("--src_key", default="src", help="Source key in jsonl")

    ap.add_argument("--src_lang", default="en", choices=["en", "zh"], help="Source language")
    ap.add_argument("--tgt_lang", default="zh", choices=["en", "zh"], help="Target language")
    ap.add_argument("--sp_model", required=True, help="SentencePiece model path (for METEOR tokenization)")

    ap.add_argument(
        "--comet_model",
        default="comet_model.ckpt",
        help="COMET checkpoint path",
    )
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1, help="COMET GPUs, 0 means CPU")

    ap.add_argument("--out", default="", help="Output markdown path")
    ap.add_argument("--out_name", default="results.md", help="Output markdown filename when --out not set")
    ap.add_argument("--err_name", default="results_errors.log", help="Error log filename")

    args = ap.parse_args()

    input_files = _resolve_inputs(args)

    if args.out:
        out_md = os.path.abspath(args.out)
        out_dir = os.path.dirname(out_md)
    elif args.dir:
        out_dir = os.path.abspath(args.dir)
        out_md = os.path.join(out_dir, args.out_name)
    else:
        out_dir = os.path.dirname(input_files[0])
        out_md = os.path.join(out_dir, args.out_name)

    os.makedirs(out_dir, exist_ok=True)
    err_log = os.path.join(out_dir, args.err_name)
    if os.path.exists(err_log):
        os.remove(err_log)

    comet_model = load_comet_model(args.comet_model)

    rows: List[Dict[str, object]] = []
    ok = 0
    bad = 0

    for input_file in input_files:
        print(f"\n[File] {input_file}")
        subset_name = os.path.splitext(os.path.basename(input_file))[0]
        try:
            data = read_eval_jsonl(input_file, pred_key=args.pred_key, ref_key=args.ref_key, src_key=args.src_key)
            if not data:
                raise ValueError("No valid samples after cleaning (empty ref/src).")

            bleu_score = evaluate_bleu(data, tgt_lang=args.tgt_lang, sp_model_path=args.sp_model)
            meteor_res = evaluate_meteor(data, sp_model_path=args.sp_model, tgt_lang=args.tgt_lang)
            meteor_avg = float(meteor_res["avg"])
            comet_res = evaluate_comet(comet_model, data, batch_size=args.batch_size, gpus=args.gpus)

            rows.append(
                {
                    "subset": subset_name,
                    "src_lang": args.src_lang,
                    "tgt_lang": args.tgt_lang,
                    "n": len(data),
                    "bleu": float(bleu_score) / 100.0,
                    "bleu_100": float(bleu_score),
                    "meteor": meteor_avg,
                    "meteor_100": meteor_avg * 100.0,
                    "comet": float(comet_res["avg"]),
                }
            )
            ok += 1
            print(
                f"  + {subset_name} {args.src_lang}->{args.tgt_lang} n={len(data)} "
                f"BLEU={bleu_score:.2f} METEOR={meteor_avg * 100:.2f} COMET={float(comet_res['avg']):.4f}"
            )
        except Exception as e:
            bad += 1
            print(f"  ! Failed {input_file}: {type(e).__name__}: {e}")
            tb = traceback.format_exc()
            append_error_log(
                err_log,
                f"[FILE] {input_file}\n"
                f"[SRC_LANG] {args.src_lang}\n"
                f"[TGT_LANG] {args.tgt_lang}\n"
                f"[SP_MODEL] {args.sp_model}\n"
                f"[ERROR] {type(e).__name__}: {e}\n{tb}\n{'-' * 80}\n",
            )

    title = args.dir if args.dir else ", ".join(input_files)
    write_results_md(
        out_path=out_md,
        title=title,
        rows=rows,
        ok=ok,
        bad=bad,
    )

    print(f"\nSaved Markdown -> {out_md}")
    if bad > 0:
        print(f"Errors logged -> {err_log}")


if __name__ == "__main__":
    main()
