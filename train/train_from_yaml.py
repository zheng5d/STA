import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except Exception as exc:
        raise RuntimeError("PyYAML is required. Please install with: pip install pyyaml") from exc

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError("YAML root must be a mapping/dict")

    return data


def _to_flag_name(key: str) -> str:
    return "--" + key.replace("_", "-")


def build_train_cli_args(cfg: Dict[str, Any]) -> List[str]:
    # store_true flags in train_sta_vatex.py
    bool_flags = {
        "allow_missing_vit",
        "strict_missing_vit",
        "keep_empty_video",
        "use_causal_mask",
        "amp",
        "pin_memory",
        "persistent_workers",
        "drop_last",
        "cudnn_benchmark",
        "allow_tf32",
        "compile_model",
        "save_last",
        "load_best_at_end",
        "scale_embedding",
        "video_encoder_conformer",
        "use_qformer",
        "use_gate",
        "use_latent",
        "use_cache",
        "use_hss",
        "legacy_speed_profile",
    }
    false_to_flag = {
        "pin_memory": "--no-pin-memory",
        "persistent_workers": "--no-persistent-workers",
        "legacy_speed_profile": "--no-legacy-speed-profile",
        "amp": "--no-amp",
        "use_causal_mask": "--no-causal-mask",
        "scale_embedding": "--no-scale-embedding",
        "use_hss": "--no-use-hss",
    }

    args: List[str] = []

    for key, value in cfg.items():
        if value is None:
            continue

        flag = _to_flag_name(key)

        if key in bool_flags:
            if bool(value):
                args.append(flag)
            elif key in false_to_flag:
                args.append(false_to_flag[key])
            continue

        if isinstance(value, list):
            if not value:
                continue
            args.append(flag)
            args.extend([str(v) for v in value])
            continue

        args.extend([flag, str(value)])

    return args


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch STA VATEX training from YAML config")
    parser.add_argument("--config", type=str, required=True, help="Path to yaml config")
    parser.add_argument("--dry-run", action="store_true", help="Only print resolved command")
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg = load_yaml(cfg_path)

    extra_args = build_train_cli_args(cfg)

    # project root expected to be .../VMT where package `STA` exists
    project_root = Path(__file__).resolve().parents[2]

    cmd = [
        sys.executable,
        "-m",
        "STA.train.train_sta_vatex",
        *extra_args,
    ]

    print("Resolved command:")
    print(" ".join(cmd))

    if args.dry_run:
        return

    subprocess.run(cmd, cwd=str(project_root), check=True)


if __name__ == "__main__":
    main()
