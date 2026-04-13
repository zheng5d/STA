from typing import Any, Dict, List, Optional, Sequence


def load_comet_model(model_path: str):
    try:
        from comet import load_from_checkpoint
    except Exception as exc:
        raise RuntimeError("COMET is not installed. Install with: pip install unbabel-comet") from exc

    return load_from_checkpoint(model_path)


def evaluate_comet(
    model,
    data: Sequence[Dict[str, str]],
    *,
    batch_size: int = 8,
    gpus: int = 1,
) -> Dict[str, Any]:
    out = model.predict(list(data), batch_size=batch_size, gpus=gpus)

    scores: Optional[List[float]] = None
    if isinstance(out, dict):
        if "scores" in out:
            scores = out["scores"]
        elif "seg_scores" in out:
            scores = out["seg_scores"]

    if scores is None and hasattr(out, "scores"):
        scores = getattr(out, "scores")

    if scores is None:
        raise RuntimeError(f"Cannot parse COMET scores from output: {out}")

    scores = [float(s) for s in scores]
    if not scores:
        raise ValueError("COMET scores is empty.")

    avg = sum(scores) / len(scores)
    return {"scores": scores, "avg": float(avg), "n": len(scores)}
