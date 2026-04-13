import re
from typing import Dict, List

from .nltk_utils import ensure_punkt_resources, ensure_wordnet_resources


_SP = None
_SP_MODEL_PATH = None
_JA_STRONG_RE = re.compile(r"[ぁ-ゖァ-ヺｦ-ﾟ々〆〤。、「」『』ー]")
_CJK_RE = re.compile(r"[一-龯]")


def detect_text_type(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "other"
    if _JA_STRONG_RE.search(text):
        return "ja"
    if _CJK_RE.search(text):
        return "cjk"
    return "other"


def _get_sp(model_path: str):
    global _SP, _SP_MODEL_PATH

    if _SP is None or _SP_MODEL_PATH != model_path:
        try:
            import sentencepiece as spm
        except Exception as exc:
            raise RuntimeError("sentencepiece is required for METEOR. Install with: pip install sentencepiece") from exc

        sp = spm.SentencePieceProcessor()
        ok = sp.load(model_path)
        if not ok:
            raise RuntimeError(f"Failed to load SentencePiece model: {model_path}")

        _SP = sp
        _SP_MODEL_PATH = model_path

    return _SP


def _sp_tokenize(text: str, sp_model_path: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []

    sp = _get_sp(sp_model_path)
    return sp.encode_as_pieces(text)


def _tokenize_text(text: str, tgt_lang: str, sp_model_path: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if tgt_lang == "zh":
        return _sp_tokenize(text, sp_model_path=sp_model_path)
    try:
        import nltk
    except Exception as exc:
        raise RuntimeError("nltk is required for tokenization. Install with: pip install nltk") from exc
    ensure_punkt_resources(nltk)
    return nltk.word_tokenize(text)


def evaluate_meteor(data: List[Dict[str, str]], sp_model_path: str, tgt_lang: str) -> Dict[str, object]:
    try:
        import nltk
        from nltk.translate.meteor_score import single_meteor_score
    except Exception as exc:
        raise RuntimeError("nltk is required for METEOR. Install with: pip install nltk") from exc

    ensure_punkt_resources(nltk)
    ensure_wordnet_resources(nltk)

    scores: List[float] = []
    langs: List[str] = []

    for x in data:
        ref = (x.get("ref") or "").strip()
        mt = (x.get("mt") or "").strip()

        langs.append(detect_text_type(ref or mt))

        ref_tokens = _tokenize_text(ref, tgt_lang=tgt_lang, sp_model_path=sp_model_path)
        mt_tokens = _tokenize_text(mt, tgt_lang=tgt_lang, sp_model_path=sp_model_path)

        if not ref_tokens:
            continue

        scores.append(float(single_meteor_score(ref_tokens, mt_tokens)))

    avg = sum(scores) / len(scores) if scores else 0.0

    return {
        "avg": avg,
        "avg_percent": avg * 100,
        "scores": scores,
        "scores_percent": [s * 100 for s in scores],
        "n": len(scores),
        "langs": langs,
    }
