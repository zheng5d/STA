from typing import Dict, List

def _tokenize_text(text: str, tgt_lang: str, sp) -> List[str]:
    text = (text or "").strip()
    if tgt_lang == "zh":
        return sp.encode_as_pieces(text)
    try:
        import nltk
    except Exception as exc:
        raise RuntimeError("nltk is required for tokenization. Install with: pip install nltk") from exc
    return nltk.word_tokenize(text)


def evaluate_bleu(data: List[Dict[str, str]], tgt_lang: str, sp_model_path: str) -> float:
    try:
        import sentencepiece as spm
    except Exception as exc:
        raise RuntimeError("sentencepiece is required for BLEU. Install with: pip install sentencepiece") from exc

    try:
        from sacrebleu.metrics import BLEU
    except Exception as exc:
        raise RuntimeError("sacrebleu is required for BLEU. Install with: pip install sacrebleu") from exc

    sp = spm.SentencePieceProcessor()
    if not sp.load(sp_model_path):
        raise RuntimeError(f"Failed to load SentencePiece model: {sp_model_path}")

    hyp_str: List[str] = []
    ref_str: List[str] = []

    for entry in data:
        ref_toks = _tokenize_text(entry["ref"], tgt_lang=tgt_lang, sp=sp)
        mt_toks = _tokenize_text(entry["mt"], tgt_lang=tgt_lang, sp=sp)
        hyp_str.append(" ".join(mt_toks))
        ref_str.append(" ".join(ref_toks))

    if not ref_str or not hyp_str:
        raise ValueError("Valid samples after tokenization is 0.")

    bleu = BLEU(trg_lang="zh" if tgt_lang == "zh" else "en")
    score = bleu.corpus_score(hyp_str, [ref_str]).score
    return float(score)
