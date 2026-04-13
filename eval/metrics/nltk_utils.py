import os
import zipfile
from typing import List


DEFAULT_NLTK_ROOTS: List[str] = [
    os.environ.get("NLTK_DATA_ROOT", "./nltk_data"),
    os.path.expanduser("~/nltk_data"),
]


def _pick_root() -> str:
    for p in DEFAULT_NLTK_ROOTS:
        if os.path.isdir(p):
            return p
    return DEFAULT_NLTK_ROOTS[0]


def configure_nltk_data_path(nltk_module) -> str:
    root = _pick_root()
    if root not in nltk_module.data.path:
        nltk_module.data.path.insert(0, root)
    return root


def _extract_pkg_if_exists(root: str, category: str, pkg_name: str) -> None:
    zip_path = os.path.join(root, "packages", category, f"{pkg_name}.zip")
    if not os.path.isfile(zip_path):
        return
    target_root = os.path.join(root, category)
    os.makedirs(target_root, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or name.endswith("/"):
                continue
            out_path = os.path.join(target_root, name)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                dst.write(src.read())


def ensure_punkt_resources(nltk_module) -> None:
    """
    Ensure punkt resources for nltk.word_tokenize.
    Prefer local nltk_data checkout with zipped packages.
    """
    root = configure_nltk_data_path(nltk_module)

    def _ok() -> bool:
        try:
            nltk_module.data.find("tokenizers/punkt_tab/english/")
            return True
        except LookupError:
            return False

    if _ok():
        return

    _extract_pkg_if_exists(root, "tokenizers", "punkt_tab")
    _extract_pkg_if_exists(root, "tokenizers", "punkt")
    if _ok():
        return

    # Fallback: try downloader (may fail offline).
    try:
        nltk_module.download("punkt_tab", download_dir=root, quiet=True)
        nltk_module.download("punkt", download_dir=root, quiet=True)
    except Exception:
        pass


def ensure_wordnet_resources(nltk_module) -> None:
    root = configure_nltk_data_path(nltk_module)

    def _ok() -> bool:
        try:
            nltk_module.data.find("corpora/wordnet")
            return True
        except LookupError:
            return False

    if _ok():
        return

    _extract_pkg_if_exists(root, "corpora", "wordnet")
    if _ok():
        return

    try:
        nltk_module.download("wordnet", download_dir=root, quiet=True)
    except Exception:
        pass
