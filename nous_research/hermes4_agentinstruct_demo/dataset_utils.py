import os
import random
import hashlib
from typing import List, Tuple

from datasets import load_dataset


def _clean_text(t: str) -> str:
    t = (t or "").strip()
    # Basic cleanup
    t = " ".join(t.split())
    return t


def load_seed_texts(
    dataset_name: str = "ag_news",
    split: str = "train",
    text_column: str = "text",
    sample_n: int = 50,
    min_len: int = 80,
    max_len: int = 1600,
    seed: int = 42,
) -> List[str]:
    """Load texts from a Hugging Face dataset, lightly clean, length-filter, and sample.

    Defaults use AG News to avoid large downloads.
    """
    random.seed(seed)
    ds = load_dataset(dataset_name, split=split)
    if text_column not in ds.column_names:
        raise ValueError(f"Column '{text_column}' not in dataset columns: {ds.column_names}")

    cleaned = []
    for rec in ds:
        txt = _clean_text(rec[text_column])
        if min_len <= len(txt) <= max_len:
            cleaned.append(txt)
    if len(cleaned) == 0:
        return []

    if sample_n and len(cleaned) > sample_n:
        cleaned = random.sample(cleaned, sample_n)
    return cleaned


def dedup_texts_hash(texts: List[str]) -> List[str]:
    """Simple hash-based deduplication (exact match robust)."""
    seen = set()
    out = []
    for t in texts:
        key = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def dedup_texts_embeddings(texts: List[str], threshold: float = 0.7) -> List[str]:
    """Semantic dedup using sentence-transformers if available.

    - Uses cosine similarity threshold. Keeps the first representative and drops near-duplicates.
    - For small N, naive O(N^2) is fine.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model_id = os.getenv("DEDUP_EMB_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        model = SentenceTransformer(model_id)
        embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        kept_idx = []
        for i in range(len(texts)):
            keep = True
            for j in kept_idx:
                sim = float(np.dot(embs[i], embs[j]))
                if sim >= threshold:
                    keep = False
                    break
            if keep:
                kept_idx.append(i)
        return [texts[i] for i in kept_idx]
    except Exception as e:
        print(f"[dedup_texts_embeddings] Falling back to hash-based dedup (reason: {e})")
        return dedup_texts_hash(texts)


def load_clean_dedup_seeds(
    dataset_name: str = "ag_news",
    split: str = "train",
    text_column: str = "text",
    sample_n: int = 50,
    use_embedding_dedup: bool = False,
    threshold: float = 0.7,
) -> Tuple[List[str], dict]:
    """End-to-end seed pre-processing: load -> clean + filter -> deduplicate.

    Returns (seeds, stats)
    """
    texts = load_seed_texts(dataset_name, split, text_column, sample_n)
    after_clean = len(texts)

    if use_embedding_dedup:
        seeds = dedup_texts_embeddings(texts, threshold=threshold)
        mode = "embedding"
    else:
        seeds = dedup_texts_hash(texts)
        mode = "hash"

    stats = {
        "dataset": dataset_name,
        "split": split,
        "text_column": text_column,
        "sampled": sample_n,
        "after_clean_filter": after_clean,
        "after_dedup": len(seeds),
        "dedup_mode": mode,
        "threshold": threshold if use_embedding_dedup else None,
    }
    return seeds, stats
