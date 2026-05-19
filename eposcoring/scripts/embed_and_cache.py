"""
Read-through disk cache for embedding extraction.

Provides two public functions:
    embed_and_cache_polar_pairs  — embed polar_pairs in an EPODimension; cache to .npz
    embed_and_cache_cv_sentences — embed a flat list of sentences; cache to .npy

Both produce a sidecar .json with provenance metadata (model, layers, timestamp …).
A cache hit is detected by .npz / .npy file existence; the hit is printed with the
timestamp and size from the sidecar so the caller can verify freshness.

Filename convention
-------------------
    run_slug  = "{model_slug}__{layers_slug}__{concat_flag}"
    polar     → {cache_dir}/{dim_name}__{run_slug}__polar.npz   +  .json
    cv        → {cache_dir}/cv__{run_slug}__{csv_stem}.npy       +  .json
"""

import json
import os
import re
from datetime import datetime, timezone

import numpy as np

from eposcoring.models.language_model import TransformersModel


# ---------------------------------------------------------------------------
# Slug helpers
# ---------------------------------------------------------------------------

def make_run_slug(lm: TransformersModel, layers: list, concatenate: bool) -> str:
    """Return a filesystem-safe slug encoding model path, layers, and concat mode.

    Examples
    --------
    >>> make_run_slug(lm, [-1], True)
    'distilroberta-finetuned-financial-news-sentiment-analysis__L-1__concat'
    >>> make_run_slug(lm, [-4, -3, -2, -1], False)
    'distilroberta-finetuned-financial-news-sentiment-analysis__L-4,-3,-2,-1__sum'
    """
    raw = lm.model_path.split("/")[-1]
    model_slug = re.sub(r"[^a-z0-9\-]", "-", raw.lower()).strip("-")[:40]
    layers_slug = "L" + ",".join(str(l) for l in layers)
    concat_flag = "concat" if concatenate else "sum"
    return f"{model_slug}__{layers_slug}__{concat_flag}"


# ---------------------------------------------------------------------------
# Polar-pair cache
# ---------------------------------------------------------------------------

def embed_and_cache_polar_pairs(
    epo_dim,
    cache_dir: str,
    force_recompute: bool = False,
) -> str:
    """Embed all polar_pairs in epo_dim and persist to disk; skip if cached.

    Iterates zip(epo_dim.polar_cats, epo_dim.polar_pairs) in the same flat
    order as EPODimension._embed_and_project_pca.

    Parameters
    ----------
    epo_dim:
        An EPODimension instance with polar_cats and polar_pairs set.
    cache_dir:
        Directory for the cache files (created if absent).
    force_recompute:
        Re-embed even if a cache file already exists.

    Returns
    -------
    str
        Absolute path to the .npz file.
    """
    if epo_dim.polar_cats is None or epo_dim.polar_pairs is None:
        raise ValueError("polar_cats and polar_pairs must be set before caching.")

    os.makedirs(cache_dir, exist_ok=True)

    lm = epo_dim.language_model
    run_slug = make_run_slug(lm, epo_dim.layers, epo_dim.concatenate_blocks)
    dim_name_safe = re.sub(r"[^a-z0-9_\-]", "-", epo_dim.dimension_name.lower())
    base_name = f"{dim_name_safe}__{run_slug}__polar"
    npz_path = os.path.abspath(os.path.join(cache_dir, base_name + ".npz"))
    json_path = npz_path.replace(".npz", ".json")

    if not force_recompute and os.path.isfile(npz_path):
        meta = {}
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        with np.load(npz_path) as cached:
            has_names = "pair_names" in cached.files
        if not has_names:
            print(
                f"[embed_and_cache] cache at {npz_path} predates pair_names; "
                f"re-embedding to include feature labels."
            )
        else:
            print(
                f"[embed_and_cache] cache hit: {npz_path}  "
                f"(n_pairs={meta.get('n_pairs', '?')}, "
                f"emb_dim={meta.get('emb_dim', '?')}, "
                f"cached={meta.get('timestamp', '?')})"
            )
            return npz_path

    # --- collect (text, token_spec) pairs for metadata ---
    pairs_text = []
    all_pos_embeds = []
    all_neg_embeds = []
    pair_names = []

    pair_names_nested = getattr(epo_dim, "polar_pair_names", None)
    if pair_names_nested is None:
        print(
            "[embed_and_cache] WARNING: epo_dim.polar_pair_names is None — "
            "falling back to auto-generated 'cat:idx' labels. "
            "Pass polar_pair_names when constructing EPODimension (and restart R "
            "if epo_dimension was previously imported)."
        )
    else:
        print(
            f"[embed_and_cache] using {sum(len(c) for c in pair_names_nested)} "
            f"polar_pair_names from epo_dim."
        )

    from eposcoring.scripts.eval_lda_validation import _embed_sentences  # noqa: F401
    # Use get_pole_embedding directly (matches _embed_and_project_pca exactly)
    lm.model.to(epo_dim.device)
    lm.model.eval()

    print(f"[embed_and_cache] embedding polar pairs for '{epo_dim.dimension_name}' …")
    for c, (cat, pairs) in enumerate(zip(epo_dim.polar_cats, epo_dim.polar_pairs)):
        cat_names = pair_names_nested[c] if pair_names_nested is not None else None
        if cat_names is not None and len(cat_names) != len(pairs):
            raise ValueError(
                f"polar_pair_names[{c}] has {len(cat_names)} labels but "
                f"polar_pairs[{c}] has {len(pairs)} pairs."
            )
        for i, (pos_tuple, neg_tuple) in enumerate(pairs):
            pos_embed = epo_dim.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten()
            neg_embed = epo_dim.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten()
            all_pos_embeds.append(pos_embed)
            all_neg_embeds.append(neg_embed)
            pairs_text.append(
                {"cat": cat, "pos": pos_tuple[0], "neg": neg_tuple[0]}
            )
            pair_names.append(cat_names[i] if cat_names is not None else f"{cat}:{i + 1}")

    pos_arr = np.array(all_pos_embeds, dtype=np.float32)
    neg_arr = np.array(all_neg_embeds, dtype=np.float32)
    names_arr = np.array(pair_names)
    np.savez_compressed(
        npz_path, pos_embs=pos_arr, neg_embs=neg_arr, pair_names=names_arr
    )

    meta = {
        "model_path":    lm.model_path,
        "layers":        list(epo_dim.layers),
        "concatenate":   bool(epo_dim.concatenate_blocks),
        "dim_name":      epo_dim.dimension_name,
        "polar_cats":    list(epo_dim.polar_cats),
        "pairs_text":    pairs_text,
        "pair_names":    pair_names,
        "n_pairs":       len(pairs_text),
        "emb_dim":       int(pos_arr.shape[1]),
        "timestamp":     datetime.now(tz=timezone.utc).isoformat(),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[embed_and_cache] saved {npz_path}  "
        f"(n_pairs={meta['n_pairs']}, emb_dim={meta['emb_dim']})"
    )
    return npz_path


# ---------------------------------------------------------------------------
# CV sentence cache
# ---------------------------------------------------------------------------

def embed_and_cache_cv_sentences(
    cv_csv_path: str,
    epo_dim,
    id_col,
    cache_dir: str,
    force_recompute: bool = False,
) -> str:
    """Embed CV sentences from a CSV file and persist to disk; skip if cached.

    Reads the CSV, extracts the 'sentence' column, delegates to _embed_sentences
    from eval_lda_validation for the actual forward pass (mean-pooled hidden
    states over configured layers).

    Parameters
    ----------
    cv_csv_path:
        Path to the CV CSV file (must have a 'sentence' column).
    epo_dim:
        EPODimension instance (provides language_model, layers, concatenate_blocks).
    cache_dir:
        Directory for the cache files (created if absent).
    force_recompute:
        Re-embed even if a cache file already exists.

    Returns
    -------
    str
        Absolute path to the .npy file.
    """
    os.makedirs(cache_dir, exist_ok=True)

    lm = epo_dim.language_model
    run_slug = make_run_slug(lm, epo_dim.layers, epo_dim.concatenate_blocks)
    csv_stem = os.path.splitext(os.path.basename(cv_csv_path))[0]
    csv_stem_safe = re.sub(r"[^a-z0-9_\-]", "-", csv_stem.lower())
    base_name = f"cv__{run_slug}__{csv_stem_safe}"
    npy_path = os.path.abspath(os.path.join(cache_dir, base_name + ".npy"))
    json_path = npy_path.replace(".npy", ".json")

    if not force_recompute and os.path.isfile(npy_path):
        meta = {}
        if os.path.isfile(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        cached_head = np.load(npy_path, mmap_mode="r")
        has_id_field = (
            cached_head.dtype.names is not None
            and "id" in cached_head.dtype.names
            and "emb" in cached_head.dtype.names
        )
        del cached_head
        if not has_id_field:
            print(
                f"[embed_and_cache] cache at {npy_path} predates id field; "
                f"re-embedding to include source ids."
            )
        else:
            print(
                f"[embed_and_cache] cache hit: {npy_path}  "
                f"(n_sentences={meta.get('n_sentences', '?')}, "
                f"emb_dim={meta.get('emb_dim', '?')}, "
                f"cached={meta.get('timestamp', '?')})"
            )
            return npy_path

    import pandas as pd
    from eposcoring.scripts.eval_lda_validation import _embed_sentences

    df = pd.read_csv(cv_csv_path)
    sentences = df["sentence"].tolist()
    ids = df[id_col].to_numpy()
    assert len(ids) == len(sentences)
    print(f"[embed_and_cache] embedding {len(sentences)} sentences from {csv_stem!r} …")
    embs = _embed_sentences(sentences, epo_dim)  # (n_sentences, emb_dim)
    embs = embs.astype(np.float32)

    emb_dim = embs.shape[1]
    record_dtype = np.dtype([("id", ids.dtype), ("emb", np.float32, (emb_dim,))])
    records = np.empty(len(sentences), dtype=record_dtype)
    records["id"] = ids
    records["emb"] = embs
    np.save(npy_path, records)

    meta = {
        "model_path":  lm.model_path,
        "layers":      list(epo_dim.layers),
        "concatenate": bool(epo_dim.concatenate_blocks),
        "csv_stem":    csv_stem,
        "csv_path":    os.path.abspath(cv_csv_path),
        "id_col":      id_col,
        "id_dtype":    str(ids.dtype),
        "n_sentences": len(sentences),
        "emb_dim":     int(emb_dim),
        "timestamp":   datetime.now(tz=timezone.utc).isoformat(),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[embed_and_cache] saved {npy_path}  "
        f"(n_sentences={meta['n_sentences']}, emb_dim={meta['emb_dim']})"
    )
    return npy_path
