"""
Out-of-sample validation for the two-branch (pos/neg) classifier built by
EPODimension.create_epo_space.

Validation CSV format
---------------------
Columns: id, sentence, <Cat1>, <Cat2>
where <Cat1>/<Cat2> are the two polar_cats. Each category column contains:
    0 -> negative-sentiment example of this category
    1 -> positive-sentiment example of this category
    2 -> neutral / not applicable

A single row contributes one eval point per non-neutral column (so a row
labelled non-neutral on both columns produces two independent eval points).
Each eval point is routed to clf_pos (column value 1) or clf_neg (value 0);
the classifier predicts which polar_cat the sentence belongs to and the
prediction is compared against the column it came from.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_score, recall_score, balanced_accuracy_score


def _embed_sentences(sentences, epo_dim):
    """Mean-pool non-padding tokens over the configured layers.

    Returns ndarray (n_sentences, emb_dim).
    """
    lm = epo_dim.language_model
    layers = epo_dim.layers
    concatenate = epo_dim.concatenate_blocks
    device = epo_dim.device

    lm.model.to(device)
    lm.model.eval()

    embeddings = []
    for sent in sentences:
        enc = lm.tokenizer(sent, return_tensors="pt", padding=True).to(device)
        attention = enc["attention_mask"][0]
        n_tokens = int(attention.sum().item())

        with torch.no_grad():
            # out = lm.model.encoder(
            #     **sent_encoded,
            #     output_hidden_states=True)
            out = lm.model(**enc)
            states = out.hidden_states

            if concatenate:
                emb = torch.cat([states[l] for l in layers], dim=-1).squeeze(0)
            else:
                emb = torch.stack([states[l] for l in layers]).sum(0).squeeze(0)

        token_embs = emb[:n_tokens]
        mean_emb = token_embs.mean(dim=0).cpu().numpy()
        embeddings.append(mean_emb)

    return np.array(embeddings)


def _resolve_cat_columns(df, polar_cats):
    """Map each polar_cat to its CSV column name (case-insensitive)."""
    csv_cols_lower = {c.lower(): c for c in df.columns}
    cat_to_col = {}
    for cat in polar_cats:
        if cat.lower() not in csv_cols_lower:
            raise ValueError(
                f"Category column for '{cat}' not found in CSV. "
                f"Available columns: {list(df.columns)}"
            )
        cat_to_col[cat] = csv_cols_lower[cat.lower()]
    return cat_to_col


def _build_eval_table(df, polar_cats, main_cat="Substance", include_sentiment: bool = False):
    """Melt the CSV into one row per eval point.

    Returns a DataFrame with columns: id, sentence, true_cat, row_idx
    and optionally branch ('pos'|'neg') when include_sentiment=True.
    row_idx is 0-based (Python/numpy convention).

    main_cat takes priority: when its value is non-neutral (0 or 1) that
    category becomes the eval point.  Only when main_cat == 2 does the
    function fall back to the second category; if that is also 2 the row
    is skipped entirely.
    """
    if main_cat not in polar_cats:
        raise ValueError(
            f"main_cat '{main_cat}' not found in polar_cats {list(polar_cats)}."
        )
    second_cat = next(c for c in polar_cats if c != main_cat)
    cat_to_col = _resolve_cat_columns(df, polar_cats)

    rows = []
    for row_idx, row in df.iterrows():
        main_val = row[cat_to_col[main_cat]]
        if pd.isna(main_val) or int(main_val) == 2:
            sec_val = row[cat_to_col[second_cat]]
            if pd.isna(sec_val) or int(sec_val) == 2:
                continue
            v, chosen_cat = int(sec_val), second_cat
        else:
            v, chosen_cat = int(main_val), main_cat

        if v not in (0, 1):
            raise ValueError(
                f"Unexpected value {v!r} in column '{cat_to_col[chosen_cat]}' "
                f"at row {row_idx}. Expected 0, 1, or 2."
            )
        row_dict = {
            "id":       row.get("id", row_idx),
            "sentence": row["sentence"],
            "true_cat": chosen_cat,
            "row_idx":  row_idx,
        }
        if include_sentiment:
            row_dict["branch"] = "pos" if v == 1 else "neg"
        rows.append(row_dict)

    return pd.DataFrame(rows)


def export_eval_table(csv_path, polar_cats, save_path):
    """Build the eval table from a validation CSV and save it to a CSV file.

    Args:
        csv_path:   Path to the raw validation CSV.
        polar_cats: List of two category names.
        save_path:  Destination path for the exported eval_tbl CSV.

    Returns:
        The eval_tbl DataFrame.
    """
    df = pd.read_csv(csv_path)
    eval_tbl = _build_eval_table(df, polar_cats, include_sentiment=True)
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")
    export_tbl = eval_tbl.copy()
    export_tbl["row_idx"] = export_tbl["row_idx"] + 1  # convert to 1-based for R
    export_tbl.to_csv(save_path, index=False)
    print(f"Exported eval_tbl ({len(export_tbl)} rows) to {save_path}")
    return eval_tbl


def eval_oos_local(epo_dim, epo_space, csv_path):
    """Evaluate the two-branch classifier on a validation CSV.

    Args:
        epo_dim:    EPODimension instance.
        epo_space:  Dict returned by epo_dim.create_epo_space().
                    Expected shape: {"pos": branch_result, "neg": branch_result}
        csv_path:   Path to the validation CSV.

    Returns:
        dict with:
            "scores":  DataFrame, one row per eval point, columns
                       [id, sentence, true_cat, branch, pred_cat, correct].
            "metrics": dict produced by compute_metrics.
    """
    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"eval_oos_local expects exactly 2 polar_cats; got "
            f"{len(polar_cats)}: {polar_cats}"
        )
    if "pos" not in epo_space or "neg" not in epo_space:
        raise ValueError(
            f"epo_space must contain 'pos' and 'neg' keys; got {list(epo_space.keys())}"
        )

    df = pd.read_csv(csv_path)
    eval_tbl = _build_eval_table(df, polar_cats, include_sentiment=True)
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")

    print(f"Embedding {len(df)} sentences for {len(eval_tbl)} eval points…")
    sent_embs = _embed_sentences(df["sentence"].tolist(), epo_dim)

    # Both branches share the same PCA basis; project once.
    pca_comps = epo_space["pos"]["pca_components"]
    X_pca_all = sent_embs @ pca_comps.T

    pred_cats = []
    for branch, idx in zip(eval_tbl["branch"].values, eval_tbl["row_idx"].values):
        clf          = epo_space[branch]["classifier"]
        class_labels = epo_space[branch]["class_labels"]
        y_pred       = int(clf.predict(X_pca_all[idx:idx + 1])[0])
        y_prob       = clf.predict_proba(X_pca_all[idx:idx + 1])
        pred_cats.append(class_labels[y_pred])

    eval_tbl["pred_prob"] = y_prob
    eval_tbl["pred_cat"]  = pred_cats
    eval_tbl["correct"]   = eval_tbl["pred_cat"] == eval_tbl["true_cat"]

    metrics = compute_metrics(eval_tbl, polar_cats)
    return {"scores": eval_tbl, "metrics": metrics}


def compute_metrics(eval_tbl, polar_cats):
    """Branch-level balanced accuracy + per-category precision/recall.

    Routes every metric through sklearn to stay aligned with the in-sample
    metrics computed in epo_dimension._fit_lda_for_polarity.

    Args:
        eval_tbl:   DataFrame with columns true_cat, pred_cat, branch.
        polar_cats: List of two category names.

    Returns:
        dict with keys:
            "accuracy_pos"  -- balanced accuracy on the pos-branch eval points
            "accuracy_neg"  -- balanced accuracy on the neg-branch eval points
            "accuracy"      -- balanced accuracy across both branches
            "n_pos"/"n_neg"/"n_total" -- row counts
            "<cat1>": {"precision": float, "recall": float, "support": int}
            "<cat2>": {"precision": float, "recall": float, "support": int}
    """
    metrics = {}

    y_true = eval_tbl["true_cat"].values
    y_pred = eval_tbl["pred_cat"].values

    for branch in ("pos", "neg"):
        sub = eval_tbl[eval_tbl["branch"] == branch]
        if len(sub) > 0:
            metrics[f"accuracy_{branch}"] = float(
                balanced_accuracy_score(sub["true_cat"], sub["pred_cat"])
            )
        else:
            metrics[f"accuracy_{branch}"] = float("nan")
        metrics[f"n_{branch}"] = int(len(sub))

    metrics["accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    metrics["n_total"]  = int(len(eval_tbl))

    for cat in polar_cats:
        precision = precision_score(
            y_true, y_pred, labels=[cat], average=None, zero_division=0
        )[0]
        recall = recall_score(
            y_true, y_pred, labels=[cat], average=None, zero_division=0
        )[0]
        metrics[cat] = {
            "precision": float(precision),
            "recall":    float(recall),
            "support":   int((y_true == cat).sum()),
        }

    return metrics


def format_metrics(metrics, polar_cats):
    """Human-readable string summary of compute_metrics output."""
    lines = [
        f"accuracy_pos : {metrics['accuracy_pos']:.3f}  (n={metrics['n_pos']})",
        f"accuracy_neg : {metrics['accuracy_neg']:.3f}  (n={metrics['n_neg']})",
        f"accuracy     : {metrics['accuracy']:.3f}  (n={metrics['n_total']})",
    ]
    for cat in polar_cats:
        m = metrics[cat]
        lines.append(
            f"{cat:>10s}   precision={m['precision']:.3f}   "
            f"recall={m['recall']:.3f}   support={m['support']}"
        )
    return "\n".join(lines)
