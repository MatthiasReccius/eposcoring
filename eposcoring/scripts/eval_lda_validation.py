"""
eval_oos_local(epo_dim, clf_results, csv_path)

Evaluates all categories on out-of-sample validation sentences.

The CSV has columns: id, sentence, <Cat1>, <Cat2>, ...
Each category column contains integer class labels:
    0 → neg_target
    1 → pos_target
    2 → nuisance

Pipeline:
  1. Load CSV and embed sentences once.
  2. For each category: project embeddings to PCA space.
  3. Call classifier.predict() and attach predicted labels.
  4. Return labeled results.
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


_INT_TO_LABEL = {0: "neg_target", 1: "pos_target", 2: "nuisance"}

def _project_single_cat(df, embs, clf_result: dict, target_cat: str) -> dict:
    """Project embeddings to PCA space for one target_cat.

    Args:
        df:         Validation DataFrame with columns id, sentence, and one
                    integer column per category (0=neg_target, 1=pos_target,
                    2=nuisance).
        embs:       ndarray (n, emb_dim) — already-embedded sentences.
        clf_result: Dict returned by analyze_polar_pairs_pca_lda_all for target_cat.
        target_cat: Name of the category column to evaluate.

    Returns a dict with:
        "scores"  — DataFrame with columns id, sentence, true_class.
        "X_pca"   — ndarray (n, n_pca_components) for passing to classifier.predict().
    """
    pca_comps = clf_result["pca_components"]
    df = df.copy()
    df["true_class"] = df[target_cat].map(_INT_TO_LABEL)
    X_pca = embs @ pca_comps.T
    return {
        "scores": df[["id", "sentence", "true_class"]],
        "X_pca":  X_pca,
    }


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
        attention = enc["attention_mask"][0]      # (seq_len,)
        n_tokens = int(attention.sum().item())

        with torch.no_grad():
            out = lm.model(**enc)
            states = out.hidden_states

            if concatenate:
                emb = torch.cat([states[l] for l in layers], dim=-1).squeeze(0)
            else:
                emb = torch.stack([states[l] for l in layers]).sum(0).squeeze(0)

        # mean pool over real tokens (exclude padding; keep CLS if present)
        token_embs = emb[:n_tokens]               # (n_tokens, emb_dim)
        mean_emb = token_embs.mean(dim=0).cpu().numpy()
        embeddings.append(mean_emb)

    return np.array(embeddings)


def eval_lda_on_validation(
    epo_dim,
    lda_result: dict,
    target_cat: str,
    csv_path: str,
    set_map: dict = None,
) -> dict:
    """Score validation sentences through already-fitted LDA axes.

    Args:
        epo_dim:     EPODimension instance (supplies language model + config).
        lda_result:  Dict returned by epo_dim.analyze_polar_pairs_pca_lda().
        target_cat:  The category that was used as target when running LDA.
        csv_path:    Path to the validation CSV.
        set_map:     Optional dict mapping integer set IDs to (polar_cat, pole)
                     tuples, e.g. {1: ("substance", "pos"), ...}.
                     Defaults to the built-in _SET_MAP.

    Returns:
        dict with keys:
            "scores"         DataFrame — one row per sentence with columns
                             [id, set, set_label, sentence, lda_class,
                              pole, LD1, LD2]
            "class_summary"  DataFrame — mean, SD, min, max of LD1/LD2 per
                             lda_class, MultiIndex (class, stat)
            "train_class_means"  class_means from the lda_result for reference
    """
    active_set_map = set_map if set_map is not None else _SET_MAP
    pca_comps = lda_result["pca_components"]         # (k, emb_dim)
    ld_vecs   = lda_result["lda_vectors_pca"]        # (2, k)

    # ── load CSV ──────────────────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    df["polar_cat"] = df["set"].map(lambda s: active_set_map.get(s, (None, None))[0])
    df["pole"]      = df["set"].map(lambda s: active_set_map.get(s, (None, None))[1])

    # assign LDA class label
    def _lda_class(row):
        if row["polar_cat"] == target_cat:
            return "pos_target" if row["pole"] == "pos" else "neg_target"
        return "nuisance"

    df["lda_class"] = df.apply(_lda_class, axis=1)

    # ── embed ─────────────────────────────────────────────────────────────────
    print(f"Embedding {len(df)} validation sentences…")
    embs = _embed_sentences(df["sentence"].tolist(), epo_dim)  # (n, emb_dim)

    # ── project ──────────────────────────────────────────────────────────────
    pca_proj = embs @ pca_comps.T          # (n, k)
    ld_proj  = pca_proj @ ld_vecs.T        # (n, 2)

    df["LD1"] = ld_proj[:, 0]
    df["LD2"] = ld_proj[:, 1]

    # ── class summary ─────────────────────────────────────────────────────────
    stat_rows = {}
    for cls in ["neg_target", "pos_target", "nuisance"]:
        mask = df["lda_class"] == cls
        vals = ld_proj[mask.values]
        if len(vals) == 0:
            continue
        stat_rows[(cls, "mean")] = vals.mean(axis=0)
        stat_rows[(cls, "sd")]   = vals.std(axis=0)
        stat_rows[(cls, "min")]  = vals.min(axis=0)
        stat_rows[(cls, "max")]  = vals.max(axis=0)

    df_summary = pd.DataFrame(stat_rows, index=["LD1", "LD2"]).T
    df_summary.index = pd.MultiIndex.from_tuples(df_summary.index,
                                                  names=["class", "stat"])

    return {
        "scores": df[["id", "set", "set_label", "polar_cat", "pole",
                       "lda_class", "sentence", "LD1", "LD2"]],
        "class_summary": df_summary,
        "train_class_means": lda_result["class_means"],
    }


def eval_oos_local(
    epo_dim,
    clf_results: dict,
    csv_path: str,
) -> dict:
    """Embed validation sentences, classify each category, return labeled results.

    CSV format: id, sentence, <Cat1>, <Cat2>, ... where category columns
    contain integer class labels (0=neg_target, 1=pos_target, 2=nuisance).

    Args:
        epo_dim:     EPODimension instance.
        clf_results: Dict mapping cat name → classifier result dict.
        csv_path:    Path to the validation CSV.

    Returns:
        dict {cat: {"scores": DataFrame with epo_label_<cat> column, "X_pca": ndarray}}
    """
    df = pd.read_csv(csv_path)
    print(f"Embedding {len(df)} validation sentences…")
    embs = _embed_sentences(df["sentence"].tolist(), epo_dim)

    projections = {
        cat: _project_single_cat(df, embs, clf_result, cat)
        for cat, clf_result in clf_results.items()
    }
    return label_data(clf_results, projections)


def label_data(
    clf_results: dict,
    projections: dict,
) -> dict:
    """Apply classifier to PCA-projected data and attach predicted labels.

    Args:
        clf_results:  Dict mapping cat name → classifier result dict.
        projections:  Dict mapping cat name → _project_single_cat output.

    Returns:
        projections with an epo_label_<cat> column added to each scores DataFrame.
    """
    data = projections.copy()

    for cat in data:
        print(cat)
        clf    = clf_results[cat]["classifier"]
        X_pca  = projections[cat]["X_pca"]
        y_pred = clf.predict(X_pca)
        data[cat]["scores"]["epo_label_" + cat] = y_pred

    return data


def performance_metrics():
    """Compute accuracy, precision and recall for each category
    """
    return None


def plot_lda_validation(eval_result: dict, target_cat: str):
    """Scatter plot of LD1/LD2 for the validation sentences.

    Overlays training class means (from lda_result) as large crosses.

    Args:
        eval_result:  Dict returned by eval_lda_on_validation().
        target_cat:   Used only for the plot title.

    Returns:
        fig, ax
    """
    scores = eval_result["scores"]
    train_cm = eval_result["train_class_means"]

    class_style = {
        "pos_target": dict(color="#2196F3", marker="^", label="pos_target (val)"),
        "neg_target": dict(color="#E53935", marker="v", label="neg_target (val)"),
        "nuisance":   dict(color="#9E9E9E", marker="o", label="nuisance (val)"),
    }

    fig, ax = plt.subplots(figsize=(7, 6))

    for cls, style in class_style.items():
        mask = scores["lda_class"] == cls
        ax.scatter(
            scores.loc[mask, "LD1"], scores.loc[mask, "LD2"],
            color=style["color"], marker=style["marker"],
            alpha=0.6, s=50, label=style["label"], linewidths=0,
        )

    # training class means + SD bars
    for cls in ["neg_target", "pos_target", "nuisance"]:
        if (cls, "mean") not in train_cm.index:
            continue
        mu = train_cm.loc[(cls, "mean")]
        sd = train_cm.loc[(cls, "sd")]
        color = class_style[cls]["color"]
        ax.scatter(mu["LD1"], mu["LD2"], color=color, marker="X",
                   s=200, zorder=6, edgecolors="black", linewidths=0.5)
        ax.errorbar(mu["LD1"], mu["LD2"],
                    xerr=sd["LD1"], yerr=sd["LD2"],
                    fmt="none", color=color, alpha=0.5,
                    capsize=4, linewidth=1.2, zorder=5)
        ax.annotate(f"{cls}\n(train μ)", (mu["LD1"], mu["LD2"]),
                    xytext=(5, 4), textcoords="offset points",
                    fontsize=7.5, color=color)

    ax.axhline(0, color="lightgrey", lw=0.8, ls="--")
    ax.axvline(0, color="lightgrey", lw=0.8, ls="--")
    ax.set_xlabel("LD1"); ax.set_ylabel("LD2")
    ax.set_title(f"LDA validation — target: {target_cat}", fontweight="bold")
    ax.legend(fontsize=8, loc="best", framealpha=0.6)
    fig.tight_layout()
    return fig, ax
