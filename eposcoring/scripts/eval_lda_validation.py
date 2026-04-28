"""
eval_lda_on_validation(epo_dim, lda_result, target_cat, csv_path)

Tests the LDA discriminant axes returned by analyze_polar_pairs_pca_lda
against the unseen validation sentences in the CSV file.

The CSV has columns: id, set, set_label, sentence
Set/label mapping:
    1 → Positive Substance  (substance pos)
    2 → Negative Substance  (substance neg)
    3 → Agency              (agency  pos)
    4 → Inaction            (agency  neg)
    5 → Confidence          (feel    pos)
    6 → Concern             (feel    neg)

For each target_cat the function:
  1. Loads the CSV and assigns the matching LDA classes (0/1/2) per row.
  2. Encodes each sentence with the language model (CLS-excluded mean pool
     over all non-padding tokens, same layers as epo_dim).
  3. Projects into PCA space (using lda_result["pca_components"]).
  4. Projects into LD space (using lda_result["lda_vectors_pca"]).
  5. Returns full per-sentence scores and a class-level summary.
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# Mapping from (set_id) → (polar_cat, pole)
_SET_MAP = {
    1: ("substance", "pos"),
    2: ("substance", "neg"),
    3: ("agency",  "pos"),
    4: ("agency",  "neg"),
    5: ("feel",    "pos"),
    6: ("feel",    "neg"),
}


def _load_and_map_csv(csv_path: str, active_set_map: dict):
    """Load the validation CSV and map the set number and label
     columns to the polar_cats using active_set_map."""
    df = pd.read_csv(csv_path)
    df["polar_cat"] = df["set"].map(lambda s: active_set_map.get(s, (None, None))[0])
    df["pole"]      = df["set"].map(lambda s: active_set_map.get(s, (None, None))[1])
    return df


def _project_single_cat(df, embs, lda_result: dict, target_cat: str) -> dict:
    """Project embeddings through one cat's LDA axes and summarize.

    Args:
        df:         Input data where the `set` and `set_label` columns 
                    have been mapped to polar categories and pole labels.
        embs:       ndarray (n, emb_dim) — already-embedded sentences.
        lda_result: Dict returned by analyze_polar_pairs_pca_lda for target_cat.
        target_cat: The category being evaluated.

    Returns the standard eval_result dict. 
    Therein, the "scores" field contains a df with columns
    "id", "set", "set_label", "polar_cat", "pole", "lda_class", "sentence", "LD1", "LD2",

    """
    pca_comps = lda_result["pca_components"]
    ld_vecs   = lda_result["lda_vectors_pca"]

    df = df.copy()

    # map cat and pole fields to targets for LDA:
    def _lda_class(row):
        if row["polar_cat"] == target_cat:
            return "pos_target" if row["pole"] == "pos" else "neg_target"
        return "nuisance"

    df["lda_class"] = df.apply(_lda_class, axis=1)

    # Project embeddings on PCs and LDs
    pca_proj = embs @ pca_comps.T
    ld_proj  = pca_proj @ ld_vecs.T

    # Store LD projections in input df
    df["LD1"] = ld_proj[:, 0]
    df["LD2"] = ld_proj[:, 1]

    # Compute summary statistics for both LDs in each category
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
    df_summary.index = pd.MultiIndex.from_tuples(df_summary.index, names=["class", "stat"])

    return {
        "scores": df[["id", "set", "set_label", "polar_cat", "pole",
                       "lda_class", "sentence", "LD1", "LD2"]],
        "class_summary": df_summary,
        "train_class_means": lda_result["class_means"],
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


# Rename: eval_oos_local
def apply_transform_all_cats(
    epo_dim,
    lda_results_dict: dict,
    csv_path: str,
    set_map: dict = None,
) -> dict:
    
    """Evaluate all categories simultaneously on the validation CSV.

    Embeds validation sentences once, straightens mapping of labels, 
    then projects on each category's LDA axes.

    Args:
        epo_dim:          EPODimension instance.
        lda_results_dict: Dict mapping cat name → lda_result, as returned by
                          analyze_polar_pairs_pca_lda_all().
        csv_path:         Path to the validation CSV.
        set_map:          Optional custom set-ID → (polar_cat, pole) mapping.
                          Defaults to the built-in _SET_MAP.

    Returns:
        dict mapping each cat name to its eval_result dict — directly
        passable to plot_lda_all_cats() and label_data().
    """
    active_set_map = set_map if set_map is not None else _SET_MAP
    df = _load_and_map_csv(csv_path, active_set_map)

    print(f"Embedding {len(df)} validation sentences…")
    embs = _embed_sentences(df["sentence"].tolist(), epo_dim)

    result = {
        cat: _project_single_cat(df,embs,lda_result,cat)
        for cat, lda_result in lda_results_dict.items()
    }
    # result["epo_dim"] = epo_dim

    return result


def label_data(
    lda_results_dict,
    projections,
) -> dict:
    
    """Compute accuracy, precision and recall for each category

    Args:
        lda_results_dict: Dict mapping cat name → lda_result, as returned by
                          analyze_polar_pairs_pca_lda_all().
        projections:      dict containing the LDA projections of the label data 

    Returns:
        The same lda_results_dict with one added epo_label column 
        for each category contained in the input dict.

    """
    data = projections.copy()

    for cat in data:
        print(cat)
        df                               = data[cat]['scores']
        X2d                              = df[["LD1", "LD2"]].values
        y_pred                           = lda_results_dict[cat]['lda_2d'].predict(X2d)
        cat_label                        = "label_" + cat 
        epo_label                        = "epo_" + cat_label
        data[cat]['scores'][epo_label]   = y_pred
    
    return data


def performance_metrics():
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
