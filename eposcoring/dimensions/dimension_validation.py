"""
optimize_n_pca_components(epo_dim, csv_path, ...)

Optimises the n_pca_components hyperparameter for the PCA → LDA pipeline
by sweeping over a candidate grid and selecting the value that maximises
mean OOS classification accuracy across all target categories.

Pipeline per candidate n:
    1. epo_dim.analyze_polar_pairs_pca_lda_all(n_pca_components=n)
       — re-fits PCA + LDA on the training poles.
    2. _eval_single_cat  (from eval_lda_validation)
       — projects pre-embedded validation sentences through the fitted axes.
    3. lda_2d.predict    (stored in the lda_result dict)
       — assigns each OOS projection to a class and computes accuracy.

Validation sentences are embedded once before the sweep; only the PCA
truncation and LDA re-fit vary across iterations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eposcoring.scripts.eval_lda_validation import (
    _SET_MAP,
    _load_and_assign_poles,
    _embed_sentences,
    _eval_single_cat,
)

# mirrors the label → integer mapping used in plot_lda_results
_LABEL_TO_INT = {"neg_target": 0, "pos_target": 1, "nuisance": 2}


# ── helpers ───────────────────────────────────────────────────────────────────

def _oos_accuracy(oos_result: dict, lda_2d) -> pd.Series:
    """Per-class and overall OOS classification rates for one category.

    Uses lda_2d (fitted on 2-D LD projections) to predict classes for the
    OOS sentences that have already been projected into LD space.

    Args:
        oos_result: Dict returned by _eval_single_cat, containing a "scores"
                    DataFrame with columns LD1, LD2, lda_class.
        lda_2d:     Fitted 2-D LDA stored in lda_result["lda_2d"].

    Returns:
        pd.Series with keys neg_target, pos_target, nuisance, overall,
        target_only.
    """
    scores = oos_result["scores"]
    X2d    = scores[["LD1", "LD2"]].values
    y_true = scores["lda_class"].map(_LABEL_TO_INT).values
    y_pred = lda_2d.predict(X2d)

    rates = {
        lbl: (y_pred[y_true == c] == c).mean()
        for lbl, c in _LABEL_TO_INT.items()
        if (y_true == c).sum() > 0
    }
    rates["overall"] = (y_pred == y_true).mean()

    # accuracy restricted to neg_target and pos_target (classes 0 and 1)
    target_mask = (y_true == 0) | (y_true == 1)
    rates["target_only"] = (
        (y_pred[target_mask] == y_true[target_mask]).mean()
        if target_mask.sum() > 0
        else np.nan
    )

    return pd.Series(rates, name="oos_accuracy")


# ── main optimisation function ────────────────────────────────────────────────

def optimize_n_pca_components(
    epo_dim,
    csv_path: str,
    candidates: list = None,
    set_map: dict = None,
    target_cats: list = None,
    metric: str = "overall",
) -> dict:
    """Sweep n_pca_components and return the value maximising mean OOS accuracy.

    Validation sentences are embedded once before the sweep.  For each
    candidate n, analyze_polar_pairs_pca_lda_all is called (which re-embeds
    the training poles and re-fits PCA + LDA), then the pre-embedded OOS
    sentences are projected and classified.

    Args:
        epo_dim:      EPODimension instance.
        csv_path:     Path to the validation CSV (same format as used by
                      eval_lda_all_cats_on_validation).
        candidates:   List of integer n_pca_components values to try.
                      Defaults to [5, 10, 15, 20, 25, 30].
        set_map:      Optional dict mapping integer set IDs to
                      (polar_cat, pole) tuples.  Defaults to _SET_MAP.
        target_cats:  Categories to include.  Defaults to epo_dim.polar_cats.
        metric:       Accuracy column to optimise.  One of:
                          "overall"     — accuracy across all classes (default)
                          "target_only" — accuracy on neg_target + pos_target,
                                          excluding nuisance sentences
                          "neg_target"  — accuracy on negative-pole class only
                          "pos_target"  — accuracy on positive-pole class only
                          "nuisance"    — accuracy on nuisance class only

    Returns:
        dict with keys:
            "best_n"          int    — optimal n_pca_components
            "best_score"      float  — mean <metric> at best_n
            "scores_df"       DataFrame (n × category + "mean") of OOS rates
            "all_lda_results" dict {n: lda_results_dict}
            "all_oos_results" dict {n: {cat: oos_result_dict}}
    """
    if candidates is None:
        candidates = [5, 10, 15, 20, 25, 30]
    if target_cats is None:
        target_cats = list(epo_dim.polar_cats)

    active_set_map = set_map if set_map is not None else _SET_MAP

    # ── early check: set_map must cover at least one target_cat ──────────────
    if metric == "target_only":
        mapped_cats = {cat for cat, _ in active_set_map.values() if cat is not None}
        missing = [c for c in target_cats if c not in mapped_cats]
        if missing:
            raise ValueError(
                f"metric='target_only' requires the set_map to contain entries "
                f"for every target category, but {missing} are not covered.\n"
                f"The active set_map maps to: {sorted(mapped_cats)}.\n"
                f"Pass a custom set_map whose values include "
                f"{target_cats}, or use metric='overall'."
            )

    # ── embed validation sentences once ───────────────────────────────────────
    print("Embedding validation sentences (once for all candidates)…")
    df_val   = _load_and_assign_poles(csv_path, active_set_map)
    val_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
    print(f"  {len(df_val)} sentences embedded.\n")

    # ── sweep ─────────────────────────────────────────────────────────────────
    records          = []   # [{n, cat, <metric>}, ...]
    all_lda_results  = {}
    all_oos_results  = {}

    for n in candidates:
        print(f"n_pca_components = {n}")
        lda_results = epo_dim.analyze_polar_pairs_pca_lda_all(n_pca_components=n)
        all_lda_results[n] = lda_results

        oos_for_n = {}
        for cat in target_cats:
            if cat not in lda_results:
                print(f"  {cat}: skipped (not in lda_results)")
                continue
            oos     = _eval_single_cat(df_val, val_embs, lda_results[cat], cat)
            acc     = _oos_accuracy(oos, lda_results[cat]["lda_2d"])
            oos_for_n[cat] = oos
            records.append({"n": n, "cat": cat, metric: float(acc[metric])})
            print(f"  {cat:20s}  {metric}: {acc[metric]:.1%}")

        all_oos_results[n] = oos_for_n
        print()

    # ── summarise ─────────────────────────────────────────────────────────────
    scores_df       = pd.DataFrame(records).pivot(index="n", columns="cat", values=metric)
    scores_df.index.name = "n_pca_components"
    scores_df["mean"] = scores_df.mean(axis=1)

    if scores_df["mean"].isna().all():
        raise ValueError(
            f"metric='{metric}' produced only NaN values across all candidates "
            f"and categories. This usually means the validation CSV contains no "
            f"sentences whose polar_cat matches any of {target_cats}.\n"
            f"Check that your set_map correctly maps set IDs to these categories, "
            f"or use metric='overall' instead."
        )

    best_n     = int(scores_df["mean"].idxmax())
    best_score = float(scores_df.loc[best_n, "mean"])

    print(f"Optimal n_pca_components = {best_n}  "
          f"(mean {metric} = {best_score:.1%})")

    return {
        "best_n":          best_n,
        "best_score":      best_score,
        "scores_df":       scores_df,
        "all_lda_results": all_lda_results,
        "all_oos_results": all_oos_results,
    }


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_optimization_results(opt_result: dict, metric: str = "overall") -> None:
    """Line plot of OOS accuracy vs n_pca_components, one line per category.

    Args:
        opt_result: Dict returned by optimize_n_pca_components.
        metric:     Column name that was optimised (used for the y-axis label).
    """
    scores_df = opt_result["scores_df"]
    best_n    = opt_result["best_n"]

    cat_cols = [c for c in scores_df.columns if c != "mean"]

    fig, ax = plt.subplots(figsize=(7, 4))

    for col in cat_cols:
        ax.plot(scores_df.index, scores_df[col], marker="o", label=col, alpha=0.8)

    ax.plot(scores_df.index, scores_df["mean"],
            color="black", linewidth=2, linestyle="--",
            marker="o", label="mean", zorder=5)

    ax.axvline(best_n, color="black", linewidth=0.8, linestyle=":",
               alpha=0.6, label=f"best n = {best_n}")

    ax.set_xlabel("n_pca_components", fontsize=11)
    ax.set_ylabel(f"OOS {metric} accuracy", fontsize=11)
    ax.set_title("PCA component sweep — OOS classification accuracy", fontsize=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(fontsize=9, framealpha=0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.show()
