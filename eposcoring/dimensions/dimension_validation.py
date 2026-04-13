"""
optimize_n_pca_components(epo_dim, csv_path, ...)

Optimises the n_pca_components hyperparameter for the PCA → LDA pipeline
by sweeping over a candidate grid and selecting the value that maximises
a chosen OOS metric across all target categories.

Pipeline per candidate n:
    1. epo_dim.analyze_polar_pairs_pca_lda_all(n_pca_components=n)
       — re-fits PCA + LDA on the training poles.
    2. _eval_single_cat  (from eval_lda_validation)
       — projects pre-embedded validation sentences through the fitted axes.
    3. lda_2d.predict    (stored in the lda_result dict)
       — assigns each OOS projection to a class and computes metrics.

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

from eposcoring.scripts.plot_lda_results import (
    plot_lda_all_cats
)

# mirrors the label → integer mapping used in plot_lda_results
_LABEL_TO_INT = {"neg_target": 0, "pos_target": 1, "nuisance": 2}

_GROUPS = ["target_only", "pos_target", "neg_target", "nuisance"]


# ── helpers ───────────────────────────────────────────────────────────────────

def _oos_accuracy(oos_result: dict, lda_2d) -> dict:
    """Precision, recall, and accuracy for every class group.

    For individual classes (pos_target, neg_target, nuisance) the metrics are
    computed one-vs-rest on the full OOS set:
        precision = TP / (TP + FP)
        recall    = TP / (TP + FN)
        accuracy  = (TP + TN) / N   [binary accuracy treating class as positive]

    For target_only the full set is restricted to pos_target + neg_target rows
    and pos_target is treated as the binary positive class:
        precision = TP_pos / (TP_pos + FP_pos)
        recall    = TP_pos / (TP_pos + FN_pos)
        accuracy  = (TP_pos + TN_neg) / N_target

    Args:
        oos_result: Dict returned by _eval_single_cat, containing a "scores"
                    DataFrame with columns LD1, LD2, lda_class.
        lda_2d:     Fitted 2-D LDA stored in lda_result["lda_2d"].

    Returns:
        dict with keys "pos_target", "neg_target", "nuisance", "target_only"
        (each a dict of {precision, recall, accuracy}) and "overall" (float).
    """
    scores = oos_result["scores"]
    X2d    = scores[["LD1", "LD2"]].values
    y_true = scores["lda_class"].map(_LABEL_TO_INT).values
    y_pred = lda_2d.predict(X2d)
    N      = len(y_true)

    def _binary_metrics(pos_mask_true, pos_mask_pred, n_total):
        tp = int(( pos_mask_true &  pos_mask_pred).sum())
        fp = int((~pos_mask_true &  pos_mask_pred).sum())
        fn = int(( pos_mask_true & ~pos_mask_pred).sum())
        tn = int((~pos_mask_true & ~pos_mask_pred).sum())
        return {
            "precision": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
            "recall":    tp / (tp + fn) if (tp + fn) > 0 else np.nan,
            "accuracy":  (tp + tn) / n_total if n_total > 0 else np.nan,
        }

    # ── per-class one-vs-rest ──────────────────────────────────────────────────
    result = {}
    print(f"_LABEL_TO_INT.items() = {_LABEL_TO_INT.items()}")
    print(f"scores = {scores}")
    print(f"y_true = {y_true}")
    print(f"y_pred = {y_pred}")
    for lbl, c in _LABEL_TO_INT.items():
        result[lbl] = _binary_metrics(y_true == c, y_pred == c, N)

    # ── target_only: binary on pos_target vs neg_target subset ────────────────
    target_mask = (y_true == 0) | (y_true == 1)
    if target_mask.sum() > 0:
        y_t = y_true[target_mask]
        y_p = y_pred[target_mask]
        result["target_only"] = _binary_metrics(y_t == 1, y_p == 1, len(y_t))
    else:
        result["target_only"] = {"precision": np.nan, "recall": np.nan, "accuracy": np.nan}

    result["overall"] = float((y_pred == y_true).mean()) if N > 0 else np.nan
    return result


def _scalar_for_metric(acc: dict, metric: str) -> float:
    """Extract the scalar used for optimisation from the full metrics dict."""
    if metric == "overall":
        return float(acc["overall"])
    return float(acc[metric]["accuracy"])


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
        metric:       Accuracy metric used to select the best n.  One of:
                          "overall"     — accuracy across all classes (default)
                          "target_only" — accuracy on neg_target + pos_target,
                                          excluding nuisance sentences
                          "neg_target"  — accuracy on negative-pole class only
                          "pos_target"  — accuracy on positive-pole class only
                          "nuisance"    — accuracy on nuisance class only

    Returns:
        dict with keys:
            "best_n"          int    — optimal n_pca_components
            "best_score"      float  — mean <metric> accuracy at best_n
            "scores_df"       DataFrame (n x category + "mean") of metric scores
            "metrics_by_cat"  dict {cat: {group: DataFrame}} — full
                              precision/recall/accuracy per group per n, where
                              each DataFrame has index=n_pca_components and
                              columns=[precision, recall, accuracy]
            "all_lda_results" dict {n: lda_results_dict}
            "all_oos_results" dict {n: {cat: oos_result_dict}}
    """
    if candidates is None:
        candidates = [5, 10, 15, 20, 25, 30]
    if target_cats is None:
        target_cats = list(epo_dim.polar_cats)

    active_set_map = set_map if set_map is not None else _SET_MAP

    # ── early check: set_map must cover target_cats when metric needs them ─────
    if metric in ("target_only", "pos_target", "neg_target"):
        mapped_cats = {cat for cat, _ in active_set_map.values() if cat is not None}
        missing = [c for c in target_cats if c not in mapped_cats]
        if missing:
            raise ValueError(
                f"metric='{metric}' requires the set_map to contain entries "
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
    # records: flat list for building scores_df (optimisation metric only)
    records         = []
    # raw_metrics: {cat: {n: {group: {precision, recall, accuracy}}}}
    raw_metrics     = {cat: {} for cat in target_cats}
    all_lda_results = {}
    all_oos_results = {}

    for n in candidates:
        print(f"n_pca_components = {n}")
        lda_results = epo_dim.analyze_polar_pairs_pca_lda_all(n_pca_components=n)
        all_lda_results[n] = lda_results

        oos_for_n = {}
        for cat in target_cats:
            if cat not in lda_results:
                print(f"  {cat}: skipped (not in lda_results)")
                continue
            oos    = _eval_single_cat(df_val, val_embs, lda_results[cat], cat)
            acc    = _oos_accuracy(oos, lda_results[cat]["lda_2d"])
            scalar = _scalar_for_metric(acc, metric)
            oos_for_n[cat] = oos
            records.append({"n": n, "cat": cat, metric: scalar})
            print(f"  {cat:20s}  {metric}: {scalar:.1%}")
            raw_metrics[cat][n] = {g: acc[g] for g in _GROUPS}
            if n == 10:
                plot_lda_all_cats(
                    epo_dim=epo_dim,
                    target_cats=[cat],
                    lda_results=lda_results,
                    eval_results=oos_for_n,
                    )

        all_oos_results[n] = oos_for_n
        print()

    # ── summarise optimisation metric ─────────────────────────────────────────
    scores_df = pd.DataFrame(records).pivot(index="n", columns="cat", values=metric)
    scores_df.index.name = "n_pca_components"
    scores_df["mean"]    = scores_df.mean(axis=1)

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
          f"(mean {metric} accuracy = {best_score:.1%})")

    # ── build metrics_by_cat: {cat: {group: DataFrame}} ───────────────────────
    metrics_by_cat = {}
    for cat in target_cats:
        metrics_by_cat[cat] = {}
        for group in _GROUPS:
            rows = {
                n: raw_metrics[cat][n][group]
                for n in candidates
                if n in raw_metrics[cat]
            }
            df = pd.DataFrame(rows, index=["precision", "recall", "accuracy"]).T
            df.index.name = "n_pca_components"
            metrics_by_cat[cat][group] = df

    return {
        "best_n":          best_n,
        "best_score":      best_score,
        "scores_df":       scores_df,
        "metrics_by_cat":  metrics_by_cat,
        "all_lda_results": all_lda_results,
        "all_oos_results": all_oos_results,
    }


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_optimization_results(opt_result: dict, cats: list = None) -> None:
    """4 subplots per category — one per group — each showing precision,
    recall, and accuracy vs n_pca_components.

    Groups: target_only | pos_target | neg_target | nuisance

    Args:
        opt_result: Dict returned by optimize_n_pca_components.
        cats:       Categories to plot. Defaults to all cats in metrics_by_cat.
    """
    metrics_by_cat = opt_result["metrics_by_cat"]
    best_n         = opt_result["best_n"]

    if cats is None:
        cats = list(metrics_by_cat.keys())

    metric_styles = {
        "precision": dict(marker="o", linestyle="-",  label="Precision"),
        "recall":    dict(marker="s", linestyle="--", label="Recall"),
        "accuracy":  dict(marker="^", linestyle=":",  label="Accuracy"),
    }

    for cat in cats:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=False)
        fig.suptitle(f"Category: {cat}", fontsize=13, fontweight="bold", y=1.01)

        for ax, group in zip(axes, _GROUPS):
            df = metrics_by_cat[cat][group]
            for m, style in metric_styles.items():
                ax.plot(df.index, df[m], **style, alpha=0.85)

            ax.axvline(best_n, color="black", linewidth=0.8,
                       linestyle=":", alpha=0.55, label=f"best n={best_n}")
            ax.set_title(group, fontsize=11, fontweight="bold")
            ax.set_xlabel("n_pca_components", fontsize=10)
            if ax is axes[0]:
                ax.set_ylabel("Score", fontsize=10)
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f"{y:.0%}")
            )
            ax.legend(fontsize=8, framealpha=0.5)
            for spine in ax.spines.values():
                spine.set_visible(False)

        plt.tight_layout()
        plt.show()
