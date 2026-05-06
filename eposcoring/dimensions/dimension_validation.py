"""
optimize_n_pca_components(epo_dim, csv_path, ...)

Sweeps n_pca_components and selects the value maximising a chosen OOS metric
on the two-branch (pos/neg) classifier built by epo_dim.create_epo_space.

Per candidate n:
    1. epo_dim.create_epo_space(n_pca_components=n)
       — re-runs PCA (P - N) and refits clf_pos + clf_neg.
    2. Pre-embedded validation sentences are projected through the new PCA
       basis and routed to clf_pos / clf_neg by their CSV column-value.
    3. Metrics are computed via compute_metrics from eval_lda_validation.

Validation sentences are embedded once before the sweep; only the PCA
truncation and classifier refit vary across iterations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from eposcoring.scripts.eval_lda_validation import (
    _embed_sentences,
    _build_eval_table,
    compute_metrics,
)


def _score_with_space(eval_tbl: pd.DataFrame, sent_embs: np.ndarray, epo_space: dict) -> pd.DataFrame:
    """Project sentence embeddings, route each eval point to its branch, predict.

    Returns a copy of eval_tbl with pred_cat and correct columns added.
    """
    pca_comps = epo_space["pos"]["pca_components"]
    X_pca_all = sent_embs @ pca_comps.T

    out = eval_tbl.copy()
    pred_cats = []
    for branch, idx in zip(out["branch"].values, out["row_idx"].values):
        clf          = epo_space[branch]["classifier"]
        class_labels = epo_space[branch]["class_labels"]
        y_pred       = int(clf.predict(X_pca_all[idx:idx + 1])[0])
        pred_cats.append(class_labels[y_pred])
    out["pred_cat"] = pred_cats
    out["correct"]  = out["pred_cat"] == out["true_cat"]
    return out


def optimize_n_pca_components(
    epo_dim,
    csv_path: str,
    candidates: list = None,
    estimation_method: str = "lda",
    metric: str = "accuracy",
    clf_priors: list = None,
    center: bool = True,
) -> dict:
    """Sweep n_pca_components and pick the value maximising `metric`.

    Args:
        epo_dim:            EPODimension instance.
        csv_path:           Path to validation CSV (same format as eval_oos_local).
        candidates:         List of integer n_pca_components values to try.
                            Defaults to [5, 10, 15, 20, 25, 30].
        estimation_method:  'lda' or 'qda'. Forwarded to create_epo_space.
        metric:             Scalar metric to maximise. Must be a column in the
                            returned metrics_by_n DataFrame:
                                'accuracy'             — overall pooled accuracy
                                'accuracy_pos'         — pos-branch accuracy
                                'accuracy_neg'         — neg-branch accuracy
                                '<cat>_precision'      — per-category precision
                                '<cat>_recall'         — per-category recall
        clf_priors:         Forwarded to create_epo_space.

    Returns:
        dict with keys:
            best_n            int
            best_score        float
            metrics_by_n      DataFrame indexed by n with one column per metric
            all_epo_spaces    {n: epo_space dict from create_epo_space}
            all_scored_tables {n: scored eval_tbl DataFrame}
    """
    if candidates is None:
        candidates = [5, 10, 15, 20, 25, 30]

    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"optimize_n_pca_components expects exactly 2 polar_cats; got "
            f"{len(polar_cats)}: {polar_cats}"
        )

    # ── load + embed validation sentences once ───────────────────────────────
    print("Embedding validation sentences (once for all candidates)…")
    df_val = pd.read_csv(csv_path)
    sent_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
    print(f"  {len(df_val)} sentences embedded.")

    eval_tbl = _build_eval_table(df_val, polar_cats)
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")
    print(f"  {len(eval_tbl)} eval points routed.\n")

    # ── sweep ────────────────────────────────────────────────────────────────
    rows              = {}
    all_epo_spaces    = {}
    all_scored_tables = {}

    for n in candidates:
        print(f"n_pca_components = {n}")
        try:
            epo_space = epo_dim.create_epo_space(
                n_pca_components=n,
                estimation_method=estimation_method,
                clf_priors=clf_priors,
                center=center
            )
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"  skipped: {e}\n")
            continue
        all_epo_spaces[n] = epo_space

        scored = _score_with_space(eval_tbl, sent_embs, epo_space)
        m      = compute_metrics(scored, polar_cats)
        all_scored_tables[n] = scored

        flat = {
            "accuracy":     m["accuracy"],
            "accuracy_pos": m["accuracy_pos"],
            "accuracy_neg": m["accuracy_neg"],
        }
        for cat in polar_cats:
            flat[f"{cat}_precision"] = m[cat]["precision"]
            flat[f"{cat}_recall"]    = m[cat]["recall"]
        rows[n] = flat

        print(f"  acc={m['accuracy']:.3f}  acc_pos={m['accuracy_pos']:.3f}  "
              f"acc_neg={m['accuracy_neg']:.3f}")
        for cat in polar_cats:
            print(f"  {cat:>10s}  prec={m[cat]['precision']:.3f}  "
                  f"rec={m[cat]['recall']:.3f}  support={m[cat]['support']}")
        print()

    if not rows:
        raise ValueError("All candidates were skipped — check candidates / data.")

    metrics_by_n = pd.DataFrame(rows).T.sort_index()
    metrics_by_n.index.name = "n_pca_components"

    if metric not in metrics_by_n.columns:
        raise ValueError(
            f"metric '{metric}' not available. Choose from: {list(metrics_by_n.columns)}"
        )

    best_idx = metrics_by_n[metric].idxmax()
    if pd.isna(best_idx):
        raise ValueError(f"metric '{metric}' is NaN for every candidate.")
    best_n     = int(best_idx)
    best_score = float(metrics_by_n.loc[best_n, metric])
    print(f"Optimal n_pca_components = {best_n}  ({metric} = {best_score:.3f})")

    return {
        "best_n":            best_n,
        "best_score":        best_score,
        "metrics_by_n":      metrics_by_n,
        "all_epo_spaces":    all_epo_spaces,
        "all_scored_tables": all_scored_tables,
    }


def plot_optimization_results(opt_result: dict) -> None:
    """Plot all metrics vs n_pca_components on a single axes."""
    df     = opt_result["metrics_by_n"]
    best_n = opt_result["best_n"]

    _, ax = plt.subplots(figsize=(9, 5))
    for col in df.columns:
        ax.plot(df.index, df[col], marker="o", label=col, alpha=0.85)
    ax.axvline(best_n, color="black", linewidth=0.8, linestyle=":",
               alpha=0.55, label=f"best n={best_n}")
    ax.set_xlabel("n_pca_components")
    ax.set_ylabel("score")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend(fontsize=8, framealpha=0.5, loc="best")
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    plt.show()
