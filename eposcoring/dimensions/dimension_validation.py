"""
optimize_n_pca_components(epo_dim, csv_path, ...)

Optimises the n_pca_components hyperparameter for the PCA → classifier pipeline
by sweeping over a candidate grid and selecting the value that maximises
a chosen OOS metric across all target categories.

Pipeline per candidate n:
    1. epo_dim.create_epo_space(n_pca_components=n)
       — re-fits PCA and the classifier on the training poles.
    2. _project_single_cat  (from eval_lda_validation)
       — projects pre-embedded validation sentences to PCA space.
    3. classifier.predict()
       — assigns each OOS projection to a class and computes metrics.

Validation sentences are embedded once before the sweep; only the PCA
truncation and classifier re-fit vary across iterations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, accuracy_score
from eposcoring.scripts.eval_lda_validation import (
    _embed_sentences,
    _project_single_cat,
)

_LABEL_TO_INT   = {"neg_target": 0, "pos_target": 1, "nuisance": 2}
_INT_TO_LABEL   = {0: "neg_target", 1: "pos_target", 2: "nuisance"}
_OVERALL_LABELS = [0, 1, 2]
_TARGET_LABELS  = [0, 1]

_GROUPS = ["overall", "target_only"]

_SKL_KW = dict(average=None, zero_division=0)


def _oos_accuracy(oos_result: dict, clf_result: dict) -> dict:
    """Per-class precision, recall, and accuracy for two groups.

    Groups:
        overall     — all three classes (neg_target, pos_target, nuisance)
        target_only — restricted to pos_target + neg_target rows

    Args:
        oos_result: Dict returned by _project_single_cat, containing a "scores"
                    DataFrame with a true_class column and an "X_pca" ndarray.
        clf_result: Classifier result dict containing "classifier".

    Returns:
        dict with keys "overall" and "target_only", each a dict of
        {precision: {label: float}, recall: {label: float}, accuracy: float}.
    """
    scores = oos_result["scores"]
    X_pca  = oos_result["X_pca"]
    y_true = scores["true_class"].map(_LABEL_TO_INT).values
    y_pred = clf_result["classifier"].predict(X_pca)

    def _per_class(y_t, y_p, labels):
        prec = precision_score(y_t, y_p, labels=labels, **_SKL_KW)
        rec  = recall_score(y_t, y_p, labels=labels, **_SKL_KW)
        acc  = {_INT_TO_LABEL[l]: accuracy_score(y_t == l, y_p == l) for l in labels}
        return (
            {_INT_TO_LABEL[l]: prec[i] for i, l in enumerate(labels)},
            {_INT_TO_LABEL[l]: rec[i]  for i, l in enumerate(labels)},
            acc,
        )

    prec_ov, rec_ov, acc_ov = _per_class(y_true, y_pred, _OVERALL_LABELS)
    result = {
        "overall": {
            "precision":          prec_ov,
            "recall":             rec_ov,
            "per_class_accuracy": acc_ov,
            "accuracy":           accuracy_score(y_true, y_pred),
        }
    }

    target_mask = (y_true == 0) | (y_true == 1)
    if target_mask.sum() > 0:
        y_t, y_p              = y_true[target_mask], y_pred[target_mask]
        prec_t, rec_t, acc_t  = _per_class(y_t, y_p, _TARGET_LABELS)
        result["target_only"] = {
            "precision":          prec_t,
            "recall":             rec_t,
            "per_class_accuracy": acc_t,
            "accuracy":           accuracy_score(y_t, y_p),
        }
    else:
        nan_t = {_INT_TO_LABEL[l]: np.nan for l in _TARGET_LABELS}
        result["target_only"] = {
            "precision":          dict(nan_t),
            "recall":             dict(nan_t),
            "per_class_accuracy": dict(nan_t),
            "accuracy":           np.nan,
        }

    return result


def _scalar_for_metric(acc: dict, metric: str) -> float:
    """Extract the scalar used for optimisation from the full metrics dict."""
    return float(acc[metric]["accuracy"])


# ── main optimisation function ────────────────────────────────────────────────

def optimize_n_pca_components(
    epo_dim,
    csv_path: str,
    candidates: list = None,
    target_cats: list = None,
    estimation_method: str = "lda",
    metric: str = "overall",
    clf_priors: list = None
) -> dict:
    """Sweep n_pca_components and return the value maximising mean OOS accuracy.

    Validation sentences are embedded once before the sweep.  For each
    candidate n, create_epo_space is called (re-embeds training poles and
    re-fits PCA + classifier), then OOS sentences are projected and classified.
    Candidates that cause a fitting error (e.g. too many PCA components for the
    available training samples) are skipped with a warning.

    Args:
        epo_dim:            EPODimension instance.
        csv_path:           Path to the validation CSV (same format as used by
                            eval_oos_local).
        candidates:         List of integer n_pca_components values to try.
                            Defaults to [5, 10, 15, 20, 25, 30].
        target_cats:        Categories to include.  Defaults to epo_dim.polar_cats.
        estimation_method:  "lda" or "qda".  Passed through to create_epo_space.
        metric:             Accuracy metric used to select the best n.  One of:
                                "overall"     — weighted accuracy across all classes
                                "target_only" — accuracy on neg_target + pos_target

    Returns:
        dict with keys:
            "best_n"          int    — optimal n_pca_components
            "best_score"      float  — mean <metric> accuracy at best_n
            "scores_df"       DataFrame (n x category + "mean") of metric scores
            "metrics_by_cat"  dict {cat: {group: DataFrame}} — full
                              per-class precision/recall and accuracy per group
                              per n; columns are prec_<label>, rec_<label>,
                              accuracy; index=n_pca_components
            "all_clf_results" dict {n: clf_results_dict}
            "all_oos_results" dict {n: {cat: oos_result_dict}}
    """
    if candidates is None:
        candidates = [5, 10, 15, 20, 25, 30]
    if target_cats is None:
        target_cats = list(epo_dim.polar_cats)

    # ── embed validation sentences once ───────────────────────────────────────
    print("Embedding validation sentences (once for all candidates)…")
    df_val   = pd.read_csv(csv_path)
    val_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
    print(f"  {len(df_val)} sentences embedded.\n")

    # ── sweep ─────────────────────────────────────────────────────────────────
    records         = []
    raw_metrics     = {cat: {} for cat in target_cats}
    all_clf_results = {}
    all_oos_results = {}

    for n in candidates:
        print(f"n_pca_components = {n}")
        try:
            clf_results = epo_dim.create_epo_space(
                n_pca_components=n, estimation_method=estimation_method, clf_priors = clf_priors
            )
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"  skipped: {e}\n")
            continue
        all_clf_results[n] = clf_results

        oos_for_n = {}
        for cat in target_cats:
            if cat not in clf_results:
                print(f"  {cat}: skipped (not in clf_results)")
                continue
            try:
                oos    = _project_single_cat(df_val, val_embs, clf_results[cat], cat)
                acc    = _oos_accuracy(oos, clf_results[cat])
            except (np.linalg.LinAlgError, ValueError) as e:
                print(f"  {cat}: skipped: {e}")
                continue
            scalar = _scalar_for_metric(acc, metric)
            oos_for_n[cat] = oos
            records.append({"n": n, "cat": cat, metric: scalar})
            grp = acc[metric]
            stats = "  ".join(
                f"{lbl}: prec={grp['precision'][lbl]:.2f}  rec={grp['recall'][lbl]:.2f}"
                for lbl in grp["precision"]
            )
            print(f"  {cat:20s}  acc={grp['accuracy']:.2f}  [{stats}]")
            raw_metrics[cat][n] = {g: acc[g] for g in _GROUPS}

        all_oos_results[n] = oos_for_n
        print()

    # ── summarise optimisation metric ─────────────────────────────────────────
    scores_df = pd.DataFrame(records).pivot(index="n", columns="cat", values=metric)
    scores_df.index.name = "n_pca_components"
    scores_df["mean"]    = scores_df.mean(axis=1)

    if scores_df["mean"].isna().all():
        raise ValueError(
            f"All candidates produced only NaN values for metric='{metric}'. "
            f"This usually means every candidate n was skipped due to fitting "
            f"errors, or the validation CSV has no sentences matching {target_cats}."
        )

    best_n     = int(scores_df["mean"].idxmax())
    best_score = float(scores_df.loc[best_n, "mean"])
    print(f"Optimal n_pca_components = {best_n}  "
          f"(mean {metric} accuracy = {best_score:.2%})")

    # ── build metrics_by_cat: {cat: {group: DataFrame}} ───────────────────────
    metrics_by_cat = {}
    for cat in target_cats:
        metrics_by_cat[cat] = {}
        for group in _GROUPS:
            rows = {}
            for n in candidates:
                if n not in raw_metrics[cat]:
                    continue
                m = raw_metrics[cat][n][group]
                flat = {}
                for lbl, v in m["precision"].items():
                    flat[f"prec_{lbl}"] = v
                for lbl, v in m["recall"].items():
                    flat[f"rec_{lbl}"] = v
                flat["accuracy"] = m["accuracy"]
                rows[n] = flat
            df = pd.DataFrame(rows).T.round(2)
            df.index.name = "n_pca_components"
            metrics_by_cat[cat][group] = df

    return {
        "best_n":          best_n,
        "best_score":      best_score,
        "scores_df":       scores_df,
        "metrics_by_cat":  metrics_by_cat,
        "all_clf_results": all_clf_results,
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
