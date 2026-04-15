"""
plot_lda_all_cats(epo_dim, target_cats)

Runs analyze_polar_pairs_pca_lda for every target_cat and produces a
summary figure with one subplot per target_cat.

Each subplot shows:
  • Individual pole projections as scatter points
    – shape:  ^ pos  |  v neg
    – colour: one per category (target highlighted, others muted)
  • Class mean markers (X) for neg_target, pos_target, nuisance
  • Error bars (±1 SD) on each class mean
  • Eigenvalue ratio as subplot title annotation
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import ipywidgets as widgets
from IPython.display import display
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from eposcoring.dimensions.dimension_validation import _LABEL_TO_INT

_POLE_MARKERS = {"pos": "^", "neg": "v"}

# colours cycling for categories; target gets full saturation, others are muted
_CAT_COLORS = [
    "#2196F3",  # blue
    "#E53935",  # red
    "#43A047",  # green
    "#FB8C00",  # orange
    "#8E24AA",  # purple
]

_INT_TO_LABEL = {0: "neg_target", 1: "pos_target", 2: "nuisance"}

def plot_ellipse(mean, cov, color, ax):
    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = np.arctan(u[1] / u[0])
    angle = 180 * angle / np.pi  # convert to degrees
    # filled Gaussian at 2 standard deviation
    ell = mpl.patches.Ellipse(
        mean,
        2 * v[0] ** 0.5,
        2 * v[1] ** 0.5,
        angle=180 + angle,
        facecolor=color,
        edgecolor="black",
        linewidth=2,
    )
    ell.set_clip_box(ax.bbox)
    ell.set_alpha(0.4)
    ax.add_artist(ell)


def plot_result(estimator, X, y, metrics, ax, target_cat):
    _C_POS      = "#0EA622"
    _C_NEG      = "#EA1616"
    _C_NUISANCE = "#369CF0"

    cmap3 = mcolors.ListedColormap([_C_NEG, _C_POS, _C_NUISANCE])

    DecisionBoundaryDisplay.from_estimator(
        estimator,
        X,
        response_method="predict",
        plot_method="pcolormesh",
        ax=ax,
        cmap=cmap3,
        alpha=0.3,
        grid_resolution=2000
    )
    DecisionBoundaryDisplay.from_estimator(
        estimator,
        X,
        response_method="predict_proba",
        plot_method="contour",
        ax=ax,
        alpha=1.0,
        levels=[0.5, 1.5],
        grid_resolution=2000
    )

    y_pred = estimator.predict(X)
    X_right, y_right = X[y == y_pred], y[y == y_pred]
    X_wrong, y_wrong = X[y != y_pred], y[y != y_pred]
    ax.scatter(X_right[:, 0], X_right[:, 1], c=y_right, s=20, cmap=cmap3, alpha=0.5)
    ax.scatter(X_wrong[:, 0], X_wrong[:, 1], c=y_wrong, s=30, cmap=cmap3, alpha=0.9, marker="x")

    ax.scatter(
        estimator.means_[:, 0],
        estimator.means_[:, 1],
        c="yellow", s=200, marker="*", edgecolor="black", zorder=7,
    )

    if isinstance(estimator, LinearDiscriminantAnalysis):
        covariance = [estimator.covariance_] * 3
    else:
        covariance = estimator.covariance_  # QDA already has one per class

    for i, color in enumerate([_C_NEG, _C_POS, _C_NUISANCE]):
        plot_ellipse(estimator.means_[i], covariance[i], color, ax)

    ax.tick_params(labelsize=11)
    ax.set_title(f"target: {target_cat}  [train]", fontsize=13, fontweight="bold")

    handles = [
        mpatches.Patch(color=_C_POS,      label=f"{target_cat} pos"),
        mpatches.Patch(color=_C_NEG,      label=f"{target_cat} neg"),
        mpatches.Patch(color=_C_NUISANCE, label="nuisance"),
    ]

    # ----- metrics text box -----
    metric_text = (
        f"{target_cat} pos\n"
        f"  precision: {metrics['pos_target']['precision']:.3f}\n"
        f"  recall:    {metrics['pos_target']['recall']:.3f}\n"
        f"  accuracy:  {metrics['pos_target']['accuracy']:.3f}\n\n"
        f"{target_cat} neg\n"
        f"  precision: {metrics['neg_target']['precision']:.3f}\n"
        f"  recall:    {metrics['neg_target']['recall']:.3f}\n"
        f"  accuracy:  {metrics['neg_target']['accuracy']:.3f}\n\n"
        f"nuisance\n"
        f"  precision: {metrics['nuisance']['precision']:.3f}\n"
        f"  recall:    {metrics['nuisance']['recall']:.3f}\n"
        f"  accuracy:  {metrics['nuisance']['accuracy']:.3f}"
    )

    ax.text(
        0.02, 0.98,
        metric_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="gray")
    )

    ax.legend(handles=handles, fontsize=10, loc="best", framealpha=0.6)


def _plot_one_cat(ax, target_cat, lda_result, 
                  eval_results, train_lda_result=None):
    """Render a single LDA subplot into ax."""
    _C_POS      = "#0EA622"   # dark green  — target positive
    _C_NEG      = "#EA1616"   # red         — target negative
    _C_NUISANCE = "#369CF0"   # light blue  — nuisance

    class_label_style = {
        "neg_target": dict(color=_C_NEG,      marker="o", s=220, zorder=6),
        "pos_target": dict(color=_C_POS,      marker="o", s=220, zorder=6),
        "nuisance":   dict(color=_C_NUISANCE, marker="X", s=220, zorder=6),
    }

    ax.cla()

    if eval_results is not None:
        # ── OOS mode ──────────────────────────────────────────────────────────
        ev       = eval_results[target_cat]
        scores   = ev["scores"]
        eval_cm  = ev["class_summary"]
        train_cm = ev["train_class_means"]

        # decision boundary and OOS classification rates (requires lda_results)
        if train_lda_result is not None:
            lda_2d    = train_lda_result["lda_2d"]
            X2d_oos   = scores[["LD1", "LD2"]].values
            pad = 0.5
            xx, yy = np.meshgrid(
                np.linspace(X2d_oos[:, 0].min() - pad, X2d_oos[:, 0].max() + pad, 300),
                np.linspace(X2d_oos[:, 1].min() - pad, X2d_oos[:, 1].max() + pad, 300),
            )
            Z = lda_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            cmap_bg = mcolors.ListedColormap([_C_NEG, _C_POS, _C_NUISANCE])
            ax.contourf(xx, yy, Z, alpha=0.10, cmap=cmap_bg,
                        levels=[-0.5, 0.5, 1.5, 2.5])
            ax.contour(xx, yy, Z, colors="black", linewidths=0.8,
                       linestyles="--", alpha=0.45, levels=[0.5, 1.5])

        for _, row in scores.iterrows():
            cat  = row["polar_cat"]
            pole = row["pole"]
            if cat == target_cat:
                color = _C_POS if pole == "pos" else _C_NEG
                alpha = 0.80
            else:
                color, alpha = _C_NUISANCE, 0.60
            ax.scatter(
                row["LD1"], row["LD2"],
                color=color,
                marker=_POLE_MARKERS.get(pole, "o"),
                alpha=alpha, s=90, linewidths=0,
            )

        for cls, style in class_label_style.items():
            if (cls, "mean") not in train_cm.index:
                continue
            mean_row = train_cm.loc[(cls, "mean")]
            sd_row   = train_cm.loc[(cls, "sd")]
            ax.scatter(mean_row["LD1"], mean_row["LD2"], **style)
            ax.errorbar(
                mean_row["LD1"], mean_row["LD2"],
                xerr=sd_row["LD1"], yerr=sd_row["LD2"],
                fmt="none", color=style["color"],
                alpha=0.6, capsize=4, linewidth=1.2, zorder=5,
            )
            ax.annotate(cls, (mean_row["LD1"], mean_row["LD2"]),
                        xytext=(5, 4), textcoords="offset points",
                        fontsize=10, color=style["color"])

        for cls, style in class_label_style.items():
            if (cls, "mean") not in eval_cm.index:
                continue
            mean_row = eval_cm.loc[(cls, "mean")]
            sd_row   = eval_cm.loc[(cls, "sd")]
            ax.scatter(mean_row["LD1"], mean_row["LD2"],
                       color="white", marker=style["marker"],
                       s=style["s"], zorder=style["zorder"],
                       edgecolors=style["color"], linewidths=1.8)
            ax.errorbar(
                mean_row["LD1"], mean_row["LD2"],
                xerr=sd_row["LD1"], yerr=sd_row["LD2"],
                fmt="none", color=style["color"],
                alpha=0.4, capsize=4, linewidth=1.2,
                linestyle="dashed", zorder=5,
            )

        if train_lda_result is not None:
            y_true_oos = scores["lda_class"].map(_LABEL_TO_INT).values
            y_pred_oos = lda_2d.predict(X2d_oos)
            rate_dict = {
                _INT_TO_LABEL[c]: (y_pred_oos[y_true_oos == c] == c).mean()
                for c in [0, 1, 2] if (y_true_oos == c).sum() > 0
            }
            rate_dict["overall"] = (y_pred_oos == y_true_oos).mean()
            rate_str = "  |  ".join(f"{k}: {v:.0%}" for k, v in rate_dict.items())
            ax.text(0.01, 0.01, rate_str, transform=ax.transAxes, fontsize=8,
                    verticalalignment="bottom",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.6))

        ax.set_xlabel("LD1", fontsize=12)
        ax.set_ylabel("LD2", fontsize=12)
        ax.set_title(f"target: {target_cat}  [val]", fontsize=13, fontweight="bold")

    else:
        # ── training mode ─────────────────────────────────────────────────────
        res     = lda_result
        X       = res["X_2d"]
        y       = res["y_true"]
        lda_2d  = res["lda_2d"]
        metrics = res["metrics"]

        plot_result(lda_2d, X, y, metrics, ax, target_cat)

    ax.tick_params(labelsize=11)

    handles = [
        mpatches.Patch(color=_C_POS,      label=f"{target_cat} pos"),
        mpatches.Patch(color=_C_NEG,      label=f"{target_cat} neg"),
        mpatches.Patch(color=_C_NUISANCE, label="nuisance"),
    ]
    ax.legend(handles=handles, fontsize=10, loc="best", framealpha=0.6)


def plot_lda_all_cats(epo_dim, target_cats=None, n_pca_components=10, estimation_method="lda",
                      figsize=None, eval_results=None, lda_results=None):
    """Interactive LDA plot with a dropdown to select the target category.

    Two modes:
      • Training (eval_results=None): calls analyze_polar_pairs_pca_lda_all
        once, caches per-cat LDA results, and returns the results dict so it
        can be passed directly to eval_lda_all_cats_on_validation — no need
        to call analyze_polar_pairs_pca_lda again.
      • OOS (eval_results provided): visualises pre-computed results.
        Pass lda_results (the dict returned in training mode) to overlay
        the in-sample decision boundary and show OOS classification rates.

    Args:
        epo_dim:           EPODimension instance.
        target_cats:       Categories to offer in the dropdown.
                           Defaults to epo_dim.polar_cats.
        n_pca_components:  Passed to analyze_polar_pairs_pca_lda_all (train
                           mode only; ignored when eval_results is provided).
        figsize:           Figure size tuple. Defaults to (7, 6).
        eval_results:      Optional dict {target_cat: eval_result_dict}.
        lda_results:       Optional dict {target_cat: lda_result} from a
                           prior training run. When provided alongside
                           eval_results, draws the in-sample decision boundary
                           and OOS classification rates on the OOS plot.

    Returns:
        Training mode: dict {target_cat: lda_result} from
            analyze_polar_pairs_pca_lda_all.
        OOS mode: None.
    """
    if target_cats is None:
        target_cats = epo_dim.polar_cats

    if eval_results is not None:
        plotted_cats = [cat for cat in target_cats if cat in eval_results]
        if not plotted_cats:
            raise ValueError(
                f"No target_cat found in eval_results.\n"
                f"  target_cats:       {list(target_cats)}\n"
                f"  eval_results keys: {list(eval_results.keys())}"
            )
        _lda_results = lda_results
    else:
        plotted_cats = list(target_cats)
        _lda_results = epo_dim.analyze_polar_pairs_pca_lda_all(
            estimation_method=estimation_method,
            n_pca_components=n_pca_components
        )

    fig, ax = plt.subplots(figsize=figsize or (7, 6))
    plt.close(fig)

    out = widgets.Output()

    def _update(target_cat):
        lda_result       = _lda_results.get(target_cat) if _lda_results is not None else None
        # print(lda_result)
        train_lda_result = lda_results.get(target_cat)  if lda_results  is not None else None
        # print(f"train results: {train_lda_result}")
        with out:
            out.clear_output(wait=True)
            _plot_one_cat(ax, target_cat, lda_result, 
                          eval_results, train_lda_result)
            fig.tight_layout()
            display(fig)

    dropdown = widgets.Dropdown(
        options=plotted_cats,
        description="Target:",
        layout=widgets.Layout(width="200px"),
    )
    dropdown.observe(lambda change: _update(change["new"]), names="value")
    display(widgets.VBox([dropdown, out]))
    _update(plotted_cats[0])  # render initial selection
    return _lda_results
