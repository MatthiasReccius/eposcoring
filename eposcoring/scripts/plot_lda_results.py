"""
plot_lda_all_cats(epo_dim, target_cats, ...)

Interactive LDA plot with a dropdown to select the target category.
Visualization follows the sklearn LDA/QDA notebook pattern:
  - DecisionBoundaryDisplay for the background regions and boundary contour
  - Circles for correctly classified points, × for misclassified points
  - Yellow stars for class means
  - Covariance ellipses at 2 standard deviations (plot_ellipse)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import ipywidgets as widgets
from IPython.display import display

from sklearn.inspection import DecisionBoundaryDisplay

# ── colour constants ───────────────────────────────────────────────────────────
_C_POS      = "#0EA622"   # dark green  — target positive
_C_NEG      = "#EA1616"   # red         — target negative
_C_NUISANCE = "#369CF0"   # light blue  — nuisance

# class integer (as stored in lda_2d) → plot colour
_CLASS_COLORS = {0: _C_NEG, 1: _C_POS, 2: _C_NUISANCE}
_CLASS_LABELS = {0: "neg_target", 1: "pos_target", 2: "nuisance"}
_LABEL_TO_INT = {"neg_target": 0, "pos_target": 1, "nuisance": 2}

_CAT_COLORS = [
    "#2196F3",  # blue
    "#E53935",  # red
    "#43A047",  # green
    "#FB8C00",  # orange
    "#8E24AA",  # purple
]

_POLE_MARKERS = {"pos": "^", "neg": "v"}


# ── sklearn notebook helpers (verbatim from plot_lda_qda) ─────────────────────

def plot_ellipse(mean, cov, color, ax):
    """Covariance ellipse at 2 standard deviations."""
    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = np.arctan(u[1] / u[0])
    angle = 180 * angle / np.pi  # convert to degrees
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


def _plot_lda_result(lda_2d, X2d, y_true, ax):
    """Core plot routine adapted from the sklearn LDA/QDA notebook.

    Renders into ax:
      - pcolormesh background coloured by predicted class region
      - dashed contour lines at the decision boundaries
      - circles for correctly classified points, × for misclassified
      - yellow star for each class mean
      - covariance ellipse (2 SD) per class

    Args:
        lda_2d: Fitted LinearDiscriminantAnalysis (solver='svd',
                store_covariance=True) operating in 2-D LD space.
        X2d:    (n, 2) array of LD1/LD2 projections.
        y_true: (n,) integer true labels  {0, 1, 2}.
        ax:     Matplotlib axes to draw into.
    """
    cmap_bg = mcolors.ListedColormap(
        [_CLASS_COLORS[c] for c in sorted(_CLASS_COLORS)]
    )

    # ── background regions (predict → integer class per grid cell) ────────────
    DecisionBoundaryDisplay.from_estimator(
        lda_2d, X2d,
        response_method="predict",
        plot_method="pcolormesh",
        ax=ax,
        cmap=cmap_bg,
        alpha=0.15,
    )

    # ── decision boundary contour lines ───────────────────────────────────────
    DecisionBoundaryDisplay.from_estimator(
        lda_2d, X2d,
        response_method="predict",
        plot_method="contour",
        ax=ax,
        colors="black",
        linewidths=0.8,
        linestyles="--",
        alpha=0.55,
        levels=[0.5, 1.5],
    )

    # ── correct (circle) vs misclassified (×) ─────────────────────────────────
    y_pred  = lda_2d.predict(X2d)
    correct = y_true == y_pred
    for cls_id, color in _CLASS_COLORS.items():
        ok  = correct  & (y_true == cls_id)
        err = ~correct & (y_true == cls_id)
        if ok.any():
            ax.scatter(X2d[ok,  0], X2d[ok,  1],
                       c=color, s=20, alpha=0.5)
        if err.any():
            ax.scatter(X2d[err, 0], X2d[err, 1],
                       c=color, s=30, alpha=0.9,
                       marker="x", linewidths=1.5)

    # ── class means (yellow stars) ────────────────────────────────────────────
    ax.scatter(
        lda_2d.means_[:, 0], lda_2d.means_[:, 1],
        c="yellow", s=200, marker="*",
        edgecolor="black", zorder=6,
    )

    # ── covariance ellipses (shared within-class covariance for LDA) ──────────
    for i, cls_id in enumerate(lda_2d.classes_):
        plot_ellipse(
            lda_2d.means_[i],
            lda_2d.covariance_,
            _CLASS_COLORS[int(cls_id)],
            ax,
        )


# ── per-subplot renderer ───────────────────────────────────────────────────────

def _plot_one_cat(ax, target_cat, epo_dim, all_cats, cat_color,
                  lda_result, eval_results, train_lda_result=None):
    """Render a single LDA subplot into ax."""

    # shared style for class-mean markers
    _mean_style = {
        "neg_target": dict(color=_C_NEG,      marker="o", s=220, zorder=6),
        "pos_target": dict(color=_C_POS,      marker="o", s=220, zorder=6),
        "nuisance":   dict(color=_C_NUISANCE, marker="X", s=220, zorder=6),
    }

    ax.cla()

    # ── OOS / validation mode ─────────────────────────────────────────────────
    if eval_results is not None:
        ev      = eval_results[target_cat]
        scores  = ev["scores"]
        eval_cm = ev["class_summary"]

        if train_lda_result is not None:
            # full sklearn-style plot with in-sample boundary
            lda_2d  = train_lda_result["lda_2d"]
            X2d_oos = scores[["LD1", "LD2"]].values
            y_true  = scores["lda_class"].map(_LABEL_TO_INT).values

            _plot_lda_result(lda_2d, X2d_oos, y_true, ax)

            # OOS class means (hollow markers + dashed errorbars)
            for cls, style in _mean_style.items():
                if (cls, "mean") not in eval_cm.index:
                    continue
                mean_row = eval_cm.loc[(cls, "mean")]
                sd_row   = eval_cm.loc[(cls, "sd")]
                ax.scatter(
                    mean_row["LD1"], mean_row["LD2"],
                    color="white", marker=style["marker"],
                    s=style["s"], zorder=style["zorder"],
                    edgecolors=style["color"], linewidths=1.8,
                )
                ax.errorbar(
                    mean_row["LD1"], mean_row["LD2"],
                    xerr=sd_row["LD1"], yerr=sd_row["LD2"],
                    fmt="none", color=style["color"],
                    alpha=0.4, capsize=4, linewidth=1.2,
                    linestyle="dashed", zorder=5,
                )

            # OOS classification rates text box
            y_pred = lda_2d.predict(X2d_oos)
            rate_dict = {
                _CLASS_LABELS[c]: (y_pred[y_true == c] == c).mean()
                for c in [0, 1, 2]
                if (y_true == c).sum() > 0
            }
            rate_dict["overall"] = (y_pred == y_true).mean()
            rate_str = "  |  ".join(f"{k}: {v:.0%}" for k, v in rate_dict.items())
            ax.text(0.01, 0.01, rate_str, transform=ax.transAxes, fontsize=8,
                    verticalalignment="bottom",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.6))

        else:
            # fallback — no boundary, plain scatter + class-mean markers
            train_cm = ev["train_class_means"]
            for _, row in scores.iterrows():
                cat  = row["polar_cat"]
                pole = row["pole"]
                color = (_C_POS if pole == "pos" else _C_NEG) \
                    if cat == target_cat else _C_NUISANCE
                alpha = 0.80 if cat == target_cat else 0.60
                ax.scatter(row["LD1"], row["LD2"], color=color,
                           marker=_POLE_MARKERS.get(pole, "o"),
                           alpha=alpha, s=90, linewidths=0)

            for cls, style in _mean_style.items():
                if (cls, "mean") not in train_cm.index:
                    continue
                mean_row = train_cm.loc[(cls, "mean")]
                sd_row   = train_cm.loc[(cls, "sd")]
                ax.scatter(mean_row["LD1"], mean_row["LD2"], **style)
                ax.errorbar(mean_row["LD1"], mean_row["LD2"],
                            xerr=sd_row["LD1"], yerr=sd_row["LD2"],
                            fmt="none", color=style["color"],
                            alpha=0.6, capsize=4, linewidth=1.2, zorder=5)
                ax.annotate(cls, (mean_row["LD1"], mean_row["LD2"]),
                            xytext=(5, 4), textcoords="offset points",
                            fontsize=10, color=style["color"])

            for cls, style in _mean_style.items():
                if (cls, "mean") not in eval_cm.index:
                    continue
                mean_row = eval_cm.loc[(cls, "mean")]
                sd_row   = eval_cm.loc[(cls, "sd")]
                ax.scatter(mean_row["LD1"], mean_row["LD2"],
                           color="white", marker=style["marker"],
                           s=style["s"], zorder=style["zorder"],
                           edgecolors=style["color"], linewidths=1.8)
                ax.errorbar(mean_row["LD1"], mean_row["LD2"],
                            xerr=sd_row["LD1"], yerr=sd_row["LD2"],
                            fmt="none", color=style["color"],
                            alpha=0.4, capsize=4, linewidth=1.2,
                            linestyle="dashed", zorder=5)

        ax.set_xlabel("LD1", fontsize=12)
        ax.set_ylabel("LD2", fontsize=12)
        ax.set_title(f"target: {target_cat}  [val]",
                     fontsize=13, fontweight="bold")

    # ── training mode ─────────────────────────────────────────────────────────
    else:
        res      = lda_result
        proj     = res["projections"]
        lda_2d   = res["lda_2d"]
        ev_ratio = res["eigenvalue_ratio"]
        cl_rates = res["classification_rates"]

        X2d    = proj.values
        y_true = res["y_true"]

        _plot_lda_result(lda_2d, X2d, y_true, ax)

        # classification rates text box
        rate_str = "  |  ".join(f"{k}: {v:.0%}" for k, v in cl_rates.items())
        ax.text(0.01, 0.01, rate_str, transform=ax.transAxes, fontsize=8,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.6))

        ax.set_xlabel(f"LD1  ({ev_ratio['LD1']:.1%} between-class var)",
                      fontsize=12)
        ax.set_ylabel(f"LD2  ({ev_ratio['LD2']:.1%} between-class var)",
                      fontsize=12)
        ax.set_title(f"target: {target_cat}  [train]",
                     fontsize=13, fontweight="bold")

    # ── shared decoration ─────────────────────────────────────────────────────
    ax.axhline(0, color="lightgrey", lw=0.8, ls="--")
    ax.axvline(0, color="lightgrey", lw=0.8, ls="--")
    ax.tick_params(labelsize=11)

    handles = [
        mpatches.Patch(color=_C_POS,      label=f"{target_cat} pos"),
        mpatches.Patch(color=_C_NEG,      label=f"{target_cat} neg"),
        mpatches.Patch(color=_C_NUISANCE, label="nuisance"),
    ]
    ax.legend(handles=handles, fontsize=10, loc="best", framealpha=0.6)


# ── public entry point ────────────────────────────────────────────────────────

def plot_lda_all_cats(epo_dim, target_cats=None, n_pca_components=10,
                      figsize=None, eval_results=None, lda_results=None):
    """Interactive LDA plot with a dropdown to select the target category.

    Two modes:
      • Training (eval_results=None): calls analyze_polar_pairs_pca_lda_all
        once, caches per-cat LDA results, and returns the results dict so it
        can be passed directly to eval_lda_all_cats_on_validation.
      • OOS (eval_results provided): visualises pre-computed results.
        Pass lda_results (the dict returned in training mode) to overlay
        the in-sample decision boundary and show OOS classification rates.

    Args:
        epo_dim:           EPODimension instance.
        target_cats:       Categories to offer in the dropdown.
                           Defaults to epo_dim.polar_cats.
        n_pca_components:  Passed to analyze_polar_pairs_pca_lda_all
                           (train mode only; ignored when eval_results is provided).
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
            n_pca_components=n_pca_components
        )

    all_cats  = epo_dim.polar_cats
    cat_color = {c: _CAT_COLORS[i % len(_CAT_COLORS)]
                 for i, c in enumerate(all_cats)}

    fig, ax = plt.subplots(figsize=figsize or (7, 6))
    plt.close(fig)

    out = widgets.Output()

    def _update(target_cat):
        lda_result       = _lda_results.get(target_cat) \
                           if _lda_results is not None else None
        train_lda_result = lda_results.get(target_cat) \
                           if lda_results is not None else None
        with out:
            out.clear_output(wait=True)
            _plot_one_cat(ax, target_cat, epo_dim, all_cats, cat_color,
                          lda_result, eval_results, train_lda_result)
            fig.tight_layout()
            display(fig)

    dropdown = widgets.Dropdown(
        options=plotted_cats,
        description="Target:",
        layout=widgets.Layout(width="200px"),
    )
    dropdown.observe(lambda change: _update(change["new"]), names="value")
    display(widgets.VBox([dropdown, out]))
    _update(plotted_cats[0])
    return _lda_results
