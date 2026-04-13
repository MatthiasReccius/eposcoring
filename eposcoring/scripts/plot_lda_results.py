"""
plot_lda_all_cats(epo_dim, target_cats, ...)

Interactive LDA plot with a dropdown to select the target category.
Follows the sklearn LDA/QDA notebook pattern exactly:
  - LinearDiscriminantAnalysis(solver="svd", store_covariance=True) fitted
    directly on the 2-D LD projections (LD1/LD2) produced by epo_dim
  - DecisionBoundaryDisplay for the background colour regions
  - Circles for correctly classified points, × for misclassified points
  - Yellow stars for class means
  - Covariance ellipses at 2 standard deviations (plot_ellipse)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import ipywidgets as widgets
from IPython.display import display

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.inspection import DecisionBoundaryDisplay

# ── colour constants ───────────────────────────────────────────────────────────
_C_NEG      = "#EA1616"   # red   — neg_target  (class 0)
_C_POS      = "#0EA622"   # green — pos_target  (class 1)
_C_NUISANCE = "#369CF0"   # blue  — nuisance    (class 2)

_CLASS_COLORS = {0: _C_NEG, 1: _C_POS, 2: _C_NUISANCE}
_CLASS_LABELS = {0: "neg_target", 1: "pos_target", 2: "nuisance"}


# ── sklearn notebook helpers ───────────────────────────────────────────────────

def plot_ellipse(mean, cov, color, ax):
    """Covariance ellipse at 2 standard deviations (verbatim from sklearn notebook)."""
    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = 180 * np.arctan(u[1] / u[0]) / np.pi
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


def plot_result(estimator, X, y, ax):
    """Core plot routine — direct adaptation of the sklearn LDA/QDA notebook.

    Renders into ax:
      - pcolormesh background coloured by predicted class region
      - circles for correctly classified points, × for misclassified
      - yellow star for each class mean
      - covariance ellipse (2 SD) per class

    Args:
        estimator: Fitted LinearDiscriminantAnalysis(solver="svd",
                   store_covariance=True).
        X:         (n, 2) array of LD1/LD2 projections.
        y:         (n,) integer true labels {0, 1, 2}.
        ax:        Matplotlib axes to draw into.
    """
    DecisionBoundaryDisplay.from_estimator(
        estimator, X, alpha=0.4, ax=ax, response_method="predict"
    )
    y_pred = estimator.predict(X)
    for class_id in estimator.classes_:
        mask    = y == class_id
        color   = _CLASS_COLORS[int(class_id)]
        correct = y_pred[mask] == class_id
        ax.scatter(X[mask][correct,  0], X[mask][correct,  1],
                   c=color, s=20, alpha=0.5, marker="o")
        ax.scatter(X[mask][~correct, 0], X[mask][~correct, 1],
                   c=color, s=30, alpha=0.9, marker="x", linewidths=1.5)
    ax.scatter(
        estimator.means_[:, 0], estimator.means_[:, 1],
        c="yellow", s=200, marker="*", edgecolor="black", zorder=6,
    )
    # LDA has one shared covariance matrix — draw the same ellipse shape
    # centred on each class mean
    for i, class_id in enumerate(estimator.classes_):
        plot_ellipse(estimator.means_[i], estimator.covariance_,
                     _CLASS_COLORS[int(class_id)], ax)


# ── public entry point ────────────────────────────────────────────────────────

def plot_lda_all_cats(epo_dim, target_cats=None, n_pca_components=10, figsize=None):
    """Interactive LDA plot with a dropdown to select the target category.

    Calls analyze_polar_pairs_pca_lda_all once, then for each selected
    category fits a fresh LinearDiscriminantAnalysis on the 2-D LD
    projections and renders the sklearn-style decision-boundary plot.

    Args:
        epo_dim:           EPODimension instance.
        target_cats:       Categories to offer in the dropdown.
                           Defaults to epo_dim.polar_cats.
        n_pca_components:  Passed to analyze_polar_pairs_pca_lda_all.
        figsize:           Figure size tuple. Defaults to (7, 6).

    Returns:
        dict {target_cat: lda_result} from analyze_polar_pairs_pca_lda_all.
    """
    if target_cats is None:
        target_cats = list(epo_dim.polar_cats)
    else:
        target_cats = list(target_cats)

    lda_results = epo_dim.analyze_polar_pairs_pca_lda_all(
        n_pca_components=n_pca_components
    )

    lda = LinearDiscriminantAnalysis(solver="svd", store_covariance=True)
    fig, ax = plt.subplots(figsize=figsize or (7, 6))
    plt.close(fig)

    out = widgets.Output()

    def _update(target_cat):
        res = lda_results[target_cat]
        X2d = res["projections"].values   # (n, 2)
        y   = res["y_true"]               # (n,) integer
        ev  = res["eigenvalue_ratio"]

        lda.fit(X2d, y)

        with out:
            out.clear_output(wait=True)
            ax.cla()
            plot_result(lda, X2d, y, ax)
            ax.set_xlabel(f"LD1  ({ev['LD1']:.1%} between-class var)", fontsize=12)
            ax.set_ylabel(f"LD2  ({ev['LD2']:.1%} between-class var)", fontsize=12)
            ax.set_title(f"target: {target_cat}  [train]",
                         fontsize=13, fontweight="bold")
            ax.axhline(0, color="lightgrey", lw=0.8, ls="--")
            ax.axvline(0, color="lightgrey", lw=0.8, ls="--")
            handles = [
                mpatches.Patch(color=_C_POS,      label=f"{target_cat} pos"),
                mpatches.Patch(color=_C_NEG,      label=f"{target_cat} neg"),
                mpatches.Patch(color=_C_NUISANCE, label="nuisance"),
            ]
            ax.legend(handles=handles, fontsize=10, loc="best", framealpha=0.6)
            fig.tight_layout()
            display(fig)

    dropdown = widgets.Dropdown(
        options=target_cats,
        description="Target:",
        layout=widgets.Layout(width="200px"),
    )
    dropdown.observe(lambda change: _update(change["new"]), names="value")
    display(widgets.VBox([dropdown, out]))
    _update(target_cats[0])
    return lda_results
