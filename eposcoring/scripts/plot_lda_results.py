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
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import ipywidgets as widgets
from IPython.display import display


_POLE_MARKERS = {"pos": "^", "neg": "v"}

# colours cycling for categories; target gets full saturation, others are muted
_CAT_COLORS = [
    "#2196F3",  # blue
    "#E53935",  # red
    "#43A047",  # green
    "#FB8C00",  # orange
    "#8E24AA",  # purple
]

_LABEL_TO_INT = {"neg_target": 0, "pos_target": 1, "nuisance": 2}
_INT_TO_LABEL = {0: "neg_target", 1: "pos_target", 2: "nuisance"}


def _plot_one_cat(ax, target_cat, epo_dim, all_cats, cat_color,
                  lda_result, eval_results, train_lda_result=None):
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
        res      = lda_result
        proj     = res["projections"]
        train_cm = res["class_means"]
        ev_ratio = res["eigenvalue_ratio"]
        lda_2d   = res["lda_2d"]
        cl_rates = res["classification_rates"]

        # decision boundary
        X2d = proj.values
        pad = 0.5
        xx, yy = np.meshgrid(
            np.linspace(X2d[:, 0].min() - pad, X2d[:, 0].max() + pad, 300),
            np.linspace(X2d[:, 1].min() - pad, X2d[:, 1].max() + pad, 300),
        )
        Z = lda_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        cmap_bg = mcolors.ListedColormap([_C_NEG, _C_POS, _C_NUISANCE])
        ax.contourf(xx, yy, Z, alpha=0.10, cmap=cmap_bg,
                    levels=[-0.5, 0.5, 1.5, 2.5])
        ax.contour(xx, yy, Z, colors="black", linewidths=0.8,
                   linestyles="--", alpha=0.45, levels=[0.5, 1.5])

        for (cat, sent, pole), row in proj.iterrows():
            if cat == target_cat:
                color = _C_POS if pole == "pos" else _C_NEG
                alpha = 0.85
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

        rate_str = "  |  ".join(
            f"{k}: {v:.0%}" for k, v in cl_rates.items()
        )
        ax.text(0.01, 0.01, rate_str, transform=ax.transAxes, fontsize=8,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.6))

        ax.set_xlabel(f"LD1  ({ev_ratio['LD1']:.1%} between-class var)", fontsize=12)
        ax.set_ylabel(f"LD2  ({ev_ratio['LD2']:.1%} between-class var)", fontsize=12)
        ax.set_title(f"target: {target_cat}  [train]", fontsize=13, fontweight="bold")

    ax.axhline(0, color="lightgrey", lw=0.8, ls="--")
    ax.axvline(0, color="lightgrey", lw=0.8, ls="--")
    ax.tick_params(labelsize=11)

    handles = [
        mpatches.Patch(color=_C_POS,      label=f"{target_cat} pos"),
        mpatches.Patch(color=_C_NEG,      label=f"{target_cat} neg"),
        mpatches.Patch(color=_C_NUISANCE, label="nuisance"),
    ]
    ax.legend(handles=handles, fontsize=10, loc="best", framealpha=0.6)


def plot_lda_all_cats(epo_dim, target_cats=None, n_pca_components=10,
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
            n_pca_components=n_pca_components
        )

    all_cats  = epo_dim.polar_cats
    cat_color = {c: _CAT_COLORS[i % len(_CAT_COLORS)] for i, c in enumerate(all_cats)}

    fig, ax = plt.subplots(figsize=figsize or (7, 6))
    plt.close(fig)

    out = widgets.Output()

    def _update(target_cat):
        lda_result       = _lda_results.get(target_cat) if _lda_results is not None else None
        train_lda_result = lda_results.get(target_cat)  if lda_results  is not None else None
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
    _update(plotted_cats[0])  # render initial selection
    return _lda_results
