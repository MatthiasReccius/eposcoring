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
    criterion: str = "strict",
    tolerance: float = 0.005,
) -> dict:
    """Sweep n_pca_components, running stepwise polar-pair selection at each n.

    For each candidate n, calls stepwise_select_polar_pairs at that n and
    records the best polar-pair combination found together with its metrics.
    The optimal n is then chosen by `metric` across the per-n stepwise
    winners. The pairs accepted at each n are documented in
    metrics_by_n[n_pairs_<cat>] and in all_pair_indices.

    Args:
        epo_dim:            EPODimension instance.
        csv_path:           Path to validation CSV (same format as eval_oos_local).
        candidates:         List of integer n_pca_components values to try.
                            Defaults to [5, 10, 15, 20, 25, 30].
        estimation_method:  'lda' or 'qda'. Forwarded to create_epo_space.
        metric:             Scalar metric to maximise. Must be a column in the
                            returned metrics_by_n DataFrame:
                                'accuracy'             — overall balanced accuracy
                                'accuracy_pos'         — pos-branch balanced accuracy
                                'accuracy_neg'         — neg-branch balanced accuracy
                                '<cat>_precision'      — per-category precision
                                '<cat>_recall'         — per-category recall
        clf_priors:         Forwarded to create_epo_space.
        center:             Forwarded to create_epo_space.
        criterion:          Drop-acceptance rule for the backward elimination
                            performed by stepwise_select_polar_pairs:
                                'strict'        — drop only if score > best (default)
                                'non_degrading' — drop if   score >= best
                                'tolerance'     — drop if   score >= best - tolerance
        tolerance:          Slack used when criterion == 'tolerance'.

    Returns:
        dict with keys:
            best_n             int
            best_score         float
            best_pair_indices  {cat: [accepted indices]} at best_n
            best_metrics       full metrics dict at best_n
            metrics_by_n       DataFrame indexed by n with metric columns plus
                               n_pairs_<cat> documenting how many pairs were
                               accepted per category at that n
            all_pair_indices   {n: {cat: [accepted indices]}}
            all_histories      {n: stepwise history DataFrame}
            all_epo_spaces     {n: best_epo_space at that n}
            all_scored_tables  {n: best_scored_table at that n}
    """
    if candidates is None:
        candidates = [5, 10, 15, 20, 25, 30]

    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"optimize_n_pca_components expects exactly 2 polar_cats; got "
            f"{len(polar_cats)}: {polar_cats}"
        )

    rows              = {}
    all_pair_indices  = {}
    all_best_metrics  = {}
    all_histories     = {}
    all_epo_spaces    = {}
    all_scored_tables = {}

    # ── load + embed validation sentences once ────────────────────────────
    print("Embedding validation sentences (once)…")
    df_val = pd.read_csv(csv_path)
    sent_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
    eval_tbl = _build_eval_table(df_val, polar_cats)
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")
    print(f"  {len(df_val)} sentences embedded; {len(eval_tbl)} eval points.\n")

    for n in candidates:
        print(f"\n=== n_pca_components = {n} ===")
        try:
            res = stepwise_select_polar_pairs(
                epo_dim=epo_dim,
                csv_path=csv_path,
                n_pca_components=n,
                estimation_method=estimation_method,
                metric=metric,
                clf_priors=clf_priors,
                center=center,
                sent_embs=sent_embs,
                eval_tbl=eval_tbl,
                criterion=criterion,
                tolerance=tolerance,
            )
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"  skipped: {e}\n")
            continue

        flat = _flatten_metrics(res["best_metrics"], polar_cats)
        flat[f"n_pairs_{polar_cats[0]}"] = len(res["best_pair_indices"][polar_cats[0]])
        flat[f"n_pairs_{polar_cats[1]}"] = len(res["best_pair_indices"][polar_cats[1]])
        rows[n]              = flat
        all_pair_indices[n]  = res["best_pair_indices"]
        all_best_metrics[n]  = res["best_metrics"]
        all_histories[n]     = res["history"]
        all_epo_spaces[n]    = res["best_epo_space"]
        all_scored_tables[n] = res["best_scored_table"]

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
    print(f"\nOptimal n_pca_components = {best_n}  ({metric} = {best_score:.3f})")
    print(f"  Selected pairs: "
          f"{polar_cats[0]} -> {all_pair_indices[best_n][polar_cats[0]]}, "
          f"{polar_cats[1]} -> {all_pair_indices[best_n][polar_cats[1]]}")

    return {
        "best_n":            best_n,
        "best_score":        best_score,
        "best_pair_indices": all_pair_indices[best_n],
        "best_metrics":      all_best_metrics[best_n],
        "metrics_by_n":      metrics_by_n,
        "all_pair_indices":  all_pair_indices,
        "all_histories":     all_histories,
        "all_epo_spaces":    all_epo_spaces,
        "all_scored_tables": all_scored_tables,
    }


def _flatten_metrics(m: dict, polar_cats: list) -> dict:
    """Flatten the nested compute_metrics output into a single-level dict
    suitable for use as DataFrame row / metric lookup."""
    flat = {
        "accuracy":     m["accuracy"],
        "accuracy_pos": m["accuracy_pos"],
        "accuracy_neg": m["accuracy_neg"],
    }
    for cat in polar_cats:
        flat[f"{cat}_precision"] = m[cat]["precision"]
        flat[f"{cat}_recall"]    = m[cat]["recall"]
    return flat


def _embed_all_polar_pairs(epo_dim, polar_pairs_orig):
    """Embed every (pos, neg) pair in polar_pairs_orig once.

    Walks polar_pairs_orig in the same flat order that
    EPODimension._embed_and_project_pca uses (outer = polar_cats, inner =
    pairs), so the cached arrays are bit-for-bit identical to what
    create_epo_space would compute on the live path.

    Returns:
        pos_cache: list[list[np.ndarray]], indexed [cat_idx][pair_idx_in_orig]
        neg_cache: list[list[np.ndarray]], indexed [cat_idx][pair_idx_in_orig]
    """
    epo_dim.language_model.model.to(epo_dim.device)
    pos_cache, neg_cache = [], []
    for cat_pairs in polar_pairs_orig:
        pos_row, neg_row = [], []
        for pos_tuple, neg_tuple in cat_pairs:
            pos_row.append(epo_dim.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten())
            neg_row.append(epo_dim.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten())
        pos_cache.append(pos_row)
        neg_cache.append(neg_row)
    return pos_cache, neg_cache


def _accept_drop(score, best_score, criterion: str, tolerance: float) -> bool:
    """Decide whether to accept dropping a polar pair given the new score.

    'strict'        — drop only if score > best_score
    'non_degrading' — drop if   score >= best_score
    'tolerance'     — drop if   score >= best_score - tolerance
    """
    if pd.isna(score):
        return False
    if criterion == "strict":
        return score > best_score
    if criterion == "non_degrading":
        return score >= best_score
    if criterion == "tolerance":
        return score >= best_score - tolerance
    raise ValueError(
        f"unknown criterion {criterion!r}; expected "
        f"'strict', 'non_degrading', or 'tolerance'."
    )


def stepwise_select_polar_pairs(
    epo_dim,
    csv_path: str,
    n_pca_components: int = 1,
    estimation_method: str = "lda",
    metric: str = "accuracy",
    clf_priors: list = None,
    center: bool = True,
    sent_embs = None,
    eval_tbl = None,
    criterion: str = "strict",
    tolerance: float = 0.005,
) -> dict:
    """Greedy best-first backward elimination over polar_pairs.

    Starts from the full polar_pairs ('kitchen-sink' baseline). On each
    round, evaluates dropping every still-present pair across both
    polar_cats and picks the candidate whose removal yields the **highest**
    metric. The chosen drop is committed iff it satisfies `criterion`
    (otherwise the search stops). Each cat is held at ≥ `min_pairs` =
    `max(2, k)` for LDA / `max(2, 2k)` for QDA — pairs below that floor
    are never proposed for removal.

    A candidate drop is accepted according to `criterion`:
        'strict'        — drop only if score > best_score (default).
        'non_degrading' — drop if   score >= best_score.
        'tolerance'     — drop if   score >= best_score - tolerance.

    All polar-pair pole embeddings are computed once at the start and reused
    via the precomputed_pos_embeds / precomputed_neg_embeds pathway in
    EPODimension.create_epo_space, so the LM is hit exactly twice per
    original pair regardless of how many drops are evaluated.

    n_pca_components is treated as an upper bound. On a fit error from
    create_epo_space (LinAlgError, or ValueError such as "number of samples
    must be more than the number of classes" / singular covariance) the
    function decrements n_pca_components and retries until the fit succeeds
    or n_pca_components = 1 also fails. If the baseline itself fails at
    n_pca_components = 1, the call raises. If a candidate drop's fit fails
    at every n, the pair is **retained** (drop rejected) and the failure is
    recorded in the history.

    The original epo_dim.polar_pairs is restored before return (using
    try/finally), so the function is non-destructive even if it raises.

    Args:
        epo_dim:           EPODimension instance.
        csv_path:          Validation CSV path (only read when sent_embs /
                           eval_tbl are not pre-supplied).
        n_pca_components:  Upper bound on PCA dim. Clamped per step.
        estimation_method: 'lda' or 'qda'. Forwarded to create_epo_space.
        metric:            Column name to optimise. Same options as
                           optimize_n_pca_components ('accuracy',
                           'accuracy_pos', 'accuracy_neg',
                           '<cat>_precision', '<cat>_recall').
        clf_priors:        Forwarded to create_epo_space.
        center:            Forwarded to create_epo_space.
        sent_embs:         Pre-computed validation sentence embeddings
                           (optional; if both this and eval_tbl are None,
                           csv_path is loaded and embedded here).
        eval_tbl:          Pre-built eval table (optional, see sent_embs).
        criterion:         Drop-acceptance rule; see above.
        tolerance:         Slack used when criterion == 'tolerance'.

    Returns:
        dict with keys:
            best_pair_indices  -- {cat_name: [retained indices into the
                                  original polar_pairs[i] list]}
            best_score         -- best metric value attained
            best_metrics       -- full metrics dict at best configuration
            history            -- DataFrame with one row per evaluation
                                  attempt: step, cat, pair_idx, n_pca,
                                  kept (True = pair was retained), error,
                                  plus all flat metrics.
            best_epo_space     -- epo_space dict at the best configuration
            best_scored_table  -- scored eval_tbl at the best configuration
    """

    if criterion not in {"strict", "non_degrading", "tolerance"}:
        raise ValueError(
            f"criterion {criterion!r} not recognised; expected "
            f"'strict', 'non_degrading', or 'tolerance'."
        )

    if estimation_method == "lda":
        min_pairs = max(2, n_pca_components)
    else:
        min_pairs = max(2, n_pca_components * 2)

    print(f"min_pairs = {min_pairs}")
    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"stepwise_select_polar_pairs expects exactly 2 polar_cats; got "
            f"{len(polar_cats)}: {polar_cats}"
        )
    polar_pairs_orig = [list(pp) for pp in epo_dim.polar_pairs]
    n0, n1 = len(polar_pairs_orig[0]), len(polar_pairs_orig[1])
    if n0 < min_pairs or n1 < min_pairs:
        raise ValueError(
            f"each polar_cat must have ≥{min_pairs} pairs; "
            f"got n0={n0}, n1={n1}."
        )

    # ── load + embed validation sentences once ────────────────────────────

    if sent_embs is None and eval_tbl is None:
        print("Embedding validation sentences (once)…")
        df_val = pd.read_csv(csv_path)
        sent_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
        eval_tbl = _build_eval_table(df_val, polar_cats)
        if eval_tbl.empty:
            raise ValueError("No eval points found — every row was neutral on both categories.")
        print(f"  {len(df_val)} sentences embedded; {len(eval_tbl)} eval points.\n")

    # ── embed all polar pairs once and cache ──────────────────────────────
    print("Embedding all polar pairs once for cache…")
    pos_cache, neg_cache = _embed_all_polar_pairs(epo_dim, polar_pairs_orig)
    print(f"  cached {sum(len(r) for r in pos_cache)} pairs.\n")

    def _evaluate(selected_idx):
        """Mutate epo_dim.polar_pairs, fit + score with n_pca fallback retry.

        Pairs are pulled from pos_cache / neg_cache (no LM forward passes).
        Tries the user-supplied n_pca_components first; on LinAlgError or
        ValueError from create_epo_space, decrements n_pca and retries until
        success or until n_pca = 1 also fails (in which case the last error
        is re-raised).

        Returns (score, full_metrics, flat_metrics, epo_space, scored_table,
                 effective_n_pca).
        """

        epo_dim.polar_pairs = [
            [polar_pairs_orig[c][i] for i in selected_idx[c]]
            for c in (0, 1)
        ]
        pos_sel = [pos_cache[c][i] for c in (0, 1) for i in selected_idx[c]]
        neg_sel = [neg_cache[c][i] for c in (0, 1) for i in selected_idx[c]]

        n = n_pca_components
        epo_space = None
        while n >= 1:
            try:
                epo_space = epo_dim.create_epo_space(
                    n_pca_components=n,
                    estimation_method=estimation_method,
                    clf_priors=clf_priors,
                    center=center,
                    precomputed_pos_embeds=pos_sel,
                    precomputed_neg_embeds=neg_sel,
                )
                break
            except (np.linalg.LinAlgError, ValueError) as e:
                if n == 1:
                    raise
                print(f"    n_pca={n} failed ({e}); retrying with n_pca={n - 1}")
                n -= 1
        scored = _score_with_space(eval_tbl, sent_embs, epo_space)
        m      = compute_metrics(scored, polar_cats)
        flat   = _flatten_metrics(m, polar_cats)
        return flat[metric], m, flat, epo_space, scored, n

    selected_idx    = [list(range(n0)), list(range(n1))]
    history         = []
    nan_metric_cols = {
        "accuracy":     float("nan"),
        "accuracy_pos": float("nan"),
        "accuracy_neg": float("nan"),
    }
    for c in polar_cats:
        nan_metric_cols[f"{c}_precision"] = float("nan")
        nan_metric_cols[f"{c}_recall"]    = float("nan")

    if metric not in nan_metric_cols:
        raise ValueError(
            f"metric '{metric}' not available; choose from {list(nan_metric_cols.keys())}"
        )

    try:
        # ── baseline: full set (kitchen sink) ─────────────────────────────
        print(f"baseline: {polar_cats[0]}={n0} + {polar_cats[1]}={n1} (full set)")
        try:
            base_score, base_m, base_flat, best_space, best_scored, base_n = \
                _evaluate(selected_idx)
        except (np.linalg.LinAlgError, ValueError) as e:
            raise ValueError(
                f"Baseline (full {n0}+{n1} pairs) configuration failed even at "
                f"n_pca_components=1: {e}. "
                f"Try estimation_method='lda' or supply more polar_pairs."
            )
        best_score   = base_score
        best_metrics = base_m
        print(f"  effective n_pca={base_n}  {metric}={base_score:.3f}  "
              f"acc={base_m['accuracy']:.3f}  "
              f"acc_pos={base_m['accuracy_pos']:.3f}  acc_neg={base_m['accuracy_neg']:.3f}")
        history.append({
            "step":     "baseline",
            "cat":      None,
            "pair_idx": None,
            "n_pca":    base_n,
            "kept":     True,
            "error":    None,
            **base_flat,
        })

        # ── best-first backward elimination ──────────────────────────────
        round_num = 0
        while True:
            round_num += 1

            droppable = []
            for cat_idx in (0, 1):
                if len(selected_idx[cat_idx]) <= min_pairs:
                    continue
                for pair_idx in selected_idx[cat_idx]:
                    droppable.append((cat_idx, pair_idx))

            if not droppable:
                print("\nAll cats at min_pairs floor; nothing left to drop.")
                break

            print(f"\n--- round {round_num}: evaluating {len(droppable)} candidate drops ---")

            round_results = []  # (cat_idx, pair_idx, score, m, flat, space, scored, eff_n, error)
            for cat_idx, pair_idx in droppable:
                trial = [list(s) for s in selected_idx]
                trial[cat_idx].remove(pair_idx)
                try:
                    score, m, flat, space, scored, eff_n = _evaluate(trial)
                except (np.linalg.LinAlgError, ValueError) as e:
                    print(f"  drop {polar_cats[cat_idx]}[{pair_idx}]  error: {e}")
                    round_results.append(
                        (cat_idx, pair_idx, float("nan"), None, None, None, None, None, str(e))
                    )
                    continue
                print(f"  drop {polar_cats[cat_idx]}[{pair_idx}]  "
                      f"{metric}={score:.3f}  (n_pca={eff_n})")
                round_results.append(
                    (cat_idx, pair_idx, score, m, flat, space, scored, eff_n, None)
                )

            valid = [r for r in round_results if not pd.isna(r[2])]
            if not valid:
                print("  every candidate drop errored; stopping.")
                for cat_idx, pair_idx, _, _, _, _, _, _, err in round_results:
                    history.append({
                        "step":     f"round{round_num} drop {polar_cats[cat_idx]}[{pair_idx}]",
                        "cat":      polar_cats[cat_idx],
                        "pair_idx": pair_idx,
                        "round":    round_num,
                        "n_pca":    None,
                        "kept":     True,
                        "error":    err,
                        **nan_metric_cols,
                    })
                break

            best = max(valid, key=lambda r: r[2])
            best_cat, best_pair, best_drop_score = best[0], best[1], best[2]
            accept = _accept_drop(best_drop_score, best_score, criterion, tolerance)

            for cat_idx, pair_idx, score, m, flat, space, scored, eff_n, err in round_results:
                chosen      = (cat_idx == best_cat and pair_idx == best_pair)
                was_dropped = chosen and accept
                history.append({
                    "step":     f"round{round_num} drop {polar_cats[cat_idx]}[{pair_idx}]",
                    "cat":      polar_cats[cat_idx],
                    "pair_idx": pair_idx,
                    "round":    round_num,
                    "n_pca":    eff_n,
                    "kept":     (not was_dropped),
                    "error":    err,
                    **(flat if flat is not None else nan_metric_cols),
                })

            if not accept:
                print(f"  best candidate {polar_cats[best_cat]}[{best_pair}] "
                      f"{metric}={best_drop_score:.3f} does not satisfy "
                      f"'{criterion}' vs best_score={best_score:.3f}; stopping.")
                break

            selected_idx = [list(s) for s in selected_idx]
            selected_idx[best_cat].remove(best_pair)
            best_score   = best_drop_score
            best_metrics = best[3]
            best_space   = best[5]
            best_scored  = best[6]
            print(f"  → dropped {polar_cats[best_cat]}[{best_pair}]  "
                  f"{metric}={best_drop_score:.3f}  (best so far)")

    finally:
        epo_dim.polar_pairs = polar_pairs_orig

    print(
        f"\nFinal selection: "
        f"{polar_cats[0]} -> {selected_idx[0]}  "
        f"{polar_cats[1]} -> {selected_idx[1]}  "
        f"({metric}={best_score:.3f})"
    )

    return {
        "best_pair_indices": {polar_cats[c]: list(selected_idx[c]) for c in (0, 1)},
        "best_score":        best_score,
        "best_metrics":      best_metrics,
        "history":           pd.DataFrame(history),
        "best_epo_space":    best_space,
        "best_scored_table": best_scored,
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
