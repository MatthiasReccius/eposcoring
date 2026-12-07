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

from itertools import combinations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score as _balanced_acc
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
    pred_cats  = []
    pred_probs = []
    for branch, idx in zip(out["branch"].values, out["row_idx"].values):
        clf          = epo_space[branch]["classifier"]
        class_labels = epo_space[branch]["class_labels"]
        y_probs      = clf.predict_proba(X_pca_all[idx:idx + 1])[0]
        y_pred       = int(clf.predict(X_pca_all[idx:idx + 1])[0])
        pred_cats.append(class_labels[y_pred])
        pred_probs.append({class_labels[i]: float(p) for i, p in enumerate(y_probs)})
    for label in pred_probs[0]:
        out[f"prob_{label.lower()}"] = [d[label] for d in pred_probs]
    out["pred_cat"]  = pred_cats
    out["correct"]   = out["pred_cat"] == out["true_cat"]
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
    enable_feature_selection: bool = True,
) -> dict:
    """Sweep n_pca_components, optionally running stepwise polar-pair selection.

    For each candidate n, either calls stepwise_select_polar_pairs (when
    enable_feature_selection=True) or fits the full model directly on all
    polar pairs (when enable_feature_selection=False). The optimal n is chosen
    by `metric` across the per-n results.

    Args:
        epo_dim:                  EPODimension instance.
        csv_path:                 Path to validation CSV (same format as eval_oos_local).
        candidates:               List of integer n_pca_components values to try.
                                  Defaults to [5, 10, 15, 20, 25, 30].
        estimation_method:        'lda' or 'qda'. Forwarded to create_epo_space.
        metric:                   Scalar metric to maximise. Must be a column in the
                                  returned metrics_by_n DataFrame:
                                      'accuracy'             — overall balanced accuracy
                                      'accuracy_pos'         — pos-branch balanced accuracy
                                      'accuracy_neg'         — neg-branch balanced accuracy
                                      '<cat>_precision'      — per-category precision
                                      '<cat>_recall'         — per-category recall
        clf_priors:               Forwarded to create_epo_space.
        center:                   Forwarded to create_epo_space.
        criterion:                Drop-acceptance rule for the backward elimination
                                  performed by stepwise_select_polar_pairs:
                                      'strict'        — drop only if score > best (default)
                                      'non_degrading' — drop if   score >= best
                                      'tolerance'     — drop if   score >= best - tolerance
                                  Ignored when enable_feature_selection=False.
        tolerance:                Slack used when criterion == 'tolerance'.
                                  Ignored when enable_feature_selection=False.
        enable_feature_selection: If True (default), run stepwise backward
                                  elimination at each candidate n. If False,
                                  fit only the full model (all polar pairs) at
                                  each n, skipping pair selection entirely.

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
            all_histories      {n: stepwise history DataFrame} (empty DataFrames
                               when enable_feature_selection=False)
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
    eval_tbl = _build_eval_table(df_val, polar_cats, include_branch=True)
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")
    print(f"  {len(df_val)} sentences embedded; {len(eval_tbl)} eval points.\n")

    full_pair_indices = {
        polar_cats[c]: list(range(len(epo_dim.polar_pairs[c]))) for c in (0, 1)
    }

    for n in candidates:
        print(f"\n=== n_pca_components = {n} ===")

        if enable_feature_selection:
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

        else:
            try:
                epo_space = epo_dim.create_epo_space(
                    n_pca_components=n,
                    estimation_method=estimation_method,
                    clf_priors=clf_priors,
                    center=center,
                )
            except (np.linalg.LinAlgError, ValueError) as e:
                print(f"  skipped: {e}\n")
                continue

            scored  = _score_with_space(eval_tbl, sent_embs, epo_space)
            metrics = compute_metrics(scored, polar_cats)
            flat    = _flatten_metrics(metrics, polar_cats)
            flat[f"n_pairs_{polar_cats[0]}"] = len(epo_dim.polar_pairs[0])
            flat[f"n_pairs_{polar_cats[1]}"] = len(epo_dim.polar_pairs[1])
            print(f"  {metric}={flat[metric]:.3f}  "
                  f"acc={metrics['accuracy']:.3f}  "
                  f"acc_pos={metrics['accuracy_pos']:.3f}  "
                  f"acc_neg={metrics['accuracy_neg']:.3f}")
            rows[n]              = flat
            all_pair_indices[n]  = full_pair_indices
            all_best_metrics[n]  = metrics
            all_histories[n]     = pd.DataFrame()
            all_epo_spaces[n]    = epo_space
            all_scored_tables[n] = scored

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


def fit_full_space_cv(
    epo_dim,
    cv_csv_path: str,
    clf_priors: list = None,
    n_cv_splits: int = 5,
    n_outer_splits: int = 5,
    max_pls_components: int = None,
    classifier: str = "plsda",
    class_ratio: tuple = (1, 1),
) -> dict:
    """PLS-DA on pole-differential projections with nested CV.

    Procedure:
      1. Embed all poles once → diff_matrix (n_pairs × emb_dim).
      2. Embed CV sentences once → X = sent_embs @ diff_matrix.T (n_eval × n_pairs).
      3. Labels = polar_cat index only (no pos/neg branch distinction).
      4. Nested CV for an honest generalisation estimate:
           outer fold f: split into D_train(f) / D_test(f).
             inner CV on D_train(f): select K*(f) = argmax mean balanced_acc.
             refit on D_train(f) with K*(f); evaluate once on D_test(f) → θ̂(f).
         Report mean/std of {θ̂(f)} and K*(f) per outer fold.
      5. Single CV on all data → K*; fit the deployable model.

    Args:
        epo_dim:              EPODimension instance.
        cv_csv_path:          Path to the CV CSV.
        clf_priors:           Optional class priors forwarded to LDA (ignored for
                              classifier='plsda').
        n_cv_splits:          Inner CV folds for K-selection (default 5).
        n_outer_splits:       Outer CV folds for the nested estimate (default 5).
        max_pls_components:   Upper bound on K candidates (defaults to n_pairs).
        classifier:           'plsda'      — mixOmics::plsda (centroid-distance prediction);
                              'splsda'     — mixOmics::splsda (sparse; tunes ncomp + keepX);
                              'lda'        — LDA on PLS X-scores (Ledoit-Wolf shrinkage);
                              'qda'        — QDA on PLS X-scores;
                              'lda_direct' — LDA fitted directly on X (no PLS);
                              'qda_direct' — QDA fitted directly on X (no PLS).
                              Default: 'plsda'.
        class_ratio:          Minority-to-majority target ratio for duplication-based
                              oversampling applied only to training partitions.
                              (1, 1) = balance to 1:1 (default); (1, 2) = 1:2;
                              None = skip oversampling entirely.

    Returns:
        dict with keys:
            pls               — fitted mixOmics R object (plsda/splsda) or PLSRegression.
            classifier        — fitted LDA/QDA, or None for plsda/splsda.
            diff_matrix       — (n_pairs × emb_dim) pole differential matrix.
            best_k            — K* from single CV on all data.
            best_dist         — best distance metric from perf() (plsda/splsda), or None.
            best_keepX        — list of keepX per component (splsda only), or None.
            var_importance    — {comp_name: [feature_indices]} (splsda only), or None.
            perf_data         — dict with error/SD arrays and the perf() plot (plsda/splsda).
            pair_indices      — {cat: [all indices]} (no pairs dropped).
            single_cv_results — DataFrame: K, mean_balanced_acc, std_balanced_acc
                                (single CV; empty DataFrame for splsda).
            nested_cv_results — DataFrame: outer_fold, best_k, balanced_acc
                                (one row per outer fold; honest generalisation).
            nested_mean       — mean balanced_acc across outer folds.
            nested_std        — std  balanced_acc across outer folds (ddof=1).
            label_map         — {polar_cat_name: int_label}.
    """
    if classifier not in ("plsda", "splsda", "lda", "qda", "lda_direct", "qda_direct"):
        raise ValueError(f"classifier must be 'plsda', 'splsda', 'lda', 'qda', 'lda_direct', or 'qda_direct'; got {classifier!r}")

    if classifier in ("plsda", "splsda"):
        os.environ['PATH'] = r'C:\Program Files\R\R-4.6.0\bin\x64' + os.pathsep + os.environ['PATH']
        import rpy2.robjects as ro
        from rpy2.robjects import numpy2ri
        from rpy2.robjects.conversion import localconverter, get_conversion
        from rpy2.robjects.packages import importr
        from rpy2.robjects import pandas2ri
        converter = ro.default_converter + numpy2ri.converter + pandas2ri.converter
        mixomics  = importr('mixOmics')
        predict_r = ro.r['predict']

    def _np_to_r_matrix(X):
        """Convert numpy → R matrix with consistent column names V1...Vp."""
        n, p = X.shape
        col_names = ro.StrVector([f"V{i+1}" for i in range(p)])
        data_r    = ro.FloatVector(X.T.flatten())          # column-major for R
        X_r       = ro.r['matrix'](data_r, nrow=n, ncol=p)
        X_r       = ro.r['colnames<-'](X_r, col_names)    # returns new object with names set
        return X_r


    polar_cats = list(epo_dim.polar_cats) 
    if len(polar_cats) != 2:
        raise ValueError(f"fit_full_space_cv expects exactly 2 polar_cats; got {polar_cats}")

    polar_pairs_orig = [list(pp) for pp in epo_dim.polar_pairs]
    n0, n1 = len(polar_pairs_orig[0]), len(polar_pairs_orig[1])
    n_pairs = n0 + n1

    # ── embed poles once → differential matrix ────────────────────────────
    print("Embedding all polar pairs once…")
    pos_cache, neg_cache = _embed_all_polar_pairs(epo_dim, polar_pairs_orig)
    pos_flat = [pos_cache[c][i] for c in (0, 1) for i in range(len(polar_pairs_orig[c]))]
    neg_flat = [neg_cache[c][i] for c in (0, 1) for i in range(len(polar_pairs_orig[c]))]
    diff_matrix = np.array(pos_flat) - np.array(neg_flat)  # (n_pairs, emb_dim)
    diff_matrix = diff_matrix / np.linalg.norm(diff_matrix, axis=1, keepdims=True)
    print(f"  diff_matrix: {n_pairs} pairs × {diff_matrix.shape[1]} dims.\n")

    # ── embed CV sentences once → project onto differentials ──────────────
    print("Embedding CV sentences once…")
    df_cv = pd.read_csv(cv_csv_path)
    sent_embs_all = _embed_sentences(df_cv["sentence"].tolist(), epo_dim)
    eval_tbl = _build_eval_table(df_cv, polar_cats)  # polar_cat labels only
    if eval_tbl.empty:
        raise ValueError("No eval points found — every row was neutral on both categories.")
    print(f"  {len(df_cv)} sentences embedded; {len(eval_tbl)} eval points.\n")

    row_indices = eval_tbl["row_idx"].values
    X = sent_embs_all[row_indices] @ diff_matrix.T  # (n_eval, n_pairs)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)

    label_map     = {polar_cats[0]: 0, polar_cats[1]: 1}
    inv_label_map = {0: polar_cats[0], 1: polar_cats[1]}
    y = np.array([label_map[cat] for cat in eval_tbl["true_cat"].values])

    # ── shared helpers ────────────────────────────────────────────────────

    _direct = classifier in ("lda_direct", "qda_direct")

    def _oversample(X, y):
        """Duplicate minority samples to approach class_ratio. Returns (X_os, y_os)."""
        if class_ratio is None:
            return X, y
        classes, counts = np.unique(y, return_counts=True)
        min_idx   = int(np.argmin(counts))
        maj_count = int(counts[1 - min_idx])
        n_target  = int(round(maj_count * class_ratio[0] / class_ratio[1]))
        n_have    = int(counts[min_idx])
        if n_target <= n_have:
            return X, y
        mask = y == classes[min_idx]
        rng  = np.random.default_rng(seed=0)
        idx  = rng.choice(n_have, size=n_target - n_have, replace=True)
        return np.vstack([X, X[mask][idx]]), np.concatenate([y, y[mask][idx]])

    def _fit(X_tr, y_tr, K, keepX=None):
        """Fit mixOmics plsda/splsda, sklearn PLS+LDA/QDA, or direct LDA/QDA."""
        if _direct:
            disc = (
                LinearDiscriminantAnalysis(solver="eigen", priors=clf_priors, shrinkage="auto")
                if classifier == "lda_direct"
                else QuadraticDiscriminantAnalysis(priors=clf_priors)
            )
            disc.fit(X_tr, y_tr)
            return None, disc

        if classifier in ("plsda", "splsda"):
            y_labels = [inv_label_map[int(i)] for i in y_tr]

            X_r = _np_to_r_matrix(X_tr)
            y_r = ro.FactorVector(y_labels)

            with localconverter(ro.default_converter):
                if classifier == "splsda":
                    if keepX is None:
                        raise ValueError(
                            "splsda requires keepX (one int per component). "
                            "Did you forget to run _tune_splsda first?"
                        )
                    if len(keepX) != K:
                        raise ValueError(
                            f"keepX length ({len(keepX)}) must equal ncomp K ({K})."
                        )
                    model = mixomics.splsda(X_r, y_r,
                                            ncomp=ro.IntVector([K]),
                                            keepX=ro.IntVector(keepX))
                else:
                    model = mixomics.plsda(X_r, y_r, ncomp=ro.IntVector([K]))
            return model, None
        
        # sklearn PLS + LDA/QDA (unchanged)
        pls = PLSRegression(n_components=K)
        X_pls = pls.fit_transform(X_tr, y_tr.reshape(-1, 1))[0]
        disc = (
            LinearDiscriminantAnalysis(solver="eigen", priors=clf_priors, shrinkage="auto")
            if classifier == "lda"
            else QuadraticDiscriminantAnalysis(solver="eigen", priors=clf_priors, shrinkage="auto")
        )
        disc.fit(X_pls, y_tr)
        return pls, disc

    def _predict(pls, disc, X_te, dist="max.dist"):
        if classifier in ("plsda", "splsda"):
            n_test = X_te.shape[0]
            X_te_r = _np_to_r_matrix(X_te)

            with localconverter(ro.default_converter):
                pred_r    = predict_r(pls, newdata=X_te_r)
                classes_r = pred_r.rx2('class').rx2(dist)
                ncomp     = int(ro.r.ncol(classes_r)[0])
                chars_2d  = np.array(list(classes_r)).reshape(ncomp, n_test).T

            pred_lbl = chars_2d[:, -1]
            return np.array([label_map[l] for l in pred_lbl], dtype=int)

        if _direct:
            return disc.predict(X_te)
        return disc.predict(pls.transform(X_te))
    
    def _tune_splsda(X_tr_os, y_tr_os, max_k):
        y_labels = [inv_label_map[int(i)] for i in y_tr_os]
        n_feat   = X_tr_os.shape[1]

        X_r = _np_to_r_matrix(X_tr_os)
        y_r = ro.FactorVector(y_labels)

        # Candidate sparsity levels per component
        test_keepX = ro.IntVector([k for k in (1, 2, 5, 10, 20, 40, n_feat) if k <= n_feat])

        with localconverter(ro.default_converter):
            tune_res = mixomics.tune_splsda(
                X_r, y_r,
                ncomp        = ro.IntVector([max_k]),
                validation   = ro.StrVector(["Mfold"]),
                folds        = ro.IntVector([n_cv_splits]),
                nrepeat      = ro.IntVector([10]),
                measure      = ro.StrVector(["BER"]),
                dist         = ro.StrVector(["max.dist"]),
                progressBar  = ro.BoolVector([False]),
                **{"test.keepX": test_keepX},
            )
            best_ncomp = int(tune_res.rx2('choice.ncomp')[0])
            best_keepX = [int(x) for x in tune_res.rx2('choice.keepX')]

        return best_ncomp, best_keepX
    
    def _inner_cv(X_tr, y_tr, skf_inner):
        """Run K-selection CV on (X_tr, y_tr); return (best_k, cv_table).

        Oversampling is applied to each training fold internally; validation
        folds are always the unmodified original data.
        """
        # Direct classifiers ignore K; a single dummy pass suffices.
        _max_k = 1 if _direct else min(n_pairs, len(y_tr) - 1)
        if not _direct and max_pls_components is not None:
            _max_k = min(_max_k, max_pls_components)
        rows = []
        for K in range(1, _max_k + 1):
            scores = []
            for ti, vi in skf_inner.split(X_tr, y_tr):
                try:
                    X_ti_os, y_ti_os = _oversample(X_tr[ti], y_tr[ti])  # train only
                    p, l = _fit(X_ti_os, y_ti_os, K)
                    scores.append(_balanced_acc(y_tr[vi], _predict(p, l, X_tr[vi])))
                except Exception as e:
                    import traceback
                    print(f"  fold failure at K={K}: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    scores.append(float("nan"))

            rows.append({"K": K,
                         "mean_balanced_acc": float(np.nanmean(scores)),
                         "std_balanced_acc":  float(np.nanstd(scores))})
        tbl = pd.DataFrame(rows)
        k_star = int(tbl.loc[tbl["mean_balanced_acc"].idxmax(), "K"])
        return k_star, tbl

    # ── nested CV: honest generalisation estimate ─────────────────────────
    outer_skf = StratifiedKFold(n_splits=n_outer_splits, shuffle=True, random_state=42)
    inner_skf = StratifiedKFold(n_splits=n_cv_splits,   shuffle=True, random_state=0)

    print(f"Nested CV ({n_outer_splits} outer × {n_cv_splits} inner folds)…")
    outer_rows = []
    for fold, (outer_tr, outer_te) in enumerate(outer_skf.split(X, y), start=1):
        if classifier == "splsda":
            _max_k_tr = min(n_pairs, len(outer_tr) - 1)
            if max_pls_components is not None:
                _max_k_tr = min(_max_k_tr, max_pls_components)
            X_os, y_os   = _oversample(X[outer_tr], y[outer_tr])
            k_f, kX_f    = _tune_splsda(X_os, y_os, _max_k_tr)
            pls_f, lda_f = _fit(X_os, y_os, k_f, keepX=kX_f)
        else:
            k_f, _       = _inner_cv(X[outer_tr], y[outer_tr], inner_skf)
            X_os, y_os   = _oversample(X[outer_tr], y[outer_tr])
            pls_f, lda_f = _fit(X_os, y_os, k_f)
        score_f = _balanced_acc(y[outer_te], _predict(pls_f, lda_f, X[outer_te]))
        print(f"  outer fold {fold}: K*={k_f}  balanced_acc={score_f:.3f}")
        outer_rows.append({"outer_fold": fold, "best_k": k_f, "balanced_acc": score_f})

    nested_df   = pd.DataFrame(outer_rows)
    nested_mean = float(nested_df["balanced_acc"].mean())
    nested_std  = float(nested_df["balanced_acc"].std(ddof=1))
    print(f"  nested CV estimate: {nested_mean:.3f} ± {nested_std:.3f}  "
          f"(K* per fold: {list(nested_df['best_k'])})")

    # ── single CV on all data → K* / keepX* for the deployable model ─────
    full_skf   = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=42)
    best_keepX = None

    if classifier == "splsda":
        _max_k_all = min(n_pairs, len(y) - 1)
        if max_pls_components is not None:
            _max_k_all = min(_max_k_all, max_pls_components)
        print(f"\nSingle tune.splsda() on all {len(y)} points to select final K and keepX…")
        X_os_all, y_os_all    = _oversample(X, y)
        best_k, best_keepX    = _tune_splsda(X_os_all, y_os_all, _max_k_all)
        single_cv_df          = pd.DataFrame()   # tune.splsda handles its own CV
        print(f"  -> best K={best_k}  keepX={best_keepX}")
    else:
        print(f"\nSingle CV on all {len(y)} points to select final K…")
        best_k, single_cv_df = _inner_cv(X, y, full_skf)
        for _, row in single_cv_df.iterrows():
            print(f"  K={int(row['K']):2d}  balanced_acc={row['mean_balanced_acc']:.3f}"
                  f" ± {row['std_balanced_acc']:.3f}")
        print(f"  -> best K={best_k}  "
              f"balanced_acc={single_cv_df.loc[single_cv_df['K']==best_k, 'mean_balanced_acc'].iloc[0]:.3f}")

    # ── fit final deployable model on all (oversampled) data ─────────────
    print(f"\nFitting final model (K={best_k}, classifier={classifier!r}) on {len(y)} points…")
    X_os_final, y_os_final = _oversample(X, y)
    pls_final, clf_final   = _fit(X_os_final, y_os_final, best_k, keepX=best_keepX)

    pair_indices = {polar_cats[c]: list(range(len(polar_pairs_orig[c]))) for c in (0, 1)}

    # ── perf() for plsda / splsda: select best distance metric ───────────
    best_dist  = None
    perf_data  = None
    n_metrics  = 3
    dist_names = ['max.dist', 'centroids.dist', 'mahalanobis.dist']

    if classifier in ("plsda", "splsda"):
        with localconverter(ro.default_converter):
            perf_result = mixomics.perf(
                pls_final,
                validation  = ro.StrVector(["Mfold"]),
                folds       = ro.IntVector([n_cv_splits]),
                nrepeat     = ro.IntVector([10]),
                progressBar = ro.BoolVector([False]),
            )
            error_overall_r   = perf_result.rx2('error.rate').rx2('overall')
            error_ber_r       = perf_result.rx2('error.rate').rx2('BER')
            sd_overall_r      = perf_result.rx2('error.rate.sd').rx2('overall')
            sd_ber_r          = perf_result.rx2('error.rate.sd').rx2('BER')
            perf_complete     = perf_result

        # numpy conversion needs converter active
        with localconverter(converter):
            error_overall = np.array(error_overall_r)
            error_ber     = np.array(error_ber_r)
            sd_overall    = np.array(sd_overall_r)
            sd_ber        = np.array(sd_ber_r)

        # Shape assertion: (ncomp × n_metrics) R matrix → n_metrics * ncomp flat elements
        for arr_name, arr in [('error.overall', error_overall), ('error.BER', error_ber),
                               ('sd.overall', sd_overall), ('sd.BER', sd_ber)]:
            assert arr.size == best_k * n_metrics, (
                f"perf() shape mismatch for '{arr_name}': "
                f"expected {best_k * n_metrics} ({best_k}×{n_metrics}), got {arr.size}. "
                f"Check column-major reshape assumptions."
            )

        # Column-major R matrix (ncomp × 3): reshape as (3, ncomp) then transpose → (ncomp, 3)
        error_2d_overall = error_overall.reshape(n_metrics, best_k).T
        error_2d_ber     = error_ber.reshape(n_metrics, best_k).T
        sd_2d_overall    = sd_overall.reshape(n_metrics, best_k).T
        sd_2d_ber        = sd_ber.reshape(n_metrics, best_k).T

        best_row, best_col = np.unravel_index(np.argmin(error_2d_overall), error_2d_overall.shape)
        best_dist = dist_names[best_col]
        print(f"  perf(): best distance={best_dist!r}  at ncomp={best_row + 1}  "
              f"error={error_2d_overall[best_row, best_col]:.3f}")

        comps  = np.arange(1, best_k + 1)
        colors = ['tab:blue', 'tab:orange', 'tab:green']
        fig, ax = plt.subplots(figsize=(9, 5))
        for j, (dist, color) in enumerate(zip(dist_names, colors)):
            ax.errorbar(comps, error_2d_overall[:, j], yerr=sd_2d_overall[:, j],
                        label=f'{dist} (overall)', color=color,
                        linestyle='-', marker='o', capsize=3)
            ax.errorbar(comps, error_2d_ber[:, j], yerr=sd_2d_ber[:, j],
                        label=f'{dist} (BER)', color=color,
                        linestyle='--', marker='s', capsize=3)
        ax.set_xlabel('Number of components')
        ax.set_ylabel('Error rate')
        ax.set_title(f'mixOmics perf() — {classifier}')
        ax.legend(fontsize=8, framealpha=0.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        plt.tight_layout()
        plt.show()

        perf_data = {
            "error_overall": error_2d_overall,
            "error_ber":     error_2d_ber,
            "sd_overall":    sd_2d_overall,
            "sd_ber":        sd_2d_ber,
            "dist_names":    dist_names,
            "best_dist":     best_dist,
        }

    # ── variable importance for splsda (non-zero loadings per component) ──
    var_importance = None
    if classifier == "splsda":
        with localconverter(ro.default_converter):
            loadings_r = pls_final.rx2('loadings').rx2('X')

        with localconverter(converter):
            loadings_np = np.array(loadings_r)
            
        var_importance = {
            f"comp{c + 1}": list(np.where(loadings_np[:, c] != 0)[0])
            for c in range(best_k)
        }

    return {
        "pls":               pls_final,
        "perf_complete":     perf_complete,   
        "classifier":        clf_final,
        "diff_matrix":       diff_matrix,
        "best_k":            best_k,
        "best_dist":         best_dist,
        "best_keepX":        best_keepX,
        "var_importance":    var_importance,
        "perf_data":         perf_data,
        "pair_indices":      pair_indices,
        "single_cv_results": single_cv_df,
        "nested_cv_results": nested_df,
        "nested_mean":       nested_mean,
        "nested_std":        nested_std,
        "label_map":         label_map,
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
    polar_cats and p_icks the candidate whose removal yields the **highest**
    metric. The chosen drop is committed iff it satisfies `criterion`
    (otherwise the search stops). Each cat is held at ≥ `min_pairs` =
    `max(2, k)` for LDA / `max(2, 2k)` for QDA — pairs below that floor
    are never proposed for removal.

    Tie-breaking via 2-tuple escalation:
      If multiple single-drop candidates share the round's top score, do
      not commit any single drop. Instead record the tying score as
      `current_highscore`, print the tied identifiers, and evaluate every
      2-element combination of the tying singles (only the tied pairs —
      not the full droppable set):
        - If the best 2-tuple drop > current_highscore, commit that
          2-drop and continue.
        - Otherwise the tying singles are equivalent under single-drop
          scoring, but their 2-tuple co-drop scores differ: drop the
          tying single whose mean 2-tuple co-drop score is highest (i.e.
          the pair whose removal is, on average, least costly to
          combinatorial gains), then continue with the regular
          best-first algorithm.
      Combinations that would push a cat below `min_pairs` are skipped.
      Tie escalation is only entered when the tying single score itself
      already satisfies `criterion` vs `best_score`.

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
        eval_tbl = _build_eval_table(df_val, polar_cats, include_branch=True)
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
        global_best  = {
            "score":        base_score,
            "selected_idx": [list(s) for s in selected_idx],
            "space":        best_space,
            "scored":       best_scored,
            "metrics":      base_m,
        }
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

        # ── best-first backward elimination with tie escalation ───────────
        TIE_EPS = 1e-12

        def _respect_min(sel, drop_set):
            counts = [0, 0]
            for c_i, _ in drop_set:
                counts[c_i] += 1
            return all(len(sel[c]) - counts[c] >= min_pairs for c in (0, 1))

        def _try_drop_set(sel, drop_set):
            """Return _evaluate(...) tuple, or ('error', msg), or None if floor violated."""
            if not _respect_min(sel, drop_set):
                return None
            trial = [list(s) for s in sel]
            for c_i, p_i in drop_set:
                trial[c_i].remove(p_i)
            try:
                return _evaluate(trial)
            except (np.linalg.LinAlgError, ValueError) as e:
                return ("error", str(e))

        def _format_set(drop_set):
            """Format [(cat_idx, pair_idx), ...] as 'Substance[4], Tone[11]'."""
            return ", ".join(f"{polar_cats[c]}[{p}]" for c, p in drop_set)

        round_index = 0
        while True:
            round_index += 1

            droppable = [(c, p) for c in (0, 1) if len(selected_idx[c]) > min_pairs
                         for p in selected_idx[c]]
            if not droppable:
                print("\nAll cats at min_pairs floor; nothing left to drop.")
                break

            print(f"\n--- round {round_index}: evaluating {len(droppable)} candidate single drops ---")

            single_results = []  # (cat_idx, pair_idx, score, m, flat, space, scored, eff_n, error)
            for c_i, p_i in droppable:
                res = _try_drop_set(selected_idx, [(c_i, p_i)])
                if res is None:
                    continue
                if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                    print(f"  drop {polar_cats[c_i]}[{p_i}]  error: {res[1]}")
                    single_results.append((c_i, p_i, float("nan"), None, None, None, None, None, res[1]))
                    continue
                score, m, flat, space, scored, eff_n = res
                print(f"  drop {polar_cats[c_i]}[{p_i}]  {metric}={score:.3f}  (n_pca={eff_n})")
                single_results.append((c_i, p_i, score, m, flat, space, scored, eff_n, None))

            valid_singles = [r for r in single_results if not pd.isna(r[2])]
            if not valid_singles:
                print("  every candidate drop errored; stopping.")
                for c_i, p_i, _, _, _, _, _, _, err in single_results:
                    history.append({
                        "step":       f"round{round_index} drop {polar_cats[c_i]}[{p_i}]",
                        "cat":        polar_cats[c_i],
                        "pair_idx":   p_i,
                        "round":      round_index,
                        "tuple_size": 1,
                        "drop_set":   None,
                        "n_pca":      None,
                        "kept":       True,
                        "error":      err,
                        **nan_metric_cols,
                    })
                break

            top_score = max(r[2] for r in valid_singles)
            _top_rec  = max(valid_singles, key=lambda r: r[2])
            if _top_rec[2] > global_best["score"]:
                _trial_sel = [list(s) for s in selected_idx]
                _trial_sel[_top_rec[0]].remove(_top_rec[1])
                global_best = {
                    "score":        _top_rec[2],
                    "selected_idx": _trial_sel,
                    "space":        _top_rec[5],
                    "scored":       _top_rec[6],
                    "metrics":      _top_rec[3],
                }
            tying     = [r for r in valid_singles if abs(r[2] - top_score) <= TIE_EPS]

            accept_top = _accept_drop(top_score, best_score, criterion, tolerance)

            multi_results = []   # (k, drop_set, score, m, flat, space, scored, eff_n, error)
            chosen_multi  = None # (drop_set, score, m, flat, space, scored, eff_n)
            chosen_single = None # (c_i, p_i) when committing a single drop
            stop_after_log = False

            if not accept_top:
                print(f"  best single {metric}={top_score:.3f} does not satisfy "
                      f"'{criterion}' vs best_score={best_score:.3f}; stopping.")
                stop_after_log = True

            elif len(tying) == 1:
                w = tying[0]
                chosen_single = (w[0], w[1])
                c_i, p_i = chosen_single
                selected_idx = [list(s) for s in selected_idx]
                selected_idx[c_i].remove(p_i)
                best_score   = w[2]
                best_metrics = w[3]
                best_space   = w[5]
                best_scored  = w[6]
                print(f"  → dropped {polar_cats[c_i]}[{p_i}]  "
                      f"{metric}={best_score:.3f}  (best so far)")

            else:
                current_highscore  = top_score
                tied_pair_ids      = [(rec[0], rec[1]) for rec in tying]
                tied_pairs_label   = _format_set(tied_pair_ids)
                n_two_tuple_combos = len(tied_pair_ids) * (len(tied_pair_ids) - 1) // 2
                print(f"  tie at {metric}={top_score:.3f} among {len(tied_pair_ids)} singles: "
                      f"{tied_pairs_label}")
                print(f"  current_highscore={current_highscore:.3f}; exploring 2-tuples "
                      f"from tied set ({n_two_tuple_combos} combinations)…")

                # Single-pass max tracking — no second list / no second filter.
                # Schema: (drop_set, score, m, flat, space, scored, eff_n)
                best_two_tuple = None
                for two_tuple in combinations(tied_pair_ids, 2):
                    drop_set       = list(two_tuple)
                    drop_set_label = _format_set(drop_set)
                    res = _try_drop_set(selected_idx, drop_set)
                    if res is None:
                        continue
                    if isinstance(res, tuple) and len(res) == 2 and res[0] == "error":
                        print(f"    drop2 ({drop_set_label})  error: {res[1]}")
                        multi_results.append((2, drop_set, float("nan"), None, None, None, None, None, res[1]))
                        continue
                    score, m, flat, space, scored, eff_n = res
                    print(f"    drop2 ({drop_set_label})  {metric}={score:.3f}")
                    multi_results.append((2, drop_set, score, m, flat, space, scored, eff_n, None))
                    if best_two_tuple is None or score > best_two_tuple[1]:
                        best_two_tuple = (drop_set, score, m, flat, space, scored, eff_n)

                if best_two_tuple is not None and best_two_tuple[1] > current_highscore:
                    chosen_multi = best_two_tuple

                if chosen_multi is not None:
                    drop_set     = chosen_multi[0]
                    sel_new      = [list(s) for s in selected_idx]
                    for c_i, p_i in drop_set:
                        sel_new[c_i].remove(p_i)
                    selected_idx = sel_new
                    best_score   = chosen_multi[1]
                    best_metrics = chosen_multi[2]
                    best_space   = chosen_multi[4]
                    best_scored  = chosen_multi[5]
                    if chosen_multi[1] > global_best["score"]:
                        global_best = {
                            "score":        chosen_multi[1],
                            "selected_idx": sel_new,
                            "space":        chosen_multi[4],
                            "scored":       chosen_multi[5],
                            "metrics":      chosen_multi[2],
                        }
                    print(f"  → dropped 2-tuple ({_format_set(drop_set)})  "
                          f"{metric}={best_score:.3f}  "
                          f"(beats current_highscore={current_highscore:.3f})")
                else:
                    # No 2-tuple strictly beat current_highscore. Within the tied set,
                    # singles look equivalent under single-drop scoring, but their
                    # 2-tuple co-drop scores differ — drop the single whose mean
                    # co-drop score is highest (i.e. the pair whose removal is, on
                    # average, least costly to combinatorial gains).
                    two_tuple_scores_per_pair = {p_id: [] for p_id in tied_pair_ids}
                    for _, two_tuple_drop_set, two_tuple_score, *_ in multi_results:
                        if pd.isna(two_tuple_score):
                            continue
                        for p_id in two_tuple_drop_set:
                            if p_id in two_tuple_scores_per_pair:
                                two_tuple_scores_per_pair[p_id].append(two_tuple_score)

                    avg_two_tuple_score_per_pair = {
                        p_id: (sum(scs) / len(scs) if scs else current_highscore)
                        for p_id, scs in two_tuple_scores_per_pair.items()
                    }

                    print("  per-pair mean 2-tuple score (over 2-tuples drawn from tied set):")
                    for p_id in tied_pair_ids:
                        print(f"    {polar_cats[p_id[0]]}[{p_id[1]}]  "
                              f"avg={avg_two_tuple_score_per_pair[p_id]:.4f}  "
                              f"(n={len(two_tuple_scores_per_pair[p_id])})")

                    chosen_single   = max(tied_pair_ids,
                                          key=lambda p_id: avg_two_tuple_score_per_pair[p_id])
                    fallback_record = next(rec for rec in tying if (rec[0], rec[1]) == chosen_single)
                    c_i, p_i          = chosen_single
                    sel_new         = [list(s) for s in selected_idx]
                    sel_new[c_i].remove(p_i)
                    selected_idx    = sel_new
                    best_score      = current_highscore
                    best_metrics    = fallback_record[3]
                    best_space      = fallback_record[5]
                    best_scored     = fallback_record[6]
                    print(f"  → no 2-tuple beat current_highscore={current_highscore:.3f}; "
                          f"dropping {polar_cats[c_i]}[{p_i}] "
                          f"(highest mean 2-tuple score="
                          f"{avg_two_tuple_score_per_pair[chosen_single]:.4f})")

            # ── log all evaluations from this round ──────────────────────
            for c_i, p_i, score, m, flat, space, scored, eff_n, err in single_results:
                committed = (chosen_single is not None and (c_i, p_i) == chosen_single)
                history.append({
                    "step":       f"round{round_index} drop {polar_cats[c_i]}[{p_i}]",
                    "cat":        polar_cats[c_i],
                    "pair_idx":   p_i,
                    "round":      round_index,
                    "tuple_size": 1,
                    "drop_set":   None,
                    "n_pca":      eff_n,
                    "kept":       (not committed),
                    "error":      err,
                    **(flat if flat is not None else nan_metric_cols),
                })
            for k, drop_set, score, m, flat, space, scored, eff_n, err in multi_results:
                committed = (chosen_multi is not None and drop_set == chosen_multi[0])
                history.append({
                    "step":       f"round{round_index} drop {k}-tuple {drop_set}",
                    "cat":        None,
                    "pair_idx":   None,
                    "round":      round_index,
                    "tuple_size": k,
                    "drop_set":   str(drop_set),
                    "n_pca":      eff_n,
                    "kept":       (not committed),
                    "error":      err,
                    **(flat if flat is not None else nan_metric_cols),
                })

            if stop_after_log:
                break

    finally:
        epo_dim.polar_pairs = polar_pairs_orig

    print(
        f"\nFinal selection: "
        f"{polar_cats[0]} -> {global_best['selected_idx'][0]}  "
        f"{polar_cats[1]} -> {global_best['selected_idx'][1]}  "
        f"({metric}={global_best['score']:.3f})"
    )

    return {
        "best_pair_indices": {polar_cats[c]: list(global_best["selected_idx"][c]) for c in (0, 1)},
        "best_score":        global_best["score"],
        "best_metrics":      global_best["metrics"],
        "history":           pd.DataFrame(history),
        "best_epo_space":    global_best["space"],
        "best_scored_table": global_best["scored"],
    }


def bootstrap_balanced_accuracy(
    epo_dim,
    csv_path: str,
    pair_indices: dict,
    n_pca_components: int,
    estimation_method: str = "lda",
    clf_priors: list = None,
    center: bool = True,
    n_runs: int = 100,
    seed: int = None,
) -> dict:
    """Stratified-bootstrap the balanced-accuracy distribution for a fixed model spec.

    Builds the epo_space once from the supplied polar-pair selection, then
    repeatedly resamples the validation eval table with replacement and
    rescores. Resampling is **stratified by (branch, true_cat)**: within
    each stratum, indices are drawn with replacement to that stratum's
    original size, so per-stratum counts match the original validation
    set in every bootstrap resample. This is robust to class / branch
    imbalance in the validation data. The classifier is **not** re-fit
    per run — only the validation sample varies — so the resulting
    distribution characterises sampling uncertainty in balanced accuracy
    for this fixed model.

    Args:
        epo_dim:           EPODimension instance.
        csv_path:          Validation CSV path (same format as
                           optimize_n_pca_components / eval_oos_local).
        pair_indices:      {polar_cat_name: [indices into the original
                           epo_dim.polar_pairs[cat]]}. Same shape as
                           best_pair_indices returned by
                           optimize_n_pca_components.
        n_pca_components:  PCA dim used when fitting the epo_space.
        estimation_method: 'lda' or 'qda'.
        clf_priors:        Forwarded to create_epo_space.
        center:            Forwarded to create_epo_space.
        n_runs:            Number of bootstrap resamples (default 100).
        seed:              RNG seed for reproducibility (default None,
                           which yields fresh entropy).

    Returns:
        dict[int, float] mapping a 0-indexed run number to the balanced
        accuracy on that bootstrap resample. Use it as
        ``pd.Series(result).describe()`` or feed to a histogram to
        recover the distribution.
    """
    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"bootstrap_balanced_accuracy expects exactly 2 polar_cats; "
            f"got {len(polar_cats)}: {polar_cats}"
        )
    if set(pair_indices) != set(polar_cats):
        raise ValueError(
            f"pair_indices keys {sorted(pair_indices)} do not match "
            f"polar_cats {sorted(polar_cats)}."
        )

    polar_pairs_orig = [list(pp) for pp in epo_dim.polar_pairs]

    # Validate the supplied indices fall within the original pair list.
    for cat_idx, cat_name in enumerate(polar_cats):
        n_orig = len(polar_pairs_orig[cat_idx])
        for i in pair_indices[cat_name]:
            if not (0 <= i < n_orig):
                raise ValueError(
                    f"pair_indices[{cat_name!r}] contains index {i} "
                    f"out of range [0, {n_orig})."
                )

    try:
        # Subset polar_pairs to the supplied selection.
        epo_dim.polar_pairs = [
            [polar_pairs_orig[c][i] for i in pair_indices[polar_cats[c]]]
            for c in (0, 1)
        ]

        # Fit once on the selected subset.
        epo_space = epo_dim.create_epo_space(
            n_pca_components=n_pca_components,
            estimation_method=estimation_method,
            clf_priors=clf_priors,
            center=center,
        )

        # Embed validation sentences once and build the eval table.
        df_val    = pd.read_csv(csv_path)
        sent_embs = _embed_sentences(df_val["sentence"].tolist(), epo_dim)
        eval_tbl  = _build_eval_table(df_val, polar_cats, include_branch=True)
        if eval_tbl.empty:
            raise ValueError(
                "No eval points in validation CSV — every row was neutral "
                "on both categories."
            )

        n_eval = len(eval_tbl)
        rng    = np.random.default_rng(seed)

        # Build (branch, true_cat) strata once, store row indices as int arrays
        # so rng.choice can sample from them in O(stratum_size) per run.
        stratum_indices = {}
        for i, (branch, cat) in enumerate(zip(eval_tbl["branch"].values,
                                              eval_tbl["true_cat"].values)):
            stratum_indices.setdefault((branch, cat), []).append(i)
        stratum_arrays = {k: np.asarray(v, dtype=np.intp) for k, v in stratum_indices.items()}

        print(f"Bootstrapping {n_runs} stratified resamples "
              f"(seed={seed}, n_eval={n_eval}, method={estimation_method}, "
              f"n_pca={n_pca_components})…")
        print(f"  strata (branch, true_cat) → size: "
              f"{ {k: len(v) for k, v in stratum_arrays.items()} }")

        balanced_accuracy_by_run = {}
        for run in range(n_runs):
            sample_idx = np.concatenate([
                rng.choice(idx_arr, size=len(idx_arr), replace=True)
                for idx_arr in stratum_arrays.values()
            ])
            eval_resample = eval_tbl.iloc[sample_idx].reset_index(drop=True)
            scored        = _score_with_space(eval_resample, sent_embs, epo_space)
            metrics       = compute_metrics(scored, polar_cats)
            balanced_accuracy_by_run[run] = metrics["accuracy"]

        acc_values = np.fromiter(balanced_accuracy_by_run.values(), dtype=float)
        c_i_low, c_i_high = np.percentile(acc_values, [2.5, 97.5])
        print(f"  balanced_accuracy: mean={acc_values.mean():.3f}  "
              f"std={acc_values.std(ddof=1):.3f}  "
              f"95% CI=[{c_i_low:.3f}, {c_i_high:.3f}]")

        return balanced_accuracy_by_run

    finally:
        epo_dim.polar_pairs = polar_pairs_orig


def eval_test_set(
    epo_dim,
    csv_path: str,
    epo_space: dict,
) -> dict:
    """Score a held-out test set against a fixed epo_space.

    No bootstrapping or multiple comparisons — a single out-of-sample result.
    The epo_space is used as-is (never re-fitted), so the classifier was not
    exposed to the test data.

    Args:
        epo_dim:   EPODimension instance (provides polar_cats and the LM for
                   embedding test sentences).
        csv_path:  Path to the test CSV (same format as the validation CSV).
        epo_space: Fitted epo_space dict, e.g. opt_result["all_epo_spaces"][best_n]
                   or stepwise_result["best_epo_space"].

    Returns:
        dict with keys:
            metrics       full compute_metrics output (accuracy, accuracy_pos,
                          accuracy_neg, per-cat precision/recall)
            flat_metrics  same metrics flattened to a single-level dict (same
                          column layout as metrics_by_n rows)
            scored_table  eval DataFrame with pred_cat, prob_*, correct columns
    """
    polar_cats = list(epo_dim.polar_cats)
    if len(polar_cats) != 2:
        raise ValueError(
            f"eval_test_set expects exactly 2 polar_cats; "
            f"got {len(polar_cats)}: {polar_cats}"
        )

    df_test   = pd.read_csv(csv_path)
    sent_embs = _embed_sentences(df_test["sentence"].tolist(), epo_dim)
    eval_tbl  = _build_eval_table(df_test, polar_cats, include_branch=True)
    if eval_tbl.empty:
        raise ValueError(
            "No eval points in test CSV — every row was neutral on both categories."
        )

    scored  = _score_with_space(eval_tbl, sent_embs, epo_space)
    metrics = compute_metrics(scored, polar_cats)
    flat    = _flatten_metrics(metrics, polar_cats)

    print(f"Test-set results ({len(eval_tbl)} eval points):")
    print(f"  accuracy={metrics['accuracy']:.3f}  "
          f"accuracy_pos={metrics['accuracy_pos']:.3f}  "
          f"accuracy_neg={metrics['accuracy_neg']:.3f}")
    for cat in polar_cats:
        print(f"  {cat}: precision={metrics[cat]['precision']:.3f}  "
              f"recall={metrics[cat]['recall']:.3f}")

    return {
        "metrics":      metrics,
        "flat_metrics": flat,
        "scored_table": scored,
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


def plot_eigenvalue_spectrum(
    epo_dim,
    center: bool = True,
    precomputed_pos_embeds: list = None,
    precomputed_neg_embeds: list = None,
) -> dict:
    """Tabulate and plot the full eigenvalue spectrum of the differential PCA.

    Fits PCA on ALL components (no truncation) of the polar-pair differential
    matrix so the complete scree can be shown and n_pca_components chosen
    visually.

    Args:
        epo_dim:                EPODimension instance with polar_cats and
                                polar_pairs set.
        center:                 If True (default), use sklearn PCA (centres the
                                differential matrix). If False, use TruncatedSVD.
        precomputed_pos_embeds: Optional flat list of pre-computed positive-pole
                                embeddings in walk order (cat0 pairs, then cat1).
                                When supplied with precomputed_neg_embeds, the LM
                                is not invoked.
        precomputed_neg_embeds: Counterpart for the negative pole.

    Returns:
        dict with keys:
            table  — DataFrame with columns PC (1-indexed), eigenvalue,
                     explained_variance_ratio, cumulative_explained_variance_ratio
            fig    — matplotlib Figure (scree bar chart + cumulative line)
    """
    import pandas as pd
    from sklearn.decomposition import PCA, TruncatedSVD

    use_cache = (
        precomputed_pos_embeds is not None
        and precomputed_neg_embeds is not None
    )

    if use_cache:
        pos_flat = [np.asarray(e).flatten() for e in precomputed_pos_embeds]
        neg_flat = [np.asarray(e).flatten() for e in precomputed_neg_embeds]
    else:
        pos_cache, neg_cache = _embed_all_polar_pairs(epo_dim, epo_dim.polar_pairs)
        pos_flat = [e for row in pos_cache for e in row]
        neg_flat = [e for row in neg_cache for e in row]

    P = np.array(pos_flat)
    N = np.array(neg_flat)
    X_diff = P - N

    n_max = min(X_diff.shape)   # max feasible components
    _pca = PCA(n_components=n_max) if center else TruncatedSVD(n_components=n_max)
    _pca.fit(X_diff)

    ev_ratio    = _pca.explained_variance_ratio_
    eigenvalues = _pca.explained_variance_

    table = pd.DataFrame({
        "PC":                                np.arange(1, len(ev_ratio) + 1),
        "eigenvalue":                        eigenvalues,
        "explained_variance_ratio":          ev_ratio,
        "cumulative_explained_variance_ratio": np.cumsum(ev_ratio),
    })

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()

    pcs = table["PC"].values
    ax1.bar(pcs, ev_ratio, color="steelblue", alpha=0.75, label="explained var (per PC)")
    ax2.plot(pcs, table["cumulative_explained_variance_ratio"].values,
             color="tomato", marker="o", markersize=3, linewidth=1.4,
             label="cumulative")
    ax2.axhline(0.9, color="tomato", linewidth=0.7, linestyle="--", alpha=0.5)

    ax1.set_xlabel("PC")
    ax1.set_ylabel("explained variance ratio", color="steelblue")
    ax2.set_ylabel("cumulative", color="tomato")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, framealpha=0.5)

    for spine in ax1.spines.values():
        spine.set_visible(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.show()

    return {"table": table, "fig": fig}
