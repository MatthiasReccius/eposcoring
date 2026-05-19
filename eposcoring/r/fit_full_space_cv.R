# Pure-R equivalent of fit_full_space_cv() from dimension_validation.py.
#
# Reads cached embeddings produced by embed_and_cache_polar_pairs /
# embed_and_cache_cv_sentences, constructs the differential embedding matrix,
# runs a nested cross-validation with mixOmics::plsda or ::splsda, selects
# the best distance metric via perf(), and returns a named list.
#
# Dependencies
# ------------
#   library(mixOmics)
#   library(reticulate)   # loads .npz / .npy files via numpy
#   library(ggplot2)      # diagnostic perf() plot
#   source("eposcoring/r/utils.R")
#
# Quick-start (from an R / IRkernel notebook)
# -------------------------------------------
#   source("eposcoring/r/utils.R")
#   source("eposcoring/r/fit_full_space_cv.R")
#
#   results <- run_plsda_cv(
#     polar_npz_path = "cache/valence__distilroberta__L-1__concat__polar.npz",
#     cv_npy_path    = "cache/cv__distilroberta__L-1__concat__cv2024.npy",
#     eval_tbl_path  = "cache/eval_tbl__cv2024.csv",
#     polar_cats     = c("positive", "negative"),
#     classifier     = "plsda"
#   )


library(mixOmics)
library(reticulate)
library(ggplot2)
library(here)
source(here::here("eposcoring", "r", "utils.R"))


# ---------------------------------------------------------------------------
# run_plsda_cv
# ---------------------------------------------------------------------------


run_plsda_cv <- function(
  polar_npz_path,
  cv_npy_path,
  eval_tbl_path,
  polar_cats,
  classifier,
  id_col,
  class_levels       = NULL,
  n_inner_splits     = 3L,
  n_outer_splits     = 5L,
  nrepeat_cv         = 10L,
  nrepeat_final      = 50L,
  max_pls_components = NULL,
  class_ratio_train  = c(1, 1),
  seed               = 20L
) {
  if (!classifier %in% c("plsda", "splsda"))
    stop(sprintf("classifier must be 'plsda' or 'splsda'; got '%s'.", classifier))
  if (length(polar_cats) != 2L)
    stop("polar_cats must have exactly 2 elements (the projection poles).")
  if (is.null(class_levels)) class_levels <- polar_cats
  if (length(class_levels) < 2L)
    stop("class_levels must have at least 2 elements.")


  # ---- 1. Load cached embeddings & compute related variables --------------
  np         <- reticulate::import("numpy")
  polar_data <- np$load(polar_npz_path)
  pos_embs   <- as.matrix(polar_data[["pos_embs"]])   # (n_pairs, emb_dim)
  neg_embs   <- as.matrix(polar_data[["neg_embs"]])   # (n_pairs, emb_dim)
  cv_records <- np$load(cv_npy_path, allow_pickle = FALSE)
  cv_ids     <- as.vector(cv_records["id"])           # length n_sentences
  cv_embs    <- as.matrix(cv_records["emb"])          # (n_sentences, emb_dim)
  n_pairs    <- nrow(pos_embs)
  emb_dim    <- ncol(pos_embs)
  pair_names <- tryCatch(as.character(polar_data[["pair_names"]]),
                         error = function(e) NULL)
  cat(sprintf("[run_plsda_cv] loaded  polar: %d pairs × %d dim  |  cv: %d × %d\n",
              n_pairs, emb_dim, nrow(cv_embs), ncol(cv_embs)))


  # ---- 2. Differential embedding matrix (row-normalized projection basis) -
  #   Mirrors dimension_validation.py:
  #     diff_matrix = (P - N); diff_matrix /= ||row||_2
  diff_mat <- pos_embs - neg_embs                                  # (n_pairs, emb_dim)
  diff_mat <- sweep(diff_mat, 1, sqrt(rowSums(diff_mat^2)), "/")


  # ---- 3. CV labels from CSV + projected eval matrix ----------------------
  #   Mirrors dimension_validation.py:
  #     X = sent_embs_all[row_indices] @ diff_matrix.T
  #     X /= ||row||_2
  #   The CSV is still needed: eval_tbl[[id_col]] selects only labeled (non-
  #   neutral) sentences from cv_embs by id-based lookup, and true_cat
  #   supplies the binary y labels. id_col names the join column in eval_tbl;
  #   the cv cache always stores ids under the structured-array field "id"
  #   (set by embed_and_cache_cv_sentences).
  label_map <- make_label_map(class_levels)   # class_levels[i] → (i - 1L)
  eval_tbl  <- read.csv(eval_tbl_path, stringsAsFactors = FALSE)
  if (!id_col %in% names(eval_tbl))
    stop(sprintf("id_col '%s' not found in eval_tbl columns: %s",
                 id_col, paste(names(eval_tbl), collapse = ", ")))
  unknown   <- setdiff(unique(eval_tbl$true_cat), class_levels)
  if (length(unknown) > 0L)
    stop(sprintf("eval_tbl$true_cat has labels not in class_levels: %s",
                 paste(unknown, collapse = ", ")))
  eval_ids    <- eval_tbl[[id_col]]
  missing_ids <- setdiff(eval_ids, cv_ids)
  if (length(missing_ids) > 0L)
    stop(sprintf("eval_tbl[[%s]] has %d ids not in cached cv_ids; first: %s",
                 id_col, length(missing_ids),
                 paste(head(missing_ids, 5), collapse = ", ")))
  row_lookup <- match(eval_ids, cv_ids)
  cv_subset  <- cv_embs[row_lookup, , drop = FALSE]                # (n_eval, emb_dim)
  X_cv      <- cv_subset %*% t(diff_mat)                           # (n_eval, n_pairs)
  X_cv      <- sweep(X_cv, 1, sqrt(rowSums(X_cv^2)), "/")
  if (!is.null(pair_names) && length(pair_names) == ncol(X_cv)) {
    colnames(X_cv) <- make.names(pair_names, unique = TRUE)
  } else {
    colnames(X_cv) <- paste0("X", seq_len(ncol(X_cv)))
  }
  y_cv      <- factor(eval_tbl$true_cat, levels = class_levels)


  # ---- 4. Helper: .oversample (closes over class_ratio_train + seed) -------------
  .oversample <- function(X, y) {
    if (length(class_levels) > 2L) return(list(X = X, y = as.character(y)))
    oversample_minority(X, as.character(y), class_ratio = class_ratio_train, seed = seed)
  }


  # ---- 5. Helper: max component count for a training set -------------------
  .max_k <- function(n_train) {
    k <- min(n_pairs, n_train - 1L)
    if (!is.null(max_pls_components)) k <- min(k, max_pls_components)
    max(k, 1L)
  }


  # ---- 6. Helper: fit plsda / splsda ---------------------------------------
  .fit_model <- function(X_tr, y_tr, K, keepX = NULL) {
    y_fac <- factor(as.character(y_tr), levels = class_levels)
    if (classifier == "splsda") {
      splsda(X_tr, y_fac, ncomp = K, keepX = keepX)
    } else {
      plsda(X_tr, y_fac, ncomp = K)
    }
  }


  # ---- 7. Helper: predict using a distance metric --------------------------
  .predict_labels <- function(model, X_te, dist = "centroids.dist", K) {
    # cat(sprintf("  [.predict_labels] dim(X_te)=%dx%d  colnames(X_te)[1:3]=%s  |  model colnames[1:3]=%s\n",
    #             nrow(X_te), ncol(X_te),
    #             paste(head(colnames(X_te), 3), collapse = ","),
    #             paste(head(colnames(model$X), 3), collapse = ",")))
    pred_obj  <- predict(model, newdata = X_te)
    class_mat <- pred_obj$class[[dist]]   # matrix: n_test × ncomp
    as.character(class_mat[, K])          # last component = K
  }


  # ---- 8. Inner CV for plsda: select K by balanced accuracy ----------------
  .inner_cv <- function(X_tr, y_tr) {
    max_k   <- .max_k(nrow(X_tr))
    folds_i <- stratified_kfold(as.character(y_tr), n_splits = n_inner_splits, seed = seed)
    # message(sprintf("    Created %d inner folds with stratification.", n_inner_splits))
    rows <- lapply(seq_len(max_k), function(K) {
      scores <- vapply(folds_i, function(fold) {
        os <- .oversample(X_tr[fold$train_idx, , drop = FALSE],
                          y_tr[fold$train_idx])
        # message(sprintf("    [inner_cv] K=%d  oversampled to %d samples",
        #                 K, nrow(os$X)))
        tryCatch({
          m   <- .fit_model(os$X, factor(os$y, levels = class_levels), K)
          prd <- .predict_labels(m, X_tr[fold$test_idx, , drop = FALSE], K = K)
          balanced_accuracy(as.character(y_tr[fold$test_idx]), prd)
        }, error = function(e) {
          # message(sprintf("    [inner_cv] K=%d error: %s", K, conditionMessage(e)))
          NA_real_
        })
      }, numeric(1L))
      cat(sprintf("  K=%d  fold_scores: %s\n", K,
            paste(round(scores, 3), collapse = ", ")))
      data.frame(K = K,
                 mean_balanced_acc = mean(scores, na.rm = TRUE),
                 std_balanced_acc  = sd(scores,   na.rm = TRUE))
    })
    tbl    <- do.call(rbind, rows)
    k_star <- tbl$K[which.max(tbl$mean_balanced_acc)]
    list(k_star = k_star, cv_table = tbl)
  }


  # ---- 9. Inner CV for splsda (via mixOmics::tune.splsda; picks K + keepX) ----
  .tune_splsda <- function(X_tr, y_tr, seed, nrepeat) {
    # max_k      <- .max_k(nrow(X_tr))
    max_k      <- 10L
    p          <- ncol(X_tr)
    # test_keepX <- unique(as.integer(seq(5L, p, length.out = 10L)))
    test_keepX <- as.integer(seq(1L, 20L))
    y_fac <- factor(as.character(y_tr), levels = class_levels)
    set.seed(seed)
    tune_res <- tune.splsda(
      X_tr, y_fac,
      ncomp       = max_k,
      test.keepX  = test_keepX,
      validation  = "Mfold",
      folds       = n_inner_splits,
      nrepeat     = nrepeat,
      measure     = "BER",
      dist        = "centroids.dist",
      progressBar = FALSE,
      seed        = seed,
      BPPARAM     = BiocParallel::SerialParam(RNGseed = seed)
    )
    # mixOmics >= 6.24 returns choice.ncomp as list(ncomp=, stable=)
    raw_ncomp  <- tune_res$choice.ncomp
    best_ncomp <- as.integer(if (is.list(raw_ncomp)) raw_ncomp$ncomp else raw_ncomp)
    best_keepX <- as.integer(tune_res$choice.keepX)[seq_len(best_ncomp)]
    list(k_star = best_ncomp, keepX = best_keepX, tune_res = tune_res)
  }


  # ---- 10. Nested outer CV (performance estimation) -----------------------
  # Stratify data row indices into CV folds:
  outer_folds <- stratified_kfold(as.character(y_cv), n_splits = n_outer_splits, seed = seed)
  message(sprintf("  Created %d outer folds with stratification.", n_outer_splits))
  outer_rows <- lapply(seq_along(outer_folds), function(fold_i) {
    fold    <- outer_folds[[fold_i]]
    X_outer <- X_cv[fold$train_idx, , drop = FALSE]
    y_outer <- y_cv[fold$train_idx]
    X_test  <- X_cv[fold$test_idx,  , drop = FALSE]
    y_test  <- y_cv[fold$test_idx]

    os <- .oversample(X_outer, y_outer)
    X_os <- os$X;  y_os <- factor(os$y, levels = class_levels)
    message(sprintf("  Outer fold %d: oversampled training data to %d samples", fold_i, nrow(X_os)))

    if (classifier == "splsda") {
      tuned   <- .tune_splsda(X_os, y_os, seed, nrepeat_cv)
      k_f     <- tuned$k_star
      keepX_f <- tuned$keepX
    } else {
      inner_res <- .inner_cv(X_outer, y_outer)
      k_f       <- inner_res$k_star
      keepX_f   <- NULL
      os        <- .oversample(X_outer, y_outer)
      X_os <- os$X; y_os <- factor(os$y, levels = class_levels)
    }

    message(sprintf("  Outer fold %d: selected K=%d", fold_i, k_f))
    model_f <- .fit_model(X_os, y_os, k_f, keepX = keepX_f)
    prd_f   <- .predict_labels(model_f, X_test, K = k_f)
    score_f <- balanced_accuracy(as.character(y_test), prd_f)

    cat(sprintf("  outer fold %d: K*=%d  balanced_acc=%.3f\n\n\n", fold_i, k_f, score_f))
    data.frame(outer_fold = fold_i, best_k = k_f, balanced_acc = score_f)
  })

  nested_df   <- do.call(rbind, outer_rows)
  nested_mean <- mean(nested_df$balanced_acc, na.rm = TRUE)
  nested_std  <- sd(nested_df$balanced_acc,   na.rm = TRUE)
  cat(sprintf("[run_plsda_cv] nested CV: %.3f ± %.3f\n", nested_mean, nested_std))



  # ---- 11. Final K / keepX selection on all data --------------------------
  os_all <- .oversample(X_cv, y_cv)
  X_cv   <- os_all$X
  y_cv   <- factor(os_all$y, levels = class_levels)

  if (classifier == "splsda") {
    tuned_all  <- .tune_splsda(X_cv, y_cv, seed, nrepeat_final)
    best_k     <- tuned_all$k_star
    best_keepX <- tuned_all$keepX
    tune_res   <- tuned_all$tune_res
    diag_keepX <- as.integer(tune_res$choice.keepX)   # full max_k vector
    plot_k     <- length(diag_keepX)
  } else {
    inner_all  <- .inner_cv(X_cv, y_cv)
    best_k     <- inner_all$k_star
    best_keepX <- NULL
    diag_keepX <- NULL
    plot_k     <- min(.max_k(nrow(X_cv)), 5L)
  }

  final_model <- .fit_model(X_cv, y_cv, plot_k,
                             keepX = if (classifier == "splsda") diag_keepX else NULL)
  perf_final  <- perf(final_model, validation = "Mfold", folds = n_outer_splits, nrepeat = nrepeat_final,
                     dist = "centroids.dist", progressBar = FALSE, seed = seed)
  cat(sprintf("[run_plsda_cv] final model: K*=%d  plot_k=%d  classifier=%s\n",
              best_k, plot_k, classifier))



  # ---- 12. Custom perf() for os regime: oversample train folds only ------
  # dist_names <- c("max.dist", "centroids.dist", "mahalanobis.dist")
  # n_metrics  <- length(dist_names)
  # nrepeat    <- 10L

  # n_iter         <- n_outer_splits * nrepeat
  # scores_overall <- array(NA_real_, dim = c(n_iter, plot_k, n_metrics))
  # scores_ber     <- array(NA_real_, dim = c(n_iter, plot_k, n_metrics))

  # iter <- 0L
  # for (rep_i in seq_len(nrepeat)) {
  #   folds_rep <- stratified_kfold(as.character(y_cv), n_splits = n_outer_splits,
  #                                  seed = seed + rep_i)
  #   for (fold in folds_rep) {
  #     iter   <- iter + 1L
  #     X_tr_f <- X_cv[fold$train_idx, , drop = FALSE]
  #     y_tr_f <- y_cv[fold$train_idx]
  #     X_te_f <- X_cv[fold$test_idx,  , drop = FALSE]
  #     y_te_f <- as.character(y_cv[fold$test_idx])

  #     os   <- .oversample(X_tr_f, y_tr_f)
  #     X_os <- os$X;  y_os <- factor(os$y, levels = polar_cats)

  #     m <- tryCatch(
  #       .fit_model(X_os, y_os, plot_k,
  #                  keepX = if (classifier == "splsda") diag_keepX else NULL),
  #       error = function(e) {
  #         message(sprintf("    [custom_perf] rep=%d fold error: %s",
  #                         rep_i, conditionMessage(e)))
  #         NULL
  #       }
  #     )
  #     if (is.null(m)) next

  #     pred_obj <- predict(m, newdata = X_te_f)
  #     for (d in seq_len(n_metrics)) {
  #       class_mat <- pred_obj$class[[dist_names[d]]]   # n_te × plot_k
  #       for (k in seq_len(plot_k)) {
  #         preds <- as.character(class_mat[, k])
  #         scores_overall[iter, k, d] <- mean(preds != y_te_f)
  #         scores_ber[iter, k, d]     <- 1 - balanced_accuracy(y_te_f, preds)
  #       }
  #     }
  #   }
  # }
  # message(sprintf("[custom_perf] %d splits × %d repeats = %d iterations completed",
  #                 n_outer_splits, nrepeat, iter))

  # rn <- paste0("comp", seq_len(plot_k))
  # err_overall <- matrix(NA_real_, nrow = plot_k, ncol = n_metrics, dimnames = list(rn, dist_names))
  # err_ber     <- matrix(NA_real_, nrow = plot_k, ncol = n_metrics, dimnames = list(rn, dist_names))
  # sd_overall  <- matrix(NA_real_, nrow = plot_k, ncol = n_metrics, dimnames = list(rn, dist_names))
  # sd_ber      <- matrix(NA_real_, nrow = plot_k, ncol = n_metrics, dimnames = list(rn, dist_names))
  # for (k in seq_len(plot_k)) {
  #   for (d in seq_len(n_metrics)) {
  #     err_overall[k, d] <- mean(scores_overall[, k, d], na.rm = TRUE)
  #     sd_overall[k, d]  <- sd(scores_overall[, k, d],   na.rm = TRUE)
  #     err_ber[k, d]     <- mean(scores_ber[, k, d],     na.rm = TRUE)
  #     sd_ber[k, d]      <- sd(scores_ber[, k, d],       na.rm = TRUE)
  #   }
  # }

  # # Best distance selected by BER at best_k
  # row_k     <- err_ber[best_k, ]
  # best_col  <- which.min(row_k)
  # best_dist <- dist_names[best_col]
  # cat(sprintf("  custom_perf: best distance=%s  BER=%.3f\n",
  #             best_dist, row_k[best_col]))



  # ---- 13. Diagnostic errorbar plot (ggplot2) -----------------------------
  # comps <- seq_len(plot_k)

  # plot_rows <- do.call(rbind, lapply(seq_len(n_metrics), function(j) {
  #   rbind(
  #     data.frame(comp = comps, metric_type = "overall",
  #                dist = dist_names[j],
  #                error = err_overall[, j], sd = sd_overall[, j]),
  #     data.frame(comp = comps, metric_type = "BER",
  #                dist = dist_names[j],
  #                error = err_ber[, j], sd = sd_ber[, j])
  #   )
  # }))
  # plot_rows$line_type <- ifelse(plot_rows$metric_type == "overall", "solid", "dashed")

  # p <- ggplot(plot_rows, aes(x = comp, y = error,
  #                             colour = dist, linetype = metric_type,
  #                             shape = metric_type)) +
  #   geom_vline(xintercept = best_k, linetype = "dotted", colour = "grey40") +
  #   geom_line() +
  #   geom_point() +
  #   geom_errorbar(aes(ymin = error - sd, ymax = error + sd), width = 0.15) +
  #   scale_x_continuous(breaks = seq_len(plot_k)) +
  #   scale_linetype_manual(values = c(overall = "solid", BER = "dashed")) +
  #   scale_shape_manual(values = c(overall = 16L, BER = 15L)) +
  #   labs(
  #     title    = sprintf("mixOmics perf() — %s", classifier),
  #     x        = "Number of components",
  #     y        = "Error rate",
  #     colour   = "Distance",
  #     linetype = "Metric",
  #     shape    = "Metric"
  #   ) +
  #   theme_minimal(base_size = 11) +
  #   theme(legend.position = "right")

  # print(p)

  # perf_data <- list(
  #   error_overall = err_overall,
  #   error_ber     = err_ber,
  #   sd_overall    = sd_overall,
  #   sd_ber        = sd_ber,
  #   dist_names    = dist_names,
  #   best_dist     = best_dist
  # )


  # ---- 14. Variable importance (splsda only) --------------------------------
  # var_importance <- NULL
  # if (classifier == "splsda") {
  #   loadings_X <- final_model$loadings$X   # (emb_dim × ncomp)
  #   var_importance <- lapply(seq_len(best_k), function(c) {
  #     which(loadings_X[, c] != 0) - 1L   # 0-based indices to match Python
  #   })
  #   names(var_importance) <- paste0("comp", seq_len(best_k))
  # }



  # ---- 15. Return -----------------------------------------------------------
  predict_data <- predict(final_model, newdata = X_cv)

  list(
    model          = final_model,
    perf_final     = perf_final,
    tune_res       = if (classifier == "splsda") tune_res else NULL,
    predict_data   = predict_data,
    eval_tbl       = eval_tbl,
    # best_k         = best_k,
    # best_dist      = best_dist,
    # best_keepX     = best_keepX,
    # perf_outer_cv  = perf_data,
    nested_cv      = nested_df,
    # nested_mean    = nested_mean,
    # nested_std     = nested_std,
    label_map      = label_map
    # var_importance = var_importance,

    )
}
