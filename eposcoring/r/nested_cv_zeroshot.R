# Nested CV evaluator for zero-shot classification outputs (Roberta-MNLI,
# BART-MNLI, GLiClass, ...). Mirrors the repeated stratified nested CV
# scheme used in fit_full_space_cv.R, but the "hyperparameter" being tuned
# in the inner loop is the choice of candidate-label set: every set has
# already been scored against all cv_data once in Python, so the CV here is
# pure index lookup against a precomputed predictions matrix.
#
# Dependencies
# ------------
#   library(jsonlite)               # read label_maps JSON
#   source("eposcoring/r/utils.R")  # stratified_kfold, balanced_accuracy, make_label_map


library(here)
library(jsonlite)
source(here::here("eposcoring", "r", "utils.R"))


# ---------------------------------------------------------------------------
# load_label_maps_json
#   Read the JSON sidecar written by the Python export step. Returns the
#   $label_maps element coerced to a named list of named character vectors
#   (one element per candidate_set, names = raw labels, values = true_cat
#   strings). $_meta is silently dropped.
# ---------------------------------------------------------------------------
load_label_maps_json <- function(path) {
  payload <- jsonlite::read_json(path, simplifyVector = FALSE)
  if (!"label_maps" %in% names(payload))
    stop(sprintf("'%s' has no top-level 'label_maps' key.", path))
  lapply(payload$label_maps, function(m) {
    v <- unlist(m, use.names = TRUE)
    if (is.null(names(v)) || any(names(v) == ""))
      stop(sprintf("malformed label_maps entry in '%s'.", path))
    v
  })
}


# ---------------------------------------------------------------------------
# run_zeroshot_nested_cv
# ---------------------------------------------------------------------------
#
# Args
# ----
#   preds_csv_path : path to a long-format CSV with columns
#                    (id, true_cat, candidate_set, y_pred). Every
#                    (id, candidate_set) pair must appear exactly once.
#   label_maps     : either (a) a length-1 character giving a path to the JSON
#                    sidecar written by the Python export step (preferred), or
#                    (b) a named list of named character vectors keyed by
#                    candidate_set, each mapping raw label -> true_cat. In both
#                    cases names(label_maps) must equal the set of
#                    candidate_set values in the CSV.
#   class_levels   : character vector of true categories, e.g.
#                    c("substance", "tone"). Defines factor levels for y_true.
#   id_col         : name of the id column in the CSV (default "id").
#   n_outer_splits : outer CV folds per repeat.
#   n_inner_splits : inner CV folds within each outer-train partition.
#   nrepeat_cv     : number of outer-CV repeats.
#   seed           : single global seed governing every partition.
#
# Returns
# -------
#   list(nested_cv, nested_mean, nested_std, full_data_scores,
#        best_set_full, label_map)
run_zeroshot_nested_cv <- function(
  preds_csv_path,
  label_maps,
  class_levels,
  id_col         = "id",
  n_outer_splits = 5L,
  n_inner_splits = 3L,
  nrepeat_cv     = 10L,
  seed           = 20L
) {

  # ---- 0. Sanity checks on arguments --------------------------------------
  if (length(class_levels) < 2L)
    stop("class_levels must have at least 2 elements.")
  if (is.character(label_maps) && length(label_maps) == 1L) {
    label_maps <- load_label_maps_json(label_maps)
  }
  if (!is.list(label_maps))
    stop("label_maps must be a list or a path to a JSON sidecar.")
  if (is.null(names(label_maps)) || any(names(label_maps) == ""))
    stop("label_maps must be a named list (names = candidate_set ids).")
  for (set_name in names(label_maps)) {
    lm <- label_maps[[set_name]]
    if (is.null(names(lm)) || any(names(lm) == ""))
      stop(sprintf("label_maps[['%s']] must be a *named* character vector.",
                   set_name))
    unknown_targets <- setdiff(unique(unname(lm)), class_levels)
    if (length(unknown_targets) > 0L)
      stop(sprintf(
        "label_maps[['%s']] maps to categories not in class_levels: %s",
        set_name, paste(unknown_targets, collapse = ", ")))
  }


  # ---- 1. Load predictions CSV --------------------------------------------
  preds <- read.csv(preds_csv_path, stringsAsFactors = FALSE)
  required <- c(id_col, "true_cat", "candidate_set", "y_pred")
  missing  <- setdiff(required, names(preds))
  if (length(missing) > 0L)
    stop(sprintf("preds CSV missing columns: %s",
                 paste(missing, collapse = ", ")))

  # candidate_set set must match names(label_maps) exactly
  csv_sets <- sort(unique(preds$candidate_set))
  map_sets <- sort(names(label_maps))
  if (!identical(csv_sets, map_sets))
    stop(sprintf(
      "candidate_set values in CSV do not match names(label_maps).\n  CSV:   %s\n  maps:  %s",
      paste(csv_sets, collapse = ", "),
      paste(map_sets, collapse = ", ")))

  # true_cat must be a subset of class_levels
  unknown_true <- setdiff(unique(preds$true_cat), class_levels)
  if (length(unknown_true) > 0L)
    stop(sprintf("true_cat has labels not in class_levels: %s",
                 paste(unknown_true, collapse = ", ")))


  # ---- 2. Pivot to wide pred_mat and build y_true -------------------------
  # Anchor row order on the first set's appearance order; require every set to
  # cover the same id collection and the same true_cat per id.
  set_names <- names(label_maps)
  anchor    <- preds[preds$candidate_set == set_names[1L], , drop = FALSE]
  anchor_id <- anchor[[id_col]]
  if (anyDuplicated(anchor_id))
    stop(sprintf("candidate_set '%s' has duplicate ids in CSV.", set_names[1L]))
  n_rows <- nrow(anchor)

  pred_mat <- matrix(NA_character_, nrow = n_rows, ncol = length(set_names),
                     dimnames = list(NULL, set_names))

  for (set_name in set_names) {
    sub <- preds[preds$candidate_set == set_name, , drop = FALSE]
    if (nrow(sub) != n_rows)
      stop(sprintf("candidate_set '%s' has %d rows; expected %d (matching '%s').",
                   set_name, nrow(sub), n_rows, set_names[1L]))
    if (anyDuplicated(sub[[id_col]]))
      stop(sprintf("candidate_set '%s' has duplicate ids in CSV.", set_name))

    ord <- match(anchor_id, sub[[id_col]])
    if (anyNA(ord))
      stop(sprintf("candidate_set '%s' missing ids present in '%s'.",
                   set_name, set_names[1L]))
    sub <- sub[ord, , drop = FALSE]

    if (!identical(as.character(sub$true_cat), as.character(anchor$true_cat)))
      stop(sprintf("candidate_set '%s' has true_cat values disagreeing with '%s'.",
                   set_name, set_names[1L]))

    lm <- label_maps[[set_name]]
    unmapped <- setdiff(unique(sub$y_pred), names(lm))
    if (length(unmapped) > 0L)
      stop(sprintf(
        "candidate_set '%s' has y_pred values not in label_maps[['%s']]: %s",
        set_name, set_name, paste(unmapped, collapse = ", ")))
    pred_mat[, set_name] <- unname(lm[sub$y_pred])
  }

  y_true <- factor(anchor$true_cat, levels = class_levels)

  cat(sprintf(
    "[run_zeroshot_nested_cv] loaded  %d rows × %d candidate sets  |  classes: %s\n",
    n_rows, length(set_names), paste(class_levels, collapse = ", ")))


  # ---- 3. Helper: balanced accuracy for one set on a row subset ----------
  .score_set <- function(rows, set_name) {
    balanced_accuracy(as.character(y_true[rows]), pred_mat[rows, set_name])
  }


  # ---- 4. Nested CV (mirrors fit_full_space_cv.R §10) --------------------
  set.seed(seed)

  repeat_rows <- lapply(seq_len(nrepeat_cv), function(rep_i) {
    outer_folds <- stratified_kfold(as.character(y_true),
                                    n_splits = n_outer_splits,
                                    seed = NULL)
    message(sprintf("  [repeat %d/%d] created %d outer folds",
                    rep_i, nrepeat_cv, n_outer_splits))

    outer_rows <- lapply(seq_along(outer_folds), function(fold_i) {
      fold       <- outer_folds[[fold_i]]
      train_idx  <- fold$train_idx
      test_idx   <- fold$test_idx

      inner_folds <- stratified_kfold(as.character(y_true[train_idx]),
                                      n_splits = n_inner_splits,
                                      seed = NULL)

      inner_means <- vapply(set_names, function(set_name) {
        scores <- vapply(inner_folds, function(ifold) {
          # ifold indices are *into train_idx*; translate to global rows
          .score_set(train_idx[ifold$test_idx], set_name)
        }, numeric(1L))
        mean(scores, na.rm = TRUE)
      }, numeric(1L))

      winner   <- set_names[which.max(inner_means)]  # ties: first occurrence
      y_pred_o <- pred_mat[test_idx, winner]
      score_o  <- balanced_accuracy(as.character(y_true[test_idx]), y_pred_o)

      cat(sprintf("  rep %d  outer fold %d: best_set='%s'  balanced_acc=%.3f\n",
                  rep_i, fold_i, winner, score_o))

      tibble::tibble(
        repeat_i     = rep_i,
        outer_fold   = fold_i,
        best_set     = winner,
        balanced_acc = score_o,
        y_test       = I(list(as.character(y_true[test_idx]))),
        y_pred       = I(list(y_pred_o))
      )
    })
    do.call(rbind, outer_rows)
  })

  nested_df   <- do.call(rbind, repeat_rows)
  nested_mean <- mean(nested_df$balanced_acc, na.rm = TRUE)
  nested_std  <- sd(nested_df$balanced_acc,   na.rm = TRUE)
  cat(sprintf(
    "[run_zeroshot_nested_cv] nested CV (%d repeats × %d folds): %.3f ± %.3f\n",
    nrepeat_cv, n_outer_splits, nested_mean, nested_std))


  # ---- 5. Full-data selection (final-fit equivalent) ----------------------
  full_scores <- vapply(set_names, function(set_name) {
    .score_set(seq_len(n_rows), set_name)
  }, numeric(1L))
  full_scores_tbl <- tibble::tibble(
    candidate_set    = set_names,
    full_balanced_acc = unname(full_scores)
  )
  best_set_full <- set_names[which.max(full_scores)]
  cat(sprintf("[run_zeroshot_nested_cv] full-data winner: '%s' (balanced_acc=%.3f)\n",
              best_set_full, max(full_scores)))


  # ---- 6. Return ----------------------------------------------------------
  list(
    nested_cv        = nested_df,
    nested_mean      = nested_mean,
    nested_std       = nested_std,
    full_data_scores = full_scores_tbl,
    best_set_full    = best_set_full,
    label_map        = make_label_map(class_levels)
  )
}
