# Shared helpers for eposcoring R analysis scripts.
# Source this file at the top of fit_full_space_cv.R.


# ---------------------------------------------------------------------------
# stratified_kfold
#   Mirrors sklearn.model_selection.StratifiedKFold(shuffle=True, random_state=seed).
#   Returns a list of n_splits lists, each with $train_idx and $test_idx (1-based).
# ---------------------------------------------------------------------------
stratified_kfold <- function(y, n_splits, seed = 42L) {
  set.seed(seed)
  y     <- as.character(y)
  n     <- length(y)
  classes <- sort(unique(y))

  # Assign each sample to a fold, stratified per class
  fold_assignments <- integer(n)
  for (cls in classes) {
    idx   <- which(y == cls)
    idx   <- sample(idx)  # shuffle within class
    folds <- ((seq_along(idx) - 1L) %% n_splits) + 1L
    fold_assignments[idx] <- folds
  }

  lapply(seq_len(n_splits), function(f) {
    list(
      train_idx = which(fold_assignments != f),
      test_idx  = which(fold_assignments == f)
    )
  })
}


# ---------------------------------------------------------------------------
# balanced_accuracy
#   Mean per-class recall, matching sklearn.metrics.balanced_accuracy_score.
# ---------------------------------------------------------------------------
balanced_accuracy <- function(y_true, y_pred) {
  classes <- unique(y_true)
  recalls <- vapply(classes, function(cls) {
    tp  <- sum(y_true == cls & y_pred == cls)
    tot <- sum(y_true == cls)
    if (tot == 0L) return(NA_real_)
    tp / tot
  }, numeric(1L))
  mean(recalls, na.rm = TRUE)
}


# ---------------------------------------------------------------------------
# make_label_map
#   Returns a named integer vector: polar_cats[1] -> 0L, polar_cats[2] -> 1L.
#   Matches the Python label_map convention used in dimension_validation.py.
# ---------------------------------------------------------------------------
make_label_map <- function(polar_cats) {
  stopifnot(length(polar_cats) == 2L)
  lmap <- c(0L, 1L)
  names(lmap) <- polar_cats
  lmap
}


# ---------------------------------------------------------------------------
# oversample_minority
#   Duplication-based oversampling targeting class_ratio (minority:majority).
#   class_ratio = NULL → no-op.
#   Returns list(X, y).
# ---------------------------------------------------------------------------
oversample_minority <- function(X, y, class_ratio, seed = 0L) {
  if (is.null(class_ratio)) return(list(X = X, y = y))
  stopifnot(length(class_ratio) == 2L, class_ratio[2L] > 0L)

  tbl     <- table(y)
  classes <- names(tbl)
  counts  <- as.integer(tbl)
  min_idx <- which.min(counts)
  maj_idx <- 3L - min_idx   # the other class (only 2 classes assumed)

  maj_count <- counts[maj_idx]
  n_target  <- round(maj_count * class_ratio[1L] / class_ratio[2L])
  n_have    <- counts[min_idx]

  if (n_target <= n_have) return(list(X = X, y = y))

  set.seed(seed)
  min_class <- classes[min_idx]
  mask      <- y == min_class
  extra_idx <- sample(which(mask), size = n_target - n_have, replace = TRUE)

  list(
    X = rbind(X, X[extra_idx, , drop = FALSE]),
    y = c(y, y[extra_idx])
  )
}
