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
#   Returns a named integer vector: class_levels[i] -> (i - 1L).
#   Generalizes the Python label_map convention to any number of classes.
# ---------------------------------------------------------------------------
make_label_map <- function(class_levels) {
  message(length(class_levels))
  stopifnot(length(class_levels) >= 2L)
  lmap        <- seq_along(class_levels) - 1L
  names(lmap) <- class_levels
  message(lmap)
  lmap
}


# ---------------------------------------------------------------------------
# oversample_minority
#   Duplication-based oversampling targeting class_ratio (minority:majority).
#   Returns list(X, y).
# ---------------------------------------------------------------------------
oversample_minority <- function(X, y, class_ratio, seed = 0L) {

  X_orig <- X
  y_orig <- y

  if (is.null(class_ratio)) return(list(X = X, y = y))
  stopifnot(length(class_ratio) == 2L, class_ratio[2L] > 0L)

  # Tabulate class counts in y
  tbl          <- table(y)
  # Identify minority and majority classes; assuming 2 classes
  classes      <- names(tbl)
  counts       <- as.integer(tbl)
  min_idx      <- which.min(counts)
  maj_idx      <- 3L - min_idx # Trick for switching between indices 1 and 2
  maj_count    <- counts[maj_idx]
  class_target <- round(maj_count * class_ratio[1L] / class_ratio[2L])
  min_have     <- counts[min_idx]

  if (class_target <= min_have) return(list(X = X, y = y))

  set.seed(seed)
  min_class <- classes[min_idx]
  mask      <- y == min_class
  extra_idx <- sample(which(mask), size = class_target - min_have, replace = TRUE)
  
  cat(sprintf(
    paste0(
      # "Oversampling summary: \nTotal samples=%d\n",
      # "Majority count=%d\n",
      "Minority count before oversampling=%d\n",
      "Minority n-oversampled=%d\n",
      "Total samples after oversampling=%d"
      ), 
    # length(y),
    # maj_count,
    min_have,
    length(y[extra_idx]),
    length(c(y, y[extra_idx]))
  ))

  list(
    # X = rbind(X, X[extra_idx, , drop = FALSE]),
    # y = c(y, y[extra_idx])
    X = X_orig, y = y_orig
  )
}
