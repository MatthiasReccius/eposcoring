library(here)
library(mixOmics)
library(ggplot2)
library(ggnewscale)
library(dplyr)
library(tidyr)
library(xtable)



data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring")

source(here("eposcoring/r/fit_full_space_cv.R"))
source(here("eposcoring/r/utils.R"))

splsda <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260531_dim_modernbert_l_splsda_pure_cats_centroid.rds"
    )
  )


splsda_maxdist <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260531_dim_modernbert_l_splsda_pure_cats_max.rds"
  )
)


splsda_residual_tone <- readRDS(
  file = here(
    "eposcoring/data/model_fits/260531_dim_modernbert_l_splsda_residual_tone_centroid.rds"
  )
)


perf     <- splsda$perf_final
perf_max <- splsda_maxdist$perf_final


###
###
###
###
# Plots----
## Plot error rates ----

dist_to_use <- "centroids.dist"

plot_error_rates <- function(model, dist_measure, size_adjust = 0){
  # Extract means and sds:
  overall_mean <- model$perf_final$error.rate$overall[, dist_measure]
  ber_mean     <- model$perf_final$error.rate$BER[,     dist_measure]
  
  overall_sd <- apply(model$perf_final$error.rate.all$overall[[dist_measure]], 1, sd)
  ber_sd     <- apply(model$perf_final$error.rate.all$BER[[dist_measure]], 1, sd)
  
  ncomp <- length(overall_mean)
  
  # Store in df:
  df <- data.frame(
    comp    = rep(1:ncomp, 2),
    measure = rep(c("overall", "BER"), each = ncomp),
    mean    = c(overall_mean, ber_mean),
    sd      = c(overall_sd,   ber_sd)
  )
  
  # plot:
  ggplot(df, aes(x = comp, y = mean, 
                 ymin = mean - sd, ymax = mean + sd,
                 color = measure, linetype = measure, 
                 shape = measure, fill = measure)) +
    geom_line(linewidth = 0.7) +
    geom_point(size = 6) +
    geom_errorbar(width = 0.8) +
    scale_x_continuous(breaks = 1:ncomp) +
    scale_y_continuous(limits = c(0.05, 0.25)) + 
    scale_color_manual(
      values = c("overall" = "steelblue4", "BER" = "steelblue4"),
      name = NULL
    ) +
    scale_fill_manual(
      values = c("overall" = "steelblue4", "BER" = "steelblue1"),
      name = NULL
    ) +
    scale_linetype_manual(
      values = c("overall" = "solid", "BER" = "dotted"),
      name = NULL
    ) +
    scale_shape_manual(
      values = c("overall" = 16, "BER" = 21),
      name = NULL
    ) +
    labs(
      x     = "k",
      y     = paste0("Classification Error Rate\n(", dist_measure, ")"),
      color = NULL, linetype = NULL
    ) +
    theme_classic(base_size = 20 + size_adjust) +  # <-- larger axis text globally
    theme(
      axis.text  = element_text(size = 21 + size_adjust),
      # axis.title = element_text(size = 17),
      axis.title.x = element_text(size = 23 + size_adjust, margin = margin(t = 12)),
      axis.title.y = element_text(size = 23 + size_adjust, margin = margin(r = 12)),
      legend.text = element_text(size = 21 + size_adjust),
      legend.position = "top",
      legend.margin = margin(b = -15)
    ) +
    guides(
      color    = guide_legend(keywidth = unit(2.5, "cm")),
      linetype = guide_legend(keywidth = unit(2.5, "cm"))
    )
}


plot_error_rates(model = splsda_maxdist, dist_measure = "max.dist", 5)
ggsave(here("eposcoring", "data", "plots", "Error_rates_max.dist.pdf"), 
       plot = last_plot(), width = 10, height = 8, units = "in")

plot_error_rates(model = splsda, dist_measure = "centroids.dist", 5)
ggsave(here("eposcoring", "data", "plots", "Error_rates_centroids.dist.pdf"), 
       plot = last_plot(), width = 10, height = 8, units = "in")


## Plot k-tuning----


plot_k_tuning <- function(model, size_adjust = 0){
  tune <- model$tune_res
  
  # --- 1. Extract data ---
  # error.rate:    matrix [ncomp × nkeepX], rownames = "comp1", "comp2", ...
  # error.rate.sd: same dimensions
  
  keepX_vals <- as.numeric(rownames(tune$error.rate))  # the tested keepX values
  ncomp      <- ncol(tune$error.rate)
  
  df_tune_sd <- tune$error.rate.sd %>% 
    as_tibble() %>% 
    rowid_to_column(var = "keepX") %>% 
    pivot_longer(
      cols = starts_with("comp"), 
      names_to = "comp", 
      values_to = "sd",
      names_prefix = "comp") %>%
    mutate(
      comp   = factor(comp, levels = as.character(1:ncomp)),
      keepX  = as.integer(keepX)
    )
  
  
  df_tune <- tune$error.rate %>%
    as_tibble() %>% 
    rowid_to_column(var = "keepX") %>% 
    pivot_longer(
      cols = starts_with("comp"), 
      names_to = "comp", 
      values_to = "mean",
      names_prefix = "comp"
      ) %>%
    mutate(
      comp   = factor(comp, levels = as.character(1:ncomp)),
      keepX  = as.integer(keepX)
    ) %>%
    left_join(df_tune_sd, by = join_by(keepX, comp)) %>%
    filter(comp %in% c(1,2,10)) %>%
    filter(keepX %in% c(1,2,3,4,5,6,8,10,15,20,30,40))
  
  
  # Mark the optimal keepX per component (for the large diamond points)
  optimal <- enframe(tune$choice.keepX, name = "comp", value = "keepX") |>
    mutate(
      comp  = as.factor(as.integer(sub("comp", "", comp))),
      keepX = as.integer(keepX)
    ) |>
    left_join(df_tune, by = c("comp", "keepX")) %>%
    filter(comp %in% c(1,2,10)) %>%
    filter(keepX %in% c(1,2,3,4,5,6,8,10,15,20,30,40))
  
  ncomp_plot <- length(unique(df_tune$comp))
  
  # --- 2. Plot ---
  ggplot(df_tune, aes(x = keepX, y = mean, 
                      ymin = mean - sd, ymax = mean + sd,
                        color = comp, group = comp)) +
    geom_line(linewidth = 0.6) +
    geom_point(size = 6 + (size_adjust / 2), shape = 19) +
    geom_errorbar(width = 0.07, linetype = "solid", linewidth = 0.5) +
    # Optimal points as large diamonds
    # geom_point(data = optimal, 
    #            aes(x = keepX, y = mean, color = comp),
    #            size = 5, shape = 18, 
    #            show.legend = FALSE,
    #            inherit.aes = FALSE) + 
    scale_x_log10(breaks = df_tune$keepX, labels = df_tune$keepX) +
    # scale_color_manual(
    #   values = colorRampPalette(c("black", "cyan3"))(ncomp_plot),
    #   name = "k"
    # ) +
    scale_color_manual(
      values = c(
        "1"  = "seagreen4",
        "2"  = "grey65",
        "10"  = "black"
      ),
      name = expression(k)
    ) +
    labs(
      x = "Number of selected features",
      y = "BER"
    ) +
    theme_bw(base_size = 28 + size_adjust) +
    theme(
      panel.grid.major = element_line(colour = "grey95", linewidth = 0.1),
      panel.grid.minor = element_blank(),
      axis.title.x = element_text(margin = margin(t = 12)),
      axis.title.y = element_text(margin = margin(r = 12)),
      legend.position   = c(0.85, 0.75),        # x, y in [0,1] relative to plot panel
      legend.background = element_rect(fill  = "white", colour = "grey50", linewidth = 0.3),
      legend.key.height = unit(0.8, "cm")
    ) +
    guides(
      color    = guide_legend(keywidth = unit(1.5, "cm")),
      linetype = guide_legend(keywidth = unit(1.5, "cm"))
    )
}

plot_k_tuning(splsda, size_adjust = -4)

ggsave(here("eposcoring", "data", "plots", "Xstar_per_comp.pdf"), 
       plot = last_plot(), width = 12, height = 6.5, units = "in")




## Plot score space classification----

plot_score_space <- function(fit){
  model       <- fit$model
  predictions <- fit$predict_data
  eval_tbl    <- fit$eval_tbl 
  
  dist = "centroids.dist"
  
  predict_bg <- background.predict(model, comp.predicted = 2,
                                    dist = dist)
  
  base <- plotIndiv(model, comp = 1:2,
                    style      = "ggplot2",
                    group      = model$Y,
                    ind.names  = FALSE,
                    background = predict_bg,
                    legend     = FALSE,
                    plot       = FALSE,
                    alpha      = 0)
  
  # Remove training-data point/text layers; keep only the background fill
  # keep <- vapply(base$graph$layers, function(l) {
  #   !inherits(l$geom, c("GeomPoint", "GeomText"))
  # }, logical(1L))
  # base$graph$layers <- base$graph$layers[keep]
  
  # Eval set scores + true labels
  scores <- as.data.frame(predictions$variates[, 1:2])
  colnames(scores) <- c("x", "y")
  scores$true_label <- eval_tbl$true_cat
  
  bg_data <- base$graph$layers[[1]]$data
  
  # bg_data$col[bg_data$col == "#F68B331A"] <- "orange"
  bg_data$col[bg_data$col == "#388ECC1A"] <- "#bedaed80"
  base$graph$layers[[1]]$data <- bg_data
  
  base$graph +
    scale_fill_identity() +             # <-- handles the background's ~col mapping
    new_scale_fill() +                  # <-- start a fresh fill scale below this
    geom_point(data = scores,
               aes(x = x, y = y, colour = true_label,
                   fill = true_label, shape = true_label),
               size = 4) +
    scale_shape_manual(values = c("Tone" = 21, "Substance" = 21), name = NULL) +
    scale_fill_manual(values  = c("Tone" = "yellow2", "Substance" = "steelblue2"), name = NULL) +
    scale_color_manual(values = c("Tone" = "orange4", "Substance" = "steelblue4"), name = NULL) +
    labs(title = NULL, x = expression(t[1]), y = expression(t[2])) +
    theme_classic(base_size = 23) +
    theme(
      panel.border     = element_rect(colour = "black", fill = NA, linewidth = 0.5),
      panel.grid.major = element_line(colour = "grey85", linewidth = 0.3),
      strip.text       = element_blank(),
      strip.background = element_blank(),
      axis.title.x     = element_text(size = 22, margin = margin(t = 14)),
      axis.title.y     = element_text(size = 22, margin = margin(r = 14)),
      legend.position  = "top",
      legend.margin    = margin(b = -10),
      legend.text      = element_text(size = 20),
    )
}

score_space_splsda <- plot_score_space(fit = splsda)

score_space_restone <- plot_score_space(fit = splsda_residual_tone)

score_space_restone

ggsave(here("eposcoring", "data", "plots", "Predictions_t1_t2.pdf"), 
            plot = score_space_splsda, width = 10, height = 8, units = "in")


## Plot correlation loadings----

## --- Recommended: correlation loadings on t_1 (replicates plotVar's quantity) ---
## plotVar plots cor(X, variates$X). For K = 1 there is only t_1, so each
## variable has a single coordinate in [-1, 1].


plot_corr_loadings <- function(model, inclusion_thresh = 0.1, size_adjust = 0){
  X  <- model$model$X                       # n x p predictor block (already centred/scaled by mixOmics)
  t1 <- model$model$variates$X[, 1]         # the first X-variate (scores on comp 1)
  
  cor.t1 <- cor(X, t1, use = "pairwise")[, 1]   # named numeric vector, one value per variable
  
  df <- data.frame(
    var = names(cor.t1),
    cor = as.numeric(cor.t1)
  ) %>%
    filter(abs(cor) > inclusion_thresh)
  df <- df[order(df$cor), ]                  # sort for readability
  df$var <- factor(df$var, levels = df$var)  # lock the sorted order
  
  ## prefix + sign-encoded colours
  group_col <- ifelse(grepl("^Ton", df$var), "orange1", "steelblue4")  # Ton = orange, Sub = blue
  df$border <- group_col
  df$fill   <- group_col
  
  cutoff <- 0
  
  p <- ggplot(df, aes(y = cor, x = var)) +
    geom_segment(aes(y = 0, yend = cor, xend = var, colour = border), linewidth = 0.8) +
    geom_point(aes(colour = border, fill = fill),
               shape = 21, size = 4 + (size_adjust / 2), stroke = 0.9) +
    geom_hline(yintercept = 0, linewidth = 0.4) +
    geom_hline(yintercept = c(-cutoff, cutoff), linetype = "dashed",
               colour = "grey50", linewidth = 0.3) +
    scale_y_continuous(limits = c(-0.85, 0.85), breaks = seq(-1, 1, 0.25)) +
    scale_colour_identity() +
    scale_fill_identity() +
    labs(y = expression("Correlation with " * t[1]), x = NULL,
         title = NULL) +
    theme_minimal(base_size = 16 + size_adjust) +
    theme(
      panel.border       = element_rect(colour = "black", fill = NA, linewidth = 0.3),
      aspect.ratio       = 0.35,                              # wide instead of tall
      axis.text.x        = element_text(angle = 50, hjust = 1, size = 11 + size_adjust),
      panel.grid         = element_line(colour = "grey85", linewidth = 0.3),
      panel.grid.minor.y = element_blank(),
    )
  p
}

correlation_loadings <- plot_corr_loadings(
  splsda, size_adjust = 3, inclusion_thresh = 0.25)

ggsave(here("eposcoring", "data", "plots", "Correlation_loadings.pdf"), 
       plot = last_plot(), width = 14, height = 6, units = "in")



## Stability of features----

stable <- splsda$perf_final$features$stable$comp1
df_stable <- data.frame(
  feature   = names(stable),
  stability = as.numeric(stable)
) %>%
  arrange(stability)  # sort ascending so highest is at top after coord_flip

df_stable$feature <- factor(df_stable$feature, levels = df_stable$feature)

# Color by prefix (Ton. vs Sub.)
df_stable$group <- ifelse(grepl("^Ton", df_stable$feature), "Tone", "Substance")

ggplot(df_stable, aes(x = feature, y = stability, fill = group, color = group)) +
  geom_col(width = 0.55) +
  # geom_hline(yintercept = 0, linetype = "dashed", linewidth = 0.4) +
  scale_fill_manual(values  = c("Tone" = "orange1", "Substance" = "steelblue4"), name = NULL) +
  scale_color_manual(values = c("Tone" = "orange1", "Substance" = "steelblue4"), name = NULL) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_x_discrete(expand = expansion(add = -5)) +
  coord_flip() +
  labs(
    x = NULL,
    y = "Stability frequency"
  ) +
  theme_classic(base_size = 13) +
  theme(
    axis.text.y        = element_text(size = 10),
    axis.title.x       = element_blank(),
    legend.position    = "top",
    panel.grid.major.x = element_line(colour = "grey45", linewidth = 0.3),
    panel.grid.minor   = element_blank(),
    aspect.ratio       = 2,
  )

ggsave(here("eposcoring", "data", "plots", "Weight_stability.pdf"), 
       plot = last_plot(), width = 6, units = "in")


###
###
###
###
# Tables----

## Also display when comparing models: ----
# Proportion of variance in X explained by k_1:
splsda$model$prop_expl_var

## Table weights----

weights_table <- function(model, comp = 1){

  # --- 1. Recover which class sits at which end of the loading spectrum ---
  y_weight <- model$loadings$Y[, comp]
  print(y_weight)
  # The class with the pos Y loading is associated with poa X loadings and vice versa
  
  pos_class <- names(which.max(y_weight))
  neg_class <- names(which.min(y_weight))
  
  cat("Positive loadings  ->", pos_class, "\n")
  cat("Negative loadings  ->", neg_class, "\n")
  
  # --- 2. Build the table of final-model weights ---
  x_weight <- model$loadings$X[, comp]
  x_weight <- x_load[x_load != 0]           # only keep non-zero features
  
  df <- data.frame(
    Feature  = names(x_weight),
    Weight   = as.numeric(x_weight),
    Class    = ifelse(x_weight > 0, pos_class, neg_class),
    row.names = NULL
  )
  df <- df[order(df$Weight), ]
  
  # --- 3. Emit LaTeX ---
  tab <- xtable(
    df,
    caption = paste0("Final-model loading weights for component ", comp,
                     ". Positive weights are associated with class \\textit{",
                     pos_class, "}, negative weights with class \\textit{",
                     neg_class, "}."),
    label   = "tab:loadings_comp1",
    digits  = c(0, 0, 4, 0)              # row, Feature, Weight, Class
  )
}


tab <- weights_table(splsda$model)

print(
  tab,
  include.rownames = FALSE,
  caption.placement = "top",
  booktabs = TRUE,
  file = here("eposcoring", "data", "tables", "loadings_comp1.tex")
)




# First extract the name of selected var:
select.name <- selectVar(splsda$model, comp = 1)$name

# Then extract the stability values from perf:
stability <- splsda$perf_final$features$stable$comp1[select.name]

# Just the head of the stability of the selected var:
cbind(selectVar(splsda$model, comp = 1)$value, stability)

splsda$perf_final$features$stable$comp1


stable.comp1 <- splsda$perf_final$features$stable$comp1
barplot(stable.comp1, xlab = 'variables selected across CV folds', 
        ylab = 'Stability frequency',
        main = 'Feature stability for comp = 2')
par(mfrow=c(1,1))
