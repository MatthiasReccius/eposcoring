# library(reticulate)
# library(here)
# source(here("eposcoring/r/fit_full_space_cv.R"))
# source(here("eposcoring/r/utils.R"))

# data_dir <- here("eposcoring/data")
# code_dir <- here("eposcoring")

# # embed_and_cache     <- reticulate::import_from_path("embed_and_cache", paste0(code_dir, "/scripts"))
# language_model      <- reticulate::import_from_path("language_model", paste0(code_dir, "/models"))
# epo_dimension       <- reticulate::import_from_path("epo_dimension", paste0(code_dir, "/dimensions"))
# dimensions          <- reticulate::import_from_path("dimensions", paste0(code_dir, "/config"))
# # eval_lda_validation <- reticulate::import_from_path("eval_lda_validation", paste0(code_dir, "/scripts"))

# reticulate::use_virtualenv(here(".venv"))


# # ModernBERT large----

# lm_modernbert_l = language_model$TransformersModel('answerdotai/ModernBERT-large')

# dim_modernbert_l = epo_dimension$EPODimension(
#   dimension_name="epo_dim_pca",
#   language_model=lm_modernbert_l,
#   ortho_method="pca",
#   polar_cats=dimensions$EPO_DIMENSIONS$epo_dim_pca$polar_cats,
#   polar_pairs=dimensions$EPO_DIMENSIONS$epo_dim_pca$polar_pairs,
#   polar_pair_names=dimensions$EPO_DIMENSIONS$epo_dim_pca$polar_pair_names,
#   sent_pos="", sent_neg="",
#   layers=list(dimensions$EPO_DIMENSIONS$epo_dim_pca$layers)
# )


# splsda_max_x_50 <- run_plsda_cv(
#   polar_npz_path = paste0(data_dir, "/cache_dir/epo_dim_pca__modernbert-large__L-1__concat__polar.npz"),
#   cv_npy_path    = paste0(data_dir, "/cache_dir/cv__modernbert-large__L-1__concat__260521_label_data_out_cv_pure_categories.npy"),
#   eval_tbl_path  = paste0(data_dir, "/out_val/260521_label_data_out_cv_pure_categories.csv"),
#   id_col         = "row_idx",
#   polar_cats     = as.list(dim_modernbert_l$polar_cats),
#   class_levels   = as.list(dim_modernbert_l$polar_cats),
#   classifier     = "splsda",
#   class_ratio    = c(1,1),
#   max_x          = 40L,
#   # x_final_fit    = 5L,
#   # k_final_fit    = 1L,
#   run_nested_cv  = TRUE,
#   nrepeat_cv     = 20L,
#   nrepeat_final  = 20L,
#   dist_measure   = "centroids.dist" 
# )
