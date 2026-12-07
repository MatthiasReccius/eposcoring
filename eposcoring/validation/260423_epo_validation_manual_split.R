library(jsonlite)
library(tidyverse)
library(here)
# library(yardstick)
# library(twinning)

data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring/src")

# df_labels_truth <- read_csv(
#   paste0(data_dir, "/out_val/260502_label_data_out.csv")) 

# 50/50 val-test split----

# set.seed(520)

# all_data <- df_labels_truth %>%
#   select(-sentence) %>%
#   as.matrix(.)

# Use twin() function to optimally split into val- and test-data,
# ie. keeping statistical properties consistent between the sets:
# split_indices <- twin(
#   all_data, 
#   2, 
#   u1 = NULL, 
#   format_data = FALSE, 
#   leaf_size = 8)

# data_val      <- df_labels_truth %>% 
#   select(-Agency) %>%
#   slice(split_indices)

# data_test     <- df_labels_truth %>% 
#   select(-Agency) %>%
#   slice(-split_indices)

# Check balance:----
# check_balance <- function(data, split_name) {
#   data |>
#     select(Substance, Agency, Tone) |>
#     pivot_longer(everything(), names_to = "variable", values_to = "value") |>
#     count(variable, value) |>
#     group_by(variable) |>
#     mutate(proportion = n / sum(n)) |>
#     ungroup() |>
#     mutate(split = split_name)
# }

# balance <- bind_rows(
#   check_balance(data_val,  "validation"),
#   check_balance(data_test, "test")
# )

# balance |>
#   select(-n) |>
#   pivot_wider(names_from = split, values_from = proportion) |>
#   mutate(diff = abs(validation - test)) |>
#   arrange(variable, value)

# Write validation set to csv----

# write_csv(data_val, paste0(
#   data_dir, "/out_val/260504_label_data_out_validation.csv"))

# Write test set to csv----

# write_csv(data_test, paste0(
#   data_dir, "/out_val/260508_label_data_out_test.csv"))

# Write CV set to csv----

# data_cv <- df_labels_truth %>%
#   select(-c(Agency))

# write_csv(data_cv, paste0(
#   data_dir, "/out_val/260510_label_data_out_cv.csv"))

# Touch-up on labeling mismatch----
# Issue: Neutral category included lots of Substance with neutral SENTIMENT
# Relabel is necessary for these rows

# Import original sentiment classification to filter out neutrals:
# sample_val <- read_csv(paste0(
#   data_dir, "/label_data_in.csv")) %>%
#   dplyr::select(c(label_mrm8488_b_sa,id))

# Recode non-neutrals from ternary "pos, neg, neut" to binary "Sub, Tone"
# and isolate "Neutral" for re-labeling:
# df_labels_splsda <- df_labels_truth %>%
#   rowid_to_column(var = "row_idx") %>%
#   left_join(sample_val, by = join_by(id)) %>%
#   filter(label_mrm8488_b_sa != 2) %>%
#   mutate(
#     true_cat = case_when(
#       Substance %in% c(0,1) & Tone == 2 ~ "Substance",
#       Tone %in% c(0,1) & Substance == 2 ~ "Tone",
#       T                                 ~ "Neutral"
#     )
#   ) %>% dplyr::select(c(id, sentence, true_cat, row_idx)) %>%
#   filter(true_cat == "Neutral")
#   arrange(true_cat)

# write_csv(df_labels_splsda, paste0(
#   data_dir, "/out_val/260518_label_data_out_splsda_neutral.csv"))

# Relabel-by-hand----

# data_cv <- read_csv(paste0(
#   data_dir, "/out_val/260510_label_data_out_cv.csv"))

# data_cv_recoded <- data_cv %>%
#   rowid_to_column(var = "row_idx") %>%
#   mutate(
#     Substance = case_when(
#       Substance == 2 ~ 0,
#       Substance != 2 ~ 1),
#     Tone = case_when(
#       Tone == 2 ~ 0,
#       Tone != 2 ~ 1)
#   )

# Join re-labels with original non-sentiment-neutral data
# Format for EPO algo:

# df_labels_touch_up <- read_csv(
#   paste0(data_dir, "/out_val/260518_label_data_out_splsda_neutral_MR.csv"))

# df_labels_new <- df_labels_touch_up %>%
#   mutate(true_value = 1) %>%
#   pivot_wider(id_cols = "row_idx", 
#               values_from = c("true_value"),
#               names_from = c("true_cat"),
#               values_fill = 0) %>%
#   full_join(data_cv_recoded, by = join_by(row_idx)) %>%
#   left_join(sample_val, by = join_by(id)) %>%
#   filter(label_mrm8488_b_sa != 2) %>%
#     mutate(
#       Substance = case_when(
#         !is.na(Substance.x)   ~ Substance.x,
#         T                     ~ Substance.y
#       ),
#       Tone = case_when(
#         !is.na(Tone.x)        ~ Tone.x,
#         T                     ~ Tone.y
#       )
#       ) %>%
#   mutate(true_cat = case_when(
#     Substance == 1 ~ "Substance",
#     Tone == 1      ~ "Tone"
#   )) %>%
#   dplyr::select(c(id,sentence,true_cat,row_idx))

  
# write_csv(df_labels_new, paste0(
#   data_dir, "/out_val/260519_label_data_out_cv_binary_cats.csv"))


# Complete re-label for consistency----
# Format for EPO algo:

df_labels_residual_tone <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Substance ~ "Substance",
    Tone      ~ "Tone",
    # Neutral should not occur, keep it as failsave
    T         ~ "Neutral"
  )) %>%
  select(c(id,sentence,true_cat,row_idx))

write_csv(df_labels_residual_tone, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_residual_tone.csv"))

# df_labels_pure_substance <- read_csv(
#   paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
#   rownames_to_column(var = "row_idx") %>%
#   mutate(true_cat = case_when(
#     Tone      ~ "Tone",
#     Substance ~ "Substance",
#     # Neutral should not occur, keep it as failsave
#     T         ~ "Neutral"
#   )) %>%
#   select(c(id,sentence,true_cat,row_idx))

# write_csv(df_labels_pure_substance, paste0(
#   data_dir, "/out_val/260521_label_data_out_cv_pure_substance.csv"))


df_labels_pure_categories <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Tone & !Substance    ~ "Tone",
    Substance & ! Tone   ~ "Substance",
    # Neutral should not occur, keep it as failsave
    T         ~ "Mixed"
  )) %>%
  select(c(id,sentence,true_cat,row_idx)) %>%
  filter(true_cat != "Mixed")

write_csv(df_labels_pure_categories, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_pure_categories.csv"))
 

df_labels_include_mixed <- read_csv(
  paste0(data_dir, "/in_val/label_data_out_non_neutral.csv")) %>%
  rownames_to_column(var = "row_idx") %>%
  mutate(true_cat = case_when(
    Tone & !Substance    ~ "Tone",
    Substance & ! Tone   ~ "Substance",
    # Neutral should not occur, keep it as failsave
    T         ~ "Mixed"
  )) %>%
  select(c(id,sentence,true_cat,row_idx))

write_csv(df_labels_include_mixed, paste0(
  data_dir, "/out_val/260521_label_data_out_cv_include_mixed.csv"))
