# library(jsonlite)
# library(tidyverse)
# library(here)
# library(yardstick)
# library(twinning)

# data_dir <- here("eposcoring/data")
# code_dir <- here("eposcoring/src")


# df_labels_truth <- read_csv(
#   paste0(data_dir, "/out_val/260504_label_data_out_validation.csv"),
#   col_types = "icfff")

# df_labels_Substance_Tone <- df_labels_truth %>%
#   select(-Agency)

# write_csv(df_labels_Substance_Tone, 
#           paste0(data_dir, "/out_val/260505_label_data_out_validation_Substance_Tone.csv"))

# epo_Substance <- read_csv(paste0(data_dir, 
#   "/out_val/260504_label_data_out_validation_qda_Substance.csv"),
#   col_select = c(id, epo_label_Substance),
#   col_types = cols(
#     id = col_integer(),
#     epo_label_Substance = col_factor()
#   ))


# epo_Agency <- read_csv(paste0(data_dir, 
#   "/out_val/260504_label_data_out_validation_qda_Agency.csv"),
#   col_select = c(id, epo_label_Agency),
#   col_types = cols(
#     id = col_integer(),
#     epo_label_Agency = col_factor()
#   ))


# epo_Tone <- read_csv(paste0(data_dir, 
#   "/out_val/260504_label_data_out_validation_qda_Tone.csv"),
#   col_select = c(id, epo_label_Tone),
#   col_types = cols(
#     id = col_integer(),
#     epo_label_Tone = col_factor()
#   ))


# df_val_Substance <- left_join(df_labels_truth, epo_Substance, by = join_by(id)) %>%
#   select(-c(Tone,Agency)) %>%
#   mutate(epo_label_Substance = factor(epo_label_Substance,
#          levels = levels(Substance)))

# df_val_Tone <- left_join(df_labels_truth, epo_Tone, by = join_by(id)) %>%
#   select(-c(Substance,Agency)) %>%
#   mutate(epo_label_Tone = factor(epo_label_Tone,
#                                       levels = levels(Tone)))

# df_val_Agency <- left_join(df_labels_truth, epo_Agency, by = join_by(id)) %>%
#   select(-c(Tone,Substance)) %>%
#   mutate(
#     epo_label_Agency = factor(case_when(
#       epo_label_Agency == "0" ~ "2",
#       TRUE                    ~ as.character(epo_label_Agency)
#     ),
#     levels = levels(Agency))
#   )



# df_val_Substance %>%
#   summarise(
#     accuracy  = accuracy_vec(
#       Substance, epo_label_Substance),
#     precision = precision_vec(
#       Substance, epo_label_Substance, estimator = "macro_weighted"),
#     recall    = recall_vec(
#       Substance, epo_label_Substance, estimator = "macro_weighted")
#   )

# df_val_Tone %>%
#   summarise(
#     accuracy  = accuracy_vec(
#       Tone, epo_label_Tone),
#     precision = precision_vec(
#       Tone, epo_label_Tone, estimator = "macro_weighted"),
#     recall    = recall_vec(
#       Tone, epo_label_Tone, estimator = "macro_weighted")
#   )

# df_val_Agency %>%
#   summarise(
#     accuracy  = accuracy_vec(
#       Agency, epo_label_Agency),
#     precision = precision_vec(
#       Agency, epo_label_Agency, estimator = "macro_weighted"),
#     recall    = recall_vec(
#       Agency, epo_label_Agency, estimator = "macro_weighted")
#   )


# df_sample_results <- df_labels_truth %>%
#   rename(
#     label_Substance = Substance,
#     label_Agency = Agency,
#     label_Tone = Tone
#   ) %>%
#   # left_join(epo_substance, by = join_by(id)) %>%
#   # left_join(epo_agency, by = join_by(id)) %>%
#   # left_join(epo_optimism, by = join_by(id)) %>%
#   # mutate(across(
#   #   c(label_substance, label_agency, label_optimism),
#   #   ~ case_when(
#   #     . == 0 ~ 2,
#   #     . == 2 ~ 0,
#   #     . == 1 ~ 1
#   #   )
#   # )) %>%
#   mutate(across(starts_with("label_"), as.factor)) %>%
#   mutate(across(starts_with("epo_label_"), as.factor)) %>%
#   relocate(id,set,set_label,sentence,
#            label_Substance,epo_label_substance,
#            label_Agency,epo_label_agency,
#            label_Optimism,epo_label_feel) %>%
#   pivot_longer(
#     cols = starts_with("label_"),
#     names_to = "cat",
#     names_prefix = "label_",
#     values_to = "truth"
#   ) %>%
#   mutate(label_epo = case_when(
#     cat == "substance" ~ epo_label_substance,
#     cat == "agency"    ~ epo_label_agency,
#     cat == "optimism"  ~ epo_label_feel
#   )) %>%
#   mutate(
#     # truth = factor(case_when(
#     #   cat == "agency" & truth == "0" ~ "2",
#     #   TRUE ~ as.character(truth)
#     # )),
#     # Collapse negative and neutral agency to one category:
#     label_epo = factor(case_when(
#       cat == "agency" & label_epo == "0" ~ "2",
#       TRUE ~ as.character(label_epo)
#     ))
#   ) %>%
#   select(-starts_with("epo_")) 


# df_sample_results %>%
#   group_by(set, cat) %>%
#   summarise(
#     accuracy  = accuracy_vec(truth, label_epo),
#     precision = precision_vec(truth, label_epo, estimator = "macro_weighted"),
#     recall    = recall_vec(truth, label_epo, estimator = "macro_weighted")
#   ) %>%
#   print(n=100)


# df_sample_results %>%
#   group_by(cat) %>%
#   # filter(truth != 2 & set %in% c(7,8)) %>%
#   # filter(!set %in% c(7,8)) %>%
#   # filter(set %in% c(7,8)) %>%
#   summarise(
#     accuracy  = accuracy_vec(truth, label_epo),
#     precision = precision_vec(truth, label_epo, estimator = "macro_weighted"),
#     recall    = recall_vec(truth, label_epo, estimator = "macro_weighted")
#   ) %>%
#   print(n=100)
      

# df_sample_results %>%
#   group_by(cat) %>%
#   # filter(truth != 2 & set %in% c(7,8)) %>%
#   # filter(!set %in% c(7,8)) %>%
#   # filter(set %in% c(7,8)) %>%
#   filter(truth != label_epo) %>%
#   print(n=200)
  