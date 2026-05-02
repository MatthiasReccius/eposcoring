library(jsonlite)
library(tidyverse)
library(here)
library(yardstick)

data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring/src")

df_labels_truth <- read_csv(
  paste0(data_dir, "/out_val/260502_label_data_out.csv"))

epo_substance <- read_csv(paste0(data_dir, 
  "/out_val/260429_epo_labels_validation_v2_substance_v17.csv")) %>%
  select(c(id, epo_label_substance))

epo_agency <- read_csv(paste0(data_dir, 
  "/out_val/260429_epo_labels_validation_v2_agency_v17.csv")) %>%
  select(c(id, epo_label_agency))

epo_optimism <- read_csv(paste0(data_dir, 
  "/out_val/260429_epo_labels_validation_v2_optimism_v17.csv")) %>%
  select(c(id, epo_label_feel))


df_sample_results <- df_sample_batch %>%
  rename(
    label_Substance = Substance,
    label_Agency = Agency,
    label_Tone = Tone
  ) %>%
  # left_join(epo_substance, by = join_by(id)) %>%
  # left_join(epo_agency, by = join_by(id)) %>%
  # left_join(epo_optimism, by = join_by(id)) %>%
  # mutate(across(
  #   c(label_substance, label_agency, label_optimism),
  #   ~ case_when(
  #     . == 0 ~ 2,
  #     . == 2 ~ 0,
  #     . == 1 ~ 1
  #   )
  # )) %>%
  mutate(across(starts_with("label_"), as.factor)) %>%
  mutate(across(starts_with("epo_label_"), as.factor)) %>%
  relocate(id,set,set_label,sentence,
           label_Substance,epo_label_substance,
           label_Agency,epo_label_agency,
           label_Optimism,epo_label_feel) %>%
  pivot_longer(
    cols = starts_with("label_"),
    names_to = "cat",
    names_prefix = "label_",
    values_to = "truth"
  ) %>%
  mutate(label_epo = case_when(
    cat == "substance" ~ epo_label_substance,
    cat == "agency"    ~ epo_label_agency,
    cat == "optimism"  ~ epo_label_feel
  )) %>%
  mutate(
    # truth = factor(case_when(
    #   cat == "agency" & truth == "0" ~ "2",
    #   TRUE ~ as.character(truth)
    # )),
    # Collapse negative and neutral agency to one category:
    label_epo = factor(case_when(
      cat == "agency" & label_epo == "0" ~ "2",
      TRUE ~ as.character(label_epo)
    ))
  ) %>%
  select(-starts_with("epo_")) 


df_sample_results %>%
  group_by(set, cat) %>%
  summarise(
    accuracy  = accuracy_vec(truth, label_epo),
    precision = precision_vec(truth, label_epo, estimator = "macro_weighted"),
    recall    = recall_vec(truth, label_epo, estimator = "macro_weighted")
  ) %>%
  print(n=100)


df_sample_results %>%
  group_by(cat) %>%
  # filter(truth != 2 & set %in% c(7,8)) %>%
  # filter(!set %in% c(7,8)) %>%
  # filter(set %in% c(7,8)) %>%
  summarise(
    accuracy  = accuracy_vec(truth, label_epo),
    precision = precision_vec(truth, label_epo, estimator = "macro_weighted"),
    recall    = recall_vec(truth, label_epo, estimator = "macro_weighted")
  ) %>%
  print(n=100)
      

df_sample_results %>%
  group_by(cat) %>%
  # filter(truth != 2 & set %in% c(7,8)) %>%
  # filter(!set %in% c(7,8)) %>%
  # filter(set %in% c(7,8)) %>%
  filter(truth != label_epo) %>%
  print(n=200)
  