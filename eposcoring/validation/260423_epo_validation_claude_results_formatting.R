library(jsonlite)
library(tidyverse)
library(here)

data_dir <- here("eposcoring/data/out_val")
code_dir <- here("eposcoring/src")

df_sample_batch <- read_csv(
  paste0(data_dir, "/260421_claude_epo_manual_validation_MR.csv"))

process_claude_output <- function(data_dir, file_name, extension){
  
  jsonl_file <- paste0(data_dir, file_name, extension)
  
  # Extract GPT response:----
  df <- stream_in(file(jsonl_file)) %>%
    as_tibble() %>%
    mutate(label = values$label, .keep = "unused") %>%
    pivot_wider(
      id_cols = custom_id, names_from = category, values_from = label) %>%
    rename_with(~ paste0("claude_", .x), .cols = -custom_id) %>%
    mutate(id = as.numeric(custom_id)) %>%
    select(-custom_id)
  
  return(df)
  # write_csv(df_new, paste0(data_dir, file_name, ".csv"))
}

claude_labels_substance <- process_claude_output(
  data_dir, "/260423_epo_validation_substance_claude_batch_output", ".jsonl")

claude_labels_agency <- process_claude_output(
  data_dir, "/260423_epo_validation_agency_claude_batch_output", ".jsonl")

claude_labels_optimism <- process_claude_output(
  data_dir, "/260423_epo_validation_optimism_claude_batch_output", ".jsonl")

df_sample_results <- df_sample_batch %>% 
  left_join(claude_labels_substance, by  = join_by(id)) %>%
  left_join(claude_labels_agency, by     = join_by(id)) %>%
  left_join(claude_labels_optimism, by   = join_by(id))

# Compute per-category statistics:
df_sample_results %>%
  pivot_longer(
    cols = matches("^label_|^claude_"),
    # uses the captured group as the column names for the values
    # "label" and "claude" become two separate value columns
    names_to = c(".value", "category"),
    names_pattern = "^(label|claude)_(.+)"
  ) %>%
  group_by(set, category) %>%
  summarise(
    TP = sum(label == 1 & claude == 1),
    TN = sum(label == 0 & claude == 0),
    FP = sum(label == 0 & claude == 1),
    FN = sum(label == 1 & claude == 0),
    accuracy  = (TP + TN) / (TP + TN + FP + FN),
    precision = TP / (TP + FP),
    recall    = TP / (TP + FN)
  )


# Compute per-category statistics:
df_sample_results %>%
  pivot_longer(
    cols = matches("^label_|^claude_"),
    # uses the captured group as the column names for the values
    # "label" and "claude" become two separate value columns
    names_to = c(".value", "category"),
    names_pattern = "^(label|claude)_(.+)"
  ) %>%
  mutate(
    oos = case_when(
      set %in% seq(1,6) ~ F,
      T                 ~ T)
  ) %>%
  group_by(oos, category) %>%
  summarise(
    TP = sum(label == 1 & claude == 1),
    TN = sum(label == 0 & claude == 0),
    FP = sum(label == 0 & claude == 1),
    FN = sum(label == 1 & claude == 0),
    accuracy  = (TP + TN) / (TP + TN + FP + FN),
    precision = TP / (TP + FP),
    recall    = TP / (TP + FN)
  )


df_sample_results %>%
  pivot_longer(
    cols = matches("^label_|^claude_"),
    # uses the captured group as the column names for the values
    # "label" and "claude" become two separate value columns
    names_to = c(".value", "category"),
    names_pattern = "^(label|claude)_(.+)"
  ) %>%
  filter(set == 7) %>%
  group_by(category) %>%
  summarise(
    TP = sum(label == 1 & claude == 1),
    TN = sum(label == 0 & claude == 0),
    FP = sum(label == 0 & claude == 1),
    FN = sum(label == 1 & claude == 0),
    accuracy  = (TP + TN) / (TP + TN + FP + FN),
    precision = TP / (TP + FP),
    recall    = TP / (TP + FN)
  )


df_sample_results %>%
  pivot_longer(
    cols = matches("^label_|^claude_"),
    # uses the captured group as the column names for the values
    # "label" and "claude" become two separate value columns
    names_to = c(".value", "category"),
    names_pattern = "^(label|claude)_(.+)"
  ) %>%
  # filter(set == 7 & category == "substance") %>%
  filter(label != claude) %>%
  print(n=100)
