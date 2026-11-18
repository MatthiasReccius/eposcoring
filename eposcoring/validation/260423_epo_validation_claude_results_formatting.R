# library(jsonlite)
# library(tidyverse)
# library(here)
# library(yardstick)

# data_dir <- here("eposcoring/data/out_val")
# code_dir <- here("eposcoring/src")

# df_sample_batch <- read_csv(
#   paste0(data_dir, "/260424_claude_epo_manual_validation_v2_MR.csv"))


# # Process claude output----
# process_claude_output <- function(data_dir, file_name, extension){
  
#   jsonl_file <- paste0(data_dir, file_name, extension)
  
#   # Extract GPT response:----
#   df <- stream_in(file(jsonl_file)) %>%
#     as_tibble() %>%
#     mutate(label = values$label, .keep = "unused") %>%
#     pivot_wider(
#       id_cols = custom_id, names_from = c(model, category), values_from = label) %>%
#     # rename_with(~ paste0(model, .x), .cols = -custom_id) %>%
#     mutate(id = as.numeric(custom_id)) %>%
#     select(-custom_id)
  
#   return(df)
#   # write_csv(df_new, paste0(data_dir, file_name, ".csv"))
# }

# claude_sonnet_substance <- process_claude_output(
#   data_dir, "/260425_epo_validation_substance_v5_claude_sonnet_batch_output", ".jsonl")

# claude_sonnet_agency <- process_claude_output(
#   data_dir, "/260425_epo_validation_agency_v5_claude_sonnet_batch_output", ".jsonl")

# claude_sonnet_optimism <- process_claude_output(
#   data_dir, "/260425_epo_validation_optimism_v5_claude_sonnet_batch_output", ".jsonl")

# claude_opus_substance <- process_claude_output(
#   data_dir, "/260425_epo_validation_substance_v5_claude_opus_batch_output", ".jsonl")

# claude_opus_agency <- process_claude_output(
#   data_dir, "/260425_epo_validation_agency_v5_claude_opus_batch_output", ".jsonl")

# claude_opus_optimism <- process_claude_output(
#   data_dir, "/260425_epo_validation_optimism_v5_claude_opus_batch_output", ".jsonl")

# df_sample_results <- df_sample_batch %>%
#   left_join(claude_sonnet_substance, by  = join_by(id)) %>%
#   left_join(claude_sonnet_agency, by     = join_by(id)) %>%
#   left_join(claude_sonnet_optimism, by   = join_by(id)) %>%
#   left_join(claude_opus_substance, by    = join_by(id)) %>%
#   left_join(claude_opus_agency, by       = join_by(id)) %>%
#   left_join(claude_opus_optimism, by     = join_by(id))


# # Compute per-category statistics:
# df_sample_results %>%
#   pivot_longer(
#     cols = matches("^label_|^claude-sonnet-4-6_|^claude-opus-4-6_"),
#     # uses the captured group as the column names for the values
#     # "label" and "claude" become two separate value columns
#     names_to = c(".value", "category"),
#     names_pattern = "^(label|claude-sonnet-4-6|claude-opus-4-6)_(.+)"
#   ) %>%
#   rename(
#     truth        = label,
#     sonnet       = `claude-sonnet-4-6`,
#     opus         = `claude-opus-4-6`
#   ) %>%
#   pivot_longer(
#     cols      = c(sonnet, opus),
#     names_to  = "model",
#     values_to = "label"
#   ) %>%
#   mutate(label = as.factor(label)) %>%
#   mutate(truth = as.factor(truth)) %>%
#   filter(set %in% c(7,8)) %>%
#   group_by(category, model) %>%
#   summarise(
#     accuracy  = accuracy_vec(truth, label),
#     precision = precision_vec(truth, label, estimator = "macro_weighted"),
#     recall    = recall_vec(truth, label, estimator = "macro_weighted")
#   ) %>%
#   print(n=48)


# # Compute per-category statistics:
# df_sample_results %>%
#   pivot_longer(
#     cols = matches("^label_|^claude_"),
#     # uses the captured group as the column names for the values
#     # "label" and "claude" become two separate value columns
#     names_to = c(".value", "category"),
#     names_pattern = "^(label|claude)_(.+)"
#   ) %>%
#   mutate(
#     oos = case_when(
#       set %in% seq(1,6) ~ F,
#       T                 ~ T)
#   ) %>%
#   group_by(oos, category) %>%
#   summarise(
#     accuracy  = accuracy_vec(label, claude),
#     precision = precision_vec(label, claude, estimator = "macro_weighted"),
#     recall    = recall_vec(label, claude, estimator = "macro_weighted")
#   )
  

# df_sample_results %>%
#   pivot_longer(
#     cols = matches("^label_|^claude_"),
#     # uses the captured group as the column names for the values
#     # "label" and "claude" become two separate value columns
#     names_to = c(".value", "category"),
#     names_pattern = "^(label|claude)_(.+)"
#   ) %>%
#   filter(set %in% c(7,8)) %>%
#   group_by(category) %>%
#   summarise(
#     TP = sum(label == 1 & claude == 1),
#     TN = sum(label == 0 & claude == 0),
#     FP = sum(label == 0 & claude == 1),
#     FN = sum(label == 1 & claude == 0),
#     accuracy  = (TP + TN) / (TP + TN + FP + FN),
#     precision = TP / (TP + FP),
#     recall    = TP / (TP + FN)
#   )


# df_sample_results %>%
#   pivot_longer(
#     cols = matches("^label_|^claude-sonnet-4-6_|^claude-opus-4-6_"),
#     # uses the captured group as the column names for the values
#     # "label" and "claude" become two separate value columns
#     names_to = c(".value", "category"),
#     names_pattern = "^(label|claude-sonnet-4-6|claude-opus-4-6)_(.+)"
#   ) %>%
#   rename(
#     truth        = label,
#     sonnet       = `claude-sonnet-4-6`,
#     opus         = `claude-opus-4-6`
#   ) %>%
#   pivot_longer(
#     cols      = c(sonnet, opus),
#     names_to  = "model",
#     values_to = "label"
#   ) %>%
#   # filter(set == 7 & category == "substance") %>%
#   filter(truth != label) %>%
#   print(n=250)
