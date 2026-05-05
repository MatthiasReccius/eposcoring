library(jsonlite)
library(tidyverse)
library(here)
library(yardstick)
library(twinning)

data_dir <- here("eposcoring/data")
code_dir <- here("eposcoring/src")

df_labels_truth <- read_csv(
  paste0(data_dir, "/out_val/260502_label_data_out.csv")) 

# 50/50 val-test split---

set.seed(520)

all_data <- df_labels_truth %>%
  select(-sentence) %>%
  as.matrix(.)

# Use twin() function to optimally split into val- and test-data,
# ie. keeping statistical properties consistent between the sets:
split_indices <- twin(
  all_data, 
  2, 
  u1 = NULL, 
  format_data = FALSE, 
  leaf_size = 8)

data_val      <- df_labels_truth %>% slice(split_indices)
data_test     <- df_labels_truth %>% slice(-split_indices)

# Check balance:----
check_balance <- function(data, split_name) {
  data |>
    select(Substance, Agency, Tone) |>
    pivot_longer(everything(), names_to = "variable", values_to = "value") |>
    count(variable, value) |>
    group_by(variable) |>
    mutate(proportion = n / sum(n)) |>
    ungroup() |>
    mutate(split = split_name)
}

balance <- bind_rows(
  check_balance(data_val,  "validation"),
  check_balance(data_test, "test")
)

balance |>
  select(-n) |>
  pivot_wider(names_from = split, values_from = proportion) |>
  mutate(diff = abs(validation - test)) |>
  arrange(variable, value)

# Write validation sample to csv----

write_csv(data_val, paste0(
  data_dir, "/out_val/260504_label_data_out_validation.csv"))
