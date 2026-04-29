library(jsonlite)
library(tidyverse)
library(here)

data_dir <- here("eposcoring/data/in_val")
code_dir <- here("eposcoring/src")


# Read instruction prompts---- 
instruct_substance <- paste(readLines(paste0(
  data_dir, "/260424_prompt_epo_substance_v5.txt")),
  collapse = " ")

instruct_agency <- paste(readLines(paste0(
  data_dir, "/260424_prompt_epo_agency_v5.txt")),
  collapse = " ")

instruct_optimism <- paste(readLines(paste0(
  data_dir, "/260424_prompt_epo_optimism_v5.txt")),
  collapse = " ")


# Read curated validation samples----
df_val <- read_csv(
  paste0(data_dir, "/260309_claude_epo_validation.csv"))


# Read first batch of oos sentences for re-validation----
df_oos_first_batch <- read_csv(
  paste0(data_dir, "/260423_claude_epo_manual_validation_MR_v2.csv")) %>%
  filter(set == 7) %>%
  mutate(
    set = 8,
    set_label = "random_refinitiv_old"
    )

# Sample oos sentences for validation:----
df <- read_csv(paste0(
  data_dir,"/1.8.1_240407_Refinitiv_presentation_ECs_sample_1_sentencized.csv"))

## 5000 samples to feed to sentiment classifier for stratified manual validation----
set.seed(523)  # for reproducibility

refinitiv_sample <- df %>%
  # Parse the Python-style list string into actual R character vectors
  mutate(sents_parsed = map(sents, ~{
    .x %>%
      # Remove outer brackets
      str_remove("^\\[") %>%
      str_remove("\\]$") %>%
      # Split on the delimiter between list elements: ', ' followed by a quote
      # Handle both single and double quoted strings
      str_split("(?<=['\"])\\s*,\\s*(?=['\"])") %>%
      .[[1]] %>%
      # Strip surrounding quotes from each element
      str_remove_all("^['\"]|['\"]$") %>%
      # Remove escaped quotes
      str_replace_all("\\\\'", "'") %>%
      str_replace_all('\\\\"', '"')
  })) %>%
  # Unnest to get one row per sentence
  unnest(sents_parsed) %>%
  # Filter out empty strings
  filter(nchar(sents_parsed) > 0) %>%
  # Sample 5000
  slice_sample(n = 5000) %>%
  rowid_to_column() %>%
  rename(sentence = sents_parsed) %>%
  select(-sents)

write_csv(refinitiv_sample, paste0(data_dir, "/260428_epo_validation_5000.csv"))


### Set weighted sample for manual labeling----
# positive and negative sentiment are overweighted because I assume they
# carry most of the "signal":
set.seed(523)  # for reproducibility

sample_val <- read_csv(paste0(
  data_dir, "/260428_epo_validation_5000_sa_mrm8488_b_sa.csv")) %>%
  mutate(
    label_mrm8488_b_sa = as_factor(label_mrm8488_b_sa),
    ) %>%
  rename(id = rowid) %>%
  group_by(label_mrm8488_b_sa) %>%
  group_modify(~ slice_sample(.x, n = case_when(
    .y$label_mrm8488_b_sa == "0" ~ 200,
    .y$label_mrm8488_b_sa == "1" ~ 200,
    .y$label_mrm8488_b_sa == "2" ~ 100
  ))) %>%
  ungroup() %>%
  mutate(
    Substance  = F,
    Agency     = F,
    Confidence = F,
  )

write_csv(sample_val, paste0(
  data_dir, "/label_data_in.csv"))



## 40 samples for claude-based validation----
set.seed(42)  # for reproducibility

refinitiv_sample <- df %>%
  # Parse the Python-style list string into actual R character vectors
  mutate(sents_parsed = map(sents, ~{
    .x %>%
      # Remove outer brackets
      str_remove("^\\[") %>%
      str_remove("\\]$") %>%
      # Split on the delimiter between list elements: ', ' followed by a quote
      # Handle both single and double quoted strings
      str_split("(?<=['\"])\\s*,\\s*(?=['\"])") %>%
      .[[1]] %>%
      # Strip surrounding quotes from each element
      str_remove_all("^['\"]|['\"]$") %>%
      # Remove escaped quotes
      str_replace_all("\\\\'", "'") %>%
      str_replace_all('\\\\"', '"')
  })) %>%
  # Unnest to get one row per sentence
  unnest(sents_parsed) %>%
  # Filter out empty strings
  filter(nchar(sents_parsed) > 0) %>%
  # Sample 40
  slice_sample(n = 40) %>%
  mutate(
    set = 7,
    set_label = "random_refinitiv"
  ) %>%
  rename(sentence = sents_parsed) %>%
  select(c(sentence, set, set_label))


# Merge curated samples with oos samples----
df_sample_batch <- bind_rows(df_val, df_oos_first_batch) %>%
  bind_rows(refinitiv_sample) %>%
  rowid_to_column() %>%
  mutate(id = case_when(
    is.na(id) ~ rowid,
    T ~ id) 
    ) %>%
  select(-rowid)


# Create Claude-API structure----
create_anthropic_batch <- function(
    sample, 
    instruct, 
    model = "claude-sonnet-4-6", 
    max_tokens = 20
) {
  batch_data <- lapply(1:nrow(sample), function(row) {
    # Reuse the existing input creation logic
    custom_id <- sample[[row, "id"]]
    date <-sample[[row, "post_date_formatted"]]
    
    input <- gsub("\"", "'", sample[row, "sentence"])
    input_text <- paste0(input, " </input>")
    
    system_prompt <- paste(
      "<instructions>",
      instruct,
      "</instructions>",
      "<input>",
      sep = " "
    )
    
    user_prompt <- paste(
      input_text
    )
    
    # Convert to Anthropic batch format
    list(
      custom_id = custom_id,
      params = list(
        model = model,
        max_tokens = max_tokens,
        system = list(
          list(
          type = "text",
          text = system_prompt,
          cache_control = list(type = "ephemeral", ttl = "1h")
        )
        ),
        messages = list(
          list(
            role = "user", 
            content = user_prompt
          )
        )
      )
    )
  }
)
  
  return(batch_data)
}


# Function to create JSONL file from batch data
write_jsonl <- function(batch_data, file_path) {
  # Open a connection to the file
  con <- file(file_path, open = "w")
  
  # Iterate through the batch data and write each element as a JSON line
  for (item in batch_data) {
    json_line <- toJSON(item, auto_unbox = TRUE)  # Convert to JSON string
    writeLines(json_line, con)
  }
  
  # Close the connection
  close(con)
}


## sonnet----
anthropic_batch_agency <- create_anthropic_batch(
  sample = df_sample_batch,
  instruct = instruct_agency
  )

anthropic_batch_optimism <- create_anthropic_batch(
  sample = df_sample_batch,
  instruct = instruct_optimism
)
anthropic_batch_substance <- create_anthropic_batch(
  sample = df_sample_batch,
  instruct = instruct_substance
)

write_jsonl(anthropic_batch_agency, paste0(data_dir, "/260424_epo_validation_agency_claude_v5.jsonl"))
write_jsonl(anthropic_batch_substance, paste0(data_dir, "/260424_epo_validation_substance_claude_v5.jsonl"))
write_jsonl(anthropic_batch_optimism, paste0(data_dir, "/260424_epo_validation_optimism_claude_v5.jsonl"))


## opus----
anthropic_batch_agency <- create_anthropic_batch(
  sample = df_sample_batch,
  model = "claude-opus-4-6",
  instruct = instruct_agency
)

anthropic_batch_optimism <- create_anthropic_batch(
  sample = df_sample_batch,
  model = "claude-opus-4-6",
  instruct = instruct_optimism
)
anthropic_batch_substance <- create_anthropic_batch(
  sample = df_sample_batch,
  model = "claude-opus-4-6",
  instruct = instruct_substance
)

write_jsonl(anthropic_batch_agency, paste0(data_dir, "/260424_epo_validation_agency_claude_v5_opus.jsonl"))
write_jsonl(anthropic_batch_substance, paste0(data_dir, "/260424_epo_validation_substance_claude_v5_opus.jsonl"))
write_jsonl(anthropic_batch_optimism, paste0(data_dir, "/260424_epo_validation_optimism_claude_v5_opus.jsonl"))


# Store oos sentences for manual annotation----
df_manual_val <- df_sample_batch %>%
  mutate(
    label_substance = case_when(
      set == 1            ~ 1,
      set == 2            ~ 2,
      set == 8            ~ label_substance,
      set %in% c(3,4,5,6) ~ 0,
      T                   ~ NA
    ),
    label_agency = case_when(
      set == 3            ~ 1,
      set == 4            ~ 2,
      set == 8            ~ label_agency,
      set %in% c(1,2,5,6) ~ 0,
      T                   ~ NA
    ),
    label_optimism = case_when(
      set == 5            ~ 1,
      set == 6            ~ 2,
      set == 8            ~ label_optimism,
      set %in% c(1,2,3,4) ~ 0,
      T                   ~ NA
    ),
  )

write_csv(df_manual_val, paste0(
  data_dir, "/260424_claude_epo_manual_validation_v2.csv"))
