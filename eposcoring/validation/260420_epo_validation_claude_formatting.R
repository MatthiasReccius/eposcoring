library(jsonlite)
library(tidyverse)
library(here)

data_dir <- here("eposcoring/data/in_val")
code_dir <- here("eposcoring/src")

instruct_substance <- paste(readLines(paste0(
  data_dir, "/260420_prompt_epo_substance.txt")),
  collapse = " ")

instruct_agency <- paste(readLines(paste0(
  data_dir, "/260420_prompt_epo_agency.txt")),
  collapse = " ")

instruct_optimism <- paste(readLines(paste0(
  data_dir, "/260420_prompt_epo_optimism.txt")),
  collapse = " ")

# Load existing validation sample for Claude-based coding----
df_val <- read_csv(
  paste0(data_dir, "/260309_claude_epo_validation.csv"))

# Sample neutral sentences to add to validation set----
df <- read_csv(paste0(
  data_dir,"/1.8.1_240407_Refinitiv_presentation_ECs_sample_1_sentencized.csv"))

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
      str_split("(?<='),\\s*(?=')|(?<=\"),\\s*(?=\")") %>%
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

  
df_sample_batch <- bind_rows(df_val, refinitiv_sample) %>%
  rowid_to_column() %>%
  mutate(id = case_when(
    is.na(id) ~ rowid,
    T ~ id) 
    ) %>%
  select(-rowid)


# Function to create nested structure----
create_anthropic_batch <- function(
    sample, 
    instruct, 
    model = "claude-sonnet-4-6", 
    max_tokens = 20, 
    temperature = 0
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
        temperature = temperature,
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

write_jsonl(anthropic_batch_agency, paste0(data_dir, "/260420_epo_validation_agency_claude.jsonl"))
write_jsonl(anthropic_batch_substance, paste0(data_dir, "/260420_epo_validation_substance_claude.jsonl"))
write_jsonl(anthropic_batch_optimism, paste0(data_dir, "/260420_epo_validation_optimism_claude.jsonl"))
