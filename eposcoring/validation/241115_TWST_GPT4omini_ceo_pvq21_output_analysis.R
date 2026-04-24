library(readr)
library(tibble)
library(jsonlite)
library(purrr)
library(tidyr) # unnest()
library(dplyr)
library(stringr)

cwd <- getwd()
print(paste0("the working directory is: ", cwd))

data_dir <- paste0(cwd, "/data/")
code_dir <- paste0(cwd, "/src/")

openai_batch_output_to_csv_1 <- function(data_dir, file_name, extension){
  jsonl_file <- paste0(data_dir, file_name, extension)
  
  # Extract GPT response:----
  df <- stream_in(file(jsonl_file))
  
  df_new <- df %>%
    as_tibble() %>%
    # Unnest the relevant API output to a simplified structure
    mutate(
      choices = map(response$body$choices, ~ .x[[2]]),  # Extract the first choice
      content = map(choices, ~ fromJSON(.x$content))
    ) %>% 
    mutate(
      original_id = str_extract(custom_id, "^[0-9]{1,}")
      ) %>%
    group_by(original_id) %>% 
    mutate(iteration = row_number()) %>%
    ungroup() %>%
    select(c(custom_id, original_id, iteration, content)) %>%
    unnest_wider(content) %>%
    rename(Self_direction = `Self-Direction`) %>%
    mutate(
      Self_direction = map_chr(as.character(Self_direction), ~ .x[[1]]),
      Stimulation = map_chr(as.character(Stimulation), ~ .x[[1]]),
      Hedonism = map_chr(as.character(Hedonism), ~ .x[[1]]),
      Achievement = map_chr(as.character(Achievement), ~ .x[[1]]),
      Power = map_chr(as.character(Power), ~ .x[[1]]),
      Security = map_chr(as.character(Security), ~ .x[[1]]),
      Conformity = map_chr(as.character(Conformity), ~ .x[[1]]),
      Tradition = map_chr(as.character(Tradition), ~ .x[[1]]),
      Benevolence = map_chr(as.character(Benevolence), ~ .x[[1]]),
      Universalism = map_chr(as.character(Universalism), ~ .x[[1]])
    )
  
  write_csv(df_new, paste0(data_dir, file_name, ".csv"))
}


openai_batch_output_to_csv_2 <- function(data_dir, file_name, extension){
  jsonl_file <- paste0(data_dir, file_name, extension)
  
  # Extract GPT response:----
  df <- stream_in(file(jsonl_file))
  
  df_new <- df %>%
    as_tibble() %>%
    # Unnest the relevant API output to a simplified structure
    mutate(
      choices = map(response$body$choices, ~ .x[[2]]),# Extract the first choice
      content = map(choices, ~ fromJSON(.x$content))
    ) %>% 
    mutate(
      original_id = str_extract(custom_id, "^[0-9]{1,}")
    ) %>%
    group_by(original_id) %>% 
    mutate(iteration = row_number()) %>%
    ungroup() %>%
    select(c(custom_id, original_id, iteration, content)) %>%
    unnest_wider(content) %>%
    mutate(
      `1` = map_chr(`1`, ~ as.character(.x[[1]])),
      `2` = map_chr(`2`, ~ as.character(.x[[1]])),
      `3` = map_chr(`3`, ~ as.character(.x[[1]])),
      `4` = map_chr(`4`, ~ as.character(.x[[1]])),
      `5` = map_chr(`5`, ~ as.character(.x[[1]])),
      `6` = map_chr(`6`, ~ as.character(.x[[1]])),
      `7` = map_chr(`7`, ~ as.character(.x[[1]])),
      `8` = map_chr(`8`, ~ as.character(.x[[1]])),
      `9` = map_chr(`9`, ~ as.character(.x[[1]])),
      `10` = map_chr(`10`, ~ as.character(.x[[1]])),
      `11` = map_chr(`11`, ~ as.character(.x[[1]])),
      `12` = map_chr(`12`, ~ as.character(.x[[1]])),
      `13` = map_chr(`13`, ~ as.character(.x[[1]])),
      `14` = map_chr(`14`, ~ as.character(.x[[1]])),
      `15` = map_chr(`15`, ~ as.character(.x[[1]])),
      `16` = map_chr(`16`, ~ as.character(.x[[1]])),
      `17` = map_chr(`17`, ~ as.character(.x[[1]])),
      `18` = map_chr(`18`, ~ as.character(.x[[1]])),
      `19` = map_chr(`19`, ~ as.character(.x[[1]])),
      `20` = map_chr(`20`, ~ as.character(.x[[1]])),
      `21` = map_chr(`21`, ~ as.character(.x[[1]]))
      )
  
  write_csv(df_new, paste0(data_dir, file_name, ".csv"))
}


anthropic_batch_output_to_csv_1 <- function(data_dir, file_name, extension){
  jsonl_file <- paste0(data_dir, file_name, extension)
  
  # Extract GPT response:----
  df <- stream_in(file(jsonl_file))
  
  df_new <- df %>%
    as_tibble() %>%
    unnest_wider(values) %>%
    # Unnest the relevant API output to a simplified structure
    rename(Self_direction = `Self-Direction`)
  
  write_csv(df_new, paste0(data_dir, file_name, ".csv"))
}


# Codebook V1:
openai_batch_output_to_csv_1(data_dir,
  "241209_4.0.2_TWST_ceo_ivq21_gpt4omini_v2_temp_0_batch_1_id_6039_output", ".jsonl")

# Batch-processing: 

write_csv(ceos_all_batches, paste0(
  data_dir, "241209_4.0.2_TWST_ceo_ivq21_gpt4omini_v2_temp_0_all_batches_output.csv"))

# Codebook v2:
openai_batch_output_to_csv_1(data_dir,
  "241119_4.0.2_TWST_ceo_ivq21_gpt4omini_v2_batch_output", ".jsonl")

openai_batch_output_to_csv_1(data_dir,
                             "241119_4.0.2_TWST_ceo_ivq21_gpt4omini_v3_batch_output", ".jsonl")

openai_batch_output_to_csv_1(data_dir,
                             "241121_4.0.2_TWST_ceo_ivq21_gpt4omini_v5_batch_output_corrected", ".jsonl")

openai_batch_output_to_csv_1(data_dir,
                             "241125_4.0.2_TWST_ceo_ivq21_gpt4omini_v2__temp_0_batch_output", ".jsonl")

jsonl_file <- paste0("data/241125_4.0.2_TWST_ceo_ivq21_gpt4omini_v2_temp_0_batch_output.jsonl")

###
###
openai_batch_output_to_csv_2(data_dir,
                             "241120_4.0.2_TWST_ceo_ivq21_gpt4omini_v4_batch_output", ".jsonl")



###
###
anthropic_batch_output_to_csv_1(data_dir,
                             "241127_4.0.2_TWST_ceo_ivq21_sonnet_35_v2_Temp_0_batch_output", ".jsonl")


sd(df_new$`1`)
sd(df_new$`2`)
sd(df_new$`3`)
sd(df_new$`4`)
sd(df_new$`5`)
sd(df_new$`6`)
sd(df_new$`7`)
sd(df_new$`8`)
sd(df_new$`9`)
sd(df_new$`10`)
sd(df_new$`11`)
sd(df_new$`12`)
sd(df_new$`13`)
sd(df_new$`14`)
sd(df_new$`15`)
sd(df_new$`16`)
sd(df_new$`17`)
sd(df_new$`18`)
sd(df_new$`19`)
sd(df_new$`20`)
sd(df_new$`21`)

sd(ceos_batch_1$Hedonism )
sd(ceos_batch_1$Achievement )
sd(ceos_batch_1$Power )
sd(ceos_batch_1$Security )
sd(ceos_batch_1$Conformity )
sd(ceos_batch_1$Tradition )
sd(ceos_batch_1$Benevolence )
sd(ceos_batch_1$Universalism)
sd(ceos_batch_1$Self_direction)
sd(ceos_batch_1$Stimulation)


# Analyze token usage:

df <- stream_in(file(jsonl_file))

df_new <- df %>%
  as_tibble() %>%
  # Unnest the relevant API output to a simplified structure
  mutate(
    choices = map(response$body$choices, ~ .x[[2]]),  # Extract the first choice
    content = map(choices, ~ fromJSON(.x$content))
  ) %>% 
  mutate(
    original_id = str_extract(custom_id, "^[0-9]{1,}"),
    prompt_tokens = df$response$body$usage$prompt_tokens,
    completitions_tokens = df$response$body$usage$completion_tokens,
    total_tokens = df$response$body$usage$total_tokens,
    costs_gpt_4o_mini_USDC = (prompt_tokens * 7.5 / 1000000) + 
      (completitions_tokens * 30 / 1000000)
  ) %>%
  group_by(original_id) %>% 
  mutate(iteration = row_number()) %>%
  ungroup() %>%
  select(c(custom_id, original_id, iteration, prompt_tokens,
           completitions_tokens, total_tokens, costs_gpt_4o_mini_USDC))

costs_ceo_values_USD = mean(df_new$costs_gpt_4o_mini_USDC) * 20000 / 100
n_tokens_ceo_values_USD = mean(df_new$total_tokens) * 20000
