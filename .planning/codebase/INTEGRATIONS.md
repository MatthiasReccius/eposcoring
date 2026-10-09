---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# External Integrations

**Analysis Date:** 2026-10-09

## APIs & External Services

**Kaggle:**
- Purpose: download input datasets and upload pipeline outputs as Kaggle datasets
- SDK/Client: `kaggle` 2.0.0 (`kaggle.api.kaggle_api_extended.KaggleApi`), wrapped in `eposcoring/utils/kaggle_io.py` (`download_dataset`, `upload_dataset`)
- Callers: `eposcoring/scripts/run_preprocessing.py` and `eposcoring/scripts/run_dimensions.py` (optional `--kaggle_dataset` flag)
- Auth: `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables, or `kaggle.json` in the user profile `.kaggle` directory

**Anthropic (Claude) API:**
- Purpose: LLM-based labeling/validation of EPO statements (batch JSONL requests built for `claude-opus-4-6` and `claude-sonnet-4-6`)
- SDK/Client: `anthropic` 0.96.0 is declared in `pyproject.toml` but not imported by tracked Python code. Batch request files are formatted in R in `eposcoring/validation/260420_epo_validation_claude_formatting.R` and `eposcoring/validation/260429_epo_validation_manual_formatting.R`; the creation functions are currently commented out.
- Auth: API key expected via environment (`.env`, git-ignored); the key itself is not referenced in tracked code
- Output consumed by: `eposcoring/validation/260423_epo_validation_claude_results_formatting.R`

**Hugging Face Hub:**
- Purpose: download pretrained models and tokenizers
- SDK/Client: `transformers` (`AutoModel`, `AutoTokenizer`, `pipeline`) in `eposcoring/models/language_model.py` and `eposcoring/scripts/run_sentiment_labels.py`
- Models: `mrm8488/ModernBERT-base-ft-financial-news-sentiment-analysis`, ModernBERT and DistilRoBERTa embedding models (paths passed as `model_path` / `--model-id`)
- Auth: anonymous for public models; a Hugging Face token is only needed for gated models (none identified)
- Local cache: `eposcoring/data/cache_dir/`

**R CRAN/mixOmics bridge:**
- Purpose: PLS-DA / sPLS-DA classification with nested CV
- Client: `rpy2` 3.6.7 (`importr('mixOmics')`) in `eposcoring/dimensions/dimension_validation.py`; `reticulate` on the R side (`eposcoring/r/fit_full_space_cv.R`, `eposcoring/r/nested_cv_zeroshot.R`)
- Not a network service; local R 4.6.0 installation at `C:\Program Files\R\R-4.6.0\bin\x64`

## Data Storage

**Databases:**
- None detected. No SQL, NoSQL, or ORM usage in tracked code.

**File Storage:**
- Local filesystem only
  - Inputs: `eposcoring/data/in_val/` (CSV, TXT such as `260309_claude_epo_validation.csv`, `260318_epo_agency_statements_original.txt`)
  - Outputs: `eposcoring/data/out/`, `eposcoring/data/out_val/`, `eposcoring/data/plots/`, `eposcoring/data/tables/`, `eposcoring/data/temp/`
  - Model artifacts: `eposcoring/data/model_fits/` (`.rds`), bibliography `eposcoring/data/eposcoring.bib`
  - Embedding and CV caches: `eposcoring/data/cache_dir/` (`.npy`, `.npz`, `.json`)
  - Serialized Python objects: `pickle` usage in pipeline scripts
- Remote file storage: Kaggle datasets (see above)

**Caching:**
- Filesystem cache of embeddings and CV results in `eposcoring/data/cache_dir/`, populated by `eposcoring/scripts/embed_and_cache.py`
- Hugging Face model cache (default user cache directory)

## Authentication & Identity

**Auth Provider:**
- None. The project does not authenticate end users.
- Service credentials: Kaggle (`KAGGLE_USERNAME`/`KAGGLE_KEY`) and Anthropic API key, both expected from the environment or `.env`.

## Monitoring & Observability

**Error Tracking:**
- None detected

**Logs:**
- `print()` statements to stdout (e.g., Kaggle authentication and upload progress in `eposcoring/utils/kaggle_io.py`); `traceback` used for error reporting in pipeline code
- Notebook outputs stored in `.ipynb` files

## CI/CD & Deployment

**Hosting:**
- Not applicable. Local execution on Windows.

**CI Pipeline:**
- None detected (no `.github/workflows`, no CI config tracked)

## Environment Configuration

**Required env vars:**
- `KAGGLE_USERNAME`, `KAGGLE_KEY` - Kaggle dataset transfer (or `kaggle.json`)
- Anthropic API key variable - only required when running Claude batch submission (variable name not present in tracked code)
- `.env` is loaded via `python-dotenv` (`python-dotenv>=1.2.2`); its contents were intentionally not read

**Secrets location:**
- `.env` at the repository root (git-ignored)
- Kaggle `kaggle.json` in the user profile

## Webhooks & Callbacks

**Incoming:**
- None

**Outgoing:**
- None. Kaggle and Anthropic calls are client-initiated; no webhook endpoints are defined.

---

*Integration audit: 2026-10-09*
