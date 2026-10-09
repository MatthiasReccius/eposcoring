---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# Technology Stack

**Analysis Date:** 2026-10-09

## Languages

**Primary:**
- Python 3.12 (`requires-python = ">=3.12,<3.14"` in `pyproject.toml`; `.python-version` pins `3.12`) - all pipeline code under `eposcoring/` (dimensions, models, preprocessing, scripts, utils)

**Secondary:**
- R (version referenced as R 4.6.0 in `eposcoring/dimensions/dimension_validation.py`) - PLS-DA / sPLS-DA classification and nested cross-validation in `eposcoring/r/*.R` and validation scripts in `eposcoring/validation/*.R`
- Jupyter notebooks - analysis notebooks `eposcoring/validation/plsda_pipeline_r.ipynb` and `eposcoring/validation/MNLI_model_benchmarking.ipynb`

## Runtime

**Environment:**
- CPython 3.12 (development on Windows 11; bytecode caches are `cpython-312`)
- R 4.6.0 (x64) installed at `C:\Program Files\R\R-4.6.0\bin\x64`, added to `PATH` at runtime by `eposcoring/dimensions/dimension_validation.py`
- Optional GPU/CUDA path via `torch` (device chosen at runtime in `eposcoring/dimensions/epo_dimension.py` and `eposcoring/scripts/run_sentiment_labels.py`)

**Package Manager:**
- `uv` - lockfile `uv.lock` present (committed)
- Local virtual environment at `.venv/` (git-ignored, Windows layout `Lib/site-packages`)
- R: no `renv.lock` found; R packages are loaded ad hoc via `library()` calls

## Frameworks

**Core:**
- PyTorch `torch>=2.10.0` (locked 2.10.0) - tensor computation and model inference in `eposcoring/models/language_model.py`, `eposcoring/dimensions/epo_dimension.py`, `eposcoring/dimensions/semantic_dimension.py`
- Hugging Face Transformers `transformers>=5.3.0` (locked 5.3.0, in optional `gpu` extra) - `AutoModel` / `AutoTokenizer` in `eposcoring/models/language_model.py`; `pipeline("text-classification")` in `eposcoring/scripts/run_sentiment_labels.py`
- spaCy `spacy>=3.8.11` (optional `gpu` extra, locked 3.8.11) - sentence handling via `spacy.lang.en.English` in `eposcoring/preprocessing/documents.py`
- scikit-learn `scikit-learn>=1.8.0` (locked 1.8.0) - classifiers and cross-validation (imported in 14 Python locations)
- pandas `pandas>=3.0.1` (locked 3.0.1) - tabular data handling throughout `eposcoring/`
- NumPy `numpy>=1.26,<2.3` (optional `gpu` extra; locked 2.2.6)
- rpy2 `rpy2>=3.6.7` (locked 3.6.7) - Python-to-R bridge; `importr('mixOmics')` in `eposcoring/dimensions/dimension_validation.py`

**Testing:**
- Not detected. No pytest/unittest configuration or test directory found in the tracked files.

**Build/Dev:**
- setuptools-style project metadata in `pyproject.toml` (project name `p-epo-scoring`, version `0.1.0`); `p_epo_scoring.egg-info/` present
- Jupyter stack: `jupyter>=1.1.1`, `ipywidgets>=8.1.8` (notebook execution in VS Code)
- `matplotlib>=3.10.8` (locked 3.10.8) - plotting in `eposcoring/scripts/plot_lda_results.py` and related scripts
- `tqdm>=4.67.3` - progress bars
- `sentencepiece>=0.2.1` - tokenizer dependency for transformer models
- `python-dotenv>=1.2.2` - `.env` loading (see Configuration)

**R packages (identified via `library()` / `::` calls in `eposcoring/r/` and `eposcoring/validation/`):**
- `mixOmics` - PLS-DA / sPLS-DA (`tune.splsda`, `predict`)
- `reticulate` - calls Python from R (`eposcoring/r/fit_full_space_cv.R`, `eposcoring/validation/260423_epo_validation_inventory.R`)
- `tidyverse` (dplyr, tidyr, purrr, tibble, readr, ggplot2, stringr), `here`, `jsonlite`, `yardstick`, `twinning`, `xtable`, `knitr`, `kableExtra`, `ggtext`, `ggnewscale`
- Linting: `.lintr` configures `lintr` with `line_length_linter = NULL` and `commented_code_linter = NULL`, UTF-8 encoding

## Key Dependencies

**Critical (pinned in `uv.lock`):**
- `anthropic` 0.96.0 (declared `anthropic>=0.96.0`) - Anthropic Python SDK. Declared but no `import anthropic` exists in tracked Python code; Claude batch requests are currently built from R (see `INTEGRATIONS.md`)
- `torch` 2.10.0 - model inference backbone
- `transformers` 5.3.0 - pretrained encoder and classifier loading
- `pandas` 3.0.1 - data frames across the pipeline
- `scikit-learn` 1.8.0 - classical ML and CV
- `rpy2` 3.6.7 - required for the PLS-DA classifier path

**Infrastructure:**
- `kaggle` 2.0.0 (declared `kaggle>=2.0.0`) - dataset download/upload in `eposcoring/utils/kaggle_io.py`
- `pyprojroot` 0.3.0+ - project-root resolution
- `ipywidgets` 8.1.8, `jupyter` 1.1.1 - notebook UI and runner

## Models Used (Hugging Face and other)

- `mrm8488/ModernBERT-base-ft-financial-news-sentiment-analysis` - default sentiment classifier in `eposcoring/scripts/run_sentiment_labels.py` (`MODEL_ID`, alias `mrm8488_b_sa`)
- ModernBERT variants (`modernbert-large`, `modernbert-embed-base`), DistilRoBERTa variants (`distilroberta-base`, `distilroberta-finetuned-financial-news-sentiment-analysis`) - embedding backbones cached under `eposcoring/data/cache_dir/`
- Model fits stored as `eposcoring/data/model_fits/260521_dim_modernbert_l_splsda_pure_categories.rds`
- Model identifiers for LLM-based labeling appear only in R batch-formatting code and are inactive/commented: `claude-opus-4-6`, `claude-sonnet-4-6`

## Configuration

**Environment:**
- `.env` file present at the repository root (git-ignored). Contents are not documented here.
- Kaggle credentials: `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables, or a `kaggle.json` file (`eposcoring/utils/kaggle_io.py`)
- Hugging Face cache location controlled by standard Transformers environment variables (no custom setting detected)
- Device selection: CPU/CUDA chosen at runtime in `eposcoring/dimensions/epo_dimension.py` and `eposcoring/scripts/run_sentiment_labels.py`
- Hard-coded Windows R path in `eposcoring/dimensions/dimension_validation.py` (`C:\Program Files\R\R-4.6.0\bin\x64`)

**Build:**
- `pyproject.toml` - project metadata and dependencies; optional extra `gpu`
- `uv.lock` - locked dependency graph
- `.python-version` - `3.12`
- `.lintr` - R lint configuration
- `.gitignore` - excludes `.venv`, `.env`, `__pycache__`, `*.egg-info`, and data outputs (`eposcoring/data/out`, `in_val`, `out_val`, `temp`, `cache_dir`, `model_fits`, `plots`, `tables`)
- `.vscode/extensions.json` - recommended VS Code extensions

## Platform Requirements

**Development:**
- Windows 11 with Python 3.12, `uv` or pip-compatible venv in `.venv/`
- R 4.6.0 with `mixOmics`, `reticulate`, and tidyverse packages available; `rpy2` must be able to locate R
- GPU optional (CUDA-capable `torch` build recommended for ModernBERT-large embeddings)

**Production:**
- No deployment target detected. The project is a local research pipeline; outputs go to `eposcoring/data/` and Kaggle datasets.

---

*Stack analysis: 2026-10-09*
