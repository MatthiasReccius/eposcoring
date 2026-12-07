---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
<!-- refreshed: 2026-10-09 -->

# Architecture

**Analysis Date:** 2026-10-09

## System Overview

```text
┌─────────────────────────────────────────────────────────────────────┐
│                  Entry points (CLI scripts, notebooks)              │
│  `eposcoring/scripts/run_preprocessing.py`  `run_dimensions.py`      │
│  `eposcoring/scripts/embed_and_cache.py`    `run_sentiment_labels.py`│
│  `eposcoring/validation/*.ipynb`, `eposcoring/validation/*.R`        │
└───────────┬──────────────────────┬──────────────────────┬───────────┘
            │                      │                      │
            ▼                      ▼                      ▼
┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
│ Preprocessing        │ │ Dimension definition │ │ Validation / eval    │
│ `eposcoring/         │ │ `eposcoring/config/  │ │ `eposcoring/         │
│  preprocessing/`     │ │  dimensions.py`      │ │  dimensions/         │
│ (sentencize, filter) │ │ `eposcoring/         │ │  dimension_validation│
└──────────┬───────────┘ │  dimensions/`        │ │  .py`, `scripts/     │
           │             │ (Semantic/EPO objs)  │ │  eval_lda_validation`│
           │             └──────────┬───────────┘ └──────────┬───────────┘
           │                        │                        │
           │                        ▼                        │
           │             ┌──────────────────────┐            │
           │             │ Language model       │◀───────────┘
           │             │ `eposcoring/models/  │
           │             │  language_model.py`  │
           │             └──────────┬───────────┘
           │                        │ embeddings (npz/npy cache)
           ▼                        ▼
┌─────────────────────────────────────────────────────────────────────┐
│ Artifacts on disk: `eposcoring/data/` (cache_dir, model_fits,       │
│ in_val, out_val) — git-ignored except `model_fits` .rds and the     │
│ `.bib` / `.csv` inputs that are tracked                             │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ file handoff (npz/npy/csv/json)
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│ R statistics layer `eposcoring/r/` (mixOmics PLS-DA / sPLS-DA CV)   │
│ called via rpy2 from `dimension_validation.py` or run from R        │
└─────────────────────────────────────────────────────────────────────┘
```

## Pattern Overview

**Overall:** Script-driven research pipeline. There is no service, no web layer, and no database. Python modules form a small library (`eposcoring/`) that is imported by thin CLI scripts and by Jupyter notebooks. Heavy stages (embedding, dimension construction, CV) communicate through files in `eposcoring/data/` rather than through in-memory APIs. A parallel R layer handles the PLS-DA/sPLS-DA classification step.

**Key Characteristics:**
- Library code lives under `eposcoring/`; the `config/` package is imported as a **top-level** package (`from config.dimensions import ...`), so scripts must be run from the repository root with the project root on `sys.path`.
- Configuration is declarative: `eposcoring/config/dimensions.py` holds plain dicts (`SEMANTIC_DIMENSIONS`, `EPO_DIMENSIONS`) that are turned into objects by a factory.
- Object model: `SemanticDimension` is the base class; `EPODimension` subclasses it and adds orthogonalisation against previously built dimensions.
- Caching is by convention-named files: `embed_and_cache.py` builds a run slug from model, layers and concatenation flags and writes `.npz`/`.npy` plus a `.json` sidecar under `eposcoring/data/cache_dir/`.
- Validation logic is large (`dimensions/dimension_validation.py`, ~1500 lines) and is mixed into the library rather than kept under `scripts/`.
- Exploratory analysis is kept in notebooks and R scripts under `eposcoring/validation/`, which hard-code dated filenames (e.g. `260521_...`).

## Layers

**Model wrapper:**
- Purpose: load a Hugging Face transformer and expose embeddings for words, sentences and token spans.
- Location: `eposcoring/models/language_model.py`
- Contains: `TransformersModel` (`transformers` AutoModel + tokenizer, layer selection).
- Depends on: `transformers`, `torch`.
- Used by: `eposcoring/dimensions/semantic_dimension.py`, `eposcoring/dimensions/epo_dimension.py`, `eposcoring/dimensions/dimensions_factory.py`, `eposcoring/scripts/embed_and_cache.py`, `eposcoring/scripts/run_dimensions.py`.

**Dimension objects:**
- Purpose: compute a semantic direction (a transformation vector) from pole statements or tokenised examples, and derive EPO spaces.
- Location: `eposcoring/dimensions/semantic_dimension.py` (base, 172 lines), `eposcoring/dimensions/epo_dimension.py` (744 lines), `eposcoring/dimensions/dimensions_factory.py`.
- Contains: `SemanticDimension` (`__call__`, `get_pole_embedding`, `compute_dimension_vector`, `get_max_min`); `EPODimension` (`analyze_polar_pairs_pca`, `create_epo_space`, `_fit_lda_poles`, `orthogonalize`, `gram_schmidt_orthogonalize`); `build_dimensions()` factory.
- Depends on: model wrapper, `scikit-learn` (PCA, LDA, Ledoit-Wolf), `numpy`, `pandas`.
- Used by: `eposcoring/scripts/run_dimensions.py`, `eposcoring/dimensions/dimension_validation.py`.

**Configuration:**
- Purpose: define every dimension's poles, token templates, layers and orthogonality constraints.
- Location: `eposcoring/config/dimensions.py` (795 lines).
- Contains: `SEMANTIC_DIMENSIONS` and `EPO_DIMENSIONS` dicts plus module-level string constants (`company_tokens`, `mask_token`, `despite_statement`).
- Depends on: nothing.
- Used by: `eposcoring/scripts/run_dimensions.py`, `eposcoring/validation/master.R` (commented-out reticulate import). Ordering matters: names referenced in `make_orthogonal_to` must be defined first.

**Preprocessing:**
- Purpose: turn raw CSV documents into sentence-level chunks with boilerplate removed.
- Location: `eposcoring/preprocessing/documents.py`.
- Contains: `prepare_documents()`, `sentencize()`, `exclude_boilerplate()`; uses `spacy.lang.en` for sentence splitting.
- Depends on: `pandas`, `spacy`, `tqdm`.
- Used by: `eposcoring/scripts/run_preprocessing.py`.

**Embedding cache:**
- Purpose: compute expensive embeddings once and reuse them.
- Location: `eposcoring/scripts/embed_and_cache.py`.
- Contains: `make_run_slug()`, `embed_and_cache_polar_pairs()` (writes `.npz`), `embed_and_cache_cv_sentences()` (writes `.npy`).
- Depends on: `TransformersModel`, `numpy`, `pandas`.
- Used by: the notebook `eposcoring/validation/plsda_pipeline_r.ipynb` and the R layer (`eposcoring/r/fit_full_space_cv.R` reads the `.npz`/`.npy` outputs through `reticulate`). Not imported by the `dimensions/` package; `epo_dimension.py` reads cv CSVs directly (~line 331) and bypasses this module.

**Validation and evaluation:**
- Purpose: fit the EPO space under cross-validation, select polar pairs, bootstrap balanced accuracy and evaluate on held-out test sets.
- Location: `eposcoring/dimensions/dimension_validation.py` (library), `eposcoring/scripts/eval_lda_validation.py` (evaluation tables and metrics), `eposcoring/scripts/plot_lda_results.py` (plots and ipywidgets UI), `eposcoring/scripts/eval_lda_validation.py` is also imported by `dimension_validation.py`.
- Depends on: sklearn, matplotlib, and `rpy2` for PLS-DA/sPLS-DA (see R bridge below).

**R statistical layer:**
- Purpose: PLS-DA / sPLS-DA cross-validation with mixOmics and nested CV for zero-shot label maps.
- Location: `eposcoring/r/fit_full_space_cv.R` (`run_plsda_cv`), `eposcoring/r/nested_cv_zeroshot.R` (`run_zeroshot_nested_cv`, `load_label_maps_json`), `eposcoring/r/utils.R` (`stratified_kfold`, `balanced_accuracy`, `make_label_map`, `oversample_minority`).
- Depends on: `here`, `reticulate` (for `np$load`), `mixOmics`.
- Used by: `eposcoring/validation/master.R` (sources the R files); from Python via `rpy2` in `eposcoring/dimensions/dimension_validation.py`.

**External data / Kaggle I/O:**
- Purpose: optionally push and pull pickled artifacts to a Kaggle dataset.
- Location: `eposcoring/utils/kaggle_io.py` (`download_dataset`, `upload_dataset`).
- Used by: `eposcoring/scripts/run_preprocessing.py`, `eposcoring/scripts/run_dimensions.py` (only when `--upload` is passed).

## Data Flow

### Dimension build path (main pipeline)

1. CSV documents are sentencized: `eposcoring/scripts/run_preprocessing.py` calls `prepare_documents()` in `eposcoring/preprocessing/documents.py` and pickles the result to a path given by `--output`.
2. A `TransformersModel` is loaded from a Hugging Face path (`eposcoring/models/language_model.py`, default `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` in `run_dimensions.py`).
3. `eposcoring/scripts/run_dimensions.py` reads `SEMANTIC_DIMENSIONS` and `EPO_DIMENSIONS` from `config/dimensions.py`.
4. `build_dimensions()` in `eposcoring/dimensions/dimensions_factory.py` builds all `SemanticDimension` objects first, then `EPODimension` objects, resolving `make_orthogonal_to` by name.
5. The resulting dict of objects is pickled to `--output`.

### Embedding and cache path

1. `embed_and_cache.py` derives a run slug (`make_run_slug`) from model name, layers and concatenation.
2. Polar-pair embeddings go to `eposcoring/data/cache_dir/<dim>__<slug>__polar.npz` (+ `.json`); CV sentence embeddings go to `eposcoring/data/cache_dir/cv__<slug>__<csv_stem>.npy` (+ `.json`).
3. Cache hits are checked before recomputation (`np.load` in `embed_and_cache.py`); `cache_dir/Temp/` holds older experimental caches.

### Validation path (PLS-DA / sPLS-DA)

1. `dimension_validation.fit_full_space_cv()` (or the notebook / R script) loads the polar `.npz` and CV `.npy`/`.csv`.
2. The classifier runs either in Python (`lda`, `qda`, `lda_direct`, `qda_direct`) or in R via `rpy2` when `classifier` is `plsda` or `splsda`.
3. Results are written to `eposcoring/data/out_val/` (CSV) and models to `eposcoring/data/model_fits/*.rds`.

**State Management:**
- No global runtime state beyond module-level constants in `config/dimensions.py` and the `os.environ['PATH']` mutation inside `dimension_validation.py` (see Architectural Constraints).
- Persistent state is entirely file-based.

## Key Abstractions

**`TransformersModel`:**
- Purpose: thin wrapper over a Hugging Face model used by every dimension.
- Examples: `eposcoring/models/language_model.py`
- Pattern: constructor loads weights; methods return numpy embeddings per layer.

**`SemanticDimension`:**
- Purpose: a direction in embedding space defined by two poles, each built from tokenised template sentences (`tokens_pos`, `tokens_neg`).
- Examples: `eposcoring/dimensions/semantic_dimension.py`; instances from `SEMANTIC_DIMENSIONS` in `eposcoring/config/dimensions.py`.
- Pattern: callable object (`__call__`) that computes and caches its vector; `get_max_min` exposes the projection range.

**`EPODimension`:**
- Purpose: a `SemanticDimension` built from polar pairs (`polar_cats`, `polar_pairs`, `polar_pair_names`) whose vector is orthogonalised against other dimensions (`make_orthogonal_to`), via `ortho_method` = `"averaging"` or `"pca"`, or Gram-Schmidt.
- Examples: `eposcoring/dimensions/epo_dimension.py`; config entries such as `epo_dim_pca` in `eposcoring/config/dimensions.py`.
- Pattern: inheritance. `create_epo_space()` returns the space consumed by the validation code.

**Dimension configuration dict:**
- Purpose: decouple parameters from code.
- Examples: `SEMANTIC_DIMENSIONS`, `EPO_DIMENSIONS` in `eposcoring/config/dimensions.py`.
- Pattern: plain `dict` keyed by dimension name; `build_dimensions()` copies entries (`copy` is imported) before construction.

## Entry Points

**Preprocessing CLI:**
- Location: `eposcoring/scripts/run_preprocessing.py`
- Triggers: `python eposcoring/scripts/run_preprocessing.py --input ... --doc_column ... --id_column ... --output ...`
- Responsibilities: CSV to sentencized pickle; optional Kaggle upload.

**Dimension build CLI:**
- Location: `eposcoring/scripts/run_dimensions.py`
- Triggers: `python eposcoring/scripts/run_dimensions.py --output ... [--semantic_only] [--upload]`
- Responsibilities: load model, build all dimensions, pickle them.

**Embedding cache:**
- Location: `eposcoring/scripts/embed_and_cache.py` (functions, no `__main__` block; called from notebooks or other scripts).
- Triggers: imported and called from validation code.

**Sentiment labelling:**
- Location: `eposcoring/scripts/run_sentiment_labels.py`
- Triggers: `python eposcoring/scripts/run_sentiment_labels.py` (argparse in `__main__`).
- Responsibilities: runs a HF `pipeline` over a CSV and writes labels.

**Notebooks and R scripts (analysis entry points):**
- Location: `eposcoring/validation/plsda_pipeline_r.ipynb`, `eposcoring/validation/MNLI_model_benchmarking.ipynb`, `eposcoring/validation/master.R`, and the dated `260423_*.R` / `260429_*.R` scripts.
- Triggers: run manually in order; `master.R` is mostly commented-out driver code.

**Root stub:**
- Location: `main.py` (prints a placeholder message; not part of the pipeline).

## Architectural Constraints

- **Threading:** Single-threaded, synchronous scripts. Parallelism only inside libraries (torch, sklearn).
- **Global state:** `eposcoring/config/dimensions.py` defines module-level dicts and constants that are shared by all importers. `eposcoring/dimensions/dimension_validation.py` mutates `os.environ['PATH']` at call time to prepend a hard-coded Windows R install path (`C:\Program Files\R\R-4.6.0\bin\x64`) before importing rpy2.
- **Circular imports:** No import cycle found among the core modules, but there is a layering inversion: `eposcoring/dimensions/dimension_validation.py` imports from `eposcoring/scripts/eval_lda_validation.py`, so library code depends on a script module.
- **Import root:** `config.dimensions` is imported without the `eposcoring.` prefix (`run_dimensions.py`, `dimensions_factory.py` docstring). Running outside the repo root breaks this import.
- **Stale references:** `eposcoring/dimensions/dimensions_factory.py` docstring refers to `eposcoring.dimensions.factory`, which does not exist; the file is `dimensions_factory.py`. `eposcoring/scripts/run_scoring.py` is absent from the working tree (uncommitted deletion), so no scoring entry point is present.
- **Nested repository:** `eposcoring/.claude/worktrees/keen-babbage/` contains its own `.git` and LICENSE. It is not part of the package architecture.

## Anti-Patterns

### Hard-coded local paths in library code

**What happens:** `eposcoring/dimensions/dimension_validation.py` (around line 311) hard-codes `C:\Program Files\R\R-4.6.0\bin\x64` and writes it into `PATH`.
**Why it's wrong:** the code fails on any other machine or OS and mutates process environment as a side effect.
**Do this instead:** read the R home from configuration or the `R_HOME` environment variable, and only modify `PATH` when the R binary is not already resolvable.

### Dated filenames as configuration

**What happens:** data and cache files embed run dates (`260521_label_data_out_cv_pure_categories.csv`), and R code hard-codes these names (see `eposcoring/validation/master.R`).
**Why it's wrong:** changing a dataset or model requires editing many call sites and notebooks.
**Do this instead:** pass the file stem or a run slug as a parameter, as `make_run_slug()` in `eposcoring/scripts/embed_and_cache.py` already does for embeddings.

### Validation code inside the library

**What happens:** `eposcoring/dimensions/dimension_validation.py` (1524 lines) contains plotting, nested CV, bootstrap and file I/O, and imports `eposcoring/scripts/eval_lda_validation.py`.
**Why it's wrong:** library modules depend on script modules, and the dependency direction is inverted.
**Do this instead:** move shared evaluation helpers (`_build_eval_table`, `compute_metrics`) into a module under `eposcoring/` that is not in `scripts/`, and keep `scripts/` as thin CLIs.

## Error Handling

**Strategy:** Fail fast with exceptions. Validation of arguments raises `ValueError` (for example the classifier name check in `dimension_validation.py`). Scripts do not catch exceptions.

**Patterns:**
- Argument validation through `argparse` `required=True` in each CLI script.
- Missing-key handling via `pd.isna` checks in `eval_lda_validation.py` (`_build_eval_table`).

## Cross-Cutting Concerns

**Logging:** `print()` statements in CLI scripts; no `logging` module configuration detected.
**Validation:** Input CSV columns are checked through pandas column lookups (`_resolve_cat_columns` in `eposcoring/scripts/eval_lda_validation.py`).
**Authentication:** Only for Kaggle (`eposcoring/utils/kaggle_io.py`, via the `kaggle` package and its credential file); the Hugging Face model download is unauthenticated for public models.

---

*Architecture analysis: 2026-10-09*
