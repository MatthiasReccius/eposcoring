---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# Codebase Structure

**Analysis Date:** 2026-10-09

## Directory Layout

```
P_EPO_Scoring_claudecode/                  # repo root (run all scripts from here)
├── main.py                                # placeholder "Hello" entry point, not used by the pipeline
├── pyproject.toml                         # project metadata; deps (uv); gpu optional extra
├── uv.lock                                # locked dependency versions
├── .python-version                        # 3.12
├── .lintr                                 # R lint configuration
├── .Rhistory                              # R session history (root copy)
├── .gitignore                             # ignores data outputs, caches, .venv, .env
├── LICENSE
├── README.md                              # empty
├── _Feedback/                             # empty directory
├── .planning/codebase/                    # generated codebase maps (this document)
├── .claude/                               # Claude Code / GSD tooling config (not pipeline code)
└── eposcoring/                            # the package and all analysis assets
    ├── __init__.py                        # empty package marker
    ├── config/                            # declarative dimension definitions
    ├── dimensions/                        # SemanticDimension / EPODimension and validation
    ├── models/                            # Hugging Face model wrapper
    ├── preprocessing/                     # sentencizing and boilerplate filtering
    ├── scripts/                           # CLI entry points and evaluation/plot helpers
    ├── utils/                             # Kaggle upload/download helpers
    ├── r/                                 # R mixOmics CV code (sourced or called via rpy2)
    ├── validation/                        # notebooks and dated R analysis scripts
    ├── data/                              # inputs, caches, fitted models, outputs
    └── .claude/worktrees/keen-babbage/    # nested git worktree (not package code)
```

## Directory Purposes

**`eposcoring/config/`:**
- Purpose: parameter definitions for every dimension.
- Contains: `dimensions.py` (795 lines) with `SEMANTIC_DIMENSIONS`, `EPO_DIMENSIONS`, and template constants (`company_tokens`, `mask_token`, `despite_statement`).
- Key files: `eposcoring/config/dimensions.py`
- No `__init__.py`: imported as `config.dimensions` from the repo root.

**`eposcoring/dimensions/`:**
- Purpose: dimension objects, factory and validation.
- Contains: base and EPO classes, factory, and the validation library.
- Key files:
  - `eposcoring/dimensions/semantic_dimension.py` (base class, 172 lines)
  - `eposcoring/dimensions/epo_dimension.py` (EPO space, orthogonalisation, 744 lines)
  - `eposcoring/dimensions/dimensions_factory.py` (`build_dimensions()`)
  - `eposcoring/dimensions/dimension_validation.py` (CV, polar-pair selection, bootstrap, plots; 1524 lines)
- Has `__init__.py` (empty).

**`eposcoring/models/`:**
- Purpose: model loading.
- Key files: `eposcoring/models/language_model.py` (`TransformersModel`).

**`eposcoring/preprocessing/`:**
- Purpose: document-to-sentence conversion.
- Key files: `eposcoring/preprocessing/documents.py` (`prepare_documents`, `sentencize`, `exclude_boilerplate`).

**`eposcoring/scripts/`:**
- Purpose: runnable CLIs and helpers that are imported by the library.
- Contains:
  - `run_preprocessing.py` (CLI: CSV to pickle)
  - `run_dimensions.py` (CLI: build dimensions to pickle)
  - `run_sentiment_labels.py` (CLI: HF sentiment pipeline over a CSV)
  - `embed_and_cache.py` (embedding cache functions, no CLI)
  - `eval_lda_validation.py` (evaluation tables and metrics; imported by `dimension_validation.py`)
  - `plot_lda_results.py` (matplotlib / ipywidgets plots)
- `run_scoring.py` is not present on disk (uncommitted deletion in the working tree).

**`eposcoring/utils/`:**
- Purpose: external storage I/O.
- Key files: `eposcoring/utils/kaggle_io.py` (`download_dataset`, `upload_dataset`).

**`eposcoring/r/`:**
- Purpose: R implementation of PLS-DA / sPLS-DA cross-validation and nested CV.
- Key files:
  - `eposcoring/r/fit_full_space_cv.R` (`run_plsda_cv`)
  - `eposcoring/r/nested_cv_zeroshot.R` (`run_zeroshot_nested_cv`, `load_label_maps_json`)
  - `eposcoring/r/utils.R` (shared helpers)
- Sourced by: `eposcoring/validation/260423_epo_validation_plots.R` via `here::here(...)`.

**`eposcoring/validation/`:**
- Purpose: analysis notebooks and dated R scripts. Not importable library code.
- Contains:
  - `plsda_pipeline_r.ipynb`, `MNLI_model_benchmarking.ipynb`
  - `master.R` (mostly commented driver code)
  - `260420_epo_validation_claude_formatting.R`, `260423_epo_validation_claude_results_formatting.R`, `260423_epo_validation_inventory.R`, `260423_epo_validation_manual_results_rough_analysis.R`, `260423_epo_validation_manual_split.R`, `260423_epo_validation_plots.R` (1742 lines), `260429_epo_validation_manual_formatting.R`
  - `.Rhistory`

**`eposcoring/data/`:**
- Purpose: all inputs, caches and outputs. Git-ignored except where noted.
- Subdirectories:
  - `in_val/`: validation inputs (CSV, JSONL of Claude labels, prompt and instruction text files). Git-ignored by rule `eposcoring/data/in_val`, but present on disk.
  - `cache_dir/`: embedding caches (`.npz`/`.npy` + `.json` sidecars). Includes `cache_dir/Temp/`.
  - `model_fits/`: fitted R models (`.rds`). Git-ignored by rule, but one `.rds` is tracked: `eposcoring/data/model_fits/260521_dim_modernbert_l_splsda_pure_categories.rds`.
  - `out_val/`, `out/`, `temp/`, `plots/`, `tables/`: outputs (git-ignored; referenced by scripts and notebooks, may not exist on disk).
  - Tracked data: `eposcoring/data/eposcoring.bib` (bibliography), `eposcoring/data/model_fits/260521_dim_modernbert_l_splsda_pure_categories.rds`.

**`.planning/codebase/`:**
- Purpose: generated codebase reference documents for GSD commands.

## Key File Locations

**Entry Points:**
- `eposcoring/scripts/run_preprocessing.py`: CSV to sentencized pickle
- `eposcoring/scripts/run_dimensions.py`: build semantic and EPO dimensions
- `eposcoring/scripts/run_sentiment_labels.py`: sentiment labelling CLI
- `main.py`: placeholder, not part of the pipeline

**Configuration:**
- `eposcoring/config/dimensions.py`: dimension definitions
- `pyproject.toml`: dependencies and Python version constraint (`>=3.12,<3.14`)
- `.python-version`: `3.12`
- `.lintr`: R lint rules
- `.vscode/extensions.json`: editor recommendations
- `.env` (exists at repo root; contains secrets, not read)

**Core Logic:**
- `eposcoring/dimensions/epo_dimension.py`: EPO space construction
- `eposcoring/dimensions/dimension_validation.py`: validation and CV
- `eposcoring/models/language_model.py`: embedding model wrapper

**Testing:**
- No test directory or test files detected. Validation is performed through the scripts in `eposcoring/validation/`.

## Naming Conventions

**Files:**
- Python modules: `snake_case.py` (`dimension_validation.py`, `embed_and_cache.py`).
- Dated analysis files: `YYMMDD_<topic>.R` or `YYMMDD_<topic>.ipynb` (e.g. `260423_epo_validation_plots.R`). The date prefix is the authoring date, and file-stem dates are also embedded in data artifacts (`260521_label_data_out_cv_pure_categories.csv`).
- Cache files: `<kind>__<run_slug>__<stem>.<ext>` where kind is `cv` or `epo_dim_*` and the run slug is built by `make_run_slug()` (for example `cv__modernbert-large__L-1__concat__260521_label_data_out_cv_pure_categories.npy`).
- Model fits: `YYMMDD_dim_<model>_<classifier>_<variant>.rds`.
- Validation inputs: `instructions_<Dimension>.md`, `prompt_epo_<dimension>_v<N>.txt`, `*_epo_validation_<dim>_claude_v<N>.jsonl`.

**Directories:**
- Lowercase, single-word names (`config`, `models`, `scripts`, `utils`, `r`, `validation`, `data`).

**Dimension names:**
- Config keys use the prefix `dim_` for semantic dimensions (`dim_confidence_concern`) and `epo_dim_` for EPO dimensions (`epo_dim_pca`, `epo_dim_ablate`).

**Identifiers in code:**
- Functions and variables: `snake_case`. Classes: `PascalCase` (`TransformersModel`, `SemanticDimension`, `EPODimension`).
- Module-level constants: `UPPER_SNAKE_CASE` (`SEMANTIC_DIMENSIONS`, `EPO_DIMENSIONS`, `MODEL_ID`, `CSV_PATH`).
- R functions: `snake_case` with `.` prefix for internal closures (`.fit_model`, `.inner_cv`).

## Where to Add New Code

**New semantic or EPO dimension:**
- Definition: add an entry to `SEMANTIC_DIMENSIONS` or `EPO_DIMENSIONS` in `eposcoring/config/dimensions.py`. If it is orthogonalised, place it after the dimensions it references.
- Class changes, if needed: `eposcoring/dimensions/semantic_dimension.py` or `eposcoring/dimensions/epo_dimension.py`.

**New dimension computation or orthogonalisation method:**
- Implementation: `eposcoring/dimensions/epo_dimension.py` (add a method next to `orthogonalize` / `gram_schmidt_orthogonalize`).
- Factory wiring: `eposcoring/dimensions/dimensions_factory.py`.

**New validation or CV metric:**
- Implementation: `eposcoring/dimensions/dimension_validation.py` for CV and bootstrap logic; `eposcoring/scripts/eval_lda_validation.py` for metrics tables.
- Tests: no test location exists. If tests are added, create `tests/` at the repo root and use `eposcoring.` imports.

**New CLI script:**
- Implementation: `eposcoring/scripts/<verb>_<noun>.py` with `parse_args()` and `main()` and `if __name__ == "__main__":`, following `eposcoring/scripts/run_dimensions.py`.

**New language model wrapper or embedding path:**
- Implementation: `eposcoring/models/` (wrapper) and `eposcoring/scripts/embed_and_cache.py` (caching).

**New preprocessing step:**
- Implementation: `eposcoring/preprocessing/documents.py`.

**New R analysis:**
- Shared R helpers: `eposcoring/r/utils.R`; CV functions: `eposcoring/r/`.
- One-off analysis: a dated script in `eposcoring/validation/` (`YYMMDD_<topic>.R`).

**Utilities:**
- Shared Python helpers: `eposcoring/utils/`.
- Shared R helpers: `eposcoring/r/utils.R`.

## Special Directories

**`eposcoring/data/`:**
- Purpose: inputs, caches, model fits and outputs.
- Generated: Yes (caches, outputs, model fits).
- Committed: Partly. Most subdirectories are git-ignored; `eposcoring/data/eposcoring.bib` and one `.rds` under `model_fits/` are tracked.

**`eposcoring/data/cache_dir/`:**
- Purpose: embedding caches keyed by run slug.
- Generated: Yes (by `eposcoring/scripts/embed_and_cache.py`).
- Committed: No (git-ignored).

**`eposcoring/data/model_fits/`:**
- Purpose: fitted R models.
- Generated: Yes (by the R / notebook pipeline).
- Committed: Partly (see above).

**`eposcoring/.claude/worktrees/keen-babbage/`:**
- Purpose: nested git worktree created by Claude Code tooling.
- Generated: Yes.
- Committed: Not part of this repository's tracked content (it has its own `.git`).

**`.venv/` and `p_epo_scoring.egg-info/`:**
- Purpose: local virtual environment and packaging metadata.
- Generated: Yes.
- Committed: No (git-ignored).

**`.planning/`:**
- Purpose: GSD planning and codebase documents.
- Generated: Yes.

---

*Structure analysis: 2026-10-09*
