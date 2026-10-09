---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# Coding Conventions

**Analysis Date:** 2026-10-09

## Languages in Use

- Python 3.12 (`.python-version`, `pyproject.toml` `requires-python = ">=3.12,<3.14"`): all package code under `eposcoring/`.
- R: analysis and validation scripts in `eposcoring/r/` (shared helpers and CV pipeline) and `eposcoring/validation/` (`master.R` and dated `YYMMDD_epo_validation_*.R` scripts).
- Jupyter notebooks: `eposcoring/validation/plsda_pipeline_r.ipynb`, `eposcoring/validation/MNLI_model_benchmarking.ipynb`.

Python and R conventions differ. Follow the convention of the language of the file you edit.

## Naming Patterns

**Python files and modules:**
- `snake_case.py`, descriptive nouns or verb phrases: `dimensions_factory.py`, `semantic_dimension.py`, `kaggle_io.py`, `run_dimensions.py`, `embed_and_cache.py`.
- Script entry points use a `run_` prefix: `eposcoring/scripts/run_dimensions.py`, `eposcoring/scripts/run_preprocessing.py`, `eposcoring/scripts/run_sentiment_labels.py`.
- Analysis scripts use a verb or noun describing the action: `eval_lda_validation.py`, `plot_lda_results.py`.

**Python functions:**
- `snake_case`: `build_dimensions`, `optimize_n_pca_components`, `download_dataset`, `upload_dataset`, `prepare_documents`.
- Module-private helpers are prefixed with a single underscore: `_get_api` (`eposcoring/utils/kaggle_io.py`), `_score_with_space`, `_flatten_metrics`, `_embed_all_polar_pairs`, `_accept_drop` (`eposcoring/dimensions/dimension_validation.py`).
- Private module constants use an underscore prefix: `_SKL_KW = dict(average="weighted", zero_division=0)` in `eposcoring/dimensions/epo_dimension.py`.

**Python classes:**
- `PascalCase`: `TransformersModel` (`eposcoring/models/language_model.py`), `SemanticDimension` and `EPODimension` (`eposcoring/dimensions/`).

**Python variables and parameters:**
- `snake_case`. Abbreviations are common in the scientific code: `sent_pos`, `sent_neg`, `tokens_pos`, `epo_vec_list`, `n_splits`, `best_k`.
- Loop-local throwaway names are short: `ti`, `vi`, `K`, `p`, `l`.
- Dimension names use a prefix convention: semantic dimensions are `dim_*` (e.g. `dim_confidence_concern` in `eposcoring/config/dimensions.py`), EPO dimensions are `epo_dim_*` (e.g. `epo_dim_pca` in `eposcoring/validation/master.R`).

**Constants:**
- Module-level configuration dictionaries and strings are `UPPER_SNAKE_CASE`: `SEMANTIC_DIMENSIONS`, `EPO_DIMENSIONS` (`eposcoring/config/dimensions.py`).
- Other module-level string constants in that file are `snake_case`: `company_tokens`, `mask_token`, `despite_statement`. Keep this split: `UPPER_SNAKE_CASE` only for the exported config dicts.

**R:**
- Functions and variables use `snake_case`: `stratified_kfold`, `balanced_accuracy`, `make_label_map` (`eposcoring/r/utils.R`), `fit_full_space_cv` (`eposcoring/r/fit_full_space_cv.R`).
- Data-file names carry a date prefix: `260423_epo_validation_manual_split.R`, `260429_epo_validation_manual_formatting.R`. Follow the `YYMMDD_` pattern for new dated analysis scripts in `eposcoring/validation/`.

## Code Style

**Python formatting:**
- No formatter configuration is committed (no `pyproject.toml` `[tool.black]`/`[tool.ruff]`, no `.flake8`, no `.editorconfig`). Code is hand-formatted.
- Indentation: 4 spaces.
- Line length is not enforced. Most lines stay under ~100 characters, but some CLI help strings and config lines run longer (`eposcoring/scripts/run_dimensions.py`).
- Double quotes dominate for strings. Single quotes appear in some modules (`eposcoring/dimensions/dimension_validation.py`), so match the file you are editing.
- Two blank lines between top-level definitions in newer modules (`eposcoring/scripts/run_dimensions.py`), one blank line in others (`eposcoring/dimensions/epo_dimension.py`). Prefer two.

**Python linting:**
- Not configured. No ruff, flake8, pylint, or mypy config is committed.
- Do not introduce a linter config as a side effect of an unrelated change. If linting is added, do it as its own change.

**R linting:**
- `.lintr` at repo root:
  ```r
  linters   <- linters_with_defaults(
    line_length_linter = NULL,
    commented_code_linter = NULL
  )
  encoding <- "UTF-8"
  ```
- Line-length and commented-code linters are disabled. The default `lintr` linters are active otherwise (for example, `<-` assignment is enforced by the default `assignment_linter`).

**R style:**
- Assignment uses `<-` (176 occurrences in `eposcoring/r/*.R` and `eposcoring/validation/*.R` combined). Use `=` only inside function call arguments.
- Section banners separate blocks in helper files:
  ```r
  # ---------------------------------------------------------------------------
  # stratified_kfold
  #   Mirrors sklearn.model_selection.StratifiedKFold(shuffle=True, random_state=seed).
  # ---------------------------------------------------------------------------
  ```
  Follow this pattern in `eposcoring/r/utils.R`.
- Package loading at the top of scripts with `library()`: `mixOmics`, `reticulate`, `ggplot2`, `here`, `jsonlite`, `tidyverse`.
- File paths are built with `here::here()`, relative to the project root, not with hard-coded absolute paths:
  ```r
  data_dir <- here("eposcoring/data")
  code_dir <- here("eposcoring")
  ```
- Python modules are imported from R through `reticulate::import_from_path()` (see `eposcoring/validation/master.R`).

**Documentation in R:**
- Helpers use an explanatory comment block above each function, not roxygen (`#'` is not used anywhere in the repo).

## Import Organization

**Python order (observed):**
1. Standard library: `argparse`, `pickle`, `os`, `json`, `copy`, `collections`, `traceback`.
2. Third-party: `numpy`, `pandas`, `torch`, `transformers`, `sklearn`, `kaggle`.
3. Project imports: `from eposcoring.models.language_model import TransformersModel`.
4. Project config: `from config.dimensions import SEMANTIC_DIMENSIONS, EPO_DIMENSIONS`.

Not every file follows this exactly. Some put `typing` before `torch`. Keep the stdlib / third-party / project grouping when adding imports.

**Path aliases:** None. Imports are absolute from the `eposcoring` package (`from eposcoring.dimensions.semantic_dimension import SemanticDimension`). Note that `scripts/run_dimensions.py` imports `config.dimensions` without the `eposcoring.` prefix, so that script must be run with `eposcoring/` on `sys.path`. Do not copy that form into new code. Use `from eposcoring.config.dimensions import ...`.

**Package layout:** `__init__.py` files are present but empty (`eposcoring/__init__.py`, `eposcoring/dimensions/__init__.py`). Do not add barrel re-exports unless there is a reason.

## Type Hints

- Partial. Public functions in newer modules use hints: `build_dimensions(language_model, semantic_config: dict, epo_config: Optional[dict] = None) -> dict` (`eposcoring/dimensions/dimensions_factory.py`), `download_dataset(dataset: str, output_dir: str, unzip: bool = True) -> None` (`eposcoring/utils/kaggle_io.py`).
- Older modules use `typing.Optional`, `typing.List` (`eposcoring/dimensions/epo_dimension.py`, `eposcoring/preprocessing/documents.py`). Use `Optional[...]` / `List[...]` for consistency inside a module that already uses them, and built-in generics (`list[str]`, `dict`) for new modules that already do so.
- Hints are not checked. No mypy configuration.

## Docstrings

**Style:** Google-style `Args:` / `Returns:` / `Raises:` sections with triple double quotes.

Example from `eposcoring/dimensions/dimensions_factory.py`:

```python
def build_dimensions(...) -> dict:
    """Builds and returns a dict of computed dimension objects.

    Args:
        language_model: An instance of TransformersModel.
        ...

    Returns:
        A dict mapping dimension names to computed dimension objects.

    Raises:
        KeyError: If a dimension name referenced in 'make_orthogonal_to'
            has not been built yet.
    """
```

**Classes:** The docstring describes the purpose and lists attributes under `Attributes:` (see `TransformersModel` and `SemanticDimension`). Keep attribute lists in sync with the constructor. `SemanticDimension` currently lists `self.token_n_pos` twice (once for the negative pole); correct it when you touch that class.

**Module docstrings:** Used for scripts and configuration. `eposcoring/dimensions/dimensions_factory.py` and `eposcoring/config/dimensions.py` open with a usage block or purpose statement. Add one to every new script.

**Comments:** Inline comments explain intent in lowercase or sentence case. Commented-out code is common in R and in the `master.R` run script. Do not add new commented-out code to the repo.

## Error Handling

**Python patterns in use:**
- Narrow exceptions around numerical code: `except (np.linalg.LinAlgError, ValueError) as e:` (`eposcoring/dimensions/dimension_validation.py`, lines around 169, 191, 903, 935, 981).
- Re-raise with context using `raise ... from e`. Example in `eposcoring/dimensions/dimensions_factory.py`: a `KeyError` is re-raised with the offending dimension name in the message.
- Explicit validation with `raise FileNotFoundError(f"File not found: {file_path}")` (`eposcoring/utils/kaggle_io.py`).
- Assertions as invariant checks: `assert arr.size == best_k * n_metrics, (...)` (`eposcoring/dimensions/dimension_validation.py`), `assert len(ids) == len(sentences)` (`eposcoring/scripts/embed_and_cache.py`).
- In long-running cross-validation loops, a fold failure is logged and recorded as `float("nan")` instead of aborting the search (`eposcoring/dimensions/dimension_validation.py`, around line 494, using `traceback.print_exc()`). This broad `except Exception` is the one deliberate exception to the narrow-exception rule. Keep it limited to such loops and always record the failure.

**Rules to follow:**
- Catch the narrowest exception type you can name.
- Never use a bare `except:`. None exist in the codebase; keep it that way.
- Raise `ValueError` or `KeyError` with the offending name or value in the message.
- Do not silently swallow errors outside the fold-loop pattern above.

**R patterns:** Errors are not caught in the helpers. `stratified_kfold` and `balanced_accuracy` return `NA` for empty classes (`eposcoring/r/utils.R`), which is the R idiom to follow for degenerate metric inputs.

## Logging

**Framework:** None. The `logging` module is not imported anywhere under `eposcoring/`. Output goes through `print()` (about 116 call sites).

**Patterns:**
- Progress messages in scripts use `print(f"...")` with a trailing ellipsis for in-progress steps and a completion line at the end. Example from `eposcoring/scripts/run_dimensions.py`: `print("Building dimensions...")` then `print("Dimensions built successfully.")`.
- Diagnostic dumps during model fitting are printed as-is (`eposcoring/dimensions/epo_dimension.py` prints the dot products before and after orthogonalization).
- The `EPODimension.__init__` currently has a `print(self.polar_pair_names)` debug statement. Do not copy that pattern into new code. Remove or gate such prints behind a `verbose` flag.

**When adding new code:** Prefer `print` in scripts to match the existing pipeline output, but use `logging.getLogger(__name__)` in any new reusable module so that callers can control verbosity. Do not mix the two inside a single module.

## Comments

**When to comment:**
- Explain non-obvious numerical choices and the reasoning behind a design (e.g. why orthogonalization is applied, why stratification is done per class).
- Explain the R-to-Python mirror when a helper reproduces a scikit-learn behaviour (see the banner comment on `stratified_kfold` in `eposcoring/r/utils.R`).
- Mark temporary code with a plain comment that states the reason, not with `TODO` alone (no `TODO`/`FIXME` markers exist in the codebase).

**JSDoc/TSDoc:** Not applicable. Python uses the Google-style docstrings above; R uses banner comments.

## Function Design

**Size:** Functions are large in the analysis code. `dimension_validation.py` (1524 lines) and `epo_dimension.py` (744 lines) contain multi-hundred-line functions such as `fit_full_space_cv` and `stepwise_select_polar_pairs`. Do not add more code to these functions. Extract helpers into `_`-prefixed private functions in the same module.

**Parameters:**
- Keyword arguments with defaults are used for configuration: `ortho_method: str = "averaging"`, `layers: Optional[List[int]] = [-1]`, `concatenate_blocks: Optional[bool] = True`.
- Do not use mutable defaults in new code. The existing `tokens_pos: List[tuple[str,int,int]] = []` in `eposcoring/dimensions/epo_dimension.py` is an exception to avoid. Use `None` and create the list inside the function.

**Return values:**
- Dictionaries or namedtuples for multi-value returns. `SemanticDimension` builds a `collections.namedtuple("semantic_dimension", ["dimension", "dimension_vector", "max_value", "min_value"])` in `eposcoring/dimensions/epo_dimension.py`.
- Return `None` explicitly for side-effect-only functions with `-> None` (e.g. `plot_optimization_results` in `eposcoring/dimensions/dimension_validation.py`).

## Module Design

**Exports:** Modules expose top-level functions and classes directly. There is no `__all__` in use.

**Barrel files:** Not used. `__init__.py` files are empty.

**Configuration as data:** Dimension definitions live in plain dicts in `eposcoring/config/dimensions.py`. Add new dimensions there, not as code in `build_dimensions`. Keep the dict definition order rule documented in that file's header: any dimension referenced in `make_orthogonal_to` must appear earlier.

**Scripts:**
- Every runnable script under `eposcoring/scripts/` follows the same skeleton: `parse_args()` returning `argparse` results, `main()` doing the work, and `if __name__ == "__main__": main()`. See `eposcoring/scripts/run_dimensions.py`.
- New CLI scripts must follow that skeleton.

**Secrets and environment:**
- Kaggle credentials come from `KAGGLE_USERNAME` / `KAGGLE_KEY` or `kaggle.json`. Do not hard-code them (`eposcoring/utils/kaggle_io.py`).
- The `.env` file at repo root exists but is git-ignored. Do not read it into code or print its values.
- Hard-coded Windows paths exist in one place (`eposcoring/dimensions/dimension_validation.py` line ~311 sets `PATH` to `C:\Program Files\R\R-4.6.0\bin\x64`). Do not add new machine-specific paths. Read them from an argument or environment variable.

## Project Skill Conventions

No `.claude/skills/` or `.agents/skills/` directories with project-specific skill rules were found in the repository. The `.claude/` directory holds GSD tooling (`.claude/gsd-core/`, `.claude/commands/`, `.claude/agents/`), not project coding rules.

---

*Convention analysis: 2026-10-09*
