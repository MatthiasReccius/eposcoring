---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# Testing Patterns

**Analysis Date:** 2026-10-09

## Current State

**No automated test suite exists in this repository.**

- No test files are tracked by git. A search for `test_*.py`, `*_test.py`, `*.test.*`, `*.spec.*`, and `tests/` directories finds nothing under `eposcoring/`, `main.py`, or the repo root (the `.venv/` directory is excluded).
- No test framework is listed in `pyproject.toml` dependencies or optional dependencies. `pytest`, `unittest`-based tooling, and `hypothesis` are not present.
- No R test framework is in use. `testthat` is not referenced in `eposcoring/r/` or `eposcoring/validation/`.
- No CI configuration (no `.github/workflows/`, no `tox.ini`, no `noxfile.py`).
- No coverage configuration.

The project is a research pipeline. Validation is performed through analysis scripts and notebooks that compute metrics against labelled data, not through unit or integration tests. The closest equivalents are described below.

## Validation Mechanisms in Place

**Runtime assertions:**
- `assert arr.size == best_k * n_metrics, (...)` in `eposcoring/dimensions/dimension_validation.py` checks shape invariants before reshaping results.
- `assert len(ids) == len(sentences)` in `eposcoring/scripts/embed_and_cache.py` guards the embedding cache.

**Cross-validation as model validation:**
- `eposcoring/dimensions/dimension_validation.py` runs nested stratified cross-validation to select the number of PLS components (`skf_inner`, `_max_k`) and to score polar-pair subsets. Fold failures are recorded as `NaN` and reported (see `CONVENTIONS.md`, Error Handling).
- `eposcoring/r/fit_full_space_cv.R` and `eposcoring/r/nested_cv_zeroshot.R` implement the R counterparts of the same nested CV.
- Bootstrap confidence intervals for balanced accuracy: `bootstrap_balanced_accuracy` in `eposcoring/dimensions/dimension_validation.py`.
- Held-out evaluation: `eval_test_set` in `eposcoring/dimensions/dimension_validation.py` and `eval_oos_local` in `eposcoring/scripts/eval_lda_validation.py`.

**Metric helpers that double as checks:**
- `balanced_accuracy` in `eposcoring/r/utils.R` mirrors `sklearn.metrics.balanced_accuracy_score`. It exists so R and Python results can be compared directly.
- `stratified_kfold` in `eposcoring/r/utils.R` mirrors `sklearn.model_selection.StratifiedKFold(shuffle=True, random_state=seed)`.

**Manual validation data:**
- Hand-labelled and LLM-labelled validation sets are processed by `eposcoring/validation/260423_epo_validation_manual_split.R`, `260429_epo_validation_manual_formatting.R`, and related scripts. Results are formatted and inspected rather than asserted.
- `eposcoring/validation/master.R` is the orchestration script that sources the pipeline in order. It is partly commented out and is meant to be run interactively.

## Test Framework (Recommended if Tests Are Added)

No framework is configured. If tests are introduced, use the following. These recommendations are based on the existing stack; no choice has been made in the repo.

**Python:**
- Runner: `pytest`. Add it as a dev dependency in `pyproject.toml` (for example under `[dependency-groups]` or `[project.optional-dependencies]`) and update `uv.lock` with `uv add --dev pytest`.
- Config: add a `[tool.pytest.ini_options]` table to `pyproject.toml`. Set `testpaths = ["tests"]` and `pythonpath = ["."]` so that `eposcoring` and `config.dimensions` import correctly.
- Assertion: plain `assert` statements, plus `numpy.testing.assert_allclose` and `pandas.testing.assert_frame_equal` for numeric and tabular results.

**R:**
- Runner: `testthat` (not present). If R code needs tests, put them under `eposcoring/r/tests/testthat/` and call them with `testthat::test_dir()`.

**Run commands (once configured):**

```bash
uv run pytest                 # Run all Python tests
uv run pytest -k <name>       # Run tests matching a name
uv run pytest --cov=eposcoring  # Coverage (requires pytest-cov)
```

```r
testthat::test_dir("eposcoring/r/tests/testthat")   # R tests
```

## Test File Organization

**Recommended location (Python):**
- Top-level `tests/` directory at the repo root, mirroring the package layout:
  ```
  tests/
  ├── dimensions/
  │   ├── test_dimensions_factory.py
  │   ├── test_epo_dimension.py
  │   └── test_semantic_dimension.py
  ├── preprocessing/
  │   └── test_documents.py
  ├── utils/
  │   └── test_kaggle_io.py
  └── conftest.py
  ```
- Naming: `test_<module>.py` for files, `test_<function_or_behaviour>` for functions.

**Recommended location (R):** `eposcoring/r/tests/testthat/test-utils.R`, one file per helper file in `eposcoring/r/`.

## Test Structure

No existing suite exists to copy. Follow this layout for new tests:

```python

# tests/dimensions/test_dimensions_factory.py

import pytest

from eposcoring.dimensions.dimensions_factory import build_dimensions

def test_build_dimensions_raises_on_unknown_orthogonal_reference(fake_language_model):
    semantic = {"dim_a": {...}}  # minimal valid params
    epo = {"epo_x": {"make_orthogonal_to": ["dim_missing"], ...}}

    with pytest.raises(KeyError, match="dim_missing"):
        build_dimensions(fake_language_model, semantic_config=semantic, epo_config=epo)
```

**Patterns to apply:**
- Arrange, act, assert in that order, separated by blank lines.
- One behaviour per test function. Name the test after the behaviour, not the function.
- Use `pytest.raises(..., match=...)` to check both the exception type and the message. The factory's `KeyError` message names the missing dimension, so match on that name.

## Mocking

**Current usage:** None. No `unittest.mock`, `pytest-mock`, or `monkeypatch` usage exists in the repository.

**Recommended framework:** `unittest.mock` (standard library) or the `pytest` `monkeypatch` fixture.

**What to mock:**
- The `TransformersModel` wrapper (`eposcoring/models/language_model.py`). It loads a HuggingFace checkpoint in `__init__` through `transformers.AutoModel.from_pretrained` and `AutoTokenizer.from_pretrained`. Tests must not download models. Replace it with a stub that exposes `.model` and `.tokenizer` returning deterministic tensors.
- Kaggle network calls in `eposcoring/utils/kaggle_io.py`. Patch `_get_api` to return a `MagicMock` so that `download_dataset` and `upload_dataset` run without credentials.
- Filesystem output in `eposcoring/scripts/run_dimensions.py` if a script-level test is written. Use `tmp_path`.

**Example stub (recommended pattern):**

```python
import numpy as np
import pytest

class StubLanguageModel:
    """Deterministic stand-in for eposcoring.models.language_model.TransformersModel."""

    def __init__(self, hidden_size: int = 8):
        self.hidden_size = hidden_size

    def embed(self, sentences):
        rng = np.random.default_rng(0)
        return rng.standard_normal((len(sentences), self.hidden_size))

@pytest.fixture
def fake_language_model():
    return StubLanguageModel()
```

**What NOT to mock:**
- The numerical core: `SemanticDimension`, `EPODimension`, and the PCA / PLS / orthogonalization steps in `eposcoring/dimensions/`. Test these with small synthetic arrays so that the real linear algebra runs.
- scikit-learn estimators and metrics. They are deterministic and fast on small data.
- `pandas` operations in `eposcoring/preprocessing/documents.py`.

## Fixtures and Factories

**Existing test data:** None under a `tests/` directory. Real data lives under `eposcoring/data/` and is git-ignored in parts (`.gitignore` lists `eposcoring/data/out`, `in_val`, `out_val`, `temp`, `cache_dir`, `model_fits`, `plots`, `tables`). Only `eposcoring/data/eposcoring.bib` and one model fit (`eposcoring/data/model_fits/260521_dim_modernbert_l_splsda_pure_categories.rds`) are tracked.

**Recommended:**
- Small synthetic inputs created in the test module, not read from `eposcoring/data/`. Tests must not depend on git-ignored data.
- Use `conftest.py` at `tests/` for shared fixtures (the stub language model, a tiny synthetic sentence set).
- For configuration tests, pass a minimal dict instead of importing the full `SEMANTIC_DIMENSIONS` from `eposcoring/config/dimensions.py`, which is 795 lines and slow to build.

**Location:** `tests/conftest.py` and `tests/fixtures/` (for any small committed data files).

## Coverage

**Requirements:** None enforced. No `--cov-fail-under`, no coverage config.

**View coverage (once `pytest-cov` is added):**

```bash
uv run pytest --cov=eposcoring --cov-report=term-missing
```

## Test Types

**Unit Tests:**
- Not present. Highest-value targets, in order:
  1. `build_dimensions` ordering and `make_orthogonal_to` resolution in `eposcoring/dimensions/dimensions_factory.py`.
  2. `SemanticDimension` and `EPODimension` vector shape and normalization (`eposcoring/dimensions/semantic_dimension.py`, `eposcoring/dimensions/epo_dimension.py`).
  3. `prepare_documents`, `sentencize`, and `exclude_boilerplate` in `eposcoring/preprocessing/documents.py`. These are pure text-processing functions and easy to test.
  4. `_accept_drop` and `stepwise_select_polar_pairs` in `eposcoring/dimensions/dimension_validation.py`. The acceptance logic is deterministic and worth pinning.

**Integration Tests:**
- Not present. A useful first integration test runs `run_dimensions.main()` with a stub model and `--semantic_only` to confirm that a pickle is written and loadable. Do not run the real HuggingFace model in CI.

**Regression and numerical checks (R/Python parity):**
- `balanced_accuracy` and `stratified_kfold` in `eposcoring/r/utils.R` are intended to match their scikit-learn counterparts. A parity test should compare the R output against a fixed fixture produced by Python. Store the fixture in `tests/fixtures/` and regenerate it deliberately.

**E2E Tests:**
- Not used. Validation runs are performed manually through `eposcoring/validation/master.R` and the notebooks.

## Common Patterns

**Async testing:** Not applicable. The codebase is synchronous.

**Error testing (recommended pattern):**

```python
def test_epo_dimension_with_unknown_reference_raises_key_error(fake_language_model):
    with pytest.raises(KeyError) as excinfo:
        build_dimensions(
            fake_language_model,
            semantic_config={},
            epo_config={"epo_x": {"make_orthogonal_to": ["missing"], ...}},
        )
    assert "missing" in str(excinfo.value)
```

**Numerical comparison (recommended):**

```python
import numpy as np

def test_orthogonalized_vector_is_orthogonal_to_basis(...):
    vec = dim.semantic_dimension.dimension_vector.numpy()
    for basis in basis_vectors:
        assert abs(np.dot(vec, basis)) < 1e-6
```

Note: `EPODimension.__call__` prints dot products to stdout. Tests can assert on the returned vector and ignore that output. Use `capsys` only if the printed text itself is under test.

## Manual Verification Practice (Current)

Until tests exist, verify changes by:
1. Running the affected script with `--semantic_only` on a small input, or with a cached model (`eposcoring/scripts/embed_and_cache.py` caches embeddings under `eposcoring/data/cache_dir`).
2. Re-running the relevant `eposcoring/validation/` R script and comparing printed metrics against the previous run recorded in `eposcoring/validation/.Rhistory`.
3. Checking that the notebook `eposcoring/validation/plsda_pipeline_r.ipynb` still executes top to bottom after changes to shared helpers.

---

*Testing analysis: 2026-10-09*
