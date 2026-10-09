---
last_mapped_commit: 28b4a4fcc2422712722b53d4712ac3f0afb00cbe
last_mapped_at: 2026-10-09
---
# Codebase Concerns

**Analysis Date:** 2026-10-09

## Tech Debt

**Layering inversion: `dimensions` imports from `scripts`:**
- Issue: The core dimension code imports helper functions from a script module, so the library depends on its CLI layer.
- Files: `eposcoring/dimensions/dimension_validation.py` (imports `_embed_sentences`, `_build_eval_table`, `compute_metrics` from `eposcoring.scripts.eval_lda_validation`), `eposcoring/dimensions/epo_dimension.py`, `eposcoring/scripts/eval_lda_validation.py`
- Impact: Moving or refactoring scripts breaks the library. Metric code is hard to reuse outside scripts. Risk of circular imports grows as the two packages evolve.
- Fix approach: Move `_embed_sentences`, `_build_eval_table` and `compute_metrics` into a shared module such as `eposcoring/evaluation/metrics.py` and have both `dimensions/` and `scripts/` import from there.

**Inconsistent import paths for config:**
- Issue: Modules import the configuration as a top-level package `config.dimensions`, but the file lives at `eposcoring/config/dimensions.py`. Only `eposcoring/config/dimensions.py` is tracked; there is no `__init__.py` in `eposcoring/config/` or `eposcoring/scripts/`. The `from config.dimensions import ...` form only resolves when the working directory or `sys.path` is `eposcoring/`.
- Files: `eposcoring/scripts/run_dimensions.py` (line 5), `eposcoring/dimensions/dimensions_factory.py` (docstring line 6 and the import in the body)
- Impact: `python eposcoring/scripts/run_dimensions.py` from the repo root fails with `ModuleNotFoundError`. Other modules use the `eposcoring.` prefix, so behaviour depends on how the script is launched.
- Fix approach: Change to `from eposcoring.config.dimensions import ...`, add `__init__.py` files to `eposcoring/config/` and `eposcoring/scripts/`, and run every entry point as `python -m eposcoring.scripts.<name>` from the repo root.

**Machine-specific R path set inside library code:**
- Issue: `optimize`/PLS-DA code mutates the process `PATH` on every call to point at `C:\Program Files\R\R-4.6.0\bin\x64`.
- Files: `eposcoring/dimensions/dimension_validation.py` (around line 311)
- Impact: The code is not portable to other machines or R versions. Each call prepends the path again, so `PATH` grows over a long session. Failure is silent if the path does not exist and another R is picked up.
- Fix approach: Read the R home from an environment variable (`R_HOME`), or from `.env` via `python-dotenv`, and only set it when unset. Do not change `PATH` globally inside a library function.

**Duplicated and hard-coded model identifiers:**
- Issue: The default sentiment model is written out in several places with different values. `TransformersModel` and `run_dimensions.py` default to `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`, while `run_sentiment_labels.py` uses `mrm8488/ModernBERT-base-ft-financial-news-sentiment-analysis`.
- Files: `eposcoring/models/language_model.py`, `eposcoring/scripts/run_dimensions.py`, `eposcoring/scripts/run_sentiment_labels.py`
- Impact: Embeddings and labels can silently come from different models. This directly affects reproducibility of reported results.
- Fix approach: Define one constant in `eposcoring/config/` and import it everywhere. Store the model id in the output metadata of every cached artefact.

**Configuration by editing source:**
- Issue: `run_sentiment_labels.py` has `CSV_PATH = ""` and asks the user to edit the file, and its `LABEL_MAP` is marked "adjust after probe check". Several R validation scripts hard-code `here(...)` paths to `eposcoring/data/...`.
- Files: `eposcoring/scripts/run_sentiment_labels.py`, `eposcoring/validation/260423_epo_validation_plots.R`, `eposcoring/validation/260429_epo_validation_manual_formatting.R`, `eposcoring/validation/master.R`
- Impact: Runs are not reproducible from the command line and rely on manual edits. Label mapping errors are not caught automatically.
- Fix approach: Expose these as CLI arguments (argparse) and move the label map into a checked config with a unit test on the probe sentences.

**Dead code and commented-out blocks:**
- Issue: `prepare_documents` contains a commented-out namedtuple line. Many R validation scripts keep `# data_dir <- here(...)` alternatives. `main.py` is a placeholder that prints "Hello from p-epo-scoring!". The `README.md` is empty.
- Files: `eposcoring/preprocessing/documents.py`, `eposcoring/validation/260420_epo_validation_claude_formatting.R`, `eposcoring/validation/260423_epo_validation_claude_results_formatting.R`, `eposcoring/validation/260423_epo_validation_manual_results_rough_analysis.R`, `main.py`, `README.md`
- Impact: Hard to tell which code path is the one used for the paper. The entry point is misleading.
- Fix approach: Delete commented alternatives, replace `main.py` with a real CLI or remove it, and write a README that lists the pipeline steps in order.

**Uncommitted and partially completed refactor:**
- Issue: The working tree shows `eposcoring/scripts/run_scoring.py` as deleted but not committed. The last commit ("Deleted some (not all) functionality not used in paper version") explicitly left functionality in place. Several validation scripts and `plsda_pipeline_r.ipynb` have uncommitted modifications.
- Files: `eposcoring/scripts/run_scoring.py` (deleted in working tree), `eposcoring/validation/*.R`, `eposcoring/validation/plsda_pipeline_r.ipynb`
- Impact: The state of the repository does not match a clean, reviewable version. Any reader cannot tell whether removed code is still needed.
- Fix approach: Decide which removals are final, commit them with a message describing the paper version, and remove orphaned references.

**Tracked personal and generated files:**
- Issue: `.Rhistory` (root and `eposcoring/validation/`), `.claude/settings.local.json` (contains local paths such as `c:\Users\MRecc\Sciebo\...`), and `eposcoring/data/model_fits/*.rds` are tracked.
- Files: `.Rhistory`, `eposcoring/validation/.Rhistory`, `.claude/settings.local.json`, `eposcoring/data/model_fits/260521_dim_modernbert_l_splsda_pure_categories.rds`
- Impact: Personal history and absolute local paths leak into the repository. Binary model fits cannot be diffed or reviewed.
- Fix approach: Add `.Rhistory` and `.claude/settings.local.json` to `.gitignore` and run `git rm --cached` on them. Keep large model artefacts out of git and document how to regenerate them.

## Known Bugs

**`upload_dataset` leaves metadata file behind on failure:**
- Symptoms: If `api.dataset_create_version` raises, `dataset-metadata.json` is left in the directory of the uploaded file and is never removed.
- Files: `eposcoring/utils/kaggle_io.py`
- Trigger: Network error, authentication failure, or invalid dataset id during upload.
- Workaround: Delete `dataset-metadata.json` manually before retrying. Note that it may overwrite a real metadata file in the same directory.
- Additional notes: The variable `owner` is unpacked and never used. `dataset.split("/")` raises a bare `ValueError` for a malformed id without a clear message.

**`optimize_n_pca_components` assumes non-empty results:**
- Symptoms: `pred_probs[0]` in `_score_with_space` raises `IndexError` if the evaluation table is empty (for example, after filtering to a category that has no rows).
- Files: `eposcoring/dimensions/dimension_validation.py` (`_score_with_space`)
- Trigger: A validation CSV with no rows for one branch or after filtering.
- Workaround: Ensure every branch has at least one validation row before calling.

**Model-specific logic in general-purpose preprocessing:**
- Symptoms: `exclude_boilerplate` truncates each document at the first occurrence of "forward-looking" (case-insensitive regex).
- Files: `eposcoring/preprocessing/documents.py`
- Trigger: Any document containing that phrase, including non-EPO corpora. The truncation is silent.
- Workaround: None in code. Document the rule in the README and make the pattern a parameter.

## Security Considerations

**Pickle files as an input format:**
- Risk: `run_preprocessing.py` and `run_dimensions.py` write pickles, and `upload_dataset` publishes them to Kaggle. Any consumer that loads these pickles with `pickle.load` will execute arbitrary code if the file has been tampered with. Files downloaded from Kaggle are trusted by default.
- Files: `eposcoring/scripts/run_preprocessing.py`, `eposcoring/scripts/run_dimensions.py`, `eposcoring/utils/kaggle_io.py`, `eposcoring/data/model_fits/*.rds`
- Current mitigation: None found. Output is only written locally and uploaded by an explicit `--upload` flag.
- Recommendations: Use `joblib`/`npz` with `allow_pickle=False` or a plain JSON/Parquet format for the dimension objects. Verify checksums of downloaded artefacts before loading. Only load pickles from locations you control.

**`ast.literal_eval` on CSV content:**
- Risk: `prepare_documents` calls `ast.literal_eval` on values read from a CSV column. `literal_eval` is safe against code execution but can consume large amounts of memory or CPU on crafted input (deeply nested literals).
- Files: `eposcoring/preprocessing/documents.py` (around line 104)
- Current mitigation: Only applies when the column type is `list`.
- Recommendations: Use `json.loads` for the list-as-string format, or catch and reject malformed rows explicitly.

**Credentials and environment handling:**
- Risk: `kaggle_io.py` relies on `KAGGLE_USERNAME`/`KAGGLE_KEY` or `kaggle.json`. The `.env` file in the repository root holds local configuration and is gitignored. Its contents were not read for this analysis.
- Files: `eposcoring/utils/kaggle_io.py`, `.env` (existence only), `.gitignore`
- Current mitigation: `.env` is listed in `.gitignore`.
- Recommendations: Confirm that `.env` has never been committed (`git log --all -- .env`). Rotate any Kaggle or Hugging Face token that might have been exposed. Document the expected variables in a `.env.example` without values.

**Remote model code loading:**
- Risk: `TransformersModel` downloads models from the Hugging Face Hub by name with no revision pin. The model can change under the same name, which also changes results.
- Files: `eposcoring/models/language_model.py`, `eposcoring/scripts/run_sentiment_labels.py`, `eposcoring/scripts/run_dimensions.py`
- Current mitigation: None.
- Recommendations: Pass a `revision=` (commit hash) to `from_pretrained`, and record it in outputs. Do not use `trust_remote_code=True`, which is currently not set.

## Performance Bottlenecks

**Repeated model loading and per-sentence inference:**
- Problem: `TransformersModel.__init__` loads the model and tokenizer from disk on every instantiation. The validation loop calls the model one sentence at a time.
- Files: `eposcoring/models/language_model.py`, `eposcoring/scripts/eval_lda_validation.py` (`_embed_sentences`, one `lm.tokenizer(sent, ...)` call per sentence), `eposcoring/dimensions/dimension_validation.py` (`_score_with_space` predicts one row per iteration)
- Cause: Per-item forward passes and per-row `predict_proba` calls instead of batched operations.
- Improvement path: Batch tokenisation and forward passes (`BATCH_SIZE` already exists in `run_sentiment_labels.py`). Vectorise `_score_with_space` by calling `predict_proba` once on the matrix of rows, grouped by branch. Cache the loaded model in a module-level or passed-in object.

**Hyperparameter sweep refits everything per candidate:**
- Problem: `optimize_n_pca_components` calls `create_epo_space` (PCA plus classifier refit) for each candidate `n` and for every stepwise drop, which is nested inside the sweep.
- Files: `eposcoring/dimensions/dimension_validation.py`, `eposcoring/dimensions/epo_dimension.py` (`create_epo_space`)
- Cause: No reuse of the full PCA decomposition across candidates; stepwise backward elimination refits at each step.
- Improvement path: Fit PCA once with the maximum number of components and slice it for each candidate. Parallelise candidates with `joblib`.

**Large single-file modules:**
- Problem: `dimension_validation.py` is about 1,500 lines and `epo_dimension.py` about 740 lines. `260423_epo_validation_plots.R` is about 1,740 lines.
- Files: `eposcoring/dimensions/dimension_validation.py`, `eposcoring/dimensions/epo_dimension.py`, `eposcoring/validation/260423_epo_validation_plots.R`
- Cause: Several unrelated responsibilities (PCA, stepwise selection, PLS-DA via rpy2, metrics, plotting) sit in one file.
- Improvement path: Split into `pca.py`, `selection.py`, `plsda_r.py`, `metrics.py`, and move plots to a separate script.

## Fragile Areas

**Cache files without validation:**
- Files: `eposcoring/scripts/embed_and_cache.py` (loads `meta` JSON and `np.load` cache at lines around 94-95 and 230-231; writes `.npz`/`.npy` at lines 157 and 268)
- Why fragile: Caches are reused based on file presence and a metadata file. The check that the cached embeddings match the current model path, layers and sentence set was not confirmed in this analysis. A changed model or changed sentences can silently reuse stale vectors.
- Safe modification: Include a hash of model path, model revision, layer selection, pole sentences and input CSV in the cache key. Refuse to load if the metadata does not match.
- Test coverage: No tests exist for the cache.

**Pole sentences encoded as tuples in config:**
- Files: `eposcoring/config/dimensions.py` (about 300 lines of `(f"... {mask_token} ...", 0, 20)` tuples)
- Why fragile: Each entry is a positional tuple `(text, start, end)` whose meaning is only documented by convention. The `0, 20` and `0, 10` offsets are literal and must match the sentence structure. Changing a sentence without updating offsets changes the embedding span silently.
- Safe modification: Replace with a small `dataclass` (`text`, `span_start`, `span_end`) and compute the span from the mask token position.
- Test coverage: None.

**Label convention spread across files:**
- Files: `eposcoring/scripts/run_sentiment_labels.py` (`LABEL_MAP`, `_OUR_CONVENTION`), `eposcoring/scripts/eval_lda_validation.py` (`label_data`), `eposcoring/dimensions/epo_dimension.py`
- Why fragile: The mapping 0 = negative, 1 = positive, 2 = neutral is documented in comments in two places. The raw model output order differs by model, and `LABEL_MAP` must be adjusted by hand.
- Safe modification: Define one `Enum` in `eposcoring/config/` and use it in all three places.
- Test coverage: None.

**Random seeds are not consistent across the pipeline:**
- Files: `eposcoring/dimensions/epo_dimension.py` (`StratifiedKFold(..., random_state=42)` at line 346), `eposcoring/r/utils.R` (`set.seed(seed)` when a seed is passed), `eposcoring/r/fit_full_space_cv.R` and `eposcoring/r/nested_cv_zeroshot.R` (`set.seed(seed)`), `eposcoring/dimensions/semantic_dimension.py` (no seed)
- Why fragile: Some stochastic steps are seeded, others are not, and the seed values are set in several places. Results in the paper depend on which seed was used.
- Safe modification: Pass one seed from the top-level config into every stochastic call and log it with the outputs.
- Test coverage: No reproducibility test exists.

**Environment assumptions in Python dependencies:**
- Files: `pyproject.toml`, `eposcoring/models/language_model.py`, `eposcoring/dimensions/dimension_validation.py`
- Why fragile: `torch`, `transformers`, `spacy` and `numpy` are only in the optional `gpu` extra, but `language_model.py` imports `transformers` and `torch` at module level and `eposcoring/preprocessing/documents.py` uses spaCy. A base install (`uv sync` without extras) cannot import these modules. `rpy2` and an R installation are required at runtime for PLS-DA but are not checked.
- Safe modification: Import heavy dependencies lazily inside functions, or make the `gpu` extra a required dependency group. Add a startup check that reports missing R.
- Test coverage: None.

**Windows-specific paths:**
- Files: `eposcoring/dimensions/dimension_validation.py` (R path), `eposcoring/validation/260423_epo_validation_plots.R` (`cairo_pdf` device), `.venv/` (Windows `Lib/` layout)
- Why fragile: The project is developed on Windows with a `.venv` created there. Scripts that assume backslashes or a Windows R install will not run unchanged on Linux or in CI.
- Safe modification: Use `pathlib.Path` throughout and resolve R via `R_HOME`.

## Scaling Limits

**In-memory processing of all documents:**
- Current capacity: `prepare_documents` builds a Python list of all sentences of all documents in memory (`sents_from_docs`). Embeddings are stored as dense arrays in `.npz`/`.npy` files.
- Limit: Not measured. A corpus that is much larger than the EPO validation set will exhaust RAM during sentencisation and embedding.
- Scaling path: Stream documents from the CSV in chunks, write embeddings to a memory-mapped `.npy` incrementally (the `mmap_mode="r"` read path already exists in `embed_and_cache.py`).

**Single GPU device selection:**
- Current capacity: `SemanticDimension` uses `cuda:0` if available, otherwise CPU (`eposcoring/dimensions/semantic_dimension.py`, line 51). No multi-GPU or batched device handling.
- Limit: Throughput is bounded by a single device and by the per-sentence loop noted under Performance Bottlenecks.
- Scaling path: Batched inference with `torch.inference_mode()` and a configurable device.

## Dependencies at Risk

**Pre-release and fast-moving pins:**
- Package: `pandas>=3.0.1`, `transformers>=5.3.0`, `torch>=2.10.0`, `anthropic>=0.96.0`, `scikit-learn>=1.8.0`
- Risk: Lower bounds are set to very recent major versions. `uv.lock` pins the exact versions, but the `pyproject.toml` bounds accept future breaking changes.
- Impact: A fresh install with a different lock file can produce different embeddings or different sklearn LDA behaviour.
- Migration plan: Pin exact versions for the paper pipeline in a separate `requirements-paper.txt` generated from `uv.lock`. Record the R version (currently referenced as R 4.6.0) and `mixOmics` version.

**`rpy2` bridge:**
- Package: `rpy2>=3.6.7`
- Risk: Tight coupling between the Python and R versions and the `mixOmics` package. The bridge is fragile on Windows.
- Impact: PLS-DA and sPLS-DA code paths fail at import time if R or `mixOmics` is missing (`dimension_validation.py` imports inside the function).
- Migration plan: Either isolate the R code behind a CLI call (`Rscript`) with file-based exchange, or document the exact R and package versions in `README.md`.

**Anthropic SDK declared but not used in the Python package:**
- Package: `anthropic>=0.96.0`
- Risk: No import of `anthropic` was found in `eposcoring/`. The dependency adds install weight and an API key requirement without a visible use.
- Impact: Unused dependency; the presence of the package may suggest an LLM-labelling step that is not in the code.
- Migration plan: Remove it if it is not needed, or document where it is used (for example, in the validation notebooks).

## Missing Critical Features

**No automated tests:**
- Problem: No test files (`test_*.py`, `*_test.py`, `tests/`, `testthat/`) are tracked in the repository.
- Blocks: Refactoring of `dimension_validation.py` and `epo_dimension.py`, safe changes to `documents.py`, and verification that cache reuse is correct.

**No reproducible end-to-end entry point:**
- Problem: The pipeline is spread across scripts, notebooks (`eposcoring/validation/*.ipynb`), and R files, with manual edits needed between steps. `main.py` does not run the pipeline.
- Blocks: Re-running the full analysis from raw data to the tables and plots in `eposcoring/data/plots` and `eposcoring/data/tables` without manual intervention.

**No lint or type checks configured:**
- Problem: A `.lintr` file exists for R, but no Python linter, formatter or type checker is configured in `pyproject.toml`.
- Blocks: Consistent style and early detection of errors such as the import issue described above.

## Test Coverage Gaps

**Dimension construction and PCA selection:**
- What's not tested: `EPODimension.create_epo_space`, `analyze_polar_pairs_pca`, `gram_schmidt_orthogonalize`, `optimize_n_pca_components`, stepwise selection.
- Files: `eposcoring/dimensions/epo_dimension.py`, `eposcoring/dimensions/dimension_validation.py`
- Risk: Errors in orthogonalisation or the sign convention (`signs` at `epo_dimension.py` line 221) change the dimension scores without any failing check.
- Priority: High

**Sentence preprocessing:**
- What's not tested: `prepare_documents`, `exclude_boilerplate`, `ast.literal_eval` branch, sentence splitting.
- Files: `eposcoring/preprocessing/documents.py`
- Risk: Boilerplate truncation and sentence boundaries directly change the corpus used for scoring.
- Priority: High

**Metric computation and label mapping:**
- What's not tested: `compute_metrics`, `label_data`, `LABEL_MAP` in `run_sentiment_labels.py`.
- Files: `eposcoring/scripts/eval_lda_validation.py`, `eposcoring/scripts/run_sentiment_labels.py`
- Risk: A swapped label order changes precision and recall per category without error.
- Priority: High

**Kaggle I/O:**
- What's not tested: `download_dataset`, `upload_dataset`, failure cleanup.
- Files: `eposcoring/utils/kaggle_io.py`
- Risk: Leftover metadata files and unclear errors on malformed dataset ids (see Known Bugs).
- Priority: Medium

**Cache correctness:**
- What's not tested: Cache hit and miss behaviour in `eposcoring/scripts/embed_and_cache.py`.
- Files: `eposcoring/scripts/embed_and_cache.py`
- Risk: Stale embeddings reused after a model or sentence change.
- Priority: High

---

*Concerns audit: 2026-10-09*
