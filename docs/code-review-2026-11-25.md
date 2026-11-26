# Code review — 2026-11-25

Branch: `diss-abgabe` (at commit `b3ec2ff`). Generated with Claude Code's `/code-review`.
These findings have not yet been checked by hand against the code.

Severity: **important** = a bug the review flagged as significant · **pre-existing** = there before this branch · **nit** = minor.

## Checklist

### Could change results without any error

- [ ] **1. "Average layers" adds the layers together** — `eposcoring/dimensions/semantic_dimension.py:128` (also `eposcoring/scripts/eval_lda_validation.py:55`) — *nit, but check against the paper*
  - With `concatenate_blocks=False`, the code calls `.sum(0)` under a comment that says "Average".
  - Example: `layers=[-1,-2,-3,-4]` gives embeddings 4x the average, so the pos/neg scaling scores (`max_value`/`min_value`) are 4x larger. Cosine-based scores aren't affected.
  - Fix: use `.mean(0)`, or correct the comment and docs.

- [ ] **2. `sentencize` returns `[]` when `sentence_sep=False`** — `eposcoring/preprocessing/documents.py:105` — *pre-existing*
  - When the column holds strings, neither the `if sentence_sep` branch nor the `elif ... == list` branch runs. The type check also only looks at row 0. Empty (NaN) rows become the text `"nan"`.
  - Example: `prepare_documents(csv, 'text', 'id', sentence_sep=False)` returns `[]`, and later scoring runs on no documents without any error.
  - Fix: add an `else` branch (use the text as a single sentence, or raise) and handle NaNs first.

- [ ] **3. `pred_prob` gets the wrong value** — `eposcoring/scripts/eval_lda_validation.py:194` — *important*
  - `y_prob` is overwritten each time through the loop. Only the last row's `(1, 2)` array is left, and it's written to the whole column.
  - Example: 50 eval points either cause a `ValueError` (shape mismatch) or every row gets the last row's probabilities.
  - Fix: collect `clf.predict_proba(...)[0]` for each row in a list and assign that list.

### Crashes in the EPO dimension code

- [ ] **4. Cross-validation (CV) mode always fails** — `eposcoring/dimensions/epo_dimension.py:332` — *important*
  - `_build_eval_table` is called without `include_sentiment=True`, so there's no `branch` column, but lines 345 and 486 read `eval_tbl["branch"]`.
  - Example: `create_epo_space(cv_csv_path='cv.csv')` raises `KeyError: 'branch'`.
  - Fix: `_build_eval_table(df_cv, polar_cats, include_sentiment=True)`.

- [ ] **5. `ortho_method='pca'` can't run** — `eposcoring/dimensions/epo_dimension.py:67` — *important*
  - `get_dimension_vectors` calls `self.get_embedding`, which doesn't exist. It also calls `compute_dimension_vector(pos, neg)`, whose signature takes no arguments. `compute_first_principal_component` is undefined, and `pos_score`/`neg_score` are never set. `epo_dim_substance` uses this path.
  - Example: `run_dimensions.py` without `--semantic_only` raises `AttributeError`.
  - Fix: implement the missing methods, or remove the branch and the config entry.

- [ ] **6. The polar-pair configs crash in `build_dimensions`** — `eposcoring/dimensions/dimensions_factory.py:87` — *important*
  - `epo_dim_pca` and `epo_dim_ablate` have no token lists but take the averaging path, so `get_pole_embedding` runs `torch.stack([])`. With `make_orthogonal_to=None`, you get `UnboundLocalError` instead.
  - Fix: skip `dim()` for polar-pair dimensions (or use `create_epo_space`), and add an `else` branch that raises a clear error.

- [ ] **7. `epo_dim_pca` is missing its Tone pairs** — `eposcoring/config/dimensions.py:499` — *important*
  - There are two `polar_cats` but only one inner list in `polar_pairs`. `zip` silently drops Tone, so LDA sees only one class, and `polar_pair_names` no longer lines up with the pairs.
  - Example: `create_epo_space()` raises "The number of classes has to be greater than one".
  - Fix: add the Tone pair list back, or adjust `polar_cats`.

### Scripts and I/O

- [ ] **8. The import path is wrong** — `eposcoring/scripts/run_dimensions.py:5` — *important*
  - `from config.dimensions import ...` raises `ModuleNotFoundError`. The factory docstring also names a module that doesn't exist (`eposcoring.dimensions.factory`).
  - Fix: `from eposcoring.config.dimensions import SEMANTIC_DIMENSIONS, EPO_DIMENSIONS`.

- [ ] **9. `--upload` without `--kaggle_dataset` fails at the very end** — `eposcoring/scripts/run_dimensions.py:38` (also `run_preprocessing.py:31`) — *important*
  - All the slow work runs first, then it crashes on `None.split('/')`.
  - Fix: in `parse_args`, call `parser.error(...)` if `--upload` is set without `--kaggle_dataset`.

- [ ] **10. The Kaggle upload sends the whole folder** — `eposcoring/utils/kaggle_io.py:80` — *important, riskiest*
  - It writes `dataset-metadata.json` into the output file's folder and uploads that whole folder. If the upload fails, the metadata file is left behind.
  - Example: `run_preprocessing --output docs.pkl --upload` from the repo root publishes the repo, including `.env`, to Kaggle.
  - Fix: copy the file into a temporary folder, upload that, and clean up in `finally`.

## Notes

- Items 4–8 suggest those code paths weren't used for the paper.
- Items 1–3 should be checked against the reported results.
- Fix item 10 before uploading anything.
