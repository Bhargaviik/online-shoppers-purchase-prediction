# Project Log: Customer Purchase Prediction

MSc Data Mining, HTW Berlin, Topic 07. Deadline: 29 January 2027 (own target: before 31 December 2026). Submission format: TBD.

### Stage 0: Setup, 2026-12-16
- What I did:
  - Moved the project from OneDrive to `C:\dev\purchase-prediction`. The old OneDrive copy is left untouched and is not used.
  - Checked the folder and the raw CSV (with the Python standard library, before installing anything): 12,330 rows, 18 columns, no empty cells, no ragged rows, 125 exact duplicate rows, `Revenue` 1,908 TRUE / 10,422 FALSE (15.5%). `Month` has 10 values (no Jan, no Apr; "June" spelled out, the others abbreviated). `VisitorType` has an "Other" category (85 rows). `OperatingSystems`, `Browser`, `Region` and `TrafficType` are integer codes for categories, some very rare (e.g. Browser 9 and TrafficType 12 and 17 have 1 row each). The file uses CRLF line endings and has no BOM. All numeric columns are non-negative.
  - Initialised git and created the branch `feature/purchase-prediction`.
  - Created a virtual environment `.venv` with `py -3.13 -m venv .venv` (Python 3.13.13, ARM64) and upgraded pip to 26.3.1.
  - Installed each library one at a time from prebuilt wheels only (`--only-binary=:all:`, so nothing compiled from source), then import-tested it.
  - Ran a smoke test with FutureWarnings turned into errors: XGBoost, HistGradientBoostingClassifier, an imbalanced-learn pipeline with SMOTE plus LogisticRegression, and a DuckDB query on the CSV (returned 12,330 rows and 1,908 purchases). All passed.
  - Created the folder structure, `config.yaml`, `src/config.py`, `.gitignore`, a pinned `requirements.txt`, the starter `README.md` and this log.
  - Checked that `pip install -r requirements.txt --dry-run` would change nothing in the environment, so the pins match what is installed.
- Why:
  - OneDrive locks the thousands of small files in a virtual environment and syncs them slowly, which breaks or slows down pip and Python. A folder outside OneDrive avoids this.
  - Windows on ARM64 lacks prebuilt wheels for some libraries, so each one had to be checked before the project relies on it.
  - One config file for the seed, split and costs keeps runs reproducible and makes the assumptions visible.
- Files created or changed: `.gitignore`, `config.yaml`, `requirements.txt`, `README.md`, `src/__init__.py`, `src/config.py`, `docs/PROJECT_LOG.md`, plus `.gitkeep` in `notebooks/`, `sql/`, `reports/figures/`, `tests/`.
- Key outputs (exact numbers, figure filenames):
  - Installed versions: numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, imbalanced-learn 0.14.2, xgboost 3.4.1, matplotlib 3.11.2, seaborn 0.13.2, duckdb 2.0.1, pyyaml 6.0.5, ipykernel 7.4.0, nbformat 5.11.1, nbconvert 7.17.2, pytest 9.2.0. Python 3.13.13 ARM64, pip 26.3.1.
  - Failed: **lightgbm** ("No matching distribution found": no Windows ARM64 wheel).
  - Config: random_seed 42; split 0.70 / 0.15 / 0.15 stratified; cost_per_intervention 5 EUR, value_per_conversion 50 EUR, uplift_rate 1.0 (all placeholder assumptions). Sensitivity ranges: cost [1, 2.5, 5, 10, 15], value [20, 35, 50, 75, 100], uplift [1.0, 0.5, 0.25, 0.1] (illustrative).
  - Break-even purchase probability with the default assumptions: 5 / (50 × 1.0) = 0.10.
  - No figures in this stage.
- Decisions made and alternatives rejected:
  - lightgbm is dropped because it will not install. XGBoost installed and passed the smoke test. HistGradientBoostingClassifier (scikit-learn) also works and is the fallback. Which gradient boosting model to use is decided in Stage 3.
  - Wheels only, no building from source: a source build on ARM64 would need a C/C++ toolchain and is fragile. Rejected.
  - `requirements.txt` pins only the libraries the project uses directly, not every sub-dependency (`pip freeze`), so it stays readable. Rejected the full freeze for that reason.
  - imbalanced-learn installed for Stage 2, so resampling (e.g. SMOTE) can run inside cross-validation in a pipeline.
  - DuckDB reads the CSV directly; no separate database file.
  - Added `uplift_rate` (default 1.0) to the config so the sensitivity analysis can show that likely buyers might buy anyway.
  - `src/config.py` checks that the split sums to 1, costs are positive and uplift_rate is in (0, 1], and turns paths into absolute ones relative to the project root.
  - `.gitignore` excludes `data/raw/`, `data/processed/`, `.venv/`, `.env` and secret-like files, plus Python and Jupyter caches.
- Problems and how they were solved:
  - lightgbm has no ARM64 wheel. Solved by dropping it (see decisions).
  - The first smoke test crashed with `AttributeError: module 'inspect' has no attribute 'cleandoc'`. A helper script named `inspect.py` in the temporary working folder was hiding Python's built-in `inspect` module. Renamed the script and reran with `python -I` (isolated mode). It passed. The project itself was not affected.
- Next step: Stage 1, data understanding: EDA notebook, DuckDB funnel queries (5 SQL files in `sql/`), and a report of anything odd in the data.
