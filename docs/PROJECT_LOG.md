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

### Stage 1: Data understanding, 2026-12-16
- What I did:
  - Built `notebooks/01_data_understanding.ipynb` and ran it top to bottom (`jupyter nbconvert --execute`) without errors. It starts with the business understanding (situation, questions, data mining goal, success criteria, placeholder assumptions with break-even probability 0.10), then covers shape, dtypes, a column dictionary, target balance, missing values, duplicates, distributions, PageValues, conversion by segment, rare codes, correlations, consistency checks and the DuckDB queries. It ends with a table of odd findings and Stage 2 proposals.
  - Loaded the raw CSV into DuckDB and wrote 5 commented SQL queries in `sql/`. Checked that the SQL month table matches the pandas month table exactly.
  - Added reusable helpers in `src/`: `data.py` (raw loader, column groups, month order), `sql_utils.py` (DuckDB connection and SQL runner), `plotting.py` (chart style and saving).
  - Data was only read. Nothing was dropped, changed or relabelled.
- Why: CRISP-DM data understanding. Know the data's size, quality, quirks and signals before preparing it, so the Stage 2 decisions are based on evidence. The SQL shows the same funnel questions as a marketing analyst would ask in a warehouse.
- Files created or changed: `notebooks/01_data_understanding.ipynb`, `src/data.py`, `src/sql_utils.py`, `src/plotting.py`, `sql/01_conversion_by_month.sql`, `sql/02_conversion_by_visitor_type.sql`, `sql/03_conversion_by_traffic_type.sql`, `sql/04_engagement_funnel.sql`, `sql/05_conversion_by_browsing_depth.sql`, 8 figures in `reports/figures/`, `README.md` (status line, how to run the notebook), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - Shape 12,330 × 18. Dtypes: 7 int64 (Administrative, Informational, ProductRelated, OperatingSystems, Browser, Region, TrafficType), 7 float64 (the 3 durations, BounceRates, ExitRates, PageValues, SpecialDay), 2 str (Month, VisitorType), 2 bool (Weekend, Revenue).
  - Column statistics (n_unique; min / max / mean): Administrative 27; 0 / 27 / 2.3152. Administrative_Duration 3,335; 0 / 3,398.75 / 80.8186. Informational 17; 0 / 24 / 0.5036. Informational_Duration 1,258; 0 / 2,549.375 / 34.4724. ProductRelated 311; 0 / 705 / 31.7315. ProductRelated_Duration 9,551; 0 / 63,973.52 / 1,194.7462. BounceRates 1,872; 0 / 0.2 / 0.0222. ExitRates 4,777; 0 / 0.2 / 0.0431. PageValues 2,704; 0 / 361.76 / 5.8893. SpecialDay 6; 0 / 1 / 0.0614. Month 10. OperatingSystems 8 (codes 1 to 8). Browser 13 (1 to 13). Region 9 (1 to 9). TrafficType 20 (1 to 20). VisitorType 3. Weekend 2 (share TRUE 0.2326). Revenue 2 (share TRUE 0.1547).
  - Column meanings: from the dataset documentation (UCI page, Sakar et al. 2018). My assumptions, marked in the notebook: duration unit = seconds; session BounceRates and ExitRates are averages over the pages visited; the TrafficType examples (banner, SMS, direct). The meaning of VisitorType "Other" is not documented.
  - Target: FALSE 10,422 (84.53%), TRUE 1,908 (15.47%).
  - Missing values: 0 missing cells, 0 blank or placeholder text cells.
  - Duplicates: 125 extra duplicate rows; 201 rows in 76 identical patterns; buyers among the 125 extra rows: 0; among the 201: 0. All are minimal bounce sessions (0 admin and info pages, 1 to 2 product pages, all durations 0, BounceRates = ExitRates = 0.2, PageValues 0). Conversion would go from 15.4745% to 15.6329% if they were dropped (12,205 rows).
  - PageValues = 0: 9,600 sessions (77.86%), 370 buyers, conversion 3.85%, 19.39% of buyers. PageValues > 0: 2,730 sessions (22.14%), 1,538 buyers, conversion 56.34%, 80.61% of buyers.
  - Conversion by Month (sessions, rate): Feb 184, 1.63%; Mar 1,907, 10.07%; May 3,364, 10.85%; June 288, 10.07%; Jul 432, 15.28%; Aug 433, 17.55%; Sep 448, 19.20%; Oct 549, 20.95%; Nov 2,998, 25.35%; Dec 1,727, 12.51%.
  - Conversion by VisitorType: Returning_Visitor 10,551, 13.93% (77.04% of buyers); New_Visitor 1,694, 24.91% (22.12% of buyers); Other 85, 18.82% (0.84% of buyers).
  - Conversion by Weekend: weekday 9,462, 14.89%; weekend 2,868, 17.40%.
  - Conversion by TrafficType (sessions, rate): 1: 2,451, 10.69%; 2: 3,913, 21.65% (44.39% of all buyers); 3: 2,052, 8.77%; 4: 1,069, 15.43%; 5: 260, 21.54%; 6: 444, 11.94%; 7: 40, 30.00%; 8: 343, 27.70%; 9: 42, 9.52%; 10: 450, 20.00%; 11: 247, 19.03%; 12: 1, 0%; 13: 738, 5.83%; 14: 13, 15.38%; 15: 38, 0%; 16: 3, 33.33%; 17: 1, 0%; 18: 10, 0%; 19: 17, 5.88%; 20: 198, 25.25%.
  - Rare levels (< 1% of rows): 20 levels, 593 rows. Browser 9 (1), 11 (6), 12 (10), 7 (49), 13 (61), 3 (105). OperatingSystems 5 (6), 7 (7), 6 (19), 8 (79). TrafficType 12 (1), 17 (1), 16 (3), 18 (10), 14 (13), 19 (17), 15 (38), 7 (40), 9 (42). VisitorType Other (85). No rare levels in Region or Month.
  - Correlation with Revenue (Spearman ρ / Pearson r): PageValues 0.6264 / 0.4926; ExitRates −0.2545 / −0.2071; ProductRelated_Duration 0.2168 / 0.1524; ProductRelated 0.1985 / 0.1585; Administrative 0.1679 / 0.1389; Administrative_Duration 0.1640 / 0.0936; BounceRates −0.1490 / −0.1507; Informational 0.1139 / 0.0952; Informational_Duration 0.1121 / 0.0703; SpecialDay −0.0869 / −0.0823. Cramér's V with Revenue: Month 0.1767, TrafficType 0.1740, VisitorType 0.1047, OperatingSystems 0.0780, Browser 0.0474, Weekend 0.0293, Region 0.0274.
  - Feature pairs with |Spearman ρ| ≥ 0.7: Informational / Informational_Duration 0.951, Administrative / Administrative_Duration 0.941, ProductRelated / ProductRelated_Duration 0.883.
  - Consistency checks: 6 sessions with 0 pages of any type; pages > 0 but duration 0: Administrative 135, Informational 226, ProductRelated 717; pages 0 but duration > 0: 0; negative values: 0; BounceRates = ExitRates = 0.2: 700 sessions, 3 buyers (0.4286%); BounceRates > ExitRates: 175; total duration > 4 h: 27 (max 19.42 h); ProductRelated > 200: 148; skewness up to 7.579 (Informational_Duration).
  - SpecialDay is non-zero only in Feb (79 rows) and May (1,172 rows). VisitorType "Other" occurs only in Nov (22), Dec (62) and June (1). Feb has 1 New_Visitor out of 184 sessions. Browser and OperatingSystems are tied (e.g. Browser 8 only with OS 1, Browser 11 only with OS 5, Browser 13: 53 of 61 with OS 8).
  - SQL files and results:
    - `sql/01_conversion_by_month.sql`: sessions, buyers, conversion and share of sessions per month in calendar order. Result: the month table above; Nov highest (25.35%), Feb lowest (1.63%).
    - `sql/02_conversion_by_visitor_type.sql`: conversion and share of buyers per visitor type. Result: new visitors convert at 24.91% vs 13.93% for returning visitors, but returning visitors bring 77.04% of buyers.
    - `sql/03_conversion_by_traffic_type.sql`: conversion and share of buyers per traffic type, with a flag for groups under 100 sessions. Result: TrafficType 2 brings 44.39% of buyers at 21.65%; 9 of 20 types have fewer than 100 sessions.
    - `sql/04_engagement_funnel.sql`: nested funnel. Result: all sessions 12,330 (100%) → viewed a product page 12,292 (99.69%) → reached a page with a value 2,730 (22.14%; 22.21% of previous) → purchased 1,538 (12.47%; 56.34% of previous). All buyers: 1,908 (15.47%), so 370 bought without a recorded page value.
    - `sql/05_conversion_by_browsing_depth.sql`: conversion by number of product pages. Result: 0 pages 38 sessions, 15.79%; 1 to 5: 2,331, 4.12%; 6 to 20: 4,364, 13.22%; 21 to 50: 3,445, 19.88%; 51+: 2,152, 25.28%.
  - Figures in `reports/figures/`: `01_target_balance.png`, `02_numeric_distributions_by_revenue.png`, `03_pagevalues_zero_vs_positive.png`, `04_conversion_by_month.png`, `05_conversion_by_visitor_type_and_weekend.png`, `06_conversion_by_traffic_type.png`, `07_correlation_heatmap.png`, `08_correlation_with_revenue.png`.
- Decisions made and alternatives rejected:
  - Duplicates only reported, not dropped (as agreed). They will be dropped at the start of Stage 2, before the split.
  - Month labels left as they are ("June" not fixed yet). The SQL sorts months by calendar order without changing labels.
  - "Rare" defined as < 1% of rows (< 124 sessions). In the SQL and the traffic-type chart, groups under 100 sessions are flagged as unreliable.
  - Spearman ρ used next to Pearson r, because most numeric columns are heavily skewed. Cramér's V used for categorical columns instead of correlating the code numbers, which would be meaningless.
  - Cramér's V computed with a short numpy function instead of importing scipy, so no extra dependency is needed in `requirements.txt`.
  - Distributions shown on a `log1p` scale as density histograms, so buyers and non-buyers can be compared by shape.
  - DuckDB now loads the CSV into an in-memory table instead of querying the file through a view (this changes the Stage 0 note "DuckDB reads the CSV directly"). Reason: see problems below.
  - Charts follow one style: one blue for single series, blue/orange for non-buyers/buyers, a blue–grey–red diverging scale for the heatmap, sample sizes in the axis labels, and a dashed line for the overall rate.
  - The notebook was generated with a builder script (nbformat) and executed with nbconvert, so its outputs come from a real run. From now on the notebook itself is the source to edit.
- Problems and how they were solved:
  - DuckDB error `Could not convert string "FALSE" to 'INTEGER'`. With a view, DuckDB 2.0.1 pushed `CAST(Revenue AS INTEGER)` down into the CSV reader. Fixed by loading the CSV into an in-memory table with explicit BOOLEAN types for Revenue and Weekend (`src/sql_utils.py`).
  - Buyer counts came back as floats (3.0). DuckDB 2.0.1 returns `COUNT_IF` as HUGEINT, which pandas turns into float64. Fixed with an explicit `::BIGINT` cast in the SQL files.
  - PowerShell 5.1 `Set-Content -Encoding utf8` added a byte-order mark to one SQL file. Removed it; all SQL files are plain UTF-8.
  - Chart checks after rendering: in the traffic-type chart the footnote overlapped the axis label and groups with 3 sessions sat at the top. Moved the footnote and sorted reliable groups first, small groups below. Value labels collided with the dashed overall-rate line, so labels now sit inside the bar ends and the line is drawn behind the bars.
- Next step: Stage 2, data preparation. Drop exact duplicates before the split and log counts and conversion before and after; fix the "June" label; stratified 70/15/15 split with seed 42; scikit-learn Pipeline with ColumnTransformer (log1p and scaling for numeric, one-hot with training-set `min_frequency` for categorical); leakage review of every column with special attention to PageValues; compare class weights vs resampling inside cross-validation.

### Repository setup between Stage 1 and Stage 2: Git identity and first push, 2026-12-17
- What I did:
  - Checked the git identity before the first push. All 11 commits had my university email address as author and committer. Decided to use my GitHub noreply address instead.
  - Set `user.name` "Bhargavi Korde" and `user.email` `338112144+Bhargaviik@users.noreply.github.com` for this repository only (`git config` without `--global`). The global setting is unchanged.
  - Made a local backup branch `backup/pre-rewrite` (old commit `ab34c87`), then rewrote author and committer on all 11 commits of `feature/purchase-prediction` with `git filter-branch --env-filter`. Removed the duplicate `refs/original` copy that filter-branch leaves behind; the backup branch is the undo point.
  - Scanned everything that would be pushed (26 file versions in the branch history) for forbidden paths, large files, user paths, usernames, emails, tokens, keys and secrets.
  - Added the remote `origin` = `https://github.com/Bhargaviik/online-shoppers-purchase-prediction.git` (HTTPS) and pushed `feature/purchase-prediction` with upstream tracking (`git push -u origin feature/purchase-prediction`). No force push.
- Why: The repository is **public**, so anything pushed is visible to anyone and stays in the history. The noreply address keeps my personal email out of it.
- Files created or changed: `docs/PROJECT_LOG.md` (this entry). Git metadata only: author and committer on 11 commits, repository-local config, remote `origin`.
- Key outputs (exact numbers, figure filenames):
  - After the rewrite, `git log --format="%an <%ae> | %cn <%ce>" | sort -u` shows only `Bhargavi Korde <338112144+Bhargaviik@users.noreply.github.com>` for author and committer.
  - `git diff backup/pre-rewrite HEAD` is empty. The tree hash is the same (`b38a164`), and author dates, committer dates and messages (including the `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` lines, kept on purpose) are identical. The commit IDs changed (e.g. the Stage 1 log commit `ab34c87` → `d6a56bd`).
  - Scan: 28 tracked files, no `data/raw/`, no `.venv`, no `.env` or secrets, no file over 1 MB (largest: the notebook, 626 KB), no user paths, usernames, tokens or keys. One harmless hit: the word "OneDrive" in this log (the move described in Stage 0, no path).
  - Push result: `* [new branch] feature/purchase-prediction -> feature/purchase-prediction`. Remote and local at `d6a56bd`. No sign-in was needed.
  - Remote: `https://github.com/Bhargaviik/online-shoppers-purchase-prediction` (public). Branch: `feature/purchase-prediction`.
- Decisions made and alternatives rejected:
  - Noreply address instead of the university address (rejected: keeping the university address public).
  - Repository-local identity instead of changing the global git config (rejected: changing it for all my other projects).
  - `filter-branch --env-filter` instead of `rebase --exec "commit --amend --reset-author"`, because the rebase approach would reset the author dates.
  - `backup/pre-rewrite` stays local and is not pushed, because it still has the old email. It will be deleted only on my instruction.
  - Kept the `Co-Authored-By: Claude` line on the commits, so the AI assistance is visible.
  - Standing rule from now on: push after every stage, never force push, and no merge into main or pull request before Stage 7.
- Problems and how they were solved: The university email in the commit metadata was found before the first push and replaced (above). No other problems.
- Next step: Stage 2, data preparation.

### Stage 2: Data preparation, 2026-12-17
- What I did:
  - Dropped exact duplicates **before** the split and renamed "June" to "Jun" (`src/features.py: clean`).
  - Wrote a leakage review of every column, separating what is documented from my own judgement (notebook section 2.2).
  - Defined three feature sets (A all, B without PageValues, C session-start only) and tied each one to a moment during the visit.
  - Made the stratified 70/15/15 split with seed 42 from `config.yaml` (`make_splits`).
  - Built scikit-learn/imbalanced-learn pipelines (`build_pipeline`): numeric transform, rare-category grouping, optional SMOTENC, one-hot encoding, model.
  - Compared three ways of handling class imbalance (none, class weights, SMOTENC) with stratified 5-fold cross-validation on the **training set only**, for logistic regression and a default random forest, on all three feature sets (90 pipeline fits).
  - Added metric functions (`src/evaluation.py`) and 4 pytest tests (`tests/test_features.py`). All 4 pass.
  - Built `notebooks/02_data_preparation.ipynb` and ran it top to bottom (about 1.5 minutes) without errors or warnings.
- Why:
  - CRISP-DM data preparation: make the data model-ready without leaking information from validation or test rows, and decide which features are usable at the moment the shop wants to act.
  - Dropping duplicates before the split stops identical rows from landing in both training and test data.
- Files created or changed: `src/features.py` (new), `src/evaluation.py` (new), `src/config.py` (checks for the new settings), `config.yaml` (new sections `preprocessing` and `cv`), `tests/test_features.py` (new), `pyproject.toml` (new, pytest settings), `notebooks/02_data_preparation.ipynb` (new), `reports/figures/09_imbalance_cv_comparison.png` (new), `README.md` (status, how to run), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - Cleaning: before 12,330 rows, 1,908 buyers, conversion 15.4745%; after 12,205 rows, 1,908 buyers, conversion 15.6329%; 125 rows dropped, 0 duplicates left. Month levels: Aug, Dec, Feb, Jul, Jun, Mar, May, Nov, Oct, Sep.
  - Split (stratified, seed 42): train 8,543 rows, 1,336 buyers, 15.6385%; validation 1,831 rows, 286 buyers, 15.6199%; test 1,831 rows, 286 buyers, 15.6199%. Shares of rows: 70.00 / 15.00 / 15.00%. The test set was not used, apart from its row and buyer counts.
  - Leakage review (documented = UCI page or Sakar et al. 2018; judgement = my own reasoning):
    - Month, Weekend, SpecialDay, VisitorType, OperatingSystems, Browser, Region, TrafficType: known at session start. **Safe.** The meanings are documented. That each is available at the first request (date, cookie, user agent, IP location, referrer or campaign tag) is my judgement.
    - The 3 page counts and 3 durations: grow during the session. Documented: "updated in real time when a user takes an action". Judgement: the data holds end-of-session totals, which for buyers include pages after the purchase decision, and live scoring would see partial counts. **Usable, moderate risk.**
    - BounceRates, ExitRates: documented as Google Analytics metrics measured for each page. Judgement: page-level historical averages that can be looked up during the session; the session average is only final at the end, and exit rates of order-confirmation pages may link weakly to the outcome. **Usable, low to moderate risk.**
    - PageValues: documented as the "average value for a web page that a user visited before completing an e-commerce transaction". Judgement: credited from completed transactions, probably including this same session's purchase, and non-zero mainly on purchase-path pages, so known only late. **High risk:** kept only in set A, as a benchmark.
  - Feature sets: A_all 17 columns (7 log1p numeric, 3 plain numeric, 7 categorical) → **late in the session** (cart or checkout; e.g. an abandonment prompt). B_no_pagevalues 16 columns (6 / 3 / 7) → **during the session** after some browsing (e.g. chat prompt or recommendation). C_session_start 8 columns (0 / 1 / 7) → **at landing** (e.g. landing offer, bid adjustment). Predicting after the session has no business use, because the purchase is already known by then.
  - Columns after one-hot encoding: A 59, B 58, C 50 (the same for the scaled and unscaled pipelines).
  - Grouped as "infrequent" (< 1% of training rows): VisitorType Other (59 training rows); OperatingSystems 5, 6, 7, 8 (78 rows); Browser 3, 7, 9, 11, 12, 13 (165 rows); TrafficType 7, 9, 14, 15, 16, 18, 19 (120 rows). Month, Weekend and Region: none. TrafficType 12 and 17 are not in the training set and would map to "infrequent" if seen.
  - CV results (mean of 5 folds; PR-AUC ± std / recall in top 10% / recall at precision ≥ 50%). A random ranking has PR-AUC 0.1564; the highest possible recall in the top 10% is 0.639.
    - A_all, logistic regression: none 0.6961 ± 0.0094 / 0.4716 / 0.8593; class weights 0.6773 ± 0.0084 / 0.4618 / 0.8593; SMOTENC 0.6527 ± 0.0119 / 0.4581 / 0.7882.
    - A_all, random forest: none 0.7364 ± 0.0066 / 0.4955 / 0.8518; class weights 0.7270 ± 0.0105 / 0.4880 / 0.8615; SMOTENC 0.6769 ± 0.0145 / 0.4671 / 0.8525.
    - B_no_pagevalues, logistic regression: none 0.3508 ± 0.0184 / 0.2590 / 0.1235; class weights 0.3424 ± 0.0201 / 0.2545 / 0.0839; SMOTENC 0.3022 ± 0.0139 / 0.2223 / 0.0397.
    - B_no_pagevalues, random forest: none 0.3781 ± 0.0182 / 0.2867 / 0.2140; class weights 0.3854 ± 0.0247 / 0.2904 / 0.1870; SMOTENC 0.3416 ± 0.0270 / 0.2522 / 0.1077.
    - C_session_start, logistic regression: none 0.2784 ± 0.0097 / 0.2096 / 0.0150; class weights 0.2787 ± 0.0095 / 0.2043 / 0.0142; SMOTENC 0.2594 ± 0.0162 / 0.1946 / 0.0120.
    - C_session_start, random forest: none 0.2259 ± 0.0075 / 0.1467 / 0.0187; class weights 0.2188 ± 0.0095 / 0.1407 / 0.0120; SMOTENC 0.2174 ± 0.0145 / 0.1534 / 0.0060.
    - ROC-AUC (none / class weights / SMOTENC): A logistic regression 0.9149 / 0.9192 / 0.8982; A random forest 0.9236 / 0.9261 / 0.9196; B logistic regression 0.7596 / 0.7588 / 0.7222; B random forest 0.7685 / 0.7745 / 0.7555; C logistic regression 0.6954 / 0.6951 / 0.6695; C random forest 0.6168 / 0.6164 / 0.6108.
  - Findings: the feature set matters far more than the imbalance method. SMOTENC had the lowest PR-AUC in all 6 combinations, 0.009 to 0.060 below the best. It also took longer to fit: about 7 to 12 times for logistic regression and 2.2 to 2.5 times for the random forest (summed over 5 folds; timings vary slightly between runs). Class weights vs none are within about one fold standard deviation, except A logistic regression (none ahead by 0.0188). With C, logistic regression (0.2787) beats the untuned random forest (0.2259).
  - Figure: `reports/figures/09_imbalance_cv_comparison.png` (2 × 2 panels: PR-AUC and recall in the top 10%, for logistic regression and random forest, by feature set and imbalance method).
  - Tests: `test_clean_drops_duplicates_and_fixes_june`, `test_split_sizes_stratified_disjoint_and_reproducible`, `test_preprocessor_learns_from_training_rows_only` (with and without SMOTE) → 4 passed.
- Decisions made and alternatives rejected:
  - Drop duplicates before the split (rejected: keeping them, or dropping after the split, which could put copies in both train and test).
  - Random stratified split (rejected: a time-based split, because the data has only the month and no year or full date).
  - Two-step split with `train_test_split` (15% test, then 15/85 of the rest for validation), so the shares are exactly 70/15/15.
  - Rare categories: my own `RareCategoryGrouper` with `min_frequency: 0.01` in `config.yaml`, learned in `fit` on training rows only. Rejected: `OneHotEncoder(min_frequency=...)` alone, because SMOTENC must run *before* one-hot encoding and needs the rare levels already grouped. The grouper also maps levels never seen in training to "infrequent", and `OneHotEncoder(handle_unknown="ignore")` is a second safety net.
  - log1p + StandardScaler on the 3 counts, 3 durations and PageValues (logistic regression only). BounceRates, ExitRates and SpecialDay are only standardised, because they are bounded rates (0 to 0.2, 0 to 1). Tree models: no scaling.
  - SMOTENC instead of plain SMOTE (rejected: plain SMOTE after one-hot encoding would create fractional category values). The SMOTE variant always uses the scaled numeric columns, also for the random forest, because SMOTE uses distances; scaling does not change tree splits. This is the only exception to "trees get no scaling".
  - Resampling only inside the pipeline, so in cross-validation only the training folds are resampled (rejected: resampling before cross-validation, which leaks synthetic copies into the held-out folds).
  - Metrics: PR-AUC (main), ROC-AUC (reference), recall in the top 10% (`top_k_share: 0.10`) and recall at precision ≥ 50% (`precision_target: 0.50`), all set in `config.yaml`. Accuracy rejected (84% by predicting no one buys).
  - The imbalance comparison used logistic regression and a default random forest (300 trees). Gradient boosting and tuning are left to Stage 3.
  - Weekend treated as a category (equivalent to a 0/1 column).
  - Added `pyproject.toml` so a plain `pytest` finds `src/`.
  - Proposals for Stage 3 (not decided yet): drop SMOTE; tune `class_weight` (None or "balanced") as a hyperparameter; B as the main feature set, A as the benchmark, C as the earliest-moment baseline; tune tree depth and leaf size; check calibration in Stage 4 before using the 0.10 break-even probability.
- Problems and how they were solved:
  - Bug found by a test: scikit-learn's pandas output relabels a transformer's columns in the order they were fitted. `RareCategoryGrouper.transform` kept the caller's column order, so input with reordered columns got mislabelled columns. Inside the pipeline the order never changes, so no result was affected. Fixed by selecting the fitted columns in fitted order in `transform`.
  - pytest 9 fixtures cannot be called directly. Moved the synthetic data builder into a plain function `make_sessions()` used by the fixture.
  - A cell that only counts output columns fitted a logistic regression on unscaled data and raised 2 ConvergenceWarnings. It now uses a `DummyClassifier`, and the notebook runs without warnings. The cross-validation results were not affected.
  - After the first run, I corrected two numbers in my summary text: the SMOTE fit-time ratio and the smallest SMOTE gap (0.009, not 0.007).
  - Transparency note: before writing the notebook, a short smoke test of the pipeline code fitted on training data and scored the **validation** set once, only to check that the code ran. Those scores were not recorded or used for any decision. The test set was not touched.
- Next step: Stage 3, modelling. Logistic regression baseline, random forest and gradient boosting (XGBoost, or HistGradientBoosting as fallback), cross-validated hyperparameter search on the training set with a small grid, on feature sets A, B and C; compare models on the validation set.

### Between Stage 2 and Stage 3: housekeeping, neon chart style, Streamlit check, course coverage, 2026-12-17
- What I did:
  - Deleted the local branch `backup/pre-rewrite` (it held the 11 commits with my university email). Expired the reflog and pruned unreachable objects (`git reflog expire --expire=now --all`, `git gc --prune=now`), so the old commits are gone locally too. The remote history was not touched.
  - Introduced a neon-on-black chart style, defined once in `src/plotting.py`, and restyled all 9 existing figures by re-running notebooks 01 and 02.
  - Checked whether Streamlit can be installed on this Windows ARM64 machine, in a throwaway virtual environment outside the project, deleted afterwards. Nothing in the project was installed or changed.
  - Added a Limitations section to `README.md`: placeholder economics, the uplift caveat (likely buyers may buy anyway), end-of-session totals, PageValues leakage risk, data coverage.
- Why:
  - The public repository must not contain my personal email anywhere.
  - One visual identity across the portfolio, with fixed colour meanings.
  - A Streamlit app (Stage 7a) is planned for Streamlit Community Cloud, so I need to know early whether it can be developed and tested on this machine.
- Files created or changed: `src/plotting.py`, `notebooks/01_data_understanding.ipynb`, `notebooks/02_data_preparation.ipynb`, the 9 figures `reports/figures/01_…` to `09_…` (same file names), `README.md`, `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - Git after cleanup: local branches only `feature/purchase-prediction` (and `origin/feature/purchase-prediction`); remote branches only `refs/heads/feature/purchase-prediction`; 0 commits, messages or files with the university address in any local history; 0 unreachable objects.
  - Neon style: background `#000000`; neon pink `#FF2BD6` = buyers (Revenue TRUE); turquoise `#00F5D4` = non-buyers (Revenue FALSE); orange `#FF9500`, electric blue `#1F8BFF`, lime `#B6FF00` (and yellow `#FFE600` as a 4th) for other categories, feature sets, models and methods. Single-series bars use electric blue; small, unreliable groups are faded (alpha 0.45). Correlation heatmap: blue (negative) → dark grey (0) → orange (positive). White titles, value labels and legend text; light-grey axis text; grey gridlines; black legend box with a thin grey border; data lines 2 pt, reference lines 1.5 pt (about 3 px at 150 dpi). Figures are saved with a black facecolor.
  - Output check: all text outputs of notebook 01 are identical before and after the restyle (`diff` empty). In notebook 02 the only differing values are the `fit_seconds` column (wall-clock timing); every metric, count and table is identical.
  - Streamlit check (Python 3.13 ARM64, wheels only):
    - **The current Streamlit (1.68.0) cannot be installed on this machine.** It requires `pyarrow>=12,<27` (not 25.0.0). pyarrow has **no Windows ARM64 wheel** ("No matching distribution found"), and building it from source (`pyarrow-26.0.1.tar.gz`) failed while installing build dependencies.
    - Without the version pin, pip silently fell back to **Streamlit 0.84.1** (2021), the last version without pyarrow. Too old to use; noted as a trap.
    - ARM64 wheels exist for the project's compiled dependencies: numpy, pandas, scikit-learn, scipy, matplotlib, contourpy, kiwisolver, fonttools, pillow, xgboost, duckdb, pyyaml, pyzmq, tornado, psutil, rpds-py, MarkupSafe, charset-normalizer, watchdog, wcwidth. Most other dependencies (altair, pydeck, protobuf, requests, etc.) are pure-Python wheels.
    - Streamlit Community Cloud runs on Linux, where pyarrow wheels exist, so **deployment is not blocked**; only local development on this laptop is.
- Decisions made and alternatives rejected:
  - Pruned the old commits locally instead of keeping them in the reflog for 90 days.
  - Colour meanings fixed in `src/plotting.py` (constants `BUYER`, `NON_BUYER`, `OTHER`, `SINGLE`, `DIVERGING`) and used by every notebook. Rejected: setting colours per chart.
  - Heatmap uses orange/blue instead of pink/turquoise, because pink and turquoise are reserved for buyers and non-buyers.
  - Black text on the brightest heatmap cells (|ρ| > 0.6), white elsewhere, for contrast.
  - Plan for Stage 7a (not built yet): keep reusable logic in `src/`, save trained pipelines (`models/*.joblib`) and result tables (`reports/tables/*.csv`) as small committed artifacts, and never rely on `data/raw/`. Put the app's dependencies in a separate requirements file in the app folder, because adding streamlit to the root `requirements.txt` would break `pip install` on this ARM64 machine. For local testing of the app, the options are an x64 Python under Windows emulation, WSL2 (Linux ARM64, where pyarrow has wheels) or GitHub Codespaces. To decide in Stage 7a. The Cloud must use the same scikit-learn and xgboost versions as the ones that saved the models (pinned in `requirements.txt`).
- Problems and how they were solved:
  - Reading pip's JSON report failed with a cp1252 decode error. Fixed by opening it as UTF-8.
  - The palette validator from my charting guidelines needs Node.js, which is not installed. The six neon colours were set by the brief and all have high contrast on black. Readability was checked by rendering every figure and looking at it.
- Course coverage (where each course topic appears):
  - Outlier removal: Stage 1 (extreme values found: 27 sessions over 4 h, max 19.42 h, up to 705 product pages); **decision to keep them**, handled by log1p in Stage 2.
  - Transforming variables: Stage 2 (log1p, standardisation, one-hot encoding, rare-level grouping).
  - Imputation of missing values: Stage 1 (0 missing cells, 0 placeholder text cells), so **not needed**.
  - Balancing and resampling: Stage 2 (class weights vs SMOTENC vs none, inside cross-validation); Stage 3 (class weights in the grid).
  - Dimensionality reduction: not yet covered; PCA proposed as an optional comparison.
  - Logistic regression: Stage 2 and Stage 3 (baseline).
  - Feature selection: Stage 2 (feature sets chosen by the leakage review); Stage 5 (feature and permutation importance).
  - Confusion matrix: Stage 4.
  - Cross-validation: Stage 2 and Stage 3.
  - Decision trees: Stage 3 (random forest and gradient boosting are tree ensembles).
  - SVM and LDA: not yet covered; proposed as extra models.
  - Cluster analysis: Stage 6 (optional k-means segmentation).
- Next step: Stage 3, modelling.

### Stage 3: Modelling, 2026-12-17
- What I did:
  - Fixed the main feature set before any test-set use: **B_no_pagevalues** (all features except PageValues). A_all and C_session_start are reference sets. A feature set is never chosen by test-set results.
  - Grid search with 5-fold stratified cross-validation (seed 42) on the **training set only** (8,543 rows, 1,336 buyers), scored by PR-AUC, for 4 models on all 3 feature sets: logistic regression (baseline), random forest, XGBoost and HistGradientBoostingClassifier. 180 grid points in total.
  - Kept the better boosting implementation by CV PR-AUC on the main set B (XGBoost), and reported both.
  - Scored each selected model (logistic regression, random forest, XGBoost) **once** on the validation set (1,831 rows, 286 buyers), for each feature set. The test set was not used: the notebook deletes it right after the split.
  - Saved the best pipeline per feature set (by validation PR-AUC) and the result tables as small artifacts that do not need `data/raw/`.
  - Built and ran `notebooks/03_modelling.ipynb` (search about 9 minutes). Added `src/modeling.py`, ranking metrics in `src/evaluation.py`, and `tests/test_evaluation.py`; all 6 tests pass.
- Why: CRISP-DM modelling. Tune each model fairly with cross-validation on the training data, compare models on data none of them was tuned on (validation), and keep the test set for one final, honest estimate in Stage 4.
- Files created or changed: `config.yaml` (new `tuning` section; `paths.models`, `paths.tables`), `src/modeling.py` (new), `src/evaluation.py` (`precision_at_top_k`, `ranking_report`), `tests/test_evaluation.py` (new), `notebooks/03_modelling.ipynb` (new), `reports/figures/10_cv_pr_auc_by_model.png`, `reports/figures/11_validation_pr_curves_main_set.png`, `reports/tables/stage3_cv_grid_all.csv`, `reports/tables/stage3_cv_best.csv`, `reports/tables/stage3_validation_scores.csv`, `models/A_all__random_forest.joblib`, `models/B_no_pagevalues__random_forest.joblib`, `models/C_session_start__random_forest.joblib`, `README.md` (status, run steps, structure), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - Exact grids (`config.yaml` → `tuning`):
    - Logistic regression: `alpha` [0.1, 1.0, 10.0, 100.0] (= C 10, 1, 0.1, 0.01); `class_weight` [None, balanced] → 8 points.
    - Random forest: `n_estimators` [200, 500]; `max_depth` [8, 16, None]; `min_samples_leaf` [1, 5, 20]; `class_weight` [None, balanced] → 36 points.
    - XGBoost: `n_estimators` [400]; `learning_rate` [0.03, 0.1]; `max_depth` [3, 5]; `subsample` [0.8]; `scale_pos_weight` [1, balanced = 5.394461 = non-buyers / buyers in training] → 8 points.
    - HistGradientBoosting: `max_iter` [400]; `learning_rate` [0.03, 0.1]; `max_depth` [3, 5]; `class_weight` [None, balanced] → 8 points.
    - 60 points per feature set, 180 in total, each with 5 folds.
  - Best grid point and CV PR-AUC (mean ± std) per set and model:
    - A_all: logistic regression alpha 10, class_weight None, 0.6988 ± 0.0090; random forest class_weight None, max_depth 16, min_samples_leaf 5, n_estimators 500, 0.7461 ± 0.0081; XGBoost learning_rate 0.03, max_depth 3, scale_pos_weight 1, 0.7498 ± 0.0112; HistGradientBoosting class_weight None, learning_rate 0.03, max_depth 3, 0.7503 ± 0.0114.
    - B_no_pagevalues: logistic regression alpha 10, None, 0.3532 ± 0.0171; random forest balanced, 16, 5, 500, 0.3994 ± 0.0233; XGBoost 0.03, 5, 1, 0.3968 ± 0.0302; HistGradientBoosting None, 0.03, 5, 0.3840 ± 0.0294.
    - C_session_start: logistic regression alpha 10, balanced, 0.2798 ± 0.0121; random forest None, 8, 5, 200, 0.2851 ± 0.0187; XGBoost 0.03, 3, 5.394, 0.2762 ± 0.0098; HistGradientBoosting balanced, 0.03, 3, 0.2747 ± 0.0077.
  - Search time (s): A 4.3 / 91.0 / 7.3 / 10.6; B 0.9 / 143.0 / 18.6 / 12.0; C 0.7 / 221.5 / 14.5 / 28.8 (logistic regression / random forest / XGBoost / HistGradientBoosting).
  - Boosting choice on B: XGBoost 0.3968 vs HistGradientBoosting 0.3840 → **XGBoost kept**. The gap of 0.0128 is within one fold standard deviation.
  - Validation scores (PR-AUC / ROC-AUC / recall in top 10% / precision in top 10%). Random PR-AUC 0.1562; highest possible recall in the top 10% is 0.6402.
    - A_all: logistic regression 0.6278 / 0.8993 / 0.4371 / 0.6793; random forest 0.7242 / 0.9162 / 0.4965 / 0.7717; XGBoost 0.7221 / 0.9235 / 0.4685 / 0.7283.
    - **B_no_pagevalues: logistic regression 0.3026 / 0.7352 / 0.2238 / 0.3478; random forest 0.3481 / 0.7641 / 0.2448 / 0.3804; XGBoost 0.3289 / 0.7527 / 0.2308 / 0.3587.**
    - C_session_start: logistic regression 0.2389 / 0.6584 / 0.1818 / 0.2826; random forest 0.2486 / 0.6608 / 0.1958 / 0.3043; XGBoost 0.2448 / 0.6545 / 0.1888 / 0.2935.
  - **Headline (main set B): random forest, validation PR-AUC 0.3481.** Acting on the top 10% of sessions, 38.04% of contacts are buyers (2.4 times the 15.62% base rate), and 24.48% of all buyers are reached.
  - Random forest is the best model on validation for all three sets.
  - Saved models (training-only fit, joblib compress=3): `models/A_all__random_forest.joblib` 7.70 MB, `models/B_no_pagevalues__random_forest.joblib` 9.18 MB, `models/C_session_start__random_forest.joblib` 0.81 MB. Tables: `stage3_cv_grid_all.csv` 17.0 KB (180 rows), `stage3_cv_best.csv` 1.8 KB, `stage3_validation_scores.csv` 1.0 KB.
  - Figures: `reports/figures/10_cv_pr_auc_by_model.png` (best CV PR-AUC ± std per model and feature set), `reports/figures/11_validation_pr_curves_main_set.png` (validation precision–recall curves for set B).
- Decisions made and alternatives rejected:
  - Main set B fixed before testing (rejected: picking the set with the best test score, which would make the test score optimistic).
  - SMOTE dropped from tuning (consistently worse and slower in Stage 2); `class_weight` / `scale_pos_weight` tuned instead of fixed.
  - Logistic regression tuned via `alpha` instead of `C`, because scikit-learn 1.10 deprecates `C`. Same four strengths.
  - Small grids on purpose (rejected: large or randomised searches, which take longer and overfit the CV more). Fixed values: XGBoost 400 trees, subsample 0.8, `tree_method="hist"`; HistGradientBoosting 400 iterations, no early stopping (rejected: early stopping, which carves out its own internal validation split).
  - Boosting implementation chosen once, on B, and applied to all sets (rejected: choosing per set, which would make the sets harder to compare).
  - Model comparison on the validation set, one score per selected model (rejected: comparing on CV scores alone, which are slightly optimistic after the search, or on the test set).
  - Saved only the best model per set to keep the repository small (rejected: saving all 12 tuned models, which would add about 50 MB).
  - Parallel folds via `GridSearchCV(n_jobs=-1)`, with single-threaded models inside (rejected: parallelism inside the models as well, which would oversubscribe the 8 cores).
  - Limitation recorded in the notebook and README: A and B use end-of-session totals, while live scoring would see partial counts.
  - Proposal for Stage 4 (not decided): keep the training-only model and choose the threshold on validation; no refit on training plus validation before the test.
- Problems and how they were solved:
  - `FutureWarning: 'C' was deprecated in version 1.10` stopped the first timing run, because FutureWarnings are treated as errors. Switched the grid to `alpha` = 1/C.
  - `cv_table` showed `None` as NaN and depth 16 as 16.0. Fixed by keeping the parameters as objects and writing None as "None".
  - My first version of `tests/test_evaluation.py` had a meaningless assertion ("either 1.0 or 0.0"). Replaced it with the correct expected value (0.0), because scikit-learn's precision–recall curve always ends with a point at precision 1, recall 0.
  - During the parallel search, joblib's resource tracker printed `KeyError` tracebacks about temporary memmapping folders to the console. This is a known cleanup race on Windows that does not affect results. Checked that none of it (and no local path) was saved in the notebook.
  - Results caveat: on B, validation PR-AUC is lower than CV PR-AUC (random forest 0.3481 vs 0.3994; logistic regression 0.3026 vs 0.3532; XGBoost 0.3289 vs 0.3968). Likely reasons: only 286 validation buyers (noisy), and slight optimism from picking the best grid point. Both boosting models chose learning rate 0.03, the lowest value tried, on every set, so better settings may lie outside the small grid. The boosting depth grid has only two values (3 and 5).
  - Course topics still uncovered (proposals only): SVM and LDA as extra models, PCA as an optional dimensionality-reduction comparison.
- Next step: Stage 4, evaluation on the held-out test set, used once: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, calibration curve, lift and cumulative gain; cost-based threshold chosen on validation; sensitivity to cost, value and uplift.

### Stage 3 addendum: chart palette, SVM, LDA and PCA on set B, final-model rule, 2026-12-17
- What I did:
  - **Chart palette.** Switched all charts to the pink and turquoise families only:
    - Colours: pink `#FF2BD6` (buyers), turquoise `#00F5D4` (non-buyers), light pink `#FF9EEA`, deep magenta `#B0128F`, light turquoise `#A0FFF0`, dark turquoise `#00A896`.
    - Removed orange, electric blue, lime and yellow everywhere.
    - Restyled all 11 figures by re-running notebooks 01, 02 and 03.
  - **New models.** Added three course methods on the main set B, with the Stage 3 protocol: 5-fold stratified CV on the training set (seed 42), grid search scored by PR-AUC, one validation score per tuned model.
    - RBF support vector machine with sigmoid (Platt) calibration.
    - Linear discriminant analysis.
    - Logistic regression on PCA components of the scaled numeric columns.
  - **Final-model rule.** Declared before any test-set use (in the notebook header and in `src/modeling.py`), then applied: "the final model for set B is the one with the highest validation PR-AUC among all tuned models. If two are within 0.01, choose the simpler or better-calibrated one and say so. Sets A and C get their own best model by the same rule, as reference."
  - **Stage 3 reproduced.** Re-ran the Stage 3 grid searches (logistic regression, random forest, XGBoost) inside the new notebook, so every candidate has fitted probabilities for the Brier score. The CV and validation scores reproduce the Stage 3 tables exactly (largest difference 0.0).
  - **Saved artifacts.** Saved the final models and a manifest. Built and ran `notebooks/03b_modelling_addendum.ipynb` twice: the second run picks up the wording and figure fixes, and its results are identical to the first. Added `tests/test_modeling.py`; all 11 tests pass.
  - The test set was not used: the notebook deletes it right after the split.
- Why:
  - The palette was requested for one consistent visual identity.
  - SVM, LDA and dimensionality reduction (PCA) are course topics not yet covered.
  - A fixed, written selection rule prevents choosing the final model after seeing test results.
  - Brier scores were needed because the rule's tie-break and the Stage 4 profit formula both depend on the quality of the probabilities.
- Files created or changed:
  - Code and config:
    - `src/plotting.py`: new palette; `SERIES` styles (colour, line style, marker, hatch); `MODEL_ORDER` and `model_style`; `marks_at`; colour maps `DIVERGING` and `SEQUENTIAL`; `INK_ON_FILL`.
    - `src/features.py`: `build_pipeline(..., pca=False)`.
    - `src/modeling.py`: `ADDENDUM_MODELS`, `SCALED`, `TIER`, `make_pipeline`, `short_name`, `select_final`; the SVM and LDA estimators; prefix handling in `param_grid`.
    - `config.yaml`: grids for `svm_rbf`, `lda` and `pca_logistic_regression`.
    - `tests/test_modeling.py` (new).
  - Notebooks: `notebooks/01_data_understanding.ipynb`, `02_data_preparation.ipynb` and `03_modelling.ipynb` (re-run); `notebooks/03b_modelling_addendum.ipynb` (new).
  - Figures:
    - Restyled: `reports/figures/01_…` to `11_…`.
    - New: `reports/figures/12_pca_explained_variance_set_b.png`, `13_cv_pr_auc_set_b_all_models.png`, `14_validation_pr_curves_set_b_all_models.png`.
  - Tables:
    - New: `reports/tables/stage3b_cv_grid_all.csv` (32 grid points), `stage3b_cv_best.csv`, `stage3b_pca_explained_variance.csv`, `stage3b_validation_scores.csv`, `stage3b_final_models.csv`.
    - Changed: `stage3_cv_best.csv` (timing column only).
  - Models: `models/A_all__xgboost.joblib`, `models/C_session_start__logistic_regression.joblib` and `models/final_models.json` (all new).
  - Documentation: `README.md`, `CLAUDE.md`, `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - Palette check:
    - Notebook 01: text outputs identical before and after the restyle.
    - Notebook 02: only `fit_seconds` differs.
    - Notebook 03: only the search seconds differ.
    - The three Stage 3 model files written by the re-run give identical validation probabilities to the committed ones, so the committed files were kept.
  - Grids (set B):
    - RBF SVM: `C` [0.1, 1, 10], `gamma` [scale, 0.01], `class_weight` [None, balanced] → 12 points.
    - LDA (solver lsqr): `shrinkage` [None, auto, 0.1, 0.5] → 4 points.
    - PCA + logistic regression: `n_components` [2, 4, 6, 9], `alpha` [1, 10], `class_weight` [None, balanced] → 16 points.
  - Best CV PR-AUC (mean ± std):
    - RBF SVM 0.3631 ± 0.0151 (C 10, gamma 0.01, balanced).
    - PCA + logistic regression 0.3532 ± 0.0171 (9 components, alpha 10, None).
    - LDA 0.3400 ± 0.0127 (shrinkage 0.1).
    - For comparison, Stage 3 on B: random forest 0.3994, XGBoost 0.3968, HistGradientBoosting 0.3840, logistic regression 0.3532.
  - Search time (saved run): SVM 86.0 s, LDA 0.5 s, PCA + logistic regression 1.7 s; the Stage 3 re-run took 587.9 s. In the first run the SVM search took 2,113.8 s with identical results.
  - PCA on the 9 scaled numeric columns of B (training set):
    - Explained variance per component: 0.4651, 0.1923, 0.1304, 0.1075, 0.0669, 0.0126, 0.0096, 0.0087, 0.0069.
    - Cumulative: 2 components 0.6574; 5 components 0.9622.
    - Best CV PR-AUC by number of components: 2 → 0.3413, 4 → 0.3469, 6 → 0.3516, 9 → 0.3532.
  - Validation set B (PR-AUC / ROC-AUC / recall top 10% / precision top 10% / Brier):

    | Model | PR-AUC | ROC-AUC | Recall top 10% | Precision top 10% | Brier |
    |---|---|---|---|---|---|
    | Random forest | 0.3481 | 0.7641 | 0.2448 | 0.3804 | 0.1739 |
    | XGBoost | 0.3289 | 0.7527 | 0.2308 | 0.3587 | 0.1198 |
    | RBF SVM | 0.3093 | 0.7436 | 0.2448 | 0.3804 | 0.1199 |
    | PCA + logistic regression | 0.3026 | 0.7352 | 0.2238 | 0.3478 | 0.1206 |
    | Logistic regression | 0.3026 | 0.7352 | 0.2238 | 0.3478 | 0.1206 |
    | LDA | 0.2998 | 0.7234 | 0.2238 | 0.3478 | 0.1220 |

    - Reference: always predicting the training buyer share gives a Brier score of 0.1318.
    - Random PR-AUC is 0.1562.
  - Validation Brier scores, sets A and C:
    - A: random forest 0.0768, XGBoost 0.0742, logistic regression 0.0849.
    - C: random forest 0.1263, XGBoost 0.2264, logistic regression 0.2286.
  - **Final models (validation only; test set not used):**
    - **B_no_pagevalues (main): random forest.** PR-AUC 0.3481, Brier 0.1739. Highest PR-AUC; the gap to the next model (XGBoost) is 0.0193, so no model is within 0.01.
    - A_all (reference): XGBoost. PR-AUC 0.7221, Brier 0.0742. The random forest is higher (0.7242) but within 0.01. Both are tier 2, and XGBoost has the lower Brier score (0.0742 vs 0.0768).
    - C_session_start (reference): logistic regression. PR-AUC 0.2389, Brier 0.2286. The random forest (0.2486) and XGBoost (0.2448) are within 0.01, so the simpler tier wins.
  - Saved models (training-only fit):
    - `models/A_all__xgboost.joblib`: 0.09 MB.
    - `models/C_session_start__logistic_regression.joblib`: 0.003 MB.
    - `models/B_no_pagevalues__random_forest.joblib`: 9.18 MB, kept from Stage 3 after checking it gives identical probabilities.
    - `models/final_models.json`: names the final file per set, its parameters, validation scores and the reason.
  - Figures:
    - `12_pca_explained_variance_set_b.png`: variance per component and cumulative.
    - `13_cv_pr_auc_set_b_all_models.png`: CV PR-AUC ± std, 7 models on B.
    - `14_validation_pr_curves_set_b_all_models.png`: 6 validation PR curves on B, with PR-AUC and Brier in the legend.
- Decisions made and alternatives rejected:
  - **Palette details:**
    - Several series differ by colour and by line style, marker and hatch, so they stay distinguishable without colour.
    - Each model keeps the same style in every figure (`MODEL_ORDER`). The 7th model (PCA + logistic regression) reuses pink with its own dotted line, star marker and ring hatch, because the palette has 6 colours. Pink was chosen because the model is a logistic-regression variant.
    - Heatmap: dark turquoise → black → pink (signed values). Correlation bars: pink (positive) and dark turquoise (negative).
    - Black value labels on bright pink bars; white labels on black or faded bars.
    - Rejected: keeping orange, blue, lime and yellow for "other" categories (that was the old palette).
  - **RBF SVM instead of linear SVM.**
    - A linear SVM would be a third linear model next to logistic regression and LDA. The RBF kernel adds a non-linear model that is not a tree ensemble.
    - Time probe: one calibrated RBF fit on the training set took 5.4 s, so the grid fit the time box.
    - Rejected: `SVC(probability=True)`, which is deprecated in scikit-learn 1.10. Used `CalibratedClassifierCV(SVC, method="sigmoid", cv=3)` instead; the calibration uses inner folds of the training data only.
  - **LDA without class weights.** The priors only shift the intercept, which does not change the ranking, so PR-AUC is unaffected. Shrinkage was tuned because count and duration pairs are strongly correlated (Spearman 0.88 to 0.95).
  - **PCA on the numeric columns only.** One-hot categories are passed on unchanged. Rejected: PCA on 0/1 indicators, which mixes unrelated categories. `n_components` = 9 was included as the "no reduction" reference.
  - **How "simpler or better-calibrated" is applied**, fixed before results:
    1. Simpler tier first: tier 1 is logistic regression, LDA and PCA + logistic regression; tier 2 is RBF SVM, random forest and XGBoost.
    2. Then the lower validation Brier score.
    - Rejected: Brier score first. That would let a complex model beat a simple one on calibration alone, although calibration can be fixed afterwards.
    - Consequence in set C: logistic regression is chosen although its Brier score is the worst (0.2286, balanced weights). C is a reference set only.
  - **Candidates per set:** the models carried to validation in Stage 3 (logistic regression, random forest, XGBoost), plus the three new models on B. HistGradientBoosting is not a candidate, because Stage 3 dropped it by CV on B (0.3840 vs 0.3968) before validation scoring.
  - **Model files.** Kept the Stage 3 random forest files for A and C as Stage 3 artifacts; the manifest says which file is final. Rejected: deleting them, which would break the Stage 3 notebook's record. An existing model file is never rewritten if its predictions are identical, to keep the repository history small.
  - **Stage 4 consequence (to apply there, not decided by test data):** the set-B random forest's probabilities must be calibrated on training data before the profit calculation, because its Brier score (0.1739) is worse than the base-rate reference (0.1318).
- Problems and how they were solved:
  - `SVC(probability=True)` raised a FutureWarning (deprecated in 1.9, removed in 1.11), which is treated as an error. Switched to `CalibratedClassifierCV`.
  - The first SVM search took 2,113.8 s against my estimate of a few minutes; the second took 86.0 s with identical results. The cause is the machine state, not the code (not further identified). The notebook text reports both times.
  - Figure 11 markers bunched up at low recall, and the "random" label was clipped. Fixed with `marks_at` (markers at recall 0.1 to 0.9) and a label in the empty lower-left corner.
  - Figure 13 x labels overlapped. Fixed with line breaks, and the reference-line note moved to a footnote.
  - The `select_final` reason text was ungrammatical ("it is lower Brier score"). Fixed, and the test was updated.
  - Notebook 01 had garbled characters in two explanation cells ("CramÃ©r", "Ï", "Ã—"). They came from a mis-encoded builder script; re-encoded to "Cramér", "ρ" and "×".
  - The notebook 02 summary quoted SMOTE fit-time ratios from one run, and they changed in the re-run (now 6.6 to 9.3 times for logistic regression and 1.8 to 2.2 times for the random forest). Reworded to the range over both runs: 6.6 to 12.3 times and 1.8 to 2.4 times as long as no handling.
- Next step: Stage 4, evaluation on the held-out test set, used once.
  - Final models from `models/final_models.json`, trained on the training set only.
  - Probability calibration on training data.
  - Threshold chosen on validation.
  - Precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, calibration curve, lift and cumulative gain.
  - Bootstrap 95% confidence intervals.
  - Sensitivity to cost, value and uplift.

### Stage 4: Evaluation, 2026-12-17
- What I did:
  - Evaluated the three final models declared in Stage 3b, trained on the training set only:
    - B random forest (main set, headline);
    - A XGBoost and C logistic regression (reference sets).
  - **Calibration (training data only).**
    - 5-fold out-of-fold scores of each final pipeline on the training set.
    - Compared no calibration, sigmoid and isotonic by Brier score on a second 5-fold split of those out-of-fold scores.
    - Fitted the chosen calibrator on all out-of-fold scores. The final model itself is unchanged.
    - Checked that this gives exactly the same probabilities as scikit-learn's `CalibratedClassifierCV(cv=5, ensemble=False)` (largest difference 0.0 for B and C).
    - Reported the Brier score and calibration curves before and after, on validation.
  - **Threshold (validation).** Chose the profit-maximising threshold on calibrated probabilities on the validation set, from a grid of 0 to 1 in steps of 0.005, with the placeholder economics from `config.yaml`. Also chose a threshold for each of the 100 sensitivity combinations (5 costs × 5 values × 4 uplift rates) for the main model, on validation.
  - **Freeze.** Wrote every decision to `reports/tables/stage4_frozen_decisions.json` and `models/final_models.json` before the test set was used. The calibration methods, the 3 thresholds and the 100 sensitivity thresholds are all in it.
  - **Test (once).** Evaluated on the test set once:
    - at the frozen threshold: precision, recall, F1 and the confusion matrix;
    - threshold-free: ROC-AUC, PR-AUC, and recall and precision in the top 10%;
    - the Brier score and calibration curve;
    - cumulative gain and lift;
    - profit against contacting nobody, contacting everybody, and contacting a random share of the same size;
    - a budget view (profit when only the top X% are contacted);
    - bootstrap 95% confidence intervals (1,000 resamples, seed 42) for PR-AUC, precision in the top 10%, total profit, and profit minus "contact everybody";
    - the sensitivity heatmaps.
  - **Dry run.** Before the real run, I ran a copy of the notebook in which the validation set stood in for the test set, to catch code errors without seeing test results. That copy (`notebooks/_dryrun_04.ipynb`) was deleted and never committed. The real notebook was then run once.
  - Added `src/calibration.py`, `src/business.py`, gain/lift and bootstrap helpers in `src/evaluation.py`, and `tests/test_business.py` (7 tests). All 18 tests pass.
- Why:
  - CRISP-DM evaluation: one honest estimate of how the chosen models and decisions perform on unseen data, translated into the business question of whom to contact.
  - Calibration comes first, because the profit formula multiplies the probability by money. The set-B random forest's raw probabilities were inflated by balanced class weights.
- Files created or changed:
  - Code and config:
    - `src/calibration.py`, `src/business.py`, `tests/test_business.py` (all new).
    - `src/evaluation.py` (`gain_table`, `bootstrap`, `percentile_ci`).
    - `config.yaml` (new `evaluation` section: calibration_folds 5, calibration_bins 10, threshold_step 0.005, bootstrap_resamples 1000, ci_level 0.95, budget_shares).
  - Notebook: `notebooks/04_evaluation.ipynb` (new).
  - Figures (all new):
    - `reports/figures/15_calibration_validation_before_after.png`
    - `16_profit_curve_validation_set_b.png`
    - `17_confusion_matrices_test.png`
    - `18_calibration_test.png`
    - `19_cumulative_gain_and_lift_test.png`
    - `20_profit_test_vs_alternatives_set_b.png`
    - `21_budget_view_test_set_b.png`
    - `22_sensitivity_test_profit_set_b.png`
    - `23_sensitivity_threshold_set_b.png`
    - `24_sensitivity_advantage_set_b.png`
  - Tables (all new):
    - `reports/tables/stage4_calibration_training_cv.csv`
    - `stage4_calibration_validation.csv`
    - `stage4_threshold_validation.csv`
    - `stage4_profit_curve_validation_main.csv`
    - `stage4_frozen_decisions.json`
    - `stage4_test_metrics.csv`
    - `stage4_bootstrap_ci_test.csv`
    - `stage4_gain_lift_test.csv`
    - `stage4_budget_view_test_main.csv`
    - `stage4_sensitivity.csv`
  - Models:
    - `models/B_no_pagevalues__random_forest__calibrator_sigmoid.joblib` (544 bytes, new).
    - `models/C_session_start__logistic_regression__calibrator_sigmoid.joblib` (544 bytes, new).
    - `models/final_models.json` (calibration, threshold and calibrator file added).
  - Documentation: `README.md` (status, run step, Stage 4 results), `CLAUDE.md` (status), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - **Calibration, training-CV Brier score (none / sigmoid / isotonic):**
    - B 0.1684 / 0.1130 / 0.1133 → **sigmoid**.
    - A 0.0691 / 0.0692 / 0.0692 → **none**.
    - C 0.2214 / 0.1241 / 0.1242 → **sigmoid**.
    - Time for the out-of-fold scores: B 30.7 s, A 5.5 s, C 1.3 s.
  - **Validation, before → after calibration:**
    - B: Brier 0.1739 → 0.1172; log loss 0.5084 → 0.3695; mean predicted 0.3727 → 0.1579 (actual 0.1562).
    - C: Brier 0.2286 → 0.1274; mean predicted 0.4605 → 0.1573.
    - A: unchanged, 0.0742.
    - Reference: always predicting the training buyer share scores 0.1318.
    - PR-AUC is unchanged by calibration (B 0.3481, A 0.7221, C 0.2389).
  - **Thresholds chosen on validation** (break-even 0.10 with cost 5, value 50, uplift 1.0):

    | Set | Threshold | Contacted (validation) | Profit (validation) | Profit at 0.10 | Contact everybody |
    |---|---|---|---|---|---|
    | B | 0.080 | 62.53% | EUR 7,675 | EUR 7,560 | EUR 5,145 |
    | A | 0.110 | 29.11% | EUR 9,835 | EUR 9,710 | EUR 5,145 |
    | C | 0.085 | 75.75% | EUR 5,915 | EUR 5,825 | EUR 5,145 |

  - **Test set** (1,831 sessions, 286 buyers, random PR-AUC 0.1562):

    | Metric | B random forest | A XGBoost | C logistic regression |
    |---|---|---|---|
    | Contacted | 1,157 (63.19%) | 550 (30.04%) | 1,393 (76.08%) |
    | TP / FP / FN / TN | 269 / 888 / 17 / 657 | 262 / 288 / 24 / 1,257 | 261 / 1,132 / 25 / 413 |
    | Precision | 0.2325 | 0.4764 | 0.1874 |
    | Recall | 0.9406 | 0.9161 | 0.9126 |
    | F1 | 0.3728 | 0.6268 | 0.3109 |
    | ROC-AUC | 0.7872 | 0.9404 | 0.6986 |
    | PR-AUC | 0.3758 | 0.7679 | 0.2858 |
    | Recall top 10% | 0.2937 | 0.5280 | 0.2238 |
    | Precision top 10% | 0.4565 | 0.8207 | 0.3478 |
    | Brier raw → calibrated | 0.1705 → 0.1131 | 0.0657 (no calibration) | 0.2244 → 0.1231 |
    | Profit | EUR 7,665 | EUR 10,350 | EUR 6,085 |

    - Simple alternatives on test: contact nobody EUR 0; contact everybody EUR 5,145; random share of the same size (expected) EUR 3,251.10 for B, EUR 1,545.47 for A, EUR 3,914.25 for C.
  - **Bootstrap 95% CIs on test** (1,000 resamples, seed 42; percentile method):

    | Statistic | B | A | C |
    |---|---|---|---|
    | PR-AUC | 0.3292 to 0.4360 | 0.7190 to 0.8175 | 0.2480 to 0.3376 |
    | Precision top 10% | 0.3804 to 0.5326 | 0.7554 to 0.8804 | 0.2772 to 0.4186 |
    | Profit (EUR) | 6,289.75 to 9,045.38 | 9,034.25 to 11,705.13 | 4,714.75 to 7,520.00 |
    | Profit minus contact everybody (EUR) | 2,074.88 to 2,925.00 | 4,700.00 to 5,710.13 | 415.00 to 1,400.00 |

    - "Contact everybody" itself: EUR 3,695 to 6,645.
    - The profit difference to "contact everybody" was above 0 in 100% of resamples for all three models.
  - **Business reading for B.** The model leaves out 674 sessions (saves EUR 3,370 in contacts) and loses 17 buyers (EUR 850), for a net +EUR 2,520 (+49% over contacting everybody).
  - **Gain and lift on test, B:**

    | Top X% contacted | Buyers captured | Lift |
    |---|---|---|
    | 5% | 17.13% | 3.43 |
    | 10% | 29.37% | 2.94 |
    | 20% | 51.05% | 2.55 |
    | 30% | 65.03% | 2.17 |
    | 50% | 83.92% | 1.68 |

  - **Budget view on test, B (top X% → profit; random expected in brackets):**
    - 5% → EUR 1,990 (257);
    - 10% → EUR 3,280 (515);
    - 20% → EUR 5,465 (1,029);
    - 30% → EUR 6,550 (1,544);
    - 50% → EUR 7,420 (2,573);
    - 60% → EUR 7,755 (3,087), the highest of the listed shares;
    - 100% → EUR 5,145.
  - **Sensitivity (main model, 100 combinations, all placeholder values):**
    - Validation-chosen thresholds range from 0.020 to 1.000.
    - Versus the better of "contact everybody" and "contact nobody" on test: the model is ahead in 59 combinations, equal in 22 (threshold 1.000: nobody contacted), and behind in 19, by at most EUR 147.50.
      - 17 of those 19 are strict thresholds (0.600 or 0.625) that contact 0.98% to 1.37% of test sessions, which then lose a little.
      - 2 are cost EUR 1 with value 75 or 100 at uplift 1.0 (−EUR 17, −EUR 111), where contacting everybody is marginally better.
    - Contacting everybody is profitable in only 36 of 100 combinations. By uplift (combinations where the model is ahead / where everybody is profitable): 1.0 → 21 / 17; 0.5 → 19 / 11; 0.25 → 13 / 6; 0.1 → 6 / 2.
    - Largest advantage: EUR 8,970 (uplift 1.0, cost 15, value 100).
    - At cost 5 and value 50:

      | Uplift | Threshold | Contacted (test) | Model profit | Contact everybody |
      |---|---|---|---|---|
      | 1.0 | 0.080 | 63.19% | EUR 7,665 | EUR 5,145 |
      | 0.5 | 0.235 | 24.85% | EUR 1,775 | −EUR 2,005 |
      | 0.25 | 0.480 | 4.53% | EUR 110 | −EUR 5,580 |
      | 0.1 | 1.000 | nobody | EUR 0 | −EUR 7,725 |

  - Test scores are higher than validation (B PR-AUC 0.3758 vs 0.3481). The validation value lies inside the test CI, which is consistent with sampling noise. Nothing was changed.
- Decisions made and alternatives rejected:
  - **No refit on training plus validation** (as decided). Rejected because the threshold and calibrator chosen on validation would then belong to a different model than the one tested. Mentioned in the notebook as an option not taken.
  - **Calibration on training out-of-fold scores, keeping the final model unchanged** (`ensemble=False`).
    - Rejected: `ensemble=True`, which averages 5 refitted copies and would no longer be the declared final model.
    - Rejected: calibrating on validation, which would leave no clean data for choosing the threshold.
  - **Method choice by training-CV Brier score** among none, sigmoid and isotonic (on an exact tie, the simpler one). Sigmoid won for B and C by 0.0003 and 0.0001 over isotonic; for A, no calibration was best. Rejected: choosing by validation Brier score, which would use validation twice.
  - **Threshold choice.** Profit-maximising on validation using the actual outcomes; on a tie, the highest threshold (fewer contacts for the same profit). Rejected: simply using the theoretical break-even 0.10. It is reported for comparison (EUR 115 less on validation for B), but the brief asked for the profit-maximising threshold.
  - **Calibrated vs raw scores.** Ranking metrics (PR-AUC, ROC-AUC, top-k, gain, lift, budget view) use the raw scores; the calibration is monotone, so the order is the same, and raw scores avoid ties at top-k cut-offs. Probability metrics and the threshold use calibrated probabilities.
  - **Baselines.** "Random X%" is reported as its expected value (X × profit of contacting everybody), not one random draw. Rejected: a single random draw, which would add noise.
  - **Bootstrap.** Paired: the same resampled sessions for the model and for "contact everybody", so their difference has its own interval. The threshold and calibration stay fixed in every resample.
  - **Sensitivity** only for the main model B. A and C are references. Thresholds per combination were chosen on validation and frozen before the test.
  - **Dry run with validation standing in for test**, to debug the test-phase code without seeing test results. Rejected: debugging on the real test set.
  - **Calibrators** saved as small separate files (544 bytes each) rather than full calibrated pipelines, which would duplicate the 9.18 MB random forest. The manifest records which calibrator belongs to which model.
- Problems and how they were solved:
  - `CalibratedClassifierCV` with a `FrozenEstimator` needs an estimator with `predict`. Added `predict` to the score pass-through estimator in `src/calibration.py`.
  - A `\n` inside an f-string in the notebook builder was escaped one level too shallow, which gave a SyntaxError in the dry run. Fixed in the builder before the real run.
  - Layout fixes after viewing the dry-run figures:
    - figure 16: the annotation overlapped the title and curves;
    - figure 19: the gain annotations sat on the curves;
    - figure 21: the legend covered the label;
    - figures 22 to 24: y labels overlapped between panels.
    All fixed before the real run.
  - The chosen threshold for B (0.080) sits below the break-even 0.10. The validation profit curve is flat around its peak (EUR 7,675 at 0.080 vs EUR 7,560 at 0.10), so the exact maximum partly reflects noise; the rule was applied as declared.
- Next step: Stage 5, explainability for the main model: feature importance and permutation importance (on validation), described as associations, not causes.

### Stage 5: Explainability, 2026-12-17
- What I did:
  - Explained the three final models from Stage 3b, unchanged:
    - B random forest (headline);
    - A XGBoost, to show how dominant PageValues is;
    - C logistic regression, briefly.
  - Everything was computed on the **validation set**. The test set stays closed after its one use in Stage 4: the notebook discards the test split unread.
  - **Permutation importance:**
    - scored by the drop in validation PR-AUC;
    - 20 shuffles per feature, seed 42 from `config.yaml`;
    - on the **original columns** (before one-hot encoding), so each feature gets one importance.
  - **Grouped permutation importance** for the three correlated page pairs (count + duration for Administrative, Informational, ProductRelated). Each pair is shuffled together with the same row order.
  - **Impurity importance** of the set-B random forest (one-hot dummies summed back per feature), compared with permutation importance.
  - **Logistic regression on set B as a cross-check:**
    - refitted on the training set with the Stage 3 settings (alpha 10, no class weight; not saved);
    - coefficients converted to odds ratios: per +1 SD for numeric features, against the most common level for categories.
  - **Partial dependence** (calibrated probabilities) for the 4 most important numeric features of B, with the 10th to 90th percentile band of the individual (ICE) curves and the observed buyer share for comparison.
  - **Conversion by Month and VisitorType,** three values per level: observed buyer share, the model's mean probability for those sessions, and partial dependence (all sessions set to that level).
  - **Business reading** of the top 5 drivers. Each comes with what the model sees, a possible confounder and an A/B-testable hypothesis. It is stated in the notebook, README and this log that these are **associations, not causes**.
  - Added `src/explain.py` and `tests/test_explain.py` (5 tests). All 23 tests pass.
  - The notebook ran twice (the second time after adding the interpretation text and figure fixes). The importance results were identical in both runs (largest difference 0.0).
- Why:
  - CRISP-DM evaluation continued: the business needs to know what signals a purchase (question 2 of the README), not only who to contact.
  - Permutation importance on validation measures what the model uses on unseen data, with the metric that matters (PR-AUC).
  - The grouped version is needed because single-feature importance understates correlated pairs.
  - The logistic regression links the result to the course topic (odds ratios) and checks that the associations do not depend on one model.
- Files created or changed:
  - Code and config:
    - `src/explain.py`, `tests/test_explain.py` (new).
    - `config.yaml`, new `explainability` section: permutation_repeats 20; groups (the three page pairs); pdp_top_numeric 4; pdp_grid_points 30; pdp_upper_quantile 0.95; ice_band [0.10, 0.90].
  - Notebook: `notebooks/05_explainability.ipynb` (new, 0.90 MB because of embedded figures).
  - Figures (all new):
    - `reports/figures/25_permutation_importance_set_b.png`
    - `26_permutation_importance_sets_a_c.png`
    - `27_rf_impurity_vs_permutation_set_b.png`
    - `28_logistic_odds_ratios_set_b.png`
    - `29_partial_dependence_set_b.png`
    - `30_month_visitortype_set_b.png`
  - Tables (all new):
    - `reports/tables/stage5_spearman_pairs.csv`
    - `stage5_permutation_importance.csv`
    - `stage5_permutation_importance_repeats.csv` (67 KB, every shuffle)
    - `stage5_rf_impurity_vs_permutation_set_b.csv`
    - `stage5_logistic_odds_ratios_set_b.csv`
    - `stage5_partial_dependence_set_b.csv`
    - `stage5_category_views_set_b.csv`
  - Models: none changed, none added. No large files.
  - Documentation: `README.md` (status, run step, Stage 5 results), `CLAUDE.md` (status), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - **Check.** Validation PR-AUC reproduced exactly: B 0.3481, A 0.7221, C 0.2389. The refitted logistic regression gives 0.3026, identical to Stage 3 (difference 0.0).
  - **Spearman correlation of the page pairs (training):**
    - Administrative 0.9412;
    - Informational 0.9510;
    - ProductRelated 0.8781.

    78.71% of training sessions have neither informational pages nor informational time.
  - **Permutation importance, B random forest** (baseline 0.3481; mean drop ± SD over 20 shuffles; figure 25):

    | Feature | Drop | Feature | Drop |
    |---|---|---|---|
    | Month | 0.0629 ± 0.0127 | Region | 0.0101 ± 0.0032 |
    | ProductRelated_Duration | 0.0462 ± 0.0066 | TrafficType | 0.0073 ± 0.0063 |
    | ExitRates | 0.0397 ± 0.0132 | Administrative_Duration | 0.0068 ± 0.0084 |
    | ProductRelated | 0.0287 ± 0.0117 | OperatingSystems | 0.0057 ± 0.0043 |
    | VisitorType | 0.0182 ± 0.0049 | Weekend | 0.0040 ± 0.0043 |
    | BounceRates | 0.0165 ± 0.0111 | SpecialDay | 0.0024 ± 0.0033 |
    | Administrative | 0.0129 ± 0.0061 | Informational | 0.0021 ± 0.0024 |
    | | | Browser | −0.0006 ± 0.0013 |
    | | | Informational_Duration | −0.0027 ± 0.0015 |

  - **Grouped importance, B** (together vs count alone vs time alone):

    | Pair | Together | Count alone | Time alone | Sum of singles |
    |---|---|---|---|---|
    | ProductRelated | 0.0653 ± 0.0132 | 0.0287 | 0.0462 | 0.0749 |
    | Administrative | 0.0238 ± 0.0113 | 0.0129 | 0.0068 | 0.0197 |
    | Informational | 0.0001 ± 0.0029 | 0.0021 | −0.0027 | |

    - Product-page engagement as a pair is the largest driver, level with Month (0.0653 vs 0.0629, difference far below one SD).
    - Why single-feature importance understates a pair: the partner column still carries the shared information, so shuffling one column barely hurts the model.
    - For ProductRelated the pair is worth less than the sum of the singles, because shuffling one member alone also creates unrealistic sessions, which adds its own damage.
    - Run time for B: 79.0 s in run 1 and 47.2 s in run 2 (machine load; same results).
  - **A XGBoost** (figure 26):
    - PageValues 0.5200 ± 0.0111: shuffling it drops PR-AUC from 0.7221 to 0.2021, below B (0.3481) and C (0.2389).
    - Next: Month 0.0417, ProductRelated pair 0.0383, ExitRates 0.0301, Administrative pair 0.0255, BounceRates 0.0198.
  - **C logistic regression** (figure 26):
    - Month 0.0333, TrafficType 0.0193, OperatingSystems 0.0107;
    - SpecialDay 0.0040, VisitorType 0.0017, Browser 0.0006, Region 0.0001, Weekend −0.0010.
  - **Impurity vs permutation, B** (shares; figure 27):
    - Both methods have the same top 4: Month, ProductRelated_Duration, ExitRates, ProductRelated.
    - Impurity ranks ExitRates 1st (0.1754; permutation 3rd, 0.1506) and Month 3rd (0.1043; permutation 1st, 0.2388).
    - VisitorType is 10th by impurity (0.0351) and 5th by permutation (0.0692), the largest rank difference (5).
    - Administrative_Duration is 6th by impurity (0.0706) and 10th by permutation (0.0258).
    - Informational_Duration (impurity 12th, 0.0240) and Browser (13th, 0.0206) get 0 by permutation.
    - Explanation: impurity importance is measured on training data and favours continuous columns with many split points (ExitRates 3,581 distinct training values, Administrative_Duration 2,513) over few-level categories (Month 10, VisitorType 3).
  - **Logistic regression odds ratios, B** (figure 28):
    - Numeric, per +1 SD:

      | Feature | Odds ratio | One SD means |
      |---|---|---|
      | ProductRelated_Duration | 1.81 | (1 + seconds) × 7.01 |
      | BounceRates | 1.09 | +0.0447 |
      | Administrative_Duration | 1.07 | |
      | Informational_Duration | 1.03 | |
      | Administrative | 1.02 | |
      | Informational | 1.01 | |
      | SpecialDay | 0.90 | +0.1997 |
      | ProductRelated | 0.88 | (1 + pages) × 3.03 |
      | ExitRates | 0.35 | +0.0457 |

    - Month against May: Nov 2.02, Oct 1.53, Jul 1.35, Aug 1.31, Sep 1.25, Jun 1.06, Dec 0.83, Mar 0.74, Feb 0.74.
    - New against returning visitors 1.40; Other (59 training sessions) 1.30; Weekend 1.05.
    - Correlated pairs split their effect. ProductRelated count and time both up 1 SD: 1.59. BounceRates and ExitRates (Pearson 0.8976 in training) both up 1 SD: 0.38.
  - **Partial dependence, B, calibrated** (figure 29):

    | Feature | Partial dependence |
    |---|---|
    | ProductRelated_Duration | 0.0845 to 0.0918 up to 184 s; 0.0940 at 269 s; 0.1780 at 920 s; plateau 0.18 (0.1808 at 4,098 s) |
    | ExitRates | 0.2027 at 0; 0.1658 at 0.02; 0.1280 at 0.03; 0.0816 at 0.05; 0.0724 at 0.2 |
    | ProductRelated | 0.1073 to 0.1117 for 0 to 6 pages; 0.1554 at 14; highest 0.1629 at 27 to 30; 0.1496 at 107.5 |
    | BounceRates | 0.1700 at 0; 0.1201 at 0.0167; 0.1009 at 0.2 |

  - **Month and VisitorType, B** (validation; observed / model on these sessions / all sessions set to the level; figure 30):

    | Level | n | Observed | Model, these sessions | All set to level |
    |---|---|---|---|---|
    | Nov | 440 | 0.2341 | 0.2557 | 0.2104 |
    | Oct | 86 | 0.1744 | 0.1802 | 0.1716 |
    | May | 467 | 0.1049 | 0.1113 | 0.1299 |
    | Mar | 285 | 0.1404 | 0.1131 | 0.1179 |
    | Dec | 263 | 0.1445 | 0.1428 | 0.1261 |
    | Feb | 24 | 0.0000 | 0.0711 | 0.1278 |
    | Sep | 76 | 0.2237 | 0.1833 | 0.1482 |
    | Returning | 1,565 | 0.1431 | 0.1452 | 0.1515 |
    | New | 253 | 0.2253 | 0.2350 | 0.2026 |
    | Other | 13 | 0.3846 | 0.1933 | 0.1779 |

    - The model attributes 0.0805 of the observed November–May gap (0.1292) to the month itself.
    - It keeps 0.0511 of the new vs returning gap.
  - **Facts used for the confounders (training set):**
    - November has 40.64% of buyers but 24.46% of sessions.
    - New-visitor share by month: Sep 23.18%, Oct 22.61%, Dec 18.93%, Nov 14.78%, overall 13.73%, May 9.35%, Feb 0%.
    - Medians, buyers vs non-buyers: 29 vs 16 product pages; 1,125.65 s vs 529.29 s of product time; ExitRates 0.0162 vs 0.0286; BounceRates 0 vs 0.0040.
  - **Top drivers, business reading** (notebook section 5.7; all associations, not causes):

    | Driver | Possible confounder | Hypothesis to A/B test |
    |---|---|---|
    | Product-page engagement | purchase intent; checkout needs product pages | recommendations on product pages raise conversion |
    | Month (November) | season, Black Friday, campaigns, one year of data | an intervention earns more uplift off-peak |
    | Exit and bounce rates | mechanical (cart and checkout pages have low exit rates; a bounce cannot buy) | an exit-intent prompt on high-exit product pages |
    | Visitor type (new) | month and campaign mix; cookie deletion | a welcome offer has more uplift for new visitors |
    | Administrative pages | login and account pages are part of checkout | guest checkout raises conversion |

  - **Stage 4 threshold in the sensitivity analysis (clarification asked for in Stage 5).**
    - The threshold was **re-optimised for each of the 100 scenarios**, not kept at 0.080. For every combination of cost, value and uplift, the profit-maximising threshold was chosen on validation (section 4.3 of notebook 04), frozen in `stage4_frozen_decisions.json` before the test, and only applied on test.
    - 13 distinct thresholds were chosen (0.020 to 1.000); 0.080 was the choice in 7 scenarios.
    - The 19 scenarios where the model was behind the better simple rule are therefore **not** caused by a fixed threshold:
      - **17 scenarios.** The break-even probability is 0.50 or higher, so contacting is only worth it for a handful of sessions. The validation search found a strict threshold (0.600 or 0.625) at which 4 to 13 validation sessions (0.22% to 0.71%) happened to make a small profit (EUR 4 to 50). On test the same thresholds contacted 0.98% to 1.37% of sessions and lost EUR 7 to 147.50, while "contact nobody" earns EUR 0. This is the threshold overfitting a few validation sessions, not a wrong threshold policy.
      - **2 scenarios.** Cost EUR 1, value 75 or 100, uplift 1.0: contacts are so cheap that "contact everybody" is almost optimal; the model was behind by EUR 17 and EUR 111.
    - The 22 ties are scenarios where the validation threshold was 1.000 (nobody contacted), the same as the best simple rule.
    - A possible improvement for Stage 7: contact nobody unless the validation profit at the chosen threshold exceeds a minimum (or a minimum number of contacted sessions). This was not applied, because it would be a rule chosen after seeing test results.
- Decisions made and alternatives rejected:
  - **Validation set for all explanations.** Rejected: the test set, which stays closed after one use. Rejected: the training set, where the trees fit noise and importance would be inflated.
  - **Shuffle original columns, not one-hot dummies,** so Month gets one importance. Rejected: scikit-learn's permutation importance applied after encoding, which would split Month into 10 dummies. Own function (`src/explain.py`) instead of `sklearn.inspection.permutation_importance`, because the latter cannot shuffle a group of columns together; the same function does single and grouped shuffles.
  - **Raw scores for permutation importance.** The sigmoid calibrators keep the order, so PR-AUC is identical. Calibrated probabilities for partial dependence and category views, because those are read as probabilities.
  - **Groups: only the three page pairs** (as briefed). BounceRates and ExitRates are also correlated (Pearson 0.8976, Spearman 0.5854 in training) but were not grouped. Their correlation is mentioned in the odds-ratio reading instead. Possible addition if wanted.
  - **Partial dependence with a percentile band of individual curves** instead of drawing individual (ICE) lines. Thin ICE lines would break the 2-pt minimum line width of the chart style; the band shows the same spread.
  - **Grid up to the 95th percentile** (sparse tails left out). Rejected: the full range, which is dominated by a few extreme sessions.
  - **Odds ratios for categories against the most common level** (May, Returning_Visitor, Weekend False), because the pipeline one-hot encodes without a dropped level. Rejected: reporting raw per-dummy coefficients, which have no fixed reference under L2 regularisation.
  - **No confidence intervals for the odds ratios.** The model is L2-regularised (alpha 10), so standard errors are not valid; the reading states that the penalty shrinks the sizes.
  - **Logistic regression refitted, not saved.** It takes under a second and is only a cross-check. The model files were not retrained or recommitted.
  - **Top drivers for the business reading** follow the permutation ranking, with the page pairs counted as groups. Rejected: the impurity ranking, which is biased towards continuous columns.
- Problems and how they were solved:
  - Figure fixes after the first run, all fixed in the second run:
    - figure 25: value labels of the grouped panel floated at a fixed height; now placed above each error bar;
    - figure 28: the log axis showed labels like 3 × 10⁻¹; now plain ticks;
    - figure 29: the legend covered the band; moved below the panels;
    - figure 30: the buyer-share label overlapped the November bars, and February's observed value (0) had no visible bar; label moved, "0.000" printed.
  - A quick check script failed with an IndexError, because the partial dependence grids have fewer than 30 points after duplicates are removed (zero-inflated features). It was a console check only, re-run printing the whole grids; the notebook was not affected.
  - The run time of the set-B permutation step varied (79.0 s vs 47.2 s) with machine load; results identical.
- Next step: Stage 6, optional k-means segmentation (approved). It starts only after "continue".

### Stage 6: Segmentation (k-means), 2026-12-17
- What I did:
  - **Clustering (training set only).** Fitted a scaler and k-means on the training set; validation sessions were assigned with the fitted objects. The test split is discarded unread.
  - **Inputs (8 behaviour columns from set B):** Administrative, Informational, ProductRelated and their 3 durations (log1p, then standardised), plus BounceRates and ExitRates (standardised).
  - **Not inputs:**
    - Revenue and PageValues.
    - VisitorType, Month, TrafficType, Weekend and SpecialDay, used only to profile the segments.
  - **Choosing k (2 to 8, training):** inertia (elbow plot), silhouette score, smallest segment share, and stability. For stability, every k was fitted with 5 seeds (42, 1, 2, 3, 4) and every pair of fits compared with the adjusted Rand index (10 pairs).
  - **Check:** refitted the chosen k with SpecialDay as an extra input and compared it with the main segments (ARI).
  - Named the segments in marketing language from the behaviour profile only, before looking at conversion.
  - **Profile table per segment:**
    - size and conversion with 95% Wilson intervals, training and validation;
    - median engagement;
    - shares of visitor types, months, traffic types, weekend and special days.
  - **Main model per segment (validation only).** The set-B random forest with its sigmoid calibrator was evaluated within each segment at the frozen Stage 4 threshold 0.080:
    - conversion rate;
    - precision in the segment's top 10%;
    - calibration (mean calibrated P against actual buyer share);
    - realised and model-expected profit with the config placeholders, against contacting the whole segment.

    Segments with fewer than 30 validation buyers are flagged unreliable.
  - Wrote a business action per segment as a hypothesis with an A/B-test design. It is stated in the notebook, README and this log that segments are descriptive groupings and associations, not causes.
  - Added `src/segments.py` and `tests/test_segments.py` (6 tests), plus segment styles in `src/plotting.py`. All 29 tests pass.
  - The notebook ran twice (the second time with names, text and figure fixes); the results were identical (largest difference 8.7e-19). Run time about 25 s.
- Why:
  - Stage list: optional k-means segmentation, approved after Stage 5.
  - Marketing teams act on groups, not single scores. The segments show which kinds of sessions exist and where the model adds value.
  - Time-boxed: one method (k-means), one feature view, no extra algorithms.
- Files created or changed:
  - Code and config:
    - `src/segments.py`, `tests/test_segments.py` (new).
    - `src/plotting.py` (`SEGMENTS`, `segment_style`: pink, turquoise, light pink, light turquoise and dark turquoise, each with its own line style, marker and hatch).
    - `config.yaml`, new `segmentation` section: k_range 2 to 8; n_init 10; stability_seeds [42, 1, 2, 3, 4]; silhouette_tolerance 0.03; min_segment_share 0.05; min_ari 0.90; min_buyers_reliable 30; segment names.
  - Notebook: `notebooks/06_segmentation.ipynb` (new, 0.65 MB).
  - Figures (all new):
    - `reports/figures/31_kmeans_elbow_silhouette.png`
    - `32_segment_behaviour_profile.png`
    - `33_segment_mix.png`
    - `34_segment_model_performance_validation.png`
  - Tables (all new):
    - `reports/tables/stage6_k_selection.csv`
    - `stage6_segment_profiles.csv`
    - `stage6_segment_mix_train.csv`
    - `stage6_segment_model_validation.csv`
  - Models: none changed, none saved (k-means refits in seconds). No large files.
  - Documentation: `README.md` (status, run step, Stage 6 results), `CLAUDE.md` (status, Stage 7 pending item), `docs/PROJECT_LOG.md`.
- Key outputs (exact numbers, figure filenames):
  - **SpecialDay (training):** non-zero in 10.36% of sessions, only in May and February.
  - **k scan, training** (figure 31; scan plus stability in 9.7 s and 9.9 s in the two runs):

    | k | Inertia | Silhouette | Smallest segment | Lowest ARI |
    |---|---|---|---|---|
    | 2 | 46,518.07 | 0.3220 | 49.78% | 0.9972 |
    | 3 | 31,016.06 | 0.4371 | 6.81% | 0.9972 |
    | **4** | **20,452.51** | **0.4114** | **6.25%** | **0.9997** |
    | 5 | 17,301.95 | 0.3726 | 5.23% | 0.9993 |
    | 6 | 15,428.63 | 0.3654 | 5.23% | 0.9940 |
    | 7 | 13,608.82 | 0.3325 | 5.21% | 0.9980 |
    | 8 | 12,415.82 | 0.3239 | 4.72% | 0.9903 |

    - Inertia drops: 15,502.00 (into k = 3), 10,563.55 (into 4), 3,150.57 (into 5), 1,873.31, 1,819.81, 1,193.01.
    - The elbow is at k = 4. **Chosen k = 4**: its silhouette 0.4114 is within 0.03 of the best (k = 3, 0.4371).
  - **SpecialDay as an extra input:** ARI 0.9798 against the main segments; the share of special-day sessions per segment is 5.36% to 16.10%, so no special-day segment appears.
  - **Segments** (training medians; figure 32):

    | # | Name | Behaviour |
    |---|---|---|
    | 1 | One-page bouncers | 1 product page, 0 s, bounce and exit rate 0.200 |
    | 2 | Quick browsers | 12 product pages, 363 s, 0 administrative or informational pages |
    | 3 | Account-using shoppers | 25 product pages, 819 s, 3 administrative pages (82 s), 0 informational |
    | 4 | Engaged researchers | 44 product pages, 1,671 s, 4 administrative pages, 2 informational pages (89 s); 100% read informational pages |

  - **Profiles** (figures 33 and 34; Wilson 95% intervals in brackets):

    | | 1 Bouncers | 2 Quick browsers | 3 Account-using | 4 Engaged researchers |
    |---|---|---|---|---|
    | Sessions train / validation | 534 / 130 | 3,523 / 756 | 2,948 / 600 | 1,538 / 345 |
    | Share train / validation | 6.25% / 7.10% | 41.24% / 41.29% | 34.51% / 32.77% | 18.00% / 18.84% |
    | Buyers train / validation | 3 / 0 | 379 / 77 | 598 / 125 | 356 / 84 |
    | Conversion, train | 0.0056 (0.0019 to 0.0164) | 0.1076 (0.0978 to 0.1182) | 0.2028 (0.1887 to 0.2177) | 0.2315 (0.2111 to 0.2532) |
    | Conversion, validation | 0.0000 (0 to 0.0287) | 0.1019 (0.0823 to 0.1255) | 0.2083 (0.1777 to 0.2426) | 0.2435 (0.2012 to 0.2914) |
    | New visitors | 4.87% | 10.53% | 21.07% | 10.08% |
    | Weekend | 17.42% | 21.91% | 24.12% | 27.63% |
    | Special day > 0 | 16.10% | 14.79% | 6.11% | 6.37% |
    | November | 21.72% | 22.85% | 24.76% | 28.54% |
    | Top traffic type | 1 (30%) | 2 (26%) | 2 (36%) | 2 (44%) |

    The bouncers' largest month is May (35%).
  - **Main model per segment, validation** (figure 34):

    | | 1 Bouncers | 2 Quick browsers | 3 Account-using | 4 Engaged researchers |
    |---|---|---|---|---|
    | Reliable (≥ 30 buyers) | no (0 buyers) | yes | yes | yes |
    | Precision top 10% (sessions) | 0.0000 (13) | 0.3553 (76) | 0.3833 (60) | 0.5429 (35) |
    | Lift top 10% | n/a | 3.49 | 1.84 | 2.23 |
    | Mean calibrated P vs actual | 0.0053 vs 0 | 0.1055 vs 0.1019 | 0.2051 vs 0.2083 | 0.2482 vs 0.2435 |
    | Contacted at 0.080 | 0.77% (1 session) | 41.40% | 85.67% | 91.88% |
    | Buyers reached | n/a | 83.12% | 96.00% | 100% |
    | Profit realised (EUR) | −5 | 1,635 | 3,430 | 2,615 |
    | Profit model-expected (EUR) | 3.06 | 1,740.37 | 3,340.10 | 2,613.50 |
    | Contact whole segment (EUR) | −650 | 70 | 3,250 | 2,475 |
    | Advantage (EUR) | +645 | +1,565 | +180 | +140 |

    - The segment profits add up to the Stage 4 validation total: EUR 7,675 against EUR 5,145 for contacting everybody (+EUR 2,530).
    - Quick browsers produce 62% of the advantage.
  - **Actions (hypotheses):**

    | Segment | Hypothesis | Test |
    |---|---|---|
    | Bouncers | no intervention budget; a landing page that matches traffic types 1 and 3 lowers bounce | A/B landing page |
    | Quick browsers | scored retargeting (P ≥ 0.080) raises conversion | randomised ad with a held-out control; measure uplift |
    | Account-using shoppers | a low-cost nudge (cart reminder, guest checkout) earns more uplift per euro than a discount | three arms: discount, reminder, nothing |
    | Engaged researchers | a chat prompt on informational pages raises conversion | A/B the chat prompt |

- Decisions made and alternatives rejected:
  - **Deviation from the brief: SpecialDay used for profiling, not as an input.** It is a calendar column (non-zero only in May and February, 0 in 89.64% of training sessions), not behaviour. Including it was checked: ARI 0.9798, no special-day segment. Rejected: including it as briefed, which would mix a date into a behaviour segmentation for almost no change.
  - **The other categorical columns are profiling only** (as briefed). Rejected: one-hot dummies in k-means (distances between 0/1 dummies and scaled numbers are not meaningful) and k-prototypes (not in the course; time box).
  - **Same transform as the modelling pipeline** (log1p + standardise counts and durations; standardise the rates). Rejected: raw values, where seconds would dominate the distance.
  - **k rule:** the elbow if within 0.03 silhouette of the best, with every segment at least 5% and lowest ARI at least 0.90; otherwise the best silhouette. Written after an exploratory scan of inertia and silhouette on training data (no target involved). Rejected: k = 3 (best silhouette, but the elbow shows the 4th group still explains a large share of the spread); k ≥ 5 (small gains, segments near 5%).
  - **Segments numbered by engagement** (mean of the 6 standardised page and time inputs), so the numbering does not depend on k-means' internal labels.
  - **Names from behaviour only**, before conversion was looked at. The conversion rates are reported afterwards, as profiles.
  - **Per-segment model results on validation only**, at the frozen Stage 4 threshold. Rejected: segment-specific thresholds, which would be chosen on the same validation data and overfit small segments (compare the Stage 5 finding on the sensitivity thresholds). Caveat noted: the threshold was chosen on validation, so absolute profits are slightly optimistic.
  - **Reliability:** segments with fewer than 30 validation buyers are flagged and faded in figure 34 (segment 1). Wilson intervals instead of normal intervals, because they work with 0 buyers.
  - **k-means not saved:** it refits in seconds from the config. If the Streamlit app needs segments, it can refit or save then.
  - **CLAUDE.md pending item for Stage 7 (as asked):** the deployment section must recommend a minimum-profit margin, set in advance and confirmed by an A/B test, before acting on model scores.
- Problems and how they were solved:
  - Figure 34, first run: the legend swatches were faded because they copied the transparency of segment 1 (unreliable). Fixed with explicit legend handles. "lift nan" for segment 1 is now shown as "n/a".
  - Figure 31: the silhouette label at k = 4 sat under the chosen-k ring. Labels moved above the points.
  - A markdown cell referenced the config value with a broken f-string placeholder in the builder. Replaced with the literal value and its config key before the first run.
- Next step: Stage 7, wrap-up (deployment section, README for recruiters, GA4 section, tests, slide outline, Stage 7a Streamlit app). It starts only after "continue" and the open decisions.

### Stage 7 (part 1): Wrap-up without the app, 2026-12-17
- What I did, in the requested order:
  1. **Tests** (`tests/test_artifacts.py`, 7 new tests; 36 in total, all pass):
     - the real split is disjoint and stratified and matches the log: 125 duplicates dropped, 12,205 rows; 8,543 / 1,831 / 1,831 rows; 1,336 / 286 / 286 buyers; each part's buyer share within 0.001 of the overall share;
     - `models/final_models.json` and every file it names exist and fit together: model and set in the file name, threshold and calibration equal to `stage4_frozen_decisions.json`, model input columns equal to the feature set;
     - the saved calibrators never reverse the order of scores (checked on 2,001 scores from 0 to 1);
     - the profit formula reproduces the Stage 4 test profits from the stored confusion matrices: B EUR 7,665, A EUR 10,350, C EUR 6,085, contact everybody EUR 5,145;
     - the validation profit at the frozen threshold is EUR 7,675 with 62.53% contacted;
     - the minimum-profit margin returns "contact nobody" when the profit is too small, and keeps the threshold when it is clear.

     The two tests that need the raw CSV are skipped without it: checked by hiding the file, which gave 5 passed and 2 skipped in that file, then restoring it.
  2. **`docs/DEPLOYMENT.md`:**
     - what is deployed;
     - nightly batch scoring after the session (because the features are end-of-session totals) into a retargeting audience or CRM list;
     - the decision rule (threshold plus a minimum-profit margin set in advance);
     - an A/B test with a holdout group, which measures the real uplift;
     - monitoring and retraining;
     - GDPR considerations (not legal advice);
     - limits.

     Summarised in the README.
  3. **README section "What I would do with real GA4 data":**
     - the BigQuery event export;
     - features built only from events up to the scoring moment;
     - cross-session user history and item-level data;
     - consent mode;
     - uplift modelling once A/B data exist.

     The link to the Closet Deck project is a marked TODO, because the URL in the brief was still the placeholder.
  4. **README rewritten for recruiters:**
     - a top summary (problem, approach, key result with its 95% CI, app marked "coming next");
     - hero figure 20, skills shown, results, deployment in short, how to run, honest limitations;
     - dataset attribution and licence; code licence; an AI-assistance note.
  5. **`docs/SLIDES.md`:** 15 slides in CRISP-DM order with on-slide bullets and plain-language speaker notes. Each slide points to an existing figure; slide 15 maps the 12 course topics to where they appear.
  6. **`LICENSE`:** MIT, copyright 2026 Bhargavi Korde.
  7. **GitHub Actions** (`.github/workflows/tests.yml`): pytest on every push and pull request (ubuntu-latest, Python 3.13, pinned `requirements.txt`, pip cache, 15-minute timeout, read-only permissions). Status badge in the README.
  - Added `decide_with_margin` to `src/business.py` and a `deployment` section to `config.yaml`.
- Why:
  - Stage list, Stage 7 part 1: make the project usable and checkable by others (tests, CI), describe how it would be used responsibly (deployment, GDPR), and present it (README, slides).
  - The minimum-profit margin is the pending item from Stage 5 and Stage 6.
- Files created or changed:
  - `tests/test_artifacts.py` (new).
  - `src/business.py` (`decide_with_margin`).
  - `config.yaml`, new `deployment` section: min_profit_eur 250, min_contacted_sessions 50 (illustrative ASSUMPTION, not used in any Stage 4 to 6 result).
  - `docs/DEPLOYMENT.md`, `docs/SLIDES.md`, `LICENSE`, `.github/workflows/tests.yml` (all new).
  - `README.md` (rewritten), `CLAUDE.md` (status), `docs/PROJECT_LOG.md`.
  - No notebook, figure, table or model changed.
- Key outputs (exact numbers, figure filenames):
  - **pytest:** 36 passed locally (Windows ARM64, Python 3.13.13, with the raw CSV). Without the CSV: the 2 data tests are skipped.
  - **GitHub Actions:** first run, id 50132733336, on commit `7c2085d`, branch `feature/purchase-prediction`, event push: **completed, success**, created 19:00:10Z, updated 19:01:08Z (58 s). Read from the public GitHub API, which does not show the job log without sign-in, so the passed/skipped counts on CI were not read; 34 passed and 2 skipped are expected.
  - **Dataset licence**, checked on the UCI dataset page on 2026-12-17:
    - licence: Creative Commons Attribution 4.0 International (CC BY 4.0);
    - dataset citation: Sakar, C. & Kastro, Y. (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, DOI 10.24432/C5F88Q;
    - paper listed separately: Sakar, C. O., Polat, S., Katircioglu, M. & Kastro, Y. (2019), Neural Computing and Applications.
  - **README hero figure:** `reports/figures/20_profit_test_vs_alternatives_set_b.png`.
  - **Slide figures:**

    | Slide | Figure | Slide | Figure |
    |---|---|---|---|
    | 1 | 20 | 9 | 16 |
    | 2 | 01 | 10 | 19 (backup 17) |
    | 3 | 02 | 11 | 24 |
    | 4 | 04 | 12 | 25 (backup 29, 28) |
    | 5 | 03 | 13 | 34 (backup 32) |
    | 6 | 09 | 14 | 21 |
    | 7 | 13 | 15 | 12 |
    | 8 | 15 | | |

  - **Rough A/B sample size in DEPLOYMENT.md (illustrative):** about 3,100 sessions per arm (computed 3,085) to detect a 3-percentage-point uplift on a base of about 23%, with 95% confidence and 80% power.
- Decisions made and alternatives rejected:
  - **Profit regression test from the stored confusion matrices** (`stage4_test_metrics.csv`), not by re-scoring the test set. Re-scoring would touch the test set again. Rejected for that reason; the validation profit is re-scored instead (EUR 7,675).
  - **Margin rule returns "contact nobody" as `threshold = None`** with a reason text. Rejected: encoding "nobody" as threshold 1.0, which is ambiguous.
  - **Margin values in the config are illustrative** (EUR 250 = the cost of 50 contacts; 50 sessions). They were not tuned. Rejected: checking how the margin would have changed the 100 sensitivity scenarios on test, which would choose a rule by test results.
  - **Deployment as a nightly batch after the session.** Rejected: live in-session scoring, because the features are end-of-session totals. Set A (PageValues) is not deployable; set C is possible at landing but weak (test PR-AUC 0.286).
  - **Hero figure 20** (profit against simple alternatives with intervals), because it shows the business result and the placeholder caveat in one picture. Rejected: the gain chart (19), which needs more explanation.
  - **README badge points to `main`.** It shows a status only after the Stage 7 pull request is merged and CI runs on `main`; on this branch it reads "no status". Rejected: pointing the badge to the feature branch, which would be wrong after the merge.
  - **Closet Deck:** neutral "Related project" line with a TODO, because I do not know the project's content. Rejected: describing it.
  - **Recommend downloading the data from UCI**, not Kaggle, because the licence was verified only on the UCI page.
  - **CI with pip install of the pinned `requirements.txt`** on ubuntu-latest (x86_64). No ARM64-specific tests exist, so nothing needed an ARM64 skip. Rejected: a matrix over operating systems (time box).
- Problems and how they were solved:
  - The GitHub CLI (`gh`) is not installed in this shell. The CI result was read from the public GitHub REST API instead (no credentials sent). `gh` will be needed for the pull request at the end of Stage 7; to check before then.
  - The README first described what the Closet Deck project contains. Removed, because I do not know it.
  - The paper's author initials were aligned to the UCI page ("Polat, S.").
  - The Closet Deck URL is still missing (placeholder in the brief); marked as TODO in the README.
- Next step: Stage 7a, the Streamlit app with its own requirements file, after "continue" and the open decisions (local testing on ARM64, data in the app, model loading, deployment branch, `gh` for the pull request). Then the pull request into `main` for review.
