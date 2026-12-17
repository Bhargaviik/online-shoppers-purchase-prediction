# Customer Purchase Prediction: who should we act on?

Predicting whether an online shopping session ends in a purchase, and turning the prediction into a targeting decision for a limited marketing budget.

> Status: **in progress** (Stages 0 to 6 of 7 done). MSc Data Mining assignment, HTW Berlin, Topic 07.

## Business question

I am the analyst for an online shop. The team has a limited budget for interventions such as a retargeting ad, a discount code or a chat prompt. Each one costs money, so we cannot act on every visitor. The questions are:

1. **Which sessions are most likely to convert?**
2. **What signals a purchase?**
3. **Who should the team act on** so that the expected value of the extra sales is higher than the cost of the interventions?

The cost figures in [config.yaml](config.yaml) (EUR 5 per intervention, EUR 50 per conversion, uplift rate 1.0) are **my placeholder assumptions, not real shop data**. The results are tested against a range of values for each.

## Method

The project follows **CRISP-DM**: business understanding (this README and the notebook introduction), data understanding, data preparation, modelling, evaluation, and deployment.

| Stage | Content |
|---|---|
| 0 | Setup: environment, structure, config |
| 1 | Data understanding, plus DuckDB funnel queries in `sql/` |
| 2 | Data preparation: split, pipeline, leakage review, class imbalance |
| 3 | Modelling: logistic regression, random forest, gradient boosting; addendum: RBF SVM, LDA, PCA + logistic regression, and the final-model rule |
| 4 | Evaluation on the test set, cost-based threshold, sensitivity |
| 5 | Explainability: permutation importance, odds ratios, partial dependence (associations, not causes) |
| 6 | Segmentation: k-means on session behaviour, model performance per segment |
| 7 | Wrap-up: deployment notes, tests, slides |

## Data

**Online Shoppers Purchasing Intention Dataset** (Sakar et al., 2018): 12,330 sessions, 17 features, and the target `Revenue` (TRUE when the session ended in a purchase). Each row is one session from a one-year period.

The raw data is **not committed** to this repository. To get it:

1. Download the CSV from Kaggle (search "Online Shoppers Intention") or from the original source at the UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>
2. Save it as `data/raw/online_shoppers_intention.csv` (create the `data/raw/` folder if needed).

## Reproduce

Tested on Windows 11 ARM64 with Python 3.13.

```powershell
git clone <repo-url>
cd purchase-prediction
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The random seed, data split and all cost assumptions are set once in [config.yaml](config.yaml) and loaded with `src/config.py`.

Run the notebooks in order from VS Code (kernel: `.venv`), or from the command line:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_data_understanding.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_data_preparation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\03_modelling.ipynb   # about 3 to 9 minutes
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks\03b_modelling_addendum.ipynb   # about 12 minutes; one earlier run took about 41 because the RBF SVM search was slow
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\04_evaluation.ipynb   # about 2 minutes
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\05_explainability.ipynb   # about 2 to 3 minutes
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\06_segmentation.ipynb   # under 1 minute
pytest
```

## Repository structure

```
config.yaml          seed, split, cost assumptions
requirements.txt     pinned dependencies
data/raw/            raw CSV (not committed)
notebooks/           analysis notebooks
src/                 reusable functions
sql/                 DuckDB funnel queries
reports/figures/     saved charts
tests/               pytest tests
models/              trained pipelines (.joblib); final_models.json names the final model per feature set
reports/tables/      result tables (CSV)
docs/PROJECT_LOG.md  stage-by-stage project log
```

## Limitations

- **Placeholder economics.** The cost per intervention (EUR 5), the value per conversion (EUR 50) and the uplift rate (1.0) are my assumptions, not real shop data. Stage 4 tests how sensitive the results are to each (100 combinations).
- **Likely buyers may buy anyway (uplift).** The model predicts *who will buy*, not *who will buy because of the intervention*. Acting on high scorers can spend budget on people who would have converted without it. The default `uplift_rate` of 1.0 ignores this; the sensitivity analysis varies it with illustrative values. Measuring real uplift needs a controlled experiment (a randomised holdout group).
- **End-of-session totals.** The page counts, durations and rates in feature sets A and B are totals at the end of the session. A live model scoring a visit in progress would only see partial counts, so offline scores for A and B are likely higher than what live scoring would achieve.
- **PageValues leakage risk.** PageValues is credited from completed transactions and probably contains part of the outcome. It is excluded from the main feature set B and kept only in the reference set A.
- **Data coverage.** One shop, one year, no January or April sessions, and category codes without labels (browser, region, traffic source).

## Results and deployment

Final model per feature set, chosen on the validation set before any test-set use (rule: highest validation PR-AUC; within 0.01 the simpler model, then the better-calibrated one). See `models/final_models.json`.

- **Main set B (no PageValues): random forest**, validation PR-AUC 0.3481 (random ranking: 0.1562).
- Reference set A (all features): XGBoost, validation PR-AUC 0.7221.
- Reference set C (session-start features only): logistic regression, validation PR-AUC 0.2389.

**Stage 4, test set (used once; threshold and calibration chosen on training and validation data only).** Money values are placeholders (cost EUR 5 per contact, value EUR 50 per conversion, uplift 1.0).

| Main model: set B, random forest | Test | 95% bootstrap interval |
|---|---|---|
| PR-AUC (random: 0.156) | 0.376 | 0.329 to 0.436 |
| Precision in the top 10% of sessions | 0.457 | 0.380 to 0.533 |
| Profit, contacting sessions with calibrated P ≥ 0.08 | EUR 7,665 | EUR 6,290 to 9,045 |
| Profit minus "contact everybody" (EUR 5,145) | +EUR 2,520 | +EUR 2,075 to +2,925 |

- Contacting the top 10% of sessions by score reaches 29.4% of all buyers (2.9 times random); the top 20% reaches 51.0%.
- The model skips the 37% least likely sessions and still reaches 94% of buyers.
- With a lower uplift (likely buyers buy anyway), contacting everybody loses money, and the model contacts far fewer sessions. At uplift 0.5 it contacts 24.8% of sessions for EUR 1,775, while contacting everybody loses EUR 2,005.
- Reference sets: A with PageValues (XGBoost) PR-AUC 0.768; C, session-start features only (logistic regression), 0.286.

Details: `notebooks/04_evaluation.ipynb`, `reports/tables/stage4_*.csv`, figures 15 to 24.

**Stage 5, what signals a purchase (validation set).** These are **associations, not causes**: the model learned which session patterns go together with buying. It does not show that changing them would raise sales. Each driver below has a plausible confounder, and only an A/B test can show whether acting on it works.

| Driver (main model, set B) | Drop in PR-AUC when shuffled | What goes with buying | Possible confounder |
|---|---|---|---|
| Product-page engagement (pages and time shuffled together) | 0.065 | longer time on product pages: model probability about 0.09 below 3 minutes, about 0.18 from 15 minutes | purchase intent; buying needs product pages |
| Month | 0.063 | November: odds ratio 2.02 vs May in a logistic regression cross-check | season, Black Friday, campaigns |
| Exit rate | 0.040 | low exit rates: probability 0.20 at 0, about 0.08 from 0.05 | partly mechanical: checkout pages have low exit rates |
| Visitor type | 0.018 | new visitors: odds ratio 1.40 vs returning | month and campaign mix |

- With PageValues (set A), shuffling that one column drops PR-AUC from 0.722 to 0.202: the model is almost a PageValues model, which is why the main set leaves it out.
- Single-feature importance understates correlated pairs (page counts and their durations, Spearman 0.88 to 0.95), so the pairs are also measured together.
- The random forest's built-in importance favours continuous columns; permutation importance on validation data is used instead.

Details: `notebooks/05_explainability.ipynb`, `reports/tables/stage5_*.csv`, figures 25 to 30.

**Stage 6, segments (k-means on behaviour only, fitted on the training set).** Segments are **descriptive groupings and associations, not causes**; every action is a hypothesis for an A/B test. Conversion and model results below are from the validation set; money values are placeholders.

| Segment | Share | Behaviour (median) | Conversion | Model vs "contact the whole segment" | Hypothesis to test |
|---|---|---|---|---|---|
| 1 One-page bouncers | 7% | 1 page, 0 s, exit rate 0.20 | 0.000 (0 buyers, unreliable) | skips them: +EUR 645 | no budget here; a better-matched landing page lowers bounce |
| 2 Quick browsers | 41% | 12 product pages, 6 minutes | 0.102 | contacts 41%, reaches 83% of buyers: +EUR 1,565 | scored retargeting raises conversion |
| 3 Account-using shoppers | 33% | 25 product pages, 14 minutes, account pages | 0.208 | contacts 86%: +EUR 180 | a cheap reminder beats a discount per euro |
| 4 Engaged researchers | 19% | 44 product pages, 28 minutes, information pages | 0.244 | contacts 92%: +EUR 140 | a chat prompt on information pages raises conversion |

The model is calibrated in every segment (gaps under 0.005). Most of its value comes from selecting among quick browsers.

Details: `notebooks/06_segmentation.ipynb`, `reports/tables/stage6_*.csv`, figures 31 to 34. Deployment notes follow in Stage 7.

## Timeline

- Deadline: 29 January 2027 (my own target: before 31 December 2026)
- Submission format: **TBD**
