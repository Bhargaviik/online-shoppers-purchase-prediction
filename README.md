# Customer Purchase Prediction: who should we act on?

[![tests](https://github.com/Bhargaviik/online-shoppers-purchase-prediction/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Bhargaviik/online-shoppers-purchase-prediction/actions/workflows/tests.yml)

**Problem:** an online shop has a limited budget for retargeting ads, discounts or chat prompts and needs to know which visitor sessions are worth acting on.
**Approach:** CRISP-DM on 12,205 sessions:
- a leakage review;
- 7 tuned models;
- calibrated probabilities;
- a profit-based threshold chosen on validation data;
- a test set used once.

**Key result:** on the test set, contacting sessions with a calibrated purchase probability of at least 0.08 earned **EUR 7,665 (95% CI 6,290 to 9,045)**, against EUR 5,145 for contacting everyone. That is **+EUR 2,520 (95% CI +2,075 to +2,925)**, under **placeholder** costs.
**Interactive app:** coming next (Stage 7a).

![Test-set profit of the model vs contacting nobody, a random share or everybody](reports/figures/20_profit_test_vs_alternatives_set_b.png)

> MSc Data Mining (HTW Berlin, course MPMD2.2, topic 07), built as a portfolio project. Status: Stages 0 to 7 (part 1) done; the Streamlit app follows.
> **Read the numbers with three caveats:**
> - the money values (EUR 5 per contact, EUR 50 per conversion, uplift 1.0) are **my placeholder assumptions, not shop data**;
> - feature importances and segments are **associations, not causes**;
> - the **test set was used once**, after every choice had been frozen on training and validation data.

## Skills shown

- **Business framing:** turning "predict purchases" into a contact decision with a cost, a value, a break-even probability (0.10) and a budget view.
- **Leakage thinking:** PageValues is partly created by the purchase itself. Shuffling it drops the reference model's PR-AUC from 0.722 to 0.202, so the main model leaves it out.
- **Modelling:** scikit-learn pipelines (log transform, scaling, rare-category grouping, one-hot encoding), class imbalance (class weights vs SMOTE), grid search with stratified cross-validation, and a written final-model rule. Models compared: logistic regression, random forest, XGBoost, HistGradientBoosting, RBF SVM, LDA, and PCA + logistic regression.
- **Honest evaluation:**
  - probability calibration fitted on training data only;
  - threshold chosen on validation;
  - one test run with bootstrap 95% confidence intervals;
  - cumulative gain and lift;
  - sensitivity analysis over 100 cost, value and uplift combinations.
- **Explainability:** permutation importance on original and grouped columns, odds ratios, partial dependence. Every driver comes with a confounder and an A/B-test hypothesis.
- **Segmentation:** k-means on session behaviour, with stability checks and model performance per segment.
- **Engineering:** reproducible config, `src/` modules, 36 pytest tests with GitHub Actions, DuckDB SQL funnel queries, and a stage-by-stage [project log](docs/PROJECT_LOG.md).

## Results

### Main model: random forest on feature set B (all features except PageValues), test set

| Metric | Test | 95% bootstrap interval |
|---|---|---|
| PR-AUC (random ranking: 0.156) | 0.376 | 0.329 to 0.436 |
| Precision in the top 10% of sessions | 0.457 | 0.380 to 0.533 |
| Profit, contacting sessions with calibrated P ≥ 0.08 | EUR 7,665 | EUR 6,290 to 9,045 |
| Profit minus "contact everybody" (EUR 5,145) | +EUR 2,520 | +EUR 2,075 to +2,925 |

- **Ranking:** the top 10% of sessions by score hold 29.4% of all buyers (2.9 times random); the top 20% hold 51.0%.
- **At the threshold:** the model skips the 37% least likely sessions and still reaches 94% of buyers.
- **The uplift matters most.** If likely buyers would buy anyway (uplift 0.5), contacting everybody loses EUR 2,005, while the model contacts 24.8% of sessions and earns EUR 1,775. At uplift 0.1 the best decision is to contact nobody.
- **Reference sets:**
  - A, with PageValues (XGBoost): PR-AUC 0.768, a leakage-influenced benchmark;
  - C, session-start features only (logistic regression): PR-AUC 0.286.

### What signals a purchase (validation set; associations, not causes)

| Driver | Drop in PR-AUC when shuffled | What goes with buying | Possible confounder |
|---|---|---|---|
| Product-page engagement (pages and time together) | 0.065 | more time on product pages: model probability about 0.09 below 3 minutes, about 0.18 from 15 minutes | purchase intent; buying needs product pages |
| Month | 0.063 | November: odds ratio 2.02 vs May (logistic regression cross-check) | season, Black Friday, campaigns |
| Exit rate | 0.040 | low exit rates: probability 0.20 at 0, about 0.08 from 0.05 | partly mechanical: checkout pages have low exit rates |
| Visitor type | 0.018 | new visitors: odds ratio 1.40 vs returning | month and campaign mix |

### Segments (k-means on behaviour, fitted on training data; results on validation)

| Segment | Share | Behaviour (median) | Conversion | Model vs "contact the whole segment" | Hypothesis to A/B test |
|---|---|---|---|---|---|
| One-page bouncers | 7% | 1 page, 0 s, exit rate 0.20 | 0.000 (0 buyers, unreliable) | skips them: +EUR 645 | no budget here; a better-matched landing page lowers bounce |
| Quick browsers | 41% | 12 product pages, 6 minutes | 0.102 | contacts 41%, reaches 83% of buyers: +EUR 1,565 | scored retargeting raises conversion |
| Account-using shoppers | 33% | 25 product pages, 14 minutes, account pages | 0.208 | contacts 86%: +EUR 180 | a cheap reminder beats a discount per euro |
| Engaged researchers | 19% | 44 product pages, 28 minutes, information pages | 0.244 | contacts 92%: +EUR 140 | a chat prompt on information pages raises conversion |

## Deployment, in short

Full design: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

- **Nightly batch scoring after the session.** The features are end-of-session totals, so sessions are scored the night after they end, to build a retargeting audience or a CRM list. Scoring live during a visit would feed the model partial counts it never saw.
- **Decision rule:** the threshold, plus a **minimum-profit margin set in advance** (contact nobody if the best held-out profit is too small). In the sensitivity analysis, 17 of the 19 scenarios where the model lost to a simple rule came from a threshold that fitted a handful of lucky validation sessions.
- **A/B test with a holdout group** before go-live. It confirms the margin and measures the real uplift, which replaces the placeholder 1.0.
- **Monitoring:** calibration and conversion drift, retraining every quarter or on a trigger.
- **GDPR considerations** (not legal advice):
  - consent for tracking and profiling;
  - the right to object to direct marketing (Art. 21);
  - automated decisions (Art. 22);
  - data minimisation, retention, and pseudonymous session IDs.

## What I would do with real GA4 data

This dataset is a one-year snapshot of end-of-session totals. With a shop's own Google Analytics 4 data I would:

- **Start from the GA4 BigQuery event export** (one row per event, with timestamps) instead of session summaries. Sessions, funnels and features are built in SQL; the DuckDB queries in `sql/` already show the funnel logic.
- **Build features only from events up to the scoring moment** (for example the first 3 minutes, or up to the first add-to-cart). This removes the end-of-session limitation, so the model could act *during* a visit.
- **Add cross-session user history** (previous visits, previous purchases, days since the last visit) and **item-level data** (categories viewed, cart value, price ranges). The anonymous category codes in this dataset can't provide either.
- **Respect consent mode.** Train and score only on consented events, and check how modelled (cookieless) conversions change the base rate.
- **Move to uplift modelling once A/B data exist.** Model *who buys because of the contact* (for example a two-model or T-learner approach on the treatment and holdout groups), instead of who buys at all.

Related project: **Closet Deck**, **[TODO: add Closet Deck link]**.

## How to run

The raw data is **not committed**. Download it from the UCI Machine Learning Repository (link under [Data and attribution](#data-and-attribution)) and save it as `data/raw/online_shoppers_intention.csv`.

```powershell
git clone https://github.com/Bhargaviik/online-shoppers-purchase-prediction.git
cd online-shoppers-purchase-prediction
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest                                # 36 tests; the 2 that need the raw CSV are skipped without it
```

Tested on Windows 11 ARM64 with Python 3.13; the tests also run on Linux in GitHub Actions. The seed, split and all cost assumptions are set once in [config.yaml](config.yaml).

Run the notebooks in order (VS Code with the `.venv` kernel, or from the command line):

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_data_understanding.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_data_preparation.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\03_modelling.ipynb            # about 3 to 9 minutes
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks\03b_modelling_addendum.ipynb  # about 12 minutes (one run took about 41)
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\04_evaluation.ipynb          # about 2 minutes
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks\05_explainability.ipynb      # about 2 to 3 minutes
python -m jupyter nbconvert --to notebook --execute --inplace notebooks\06_segmentation.ipynb                                           # under 1 minute
```

| Stage (CRISP-DM) | Notebook |
|---|---|
| 1 Data understanding, plus DuckDB funnel queries in `sql/` | `01_data_understanding.ipynb` |
| 2 Data preparation: cleaning, split, leakage review, pipelines, class imbalance | `02_data_preparation.ipynb` |
| 3 Modelling: grid search, validation comparison, final-model rule | `03_modelling.ipynb`, `03b_modelling_addendum.ipynb` |
| 4 Evaluation: calibration, threshold, one test run, bootstrap, sensitivity | `04_evaluation.ipynb` |
| 5 Explainability | `05_explainability.ipynb` |
| 6 Segmentation | `06_segmentation.ipynb` |
| 7 Deployment design, tests, slides | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/SLIDES.md](docs/SLIDES.md) |

**Repository structure:**

```
config.yaml           seed, split, cost assumptions, all settings
requirements.txt      pinned dependencies
data/raw/             raw CSV (not committed)
notebooks/            analysis notebooks 01 to 06
src/                  reusable code (features, models, calibration, business rules, explainability, segments, plotting)
sql/                  DuckDB funnel queries
models/               trained pipelines and calibrators; final_models.json names the final model per feature set
reports/figures/      charts 01 to 34
reports/tables/       result tables (CSV)
tests/                pytest tests
docs/                 PROJECT_LOG.md (every decision and number), DEPLOYMENT.md, SLIDES.md
```

## Limitations

- **Placeholder economics.** The cost per intervention (EUR 5), value per conversion (EUR 50) and uplift rate (1.0) are my assumptions, not real shop data. The sensitivity analysis covers 100 combinations; the model beats the better simple rule in 59, ties in 22 and is behind in 19 (by at most EUR 147.50).
- **Likely buyers may buy anyway.** The model predicts *who will buy*, not *who will buy because of the contact*. Only a randomised holdout test can measure that uplift.
- **End-of-session totals.** Page counts, durations and rates are totals at the end of the session, so the model fits after-the-session use, not live scoring.
- **PageValues leakage risk.** It is excluded from the main model; set A, which includes it, is a benchmark only.
- **Moderate ranking quality.** Test PR-AUC 0.376 against 0.156 for random ranking. At the chosen threshold, 23.25% of contacted sessions buy.
- **Data coverage.** One shop and one year; no January or April sessions; category codes without labels (browser, region, traffic source). 125 exact duplicate rows were removed before the split.
- **Associations, not causes.** Drivers and segments describe patterns; only experiments show what changes behaviour.

## Data and attribution

**Dataset:** Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5F88Q>. Dataset page: <https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>.

**Licence of the dataset:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)), as stated on the UCI dataset page (checked on 2026-12-17). The raw data is not redistributed here. The committed models, tables and figures are derived from it, with the attribution above.

**Paper:** Sakar, C. O., Polat, S., Katircioglu, M. & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*.

## Licence and credits

- **Code:** [MIT licence](LICENSE), © 2026 Bhargavi Korde.
- **AI assistance:** built with Claude Code (Anthropic) as a coding assistant; commits carry a `Co-Authored-By` trailer. The analysis decisions and the full reasoning are recorded in [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md).
- **Deadline:** 29 January 2027 (own target: before 31 December 2026). Submission format: to be confirmed.
