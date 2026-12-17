# Slide outline: Customer Purchase Prediction

15 slides in CRISP-DM order. Each slide lists its title, the figure to show (all in `reports/figures/`), 2 to 4 on-slide bullets, and plain-language speaker notes. Every number comes from [`docs/PROJECT_LOG.md`](PROJECT_LOG.md).

The same caveats apply to every slide:
- the money values (EUR 5 per contact, EUR 50 per conversion, uplift 1.0) are **placeholder assumptions, not shop data**;
- importances and segments are **associations, not causes**;
- the **test set was used once**.

---

## 1. Who should we act on?

**Figure:** `20_profit_test_vs_alternatives_set_b.png`

- An online shop has a limited budget for retargeting ads, discounts or chat prompts.
- Question: which sessions are worth a contact?
- Test result: model EUR 7,665 (95% CI 6,290 to 9,045) against EUR 5,145 for contacting everybody (placeholder costs).

**Speaker notes:** "This is the end result, so you know where we are going. Each bar is a way to spend the budget: contact nobody, a random group, everybody, or only the sessions the model thinks are likely to buy. With my assumed costs the model earns about EUR 2,500 more than contacting everybody, and the 95% interval of that difference stays positive, from about EUR 2,075 to 2,925. The money values are my assumptions, not the shop's, and I will show what happens when they change."

---

## 2. Business understanding: a decision, not just a prediction

**Figure:** `01_target_balance.png`

- 15.47% of sessions end in a purchase, so most contacts would go to non-buyers.
- Contact a session only if P(purchase) × uplift × value > cost.
- With EUR 5 cost and EUR 50 value: break-even probability 0.10.

**Speaker notes:** "Only about one session in six buys. If the shop contacts everybody, five out of six contacts are wasted. The question is therefore an economic one: a contact pays off when the chance of a purchase, times the value it adds, is higher than its cost. With my placeholder numbers that line is at a 10% purchase probability. The 'uplift' factor is the share of purchases the contact actually causes. I set it to 1 for the main result and vary it later."

---

## 3. Data understanding: what the data looks like

**Figure:** `02_numeric_distributions_by_revenue.png`

- 12,330 sessions from one shop over one year; 17 features, target `Revenue`.
- 0 missing values, so no imputation was needed. 125 exact duplicate rows were dropped before the split.
- Heavily skewed counts and durations, with extreme sessions (up to 19.42 hours and 705 product pages).

**Speaker notes:** "The data is clean: nothing is missing, so there was nothing to impute. There were 125 identical rows, all one-page visits with no purchase, and I removed them before splitting the data so no copy could end up in both training and test. Page counts and time on site are very skewed; a few sessions last many hours. I kept these extreme sessions, because they are real behaviour, and used a log transform so they don't dominate."

---

## 4. Data understanding: what goes together with buying

**Figure:** `04_conversion_by_month.png`

- November converts at 25.35%; February at 1.63%.
- New visitors 24.91% against returning visitors 13.93%, but returning visitors bring 77.04% of buyers.
- SQL funnel (DuckDB): 12,330 sessions → 12,292 viewed a product → 2,730 reached a page with a value → 1,538 purchased.

**Speaker notes:** "Before any model, simple counts already tell a story. November, with Black Friday and pre-Christmas shopping, converts far better than spring. New visitors convert more often, but most buyers are returning visitors, simply because there are many more of them. I also wrote the funnel as SQL queries, the way an analyst would in a data warehouse."

---

## 5. Data preparation: avoiding leakage

**Figure:** `03_pagevalues_zero_vs_positive.png`

- PageValues > 0: 56.34% buy; PageValues = 0: 3.85% buy.
- PageValues is credited from completed transactions, so it partly records the purchase itself.
- Three feature sets: A (all), **B (without PageValues, main)**, C (session start only).

**Speaker notes:** "One column looked too good to be true. PageValues is Google Analytics' value of the pages a visitor saw before buying, so it is partly created by the purchase. A model using it would look excellent on paper and fail in practice. I fixed set B, everything except PageValues, as the main set before any model was trained, and kept A and C only as references."

---

## 6. Data preparation: handling the imbalance

**Figure:** `09_imbalance_cv_comparison.png`

- Compared three options with 5-fold cross-validation on training data: none, class weights, and SMOTE (synthetic buyers).
- SMOTE had the lowest PR-AUC in all 6 comparisons and took 6.6 to 12.3 times as long for logistic regression (1.8 to 2.4 times for the random forest).
- Decision: drop SMOTE; tune class weights as a setting.

**Speaker notes:** "Because buyers are rare, a model can look accurate by predicting 'nobody buys'. That is why I use PR-AUC, which focuses on finding the buyers. I tested three ways of dealing with the imbalance, and SMOTE, which creates synthetic buyers, was the worst and the slowest every time. So class weights became a normal setting to tune instead."

---

## 7. Modelling: seven models, one written rule

**Figure:** `13_cv_pr_auc_set_b_all_models.png`

- Grid search with 5-fold stratified cross-validation on the training set; best CV PR-AUC on set B:

  | Model | CV PR-AUC |
  |---|---|
  | Random forest | 0.3994 |
  | XGBoost | 0.3968 |
  | HistGradientBoosting | 0.3840 |
  | RBF SVM | 0.3631 |
  | Logistic regression | 0.3532 |
  | PCA + logistic regression | 0.3532 |
  | LDA | 0.3400 |

- Final-model rule, written before testing: highest validation PR-AUC; within 0.01, the simpler or better-calibrated model.
- Final: **random forest on set B**, validation PR-AUC 0.3481 (random: 0.1562).

**Speaker notes:** "I tuned seven models from the course, each with cross-validation on the training data only. Then I compared them once on a separate validation set and applied a rule I had written down in advance. That prevents choosing the model that happens to look best on the final test. The random forest won on set B; the next model was 0.0193 behind, so no tie-break was needed."

---

## 8. Evaluation: making the probabilities honest

**Figure:** `15_calibration_validation_before_after.png`

- The random forest's raw probabilities were too high (mean 0.3727 against an actual buyer share of 0.1562).
- Sigmoid calibration, fitted on training data only: validation Brier score 0.1739 → 0.1172.
- Needed because the profit rule multiplies the probability by money.

**Speaker notes:** "The model ranked sessions well, but its probabilities were inflated: on average it said 37% when the truth was 16%. For a ranking that doesn't matter, but my profit rule multiplies the probability by euros, so it must be honest. I fitted a calibration curve on training data only, and on validation the probabilities now match reality closely."

---

## 9. Evaluation: choosing the threshold on validation

**Figure:** `16_profit_curve_validation_set_b.png`

- For each threshold, the profit of contacting every session with P ≥ threshold (validation set).
- Maximum at 0.080: EUR 7,675, contacting 62.53% (EUR 7,560 at the theoretical break-even 0.10).
- The threshold was frozen in a file before the test set was opened.

**Speaker notes:** "This curve shows profit for every possible cut-off. The best one on the validation data is 0.08, close to the theoretical 0.10, and the curve is flat near the top, so the exact value matters little. I wrote this threshold, the calibration and all other choices to a file before I looked at the test data even once."

---

## 10. Evaluation: one honest test

**Figure:** `19_cumulative_gain_and_lift_test.png` (backup: `17_confusion_matrices_test.png`)

- Test PR-AUC 0.3758 (95% CI 0.3292 to 0.4360); random ranking 0.1562.
- Top 10% of sessions → 29.37% of buyers (lift 2.94); top 20% → 51.05%.
- At P ≥ 0.080: 63.19% contacted, 94.06% of buyers reached, precision 0.2325.

**Speaker notes:** "This is the one and only test. If the team can only afford to contact the top 10% of sessions by score, they reach almost 30% of all buyers, three times better than picking at random. At the chosen threshold the model skips the 37% least likely sessions and still reaches 94% of buyers. The confidence intervals come from 1,000 bootstrap resamples of the test set."

---

## 11. Evaluation: what if my assumptions are wrong?

**Figure:** `24_sensitivity_advantage_set_b.png`

- 100 combinations of cost (EUR 1 to 15), value (EUR 20 to 100) and uplift (1.0 to 0.1); threshold re-chosen on validation for each.
- Model ahead of the better simple rule in 59, equal in 22, behind in 19 (by at most EUR 147.50).
- Uplift matters most: at 0.5 the model earns EUR 1,775 while contacting everybody loses EUR 2,005.

**Speaker notes:** "My cost numbers are guesses, so I tested 100 other combinations. Where contacting is clearly worth it, the model wins. Where nothing is worth it, it says 'contact nobody'. The 19 losses are small, and most come from a threshold that fitted a few lucky sessions, which is why the deployment plan adds a minimum-profit margin. The biggest unknown is uplift: whether people buy *because* of the contact. Only an A/B test can measure it."

---

## 12. Explainability: what signals a purchase

**Figure:** `25_permutation_importance_set_b.png` (backup: `29_partial_dependence_set_b.png`, `28_logistic_odds_ratios_set_b.png`)

- Biggest drivers (drop in PR-AUC when shuffled):
  - product-page pages and time together 0.0653;
  - Month 0.0629;
  - ExitRates 0.0397.
- Logistic regression cross-check: November odds ratio 2.02 vs May; new visitors 1.40 vs returning.
- **Associations, not causes:** each driver has a confounder (purchase intent, season, campaigns).

**Speaker notes:** "To see what the model relies on, I shuffled one column at a time and measured how much worse it got. Time and pages on product pages matter most, together with the month and how often visitors leave. A simple logistic regression agrees on the direction. But people who already want to buy look at more products; showing more products to someone else may not make them buy. So each driver becomes a hypothesis for an experiment, not a lever."

---

## 13. Segmentation: four kinds of sessions

**Figure:** `34_segment_model_performance_validation.png` (backup: `32_segment_behaviour_profile.png`)

- k-means on behaviour only (training set): one-page bouncers 6.25%, quick browsers 41.24%, account-using shoppers 34.51%, engaged researchers 18.00%.
- Validation conversion: 0.0000, 0.1019, 0.2083, 0.2435. The model is calibrated in every segment.
- Quick browsers produce EUR 1,565 of the model's EUR 2,530 advantage (validation).

**Speaker notes:** "I grouped sessions by how they browse, without looking at whether they bought. Four groups came out, and they were stable across random seeds. The model adds most value among quick browsers, where only one in ten buys and choosing whom to contact really matters. Engaged researchers mostly buy anyway, so for them the question is whether a contact changes anything at all. These are descriptions, not causes."

---

## 14. Deployment: how the shop would use it

**Figure:** `21_budget_view_test_set_b.png`

- Nightly batch scoring after the session (the features are end-of-session totals) → retargeting audience or CRM list.
- Rule: threshold plus a minimum-profit margin set in advance; A/B test with a holdout group measures the real uplift.
- Monitoring of calibration and conversion drift; GDPR: consent, the right to object (Art. 21), automated decisions (Art. 22), data minimisation. Details in `docs/DEPLOYMENT.md`.

**Speaker notes:** "The data only has totals at the end of a visit, so the honest way to use the model is the night after: build a retargeting list of people who did not buy but probably would. Before trusting it, the shop should run an A/B test where some of those people are not contacted. That is the only way to know how many purchases the contact really causes. It also needs consent and a working opt-out, because this is profiling for marketing. With real GA4 event data, the next step would be to score during the visit."

---

## 15. Course topics in this project

**Figure:** `12_pca_explained_variance_set_b.png`

| Course topic | Where it appears |
|---|---|
| Outliers | Stage 1: extreme sessions found (27 over 4 hours, max 19.42 h; up to 705 product pages); kept on purpose, softened by log1p (notebooks 01, 02). |
| Transforming variables | Stage 2: log1p, standardisation, one-hot encoding, rare-category grouping (`src/features.py`). |
| Imputation | Stage 1: 0 missing cells and 0 placeholder values, so not needed. |
| Balancing and resampling | Stage 2: none vs class weights vs SMOTENC in cross-validation (figure 09); class weights tuned in Stage 3. |
| Dimensionality reduction | Stage 3b: PCA on 9 numeric columns; 5 components explain 96.22% of the variance; best CV result with all 9 (figure 12). |
| Logistic regression | Stage 3 baseline, final model for set C, odds ratios in Stage 5 (figure 28). |
| Feature selection | Stage 2: feature sets A, B, C from the leakage review; Stage 5: permutation importance (figure 25). |
| Confusion matrix | Stage 4: test confusion matrices at the frozen thresholds (figure 17). |
| Cross-validation | Stages 2 and 3: stratified 5-fold on training data; Stage 4: out-of-fold scores for calibration. |
| Decision trees | Stage 3: random forest, XGBoost, HistGradientBoosting (tree ensembles); impurity importance in Stage 5 (figure 27). |
| SVM and LDA | Stage 3b: RBF SVM (CV PR-AUC 0.3631) and LDA (0.3400) on set B (figure 13). |
| Cluster analysis | Stage 6: k-means, elbow, silhouette, stability (figures 31 to 34). |

**Speaker notes:** "This table maps each course topic to the place where it was used. Some topics led to a 'no' that I can justify: there was nothing to impute, the outliers are real and were kept, and PCA did not improve the model, because the best result used all nine components. A clear 'not needed, and here is why' is part of the method too."
