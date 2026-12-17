# Deployment: how the model would be used in a shop

This page describes how the purchase-propensity model from this project could be put to work, what has to be true before acting on it, and what to watch afterwards. It is a design proposal for a portfolio project: nothing here has been deployed. All money values are **placeholder assumptions** from [`config.yaml`](../config.yaml):
- cost per intervention EUR 5;
- value per conversion EUR 50;
- uplift rate 1.0.

They are not real shop data.

## 1. What is deployed

| Part | File | Note |
|---|---|---|
| Model | `models/B_no_pagevalues__random_forest.joblib` | Random forest on feature set B (all features except PageValues); trained on the training set only. |
| Calibrator | `models/B_no_pagevalues__random_forest__calibrator_sigmoid.joblib` | Sigmoid calibration fitted on out-of-fold training scores. It turns scores into probabilities that can be multiplied by money. |
| Threshold | `models/final_models.json` → 0.080 | Profit-maximising calibrated probability on the validation set, with the placeholder economics. |
| Decision rule | `src/business.py` → `decide_with_margin` | Threshold plus a minimum-profit margin (section 3). |

**Test-set result (used once).** Contacting sessions with calibrated P ≥ 0.080 earned EUR 7,665 (95% bootstrap interval 6,290 to 9,045). Contacting everybody earned EUR 5,145. The difference was +EUR 2,520 (+2,075 to +2,925). See `docs/PROJECT_LOG.md`, Stage 4.

## 2. How the score is used: nightly batch, after the session

The features in set B (page counts, time on pages, bounce and exit rates) are **totals at the end of a session**. The model learned from those totals. A visit in progress only has partial counts, so scoring it live would feed the model numbers it was not trained on.

The honest use is therefore **after the session**:

1. **Every night:** export yesterday's finished sessions from the analytics tool, only for visitors who gave consent (section 6).
2. Build the set-B features exactly as in `src/features.py` (same cleaning, same rare-category grouping learned from the training data).
3. Score each session with the model and the calibrator, giving a calibrated P(purchase).
4. Keep the sessions **without a purchase** (buyers need no retargeting) whose P passes the decision rule in section 3.
5. Send their pseudonymous IDs to:
   - an **ad platform** as a retargeting audience (for example a custom audience for a reminder ad), or
   - the **CRM** for a follow-up (for example a reminder email to logged-in customers who agreed to marketing email).

   Only IDs that are not on the objection or suppression list (section 6) are sent.
6. Keep a random **holdout group** that is never contacted (section 4).

The ranking also works as a **budget tool**. On the test set, the top 10% of sessions by score held 29.4% of all buyers (2.9 times random), and the top 20% held 51.0%. If the budget allows only N contacts, take the N highest scores.

**Feature sets A and C:**
- Set A (with PageValues) is not deployed: it needs a column that is partly created by the purchase itself (Stage 2 leakage review).
- Set C (session-start features only) could score at landing, but its test PR-AUC was only 0.286.

## 3. Decision rule: threshold plus a minimum-profit margin

**Rule:** contact a session if its calibrated P(purchase) ≥ the threshold, **but only if** the threshold passes a minimum-profit margin on held-out data. Both parts are set **in advance**.

- **Threshold.** The one with the highest realised profit on held-out data (here validation), given the agreed cost, value and uplift. With the placeholders it is 0.080. With real costs it must be re-chosen on held-out data, frozen, and only then used.
- **Minimum-profit margin.** If the best held-out profit is below a margin (illustrative defaults in `config.yaml`: EUR 250 **and** at least 50 contacted sessions), the rule says **contact nobody**.
- **Why the margin is needed.** In the Stage 4 sensitivity analysis the threshold was re-chosen on validation for each of 100 cost, value and uplift combinations.
  - In 19 of them the model then did worse on test than the better simple rule ("contact everybody" or "contact nobody").
  - In **17 of those 19**, contacting only pays above a probability of 0.5 or more. The validation search found a strict threshold that 4 to 13 lucky sessions made slightly profitable (EUR 4 to 50), and on test that threshold lost money (up to EUR 147.50).
  - When there is little profit to find, a re-chosen threshold fits noise. The margin stops the shop acting on such thin evidence.
- **Set in advance, confirmed by an A/B test.** The margin values above are illustrative, not tuned; choosing them by looking at results would reintroduce the same overfitting. The business sets them before the analysis, and the A/B test (section 4) confirms that acting is worth it.
- **Code:** `decide_with_margin` in `src/business.py`, tested in `tests/test_artifacts.py`.

## 4. A/B test with a holdout group (measures the real uplift)

The model predicts **who will buy**, not **who will buy *because of* the contact**. Likely buyers may buy anyway, so the uplift rate (placeholder 1.0) is the most important unknown. The sensitivity analysis showed it matters more than cost or value: at uplift 0.5 the model earned EUR 1,775 on test, while contacting everybody lost EUR 2,005.

**Design:**
1. Among the sessions that pass the decision rule, randomly assign a share (for example 50%) to **treatment** (contacted) and the rest to **control** (not contacted). The assignment is random, never by score.
2. Also contact a small random sample **below** the threshold. This checks whether the model skips people the contact would have persuaded.
3. **Measure:**
   - uplift = conversion(treatment) − conversion(control);
   - profit per contact = uplift × value − cost.
4. **Go-live criterion, set before the test:** the 95% interval of the profit per contact is above zero, and the total meets the margin from section 3.

**Rough sample size (illustrative).** To detect an uplift of 3 percentage points on a base conversion of about 23% (the share of buyers among contacted sessions, 0.2325 on test), with 95% confidence and 80% power, the test needs about 3,100 sessions per arm. Smaller uplifts need many more.

The measured uplift replaces the placeholder in `config.yaml`. After that, the threshold is re-chosen once on held-out data and frozen.

## 5. Monitoring and retraining

**Weekly checks (from the scoring log and the holdout group):**

| What | Why | Example trigger |
|---|---|---|
| Calibration: mean predicted P vs actual buyer share, overall and per score decile | The profit rule multiplies P by money | gap above 0.02 for two weeks in a row |
| Brier score | Probability quality; Stage 4 reference: always predicting the base rate scores 0.1318 | worse than the base-rate reference |
| Conversion rate (all sessions and per Stage 6 segment) | The base rate moves with season; November converts about twice as often as May | outside the range seen in training |
| Score distribution, share contacted | Changes in traffic or site design | contacted share outside the expected band |
| Measured uplift and profit vs holdout | The business result itself | profit per contact interval includes zero |

**Retraining:**
- **Scheduled:** quarterly. The training data cover one year, so every month has to be seen again before it is trusted.
- **Triggered:** by any trigger above.
- **Each time,** the Stage 2 to 4 protocol is repeated:
  - train on a training window;
  - calibrate on out-of-fold training scores;
  - choose the threshold (with the margin) on a later validation window;
  - check once on an untouched test window;
  - replace the model only if the new one is better on that window.
- A **time-based split** (train on older months, validate and test on newer ones) should replace the random split once real dates are available. This dataset has only the month, no year or day.

## 6. Data protection (GDPR): considerations, not legal advice

These are points a data protection officer would raise; they are not legal advice. Profiling visitors for marketing is personal-data processing even when IDs are pseudonymous.

- **Consent for tracking and profiling.**
  - Reading or storing cookies and similar identifiers on the device needs consent under the ePrivacy rules (in Germany § 25 TDDDG).
  - Using that data to profile people for advertising usually also needs a lawful basis under GDPR Art. 6, in practice usually consent.
  - Only sessions with valid consent go into the nightly scoring. The privacy notice must say that sessions are scored for marketing (transparency, Art. 13).
- **Right to object to direct marketing (Art. 21(2) and (3)).** People can object at any time to processing for direct marketing, including profiling for it, and the objection must then be followed without exception. In practice: a suppression list that is applied **before** any audience or CRM upload, and opt-out links in every message.
- **Automated decisions (Art. 22).** Showing or not showing a retargeting ad is unlikely to be a decision with "legal or similarly significant effects". Using the score to give some people **different prices or discounts** could come closer to that line and raises fairness questions. Keep interventions low-stakes (reminders, information, service), keep a human owner of the rule, and check outcomes by group.
- **Data minimisation (Art. 5(1)(c)).** Score only with the set-B session features; no names, addresses or raw IP addresses are needed. PageValues is not used.
- **Pseudonymous session IDs.**
  - Work with pseudonymous IDs (Art. 4(5)) and keep the key that links them to a person separate. Pseudonymised data is still personal data.
  - For ad-platform audiences, upload only hashed identifiers that the platform's terms allow.
  - The ad platform and CRM provider act as processors or joint controllers, which needs the matching contracts (Art. 28 or Art. 26), and checks of transfers outside the EU.
- **Retention (Art. 5(1)(e)).** Keep daily scores and audience lists only as long as the campaign needs them (for example 30 days). Keep training data under a defined retention period, with consent withdrawals honoured in the next retraining.
- **Data protection impact assessment (Art. 35).** Large-scale profiling of website visitors may require one before launch.

## 7. Limits to state openly

- **One shop, one year:** no January or April sessions; category codes without labels (browser, region, traffic source). Results may not carry over to another shop or year.
- **Placeholder economics:** cost EUR 5, value EUR 50 and uplift 1.0 are assumptions. Real values change the threshold and can make contacting not worth it at all: at uplift 0.1 with cost 5 and value 50, the rule contacts nobody.
- **Uplift unknown:** only the A/B test in section 4 can measure it.
- **End-of-session totals:** the reason this design scores after the session, not live.
- **PageValues:** excluded because it is partly created by the purchase. The 0.768 test PR-AUC of set A is a leakage-influenced benchmark, not a deployable result.
- **Moderate ranking quality:** test PR-AUC 0.376 (95% interval 0.329 to 0.436) against 0.156 for random ranking. The model separates likely from unlikely buyers, but many contacted sessions will not buy (test precision at the threshold 0.2325).
- **Associations, not causes:** the drivers (Stage 5) and segments (Stage 6) describe patterns in historical data. They do not show that changing a session would change the outcome.
