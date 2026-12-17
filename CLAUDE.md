# Project instructions for Claude Code: online shoppers purchase prediction

## Who and what
- Bhargavi Korde, MSc student at HTW Berlin, course MPMD2.2 (Data Mining). Individual assignment, topic 07, Customer Purchase Prediction (supervised classification on the Online Shoppers Intention dataset, target Revenue). The topic must become a concrete business use case. The course teaches CRISP-DM.
- Built as a GitHub portfolio project toward growth analyst and go-to-market roles. Intermediate Python user, works in VS Code, Windows on ARM64 (Snapdragon).
- Deadline 29 January 2027. Own target: finish before 31 December 2026. Submission format: TBD.
- Business story: analyst for an online shop with a limited budget for interventions (retargeting ad, discount, chat prompt). Which sessions are most likely to convert, what signals it, who should the team act on?

## Working rules (always)
- Work in stages. After each stage STOP, summarise in 3 to 5 lines, and wait for "continue".
- Do not report a result until the code has run. If something fails, say so. Exact numbers, never rounded descriptions.
- Fixed seed (42) and all cost assumptions live in config.yaml. Costs are placeholders: cost_per_intervention 5 EUR, value_per_conversion 50 EUR, uplift_rate 1.0, each with sensitivity ranges. Never present them as real shop data.
- After each stage append an entry to docs/PROJECT_LOG.md: "### Stage N: [name], [date]" with: What I did / Why / Files created or changed / Key outputs (exact numbers, figure filenames) / Decisions made and alternatives rejected / Problems and how they were solved / Next step. Keep it factual and never leave out a decision. The log is pasted into a separate chat that writes the project documentation.
- Notebook: short "Explanation" paragraph for any method she may not know (not for basic Python or pandas). Concise comments. Reusable logic goes in src/.
- Do not renumber the stages.

## Git (public repository)
- Remote: https://github.com/Bhargaviik/online-shoppers-purchase-prediction, branch feature/purchase-prediction. Push at the end of every stage after committing and writing the log. Never force push. No merge into main and no pull request until Stage 7.
- Commit identity for this repo is the GitHub noreply address (set repo-only). The university email must never appear in history. Keep the "Co-Authored-By: Claude" trailer on commits. Small commits with clear messages.
- Never commit data/raw/, .venv, secrets, personal paths or large files. Run a sensitive-content check (including saved model files) before every push.

## Environment
- Use `py -3.13`; .venv lives inside the project. lightgbm is not available (no Windows ARM64 wheel). Streamlit does not install locally (pyarrow has no ARM64 wheel), but Streamlit Community Cloud is fine; the app gets its own requirements file. Check that each new library installs before using it.

## Style for all charts (neon)
- Black background, white legend text, grey grid, lines at least 2 pt. Only pink and turquoise families: pink #FF2BD6 (buyers), turquoise #00F5D4 (non-buyers), light pink #FF9EEA, deep magenta #B0128F, light turquoise #A0FFF0, dark turquoise #00A896. Vary line style and marker for several series. Heatmaps: diverging dark turquoise to black to pink; sequential black to deep magenta to pink to light pink. Style defined once in src/plotting.py. Figure 02 (numeric distributions) is the style reference. Save with black facecolor.

## Stages and status
0 Setup: done. 1 Data understanding (+5 DuckDB SQL files): done. 2 Data preparation: done. 3 Modelling: done. 3 addendum (RBF SVM, LDA, PCA + logistic regression on set B; final-model rule): done. Final models: B random forest, A XGBoost, C logistic regression (models/final_models.json). 4 Evaluation: done (test used once; calibration sigmoid for B and C, none for A; thresholds B 0.080, A 0.110, C 0.085, frozen in reports/tables/stage4_frozen_decisions.json; sensitivity thresholds re-optimised per scenario on validation). 5 Explainability: done (validation set only; permutation importance on original columns plus grouped page pairs, impurity vs permutation, set-B logistic regression odds ratios, partial dependence, Month/VisitorType views; associations, not causes). 6 Segmentation: done (k-means k=4 on 8 behaviour columns, training only; SpecialDay used for profiling, not as input; segments: one-page bouncers, quick browsers, account-using shoppers, engaged researchers; model per segment on validation). 7 part 1: done (tests 36 incl. artifact and regression checks; docs/DEPLOYMENT.md; README for recruiters with GA4 section and CC BY 4.0 attribution; docs/SLIDES.md; MIT LICENSE; GitHub Actions pytest workflow, first run green). Next: Stage 7a Streamlit app (after decisions and "continue"), then PR into main opened with gh for her review; she merges.
4 Evaluation (test set used ONCE). 5 Explainability (feature and permutation importance; associations, not causes). 6 Optional k-means segmentation (ask first). 7 Wrap-up: deployment section (CRM or ad audience, limits, GDPR), README for recruiters, section "what I would do with real GA4 data" linking to her Closet Deck project, pytest tests, slide outline in CRISP-DM order with speaker notes, and Stage 7a: Streamlit app (data explorer, imbalance demo, profit curve with sliders for cost, value, uplift and threshold, a page to score a session; deployed on Streamlit Community Cloud).

## Decisions so far (details in docs/PROJECT_LOG.md)
- 125 exact duplicate rows dropped before the split (12,330 to 12,205 rows). Stratified 70/15/15 split. Test set is not to be looked at before Stage 4.
- Three feature sets: A all features, B all except PageValues (MAIN, because PageValues is high leakage risk), C session-start features only. Fixed before any test use. Never choose anything by test results.
- SMOTE dropped (worst and slowest in all comparisons); class_weight is a tuned setting. Models: logistic regression baseline, random forest, gradient boosting (xgboost kept), plus SVM, LDA and PCA in the addendum.
- Final model rule: highest validation PR-AUC among tuned models; within 0.01, choose the simpler or better-calibrated one. Applied as: simpler tier first (linear models before SVM and tree ensembles), then lower validation Brier score (src/modeling.py select_final).
- The set-B random forest uses balanced class weights; its validation Brier score (0.1739) is worse than predicting the base rate (0.1318), so its probabilities must be calibrated (training data only) before the Stage 4 profit calculation.
- Stage 4: models trained on the training set only, threshold chosen on validation, one evaluation on test, no refit on train plus validation. Calibrate probabilities if needed using training data only. Profit per contacted session = P(purchase) x uplift_rate x value_per_conversion - cost_per_intervention. Bootstrap 95% confidence intervals (1,000 resamples). Sensitivity analysis over the config ranges.
- Known limitation to keep mentioning: features in sets A and B are end-of-session totals, but live scoring during a session would only see partial counts. Also the uplift caveat: likely buyers may buy anyway.
- Course topics (imputation, outliers, dimensionality reduction, SVM/LDA, etc.): no missing values in the data (imputation not needed); extreme values are kept on purpose (real behaviour), their influence is reduced by log transform.

## Pending for Stage 7
- Done in part 1: minimum-profit margin in docs/DEPLOYMENT.md and src/business.py decide_with_margin.

- Closet Deck URL still missing: README has a TODO link to replace.
- gh CLI not found in the shell; needed for the PR at the end of Stage 7.

## Where to find details
docs/PROJECT_LOG.md (full history and numbers), README.md, config.yaml, notebooks/, src/.