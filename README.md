# Week 8 Raid - Forest Cover Type

This project builds a reproducible seven-class classifier for the UCI Forest Cover Type
dataset. The source contains 581,012 plots and 54 cartographic and soil features. We
created one stratified, reproducible sample of 50,000 rows, with class proportions of
36.5%, 48.8%, 6.2%, 0.5%, 1.6%, 3.0%, and 3.5% for classes 1 through 7. The sample is
stored in `forest_sample.csv`, and the stratified 80/20 split is shared by every experiment.

The `forest-cover` MLflow experiment records three baseline pipelines and one tuned
pipeline. The baseline runs are `logreg` (`7038ee157af448c4bc9243b32fb5681d`, test
accuracy 0.7271), `random_forest` (`867ddc46a5534f5486f0442fe80fcce5`, test accuracy
0.8753), and `hist_gb` (`cc25ab326e724d9ca470931cf0b431e6`, test accuracy 0.8259).
The winning baseline family was Random Forest. The `rf-tuned` run
(`a999d43581034c1f885f1a44b36da093`) searches eight combinations of tree count, depth,
and leaf size; its best test accuracy is 0.8753 and its CV mean is 0.8652. The selected
parameters are 100 trees, unrestricted depth, and
`min_samples_leaf=1`, so this grid confirms the baseline configuration rather than
claiming a tuning improvement.

All pipelines use one `ColumnTransformer`: the ten numeric features are standardized,
while the 44 binary wilderness and soil indicators pass through unchanged. Each model
and metric is logged to MLflow with the run ID printed by `forest.py`. The final fitted
pipeline is saved as `forest_model.joblib` with compression level 3, and
`forest_model.metadata.json` records its parameters, data sizes, feature count, class
count, and metrics. The reloaded artifact is scored before the script exits to verify
that its accuracy matches the sidecar metadata.

Focused pytest coverage checks class-count ordering and the reproducible feature grouping
and stratified split used by the training script.

The model was trained on a 50,000-row sample, so performance on all 581,012 rows may
differ; macro-F1 is lower than accuracy because minority classes 4, 5, and 6 are harder
to predict. The complete audit table is in `RUNS.md`, and the contributor summary is in
`PULL_REQUEST.md`.
