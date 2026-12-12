# CSIT 554 Final Project

- Author: Roger Shagawat
- CWID: 21703811
- Notebook: [Shagawat_Roger.ipynb](Shagawat_Roger.ipynb)
- Assignment Specification: [project.pdf](project.pdf)

This project uses a PySpark DataFrame and MLlib pipeline to predict whether individual annual income exceeds `$50K` on the UCI Adult dataset (`48,842` rows and `15` columns).

## Repository Contents

- `Shagawat_Roger.ipynb` contains the workflow for Tasks 1 to 6, column distribution charts, five feature-engineering comparisons, and per-cell runtime logs.
- `project.pdf` states the project requirements and submission instructions.
- `course_files/` stores the CSIT 554 lecture slides, companion notebooks, and assignments that informed this project.

## Environment and Run Steps

### Databricks

1. Import `Shagawat_Roger.ipynb` into a Databricks workspace.
2. Run all cells from top to bottom.
3. Cell 2 installs missing packages only when needed, so Databricks keeps its built-in `pyspark` runtime.
4. Cell 3 skips local macOS environment configuration when `/opt/homebrew/opt/openjdk@17` does not exist.
5. Cell 15 computes Logistic Regression metrics with `roc_evaluator` and Spark SQL instead of `lr_model.summary` for Serverless support.
6. Cell 18 queries `system.information_schema.volumes` for `SPARKML_TEMP_DFS_PATH` only on Databricks and drops stale Databricks paths locally.

### Local macOS

Verification ran in Python `3.15.3` with OpenJDK 17 (`JAVA_HOME=/opt/homebrew/opt/openjdk@17`) and `4g` Spark driver memory.

```bash
/opt/homebrew/Cellar/jupyterlab/4.6.7/libexec/bin/jupyter-nbconvert \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
  Shagawat_Roger.ipynb
```

## Pipeline Overview (Tasks 1 to 6)

1. **Task 1 (Data Collection).** Cell 3 loads the UCI Adult dataset (`id=2`) with `ucimlrepo`, converts rows into a single Spark DataFrame (`df`), and displays sample rows.
2. **Task 2 (Data Cleaning).** Inspection finds `3,620` rows (`7.41%`) with missing values across `workclass` (`2,799`), `occupation` (`2,809`), and `native-country` (`857`). The cleaning step replaces `NULL`, `""`, and `"?"` with `"Unknown"` using `df.na.fill(...)` and removes trailing periods from `income` (`<=50K`: `37,155`, `>50K`: `11,687`).
3. **Task 3 (Feature Engineering).** Cell 9 plots distributions and prints numeric range/zero-share statistics (`capital-gain` `91.7%` zero, `capital-loss` `95.3%` zero). `randomSplit([0.8, 0.2], seed=42)` splits `df` into `39,227` training rows (`80.31%`, `76.00% <=50K`) and `9,615` testing rows (`19.69%`, `76.38% <=50K`). Task 3 builds `134` `Approach 1` features (`6` raw numeric, `6` capital transforms, `122` one-hot slots) and verifies their metadata breakdown.
4. **Task 4 (Training).** Task 4 fits baseline `LogisticRegression` (training `areaUnderROC = 0.9168`, accuracy `0.8607`) and `GBTClassifier` (`20` trees, `1242` nodes, training `areaUnderROC = 0.9176`) on `train_ml_df`.
5. **Task 5 (Tuning and Evaluation).** Five-fold `CrossValidator` evaluates `12` Logistic Regression combinations and `4` Gradient-Boosted Tree combinations (`stepSize=0.1`) optimizing `areaUnderROC`. Best 5-fold CV reaches `0.9147` for Logistic Regression (`regParam=0.0, elasticNetParam=0.5`) and `0.9128` for Gradient-Boosted Trees (`maxDepth=5, maxIter=40, stepSize=0.1`).
6. **Task 6 (Prediction).** On `test_df`, tuned `LogisticRegression` reaches `0.9094` `areaUnderROC` (`0.8563` accuracy) and tuned `GBTClassifier` reaches `0.9100` `areaUnderROC` (`0.8571` accuracy).

## Feature Engineering Approaches Comparison

The final section compares the original `Option A` baseline and Approaches `2` to `5` against `Approach 1` (selected for Tasks `3` to `6`).

| Approach | Features | LR CV `areaUnderROC` | LR Test `areaUnderROC` | GBT CV `areaUnderROC` | GBT Test `areaUnderROC` |
|---|---|---|---|---|---|
| Baseline (Option A) | 116 | 0.9075 | 0.9032 | **0.9129** | 0.9104 |
| Approach 1 (Buckets + Capital - Task 3) | 134 | **0.9147** | **0.9094** | 0.9128 | 0.9100 |
| Approach 2 (Pruned + Grouped + Scaled) | 68 | 0.9070 | 0.9034 | 0.9127 | **0.9105** |
| Approach 3 (Domain Interactions) | 201 | 0.9075 | 0.9037 | 0.9125 | 0.9100 |
| Approach 4 (`PCA k=40`) | 40 | 0.8872 | 0.8868 | 0.8906 | 0.8872 |
| Approach 5 (Combined: 1 + 2 + 3) | 171 | 0.9133 | 0.9089 | 0.9121 | 0.9102 |

- **Buckets and capital transforms lift Logistic Regression scores.** `Approach 1` raises Logistic Regression CV `areaUnderROC` from `0.9075` to `0.9147` at `regParam=0.0` (`+0.0072`). It also reaches `0.9137` at fixed `regParam=0.001`, exceeding GBT (`0.9128`).
- **Approach 2 cuts features with minimal `areaUnderROC` change.** `Approach 2` reduces `116` features to `68` while keeping `areaUnderROC` near baseline (`0.9070` LR CV / `0.9034` testing and `0.9127` GBT CV / `0.9105` testing).
- **`PCA` lowers both models.** Compressing sparse features into `40` components lowers testing `areaUnderROC` to `0.8868` (LR) and `0.8872` (GBT).

## Measured Cell Runtimes

Total measured runtime across all timed code cells is `972.38 s` (`16.21 min`), led by `Comparison: Feature Approaches 1-5` (`639.70 s` / `65.79%`) and `Task 5: Tuning & 5-Fold CV` (`289.63 s` / `29.79%`).
