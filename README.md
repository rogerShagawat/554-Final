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
3. **Task 3 (Feature Engineering).** Cell 9 plots distributions for all `6` numeric and `9` string columns. `randomSplit([0.8, 0.2], seed=42)` splits `df` into `39,227` training rows (`80.31%`) and `9,615` testing rows (`19.69%`). `StringIndexer` and `OneHotEncoder` encode `income` and all `8` categorical columns, and `VectorAssembler` builds `116` baseline features.
4. **Task 4 (Training).** Task 4 fits baseline `LogisticRegression` (training `areaUnderROC = 0.9091`, accuracy `0.8543`) and `GBTClassifier` (`20` trees, `1238` nodes, training `areaUnderROC = 0.9177`) on `train_df`.
5. **Task 5 (Tuning and Evaluation).** Five-fold `CrossValidator` evaluates `12` Logistic Regression combinations and `4` Gradient-Boosted Tree combinations (`stepSize=0.1`) optimizing `areaUnderROC`. Best 5-fold CV reaches `0.9075` for Logistic Regression (`regParam=0.001, elasticNetParam=1.0`) and `0.9129` for Gradient-Boosted Trees (`maxDepth=5, maxIter=40, stepSize=0.1`).
6. **Task 6 (Prediction).** On `test_df`, tuned `LogisticRegression` reaches `0.9032` `areaUnderROC` (`0.8522` accuracy) and tuned `GBTClassifier` reaches `0.9104` `areaUnderROC` (`0.8565` accuracy).

## Feature Engineering Approaches Comparison

The final section compares five alternative approaches against the Task 3 baseline (`Option A`) using 5-fold cross-validation on `train_raw` before evaluating on `test_raw`.

| Approach | Features | LR CV `areaUnderROC` | LR Test `areaUnderROC` | GBT CV `areaUnderROC` | GBT Test `areaUnderROC` |
|---|---|---|---|---|---|
| Baseline (Option A) | 116 | 0.9075 | 0.9032 | **0.9129** | 0.9104 |
| Approach 1 (Buckets + Capital) | 134 | **0.9137** | 0.9086 | 0.9128 | 0.9100 |
| Approach 2 (Pruned + Grouped + Scaled) | 68 | 0.9070 | 0.9034 | 0.9127 | **0.9105** |
| Approach 3 (Domain Interactions) | 201 | 0.9075 | 0.9037 | 0.9125 | 0.9100 |
| Approach 4 (`PCA k=40`) | 40 | 0.8872 | 0.8869 | 0.8906 | 0.8872 |
| Approach 5 (Combined: 1 + 2 + 3) | 171 | 0.9133 | **0.9089** | 0.9121 | 0.9102 |

- **Buckets and capital transforms help linear models most.** `Approach 1` raises Logistic Regression CV `areaUnderROC` by `+0.0062` (`0.9075` to `0.9137`) and exceeds GBT on 5-fold CV.
- **Pruning removes noise safely.** `Approach 2` reduces `116` features to `68` while keeping testing `areaUnderROC` near baseline (`0.9034` LR, `0.9105` GBT).
- **`PCA` lowers both models.** Compressing sparse one-hot columns into `40` dense components lowers testing `areaUnderROC` to `0.8869` (LR) and `0.8872` (GBT).

## Measured Cell Runtimes

Total measured runtime across all timed code cells is `858.98 s` (`14.32 min`), led by `Comparison: Feature Approaches 1-5` (`575.01 s` / `66.94%`) and `Task 5: Tuning & 5-Fold CV` (`247.04 s` / `28.76%`).
