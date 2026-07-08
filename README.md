# All You Need For Supervized Learning

A personal reference library for building machine learning models on tabular data — from raw, messy CSVs all the way to a tuned, evaluated pipeline. Everything here is organized as short, skimmable reference files rather than long tutorials, so you can jump straight to what you need mid-project.

---

## How This Repo Is Organized

```
Model-Building-Workflow/
├── Data Cleaning/
├── Data Manipulation/
├── EDA and Preprocessing/
├── Model Guides/
├── Scripts/
├── Classification Metrics/
├── Regression Metrics/
├── Feature Engineering - Part 1/
├── Feature Engineering - Part 2/
├── Feature Engineering - Part 3/
├── Feature Engineering - Part 4/
├── README.md
└── LICENSE
```

### `Data Cleaning/`
Cheat sheets for fixing messy raw data: data type conversions, duplicate detection, text/categorical cleanup, missing values, and fuzzy string matching. Includes a quick-reference table (`clean_summary.md`) mapping common tasks straight to pandas syntax, plus dedicated notes on when to drop vs. impute missing data (`dropping.md`).

### `Data Manipulation/`
Core pandas syntax reference, split into four focused parts: transforming DataFrames (sorting, subsetting, new columns), aggregating (summary stats, grouping, pivot tables), slicing/indexing (including multi-level indexes), and creating/visualizing DataFrames (histograms, bar/line/scatter plots).

### `EDA and Preprocessing/`
What to do between "data is clean" and "data is ready for a pipeline": reading automated EDA reports and translating their warnings into concrete fixes (`playbookEDAFE.md`), a pre-pipeline checklist for structural fixes, outliers, and feature engineering (`pre-build.md`), and handling severe class imbalance with SMOTE (`SMOTE.md`).

### `Model Guides/`
One reference file per model family — what it's good for, required preprocessing, key hyperparameters, and common failure modes:
- `READ.md` — model selection overview, bias-variance tradeoff, and general tips for improving accuracy
- `LinearModels.md` — Logistic/Linear Regression
- `TreeBasedModels.md` — Random Forest
- `XGBoost.md` — Extreme Gradient Boosting

### `Scripts/`
Ready-to-adapt, end-to-end pipeline scripts (load → preprocess → train → tune → evaluate) for the two most common tasks:
- `classification.py` — Logistic Regression classification pipeline with `GridSearchCV` and a full classification report
- `Ridge_Regression.py` — Ridge Regression pipeline with `GridSearchCV` and a regression performance dashboard

### `Classification Metrics/`
One file per classification metric — what it measures, its formula, and how to judge whether a given score is good or bad (accuracy, precision, recall, F1, ROC-AUC, and more).

### `Regression Metrics/`
Same idea for regression: MAE, MSE, RMSE, R², plus a quick-reference summary table for picking the right metric for a given situation.

### `Feature Engineering - Part 1–4/`
Techniques for turning raw columns into model-ready features — interaction/ratio features, binning, aggregation features, boolean flags, and more, split across four parts.

---

## Suggested Workflow

1. **Clean** the raw data → `Data Cleaning/`
2. **Explore** it and read the warnings in an automated EDA report → `EDA and Preprocessing/playbookEDAFE.md`
3. **Engineer features** based on what EDA reveals → `Feature Engineering - Part 1–4/`
4. **Handle imbalance**, if your target is skewed → `EDA and Preprocessing/SMOTE.md`
5. **Pick a model** based on your data type and size → `Model Guides/READ.md`
6. **Build the pipeline** → adapt a script from `Scripts/`
7. **Evaluate** → `Classification Metrics/` or `Regression Metrics/`, depending on the task

---

## License

This project is licensed under the terms of the `LICENSE` file included in this repo.
