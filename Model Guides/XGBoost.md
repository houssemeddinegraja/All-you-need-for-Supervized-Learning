# ML Models Reference Guide: Part 3
---
## XGBoost (Extreme Gradient Boosting)

### When to use it
- After Random Forest — when you need that extra 2–5% accuracy for a competition or critical project.
- You have a medium to large dataset (10k+ rows).
- You are willing to spend time tuning hyperparameters (XGBoost is powerful but sensitive).

### Why it is different from Random Forest

| Aspect | Random Forest | XGBoost |
|--------|--------------|---------|
| Building style | Trees built independently in parallel. | Trees built sequentially — each new tree corrects errors of previous ones. |
| Overfitting control | Uses bagging (random subsets). | Uses boosting + built-in regularization (L1/L2). |
| Speed | Fast to train, slower to predict. | Slower to train (sequential), fast to predict. |
| Missing values | Must be imputed. | Handles missing values natively (learns best direction). |

> XGBoost is more prone to overfitting than Random Forest if not tuned carefully, but when tuned well, it often wins.

### Preprocessing needs (different from Random Forest)

```python
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # XGBoost can handle missing values, but imputation can still help
    # Still NO scaler – XGBoost is tree-based internally
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))  # Or use enable_categorical=True in XGBoost directly
])
```

> **Key point:** XGBoost does not need scaling. But you may want to skip one-hot encoding for high-cardinality categoricals — instead use `enable_categorical=True` and pass categories as integers or strings. For simplicity, one-hot encoding works fine.

### Hyperparameters to tune (XGBoost)

```python
param_grid = {
    # Preprocessing: still tune imputation
    'preprocessor__num__imputer__strategy': ['mean', 'median'],

    # XGBoost specific parameters
    'classifier__n_estimators': [100, 300, 500],     # Number of boosting rounds
    'classifier__learning_rate': [0.01, 0.05, 0.1],  # Step size shrinkage
    'classifier__max_depth': [3, 6, 9],              # Max tree depth (shallow is better)
    'classifier__subsample': [0.7, 0.9, 1.0],        # Fraction of rows used per tree
    'classifier__colsample_bytree': [0.7, 0.9, 1.0], # Fraction of columns per tree
    'classifier__reg_alpha': [0, 0.1, 1],            # L1 regularization (sparsity)
    'classifier__reg_lambda': [1, 1.5, 2]            # L2 regularization (shrinkage)
}
```

### Explanation of XGBoost parameters

| Parameter | What it does | Typical range / effect |
|-----------|-------------|----------------------|
| `n_estimators` | Number of boosting rounds (trees). | Larger is better, but must be paired with early stopping or strong regularization. |
| `learning_rate` (eta) | Shrinks the contribution of each tree. | Small LR (0.01–0.1) + many trees = powerful but slow. High LR (0.3) = fast but may overfit. |
| `max_depth` | Max depth of each tree. | Much smaller than Random Forest (3–9). Deeper = more overfitting. |
| `subsample` | Fraction of training rows used for each tree. | 0.7–0.9 = stochastic gradient boosting (reduces overfitting). 1.0 = no subsampling. |
| `colsample_bytree` | Fraction of columns used for each tree. | Similar to Random Forest's `max_features`. 0.7–0.9 works well. |
| `reg_alpha` (L1) | Adds penalty on absolute weight values. | Pushes some feature weights to zero. Good for high-dimensional data. |
| `reg_lambda` (L2) | Adds penalty on squared weight values. | Default is 1 — XGBoost's built-in Ridge regularization. Increase to 2–5 to reduce overfitting. |

### A good starting point for tuning

Instead of grid searching all at once, use a two-stage approach:

1. **Tune `learning_rate` & `n_estimators`** (fix depth=6, subsample=0.8, etc.)
   - Grid `learning_rate`: `[0.01, 0.05, 0.1]`
   - For each LR, set `n_estimators` high (500) and use `early_stopping_rounds=20` to find the optimal number automatically.

2. **Tune tree-specific params** (depth, subsample, colsample) with fixed LR from step 1.

### Common problems & fixes

- **Overfitting** (train score much higher than validation) → Lower `learning_rate`, increase `reg_lambda`, reduce `max_depth`, or add more `subsample`.
- **Underfitting** (both scores low) → Increase `n_estimators`, raise `learning_rate` slightly, or allow slightly deeper trees (`max_depth=9`).
- **Slow training** → Reduce `n_estimators`, use `subsample=0.5`, or set `tree_method='hist'` for faster histogram-based splits.

### When to stick with Random Forest over XGBoost

- Your dataset is small (< 5000 rows) — XGBoost's sequential nature can overfit easily.
- You need very fast training without tuning — Random Forest works well out of the box.
- Interpretability is crucial — Random Forest feature importances are more stable.
