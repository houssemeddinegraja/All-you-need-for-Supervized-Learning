# ML Models Reference Guide: Part 2
---
## Tree-Based Models (Random Forest)

### When to use them
- Default first choice for tabular data (CSV, Excel, databases).
- You have mixed numeric and categorical features.
- You don't want to spend too much time on feature scaling or outlier removal (trees handle them naturally).
- You need feature importance (to understand which columns drive predictions).

### Why they are different

A decision tree splits data repeatedly using "if-then" rules (e.g., *"if Views < 5000 and Followers > 100 then predict Mature = 1"*).  
Random Forest builds many trees on random subsets of rows and columns, then averages their predictions.

This makes them:
- **Non-linear** — they can model complex interactions without you creating explicit interaction features.
- **Robust to outliers** — a split isn't influenced by extreme values (except at the split boundary).
- **Scale-invariant** — you don't need to normalize or standardize numeric columns.

### Preprocessing needs (your pipeline)

```python
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # 'median' also fine
    # NO scaler needed for trees! Scaling doesn't help and wastes time.
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))  # Still needed for categories
])
```

> **Key point:** You can remove `StandardScaler` from the numeric pipeline — trees don't care about feature ranges. However, keep imputation because trees cannot handle missing values natively.

### Hyperparameters to tune (Random Forest)

```python
param_grid = {
    # Preprocessing: imputer strategy (still matters)
    'preprocessor__num__imputer__strategy': ['mean', 'median'],

    # Random Forest specific parameters
    'classifier__n_estimators': [50, 100, 200],     # Number of trees
    'classifier__max_depth': [None, 10, 20],        # Max depth per tree
    'classifier__min_samples_split': [2, 5, 10],    # Min samples to split a node
    'classifier__min_samples_leaf': [1, 2, 4]       # Min samples in a leaf
}
```

### Explanation of Random Forest parameters

| Parameter | What it does | Effect |
|-----------|-------------|--------|
| `n_estimators` | Number of trees in the forest. | More trees = more stable predictions, but slower training. Returns diminish after ~200. |
| `max_depth` | Maximum depth of each tree (`None` = unlimited). | Deeper trees can overfit. Limit depth (e.g., 10–20) to regularize. |
| `min_samples_split` | Minimum samples required to split an internal node. | Higher values = simpler trees (less overfitting). |
| `min_samples_leaf` | Minimum samples a leaf node can have. | Similar to above — prevents leaves with single outliers. |

### Common problems & fixes

- **Overfitting** (great train accuracy, poor test) → Reduce `max_depth`, increase `min_samples_split` or `min_samples_leaf`.
- **Underfitting** (both train and test low) → Increase `n_estimators`, allow deeper trees (`max_depth=None` initially), add more features.
- **Slow prediction** → Reduce `n_estimators` (e.g., to 50) after tuning — often 50 trees give 95% of the accuracy of 200.

### When to move beyond Random Forest

- You've tuned Random Forest and still want +2–5% accuracy → try XGBoost (next section).
- Your dataset has millions of rows → LightGBM or XGBoost are faster.

