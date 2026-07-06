# ML Models Reference Guide: Part 1

---

## Linear Models (Logistic Regression / Linear Regression)

### When to use them
- **Baseline** for any tabular problem (start here).
- Small datasets (< 1000 rows).
- When you need fast training and interpretability (coefficients tell you feature importance).
- When the relationship between features and target is roughly **linear** (or you can make it linear via feature engineering).

### Why they are different

Linear models draw a straight line (or hyperplane) through your data.  
They assume: *target = weight₁ × feature₁ + weight₂ × feature₂ + … + bias*.

Because of this assumption, they are **sensitive to**:
- **Scale** — a feature with large numbers dominates the weights
- **Outliers** — a single extreme point can tilt the whole line
- **Collinearity** — correlated features confuse the weight estimates

### Preprocessing needs (your pipeline)

```python
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # 'median' also works
    ('scaler', StandardScaler())                  # CRUCIAL for linear models
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))  # Creates binary columns
])
```

> **Key point:** Scaling (`StandardScaler`) is mandatory for linear models. Without it, features with large ranges (e.g., Views) will dominate those with small ranges (e.g., WatchTime), even if they are less predictive.

### Hyperparameters to tune (Logistic Regression example)

```python
param_grid = {
    # Preprocessing choices
    'preprocessor__num__imputer__strategy': ['mean', 'median'],

    # Linear model specific
    'classifier__C': [0.01, 0.1, 1, 10],      # Inverse of regularization strength
    'classifier__penalty': ['l1', 'l2'],       # l1 = Lasso (sparse weights), l2 = Ridge
    'classifier__solver': ['liblinear', 'saga'] # Must match penalty
}
```

### Explanation of linear model parameters

| Parameter | What it does | Effect |
|-----------|-------------|--------|
| `C` | Controls regularization (smaller C = stronger regularization). | Low C → simpler model (underfitting risk). High C → more complex (overfitting risk). |
| `penalty` | `l1` can shrink some weights to zero (feature selection). `l2` shrinks all weights but keeps them non-zero. | `l1` is good for high-dimensional data with many useless features. `l2` is the default. |
| `solver` | Algorithm to find the best weights. | `liblinear` works for small datasets. `saga` supports both `l1` and `l2` (and larger data). |

### Common problems & fixes

- **Poor accuracy** → Your data is likely non-linear. Add polynomial features (e.g., Views², or interaction Views×Followers) or switch to a tree model.
- **Weird coefficients** → Check for outliers (log-transform skewed columns) or strong collinearity (drop one of the correlated features).

### When to move away from linear models

- You see a validation accuracy plateau below 80% and you've already tried feature engineering.
- You have more than ~10,000 rows and many columns — trees will likely outperform.
