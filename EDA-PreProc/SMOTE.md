# Handling Class Imbalance with SMOTE

## The Problem It Solves

When one class massively outnumbers another (e.g., 1169 "no depression" rows vs. 31 "depression" rows), most models learn to just favor the majority class, since that's the easiest way to minimize overall error. The minority class ends up with poor recall, poor precision, or both.

**SMOTE (Synthetic Minority Oversampling Technique)** fixes this not by duplicating existing minority rows, but by generating **new, synthetic minority rows** that sit between real ones.

---

## How It Works

1. Look only at the minority class rows (e.g., your 31 `depression_label = 1` rows).
2. For each one, find its *k* nearest neighbors — other minority rows closest to it in feature space (after scaling).
3. Pick one neighbor at random, and generate a new point **somewhere on the straight line between the two** — for each feature, a random value between the two real values.
4. Label the new row with the minority class and add it to training data. Repeat until classes are balanced.

**Key clarification:** SMOTE creates **entire new synthetic rows — all feature values, not just extra target labels.** Every value is an interpolation between two real minority examples; it never touches the majority class.

**Why it helps:** with only 31 real examples, a model barely has enough data to learn the *shape* of the minority class — it risks memorizing individual points instead of a real pattern. SMOTE densifies that region of feature space.

**Why it isn't a full fix:** SMOTE only interpolates *between existing minority points*. If your 31 real rows don't cover the true range of minority-class examples in the real world, SMOTE reproduces that same limited coverage — it can't invent patterns your data never hinted at.

---

## Code: Adding SMOTE to a Pipeline

SMOTE needs numeric input (it computes distances) and must never run at prediction time — so use `imblearn`'s pipeline, not plain `sklearn.pipeline.Pipeline`:

```python
# pip install imbalanced-learn --break-system-packages

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())]), numeric_cols),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical_cols)
])

full_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42, k_neighbors=3)),  # lower k_neighbors for very small minority classes
    ('classifier', LogisticRegression(max_iter=1000))
])

full_pipeline.fit(X_train, y_train)
predictions = full_pipeline.predict(X_test)
```

**Why `k_neighbors=3`:** the default `k_neighbors=5` needs at least 6 minority samples to find neighbors from. With a tiny minority class (like 31 rows, split further across CV folds), the default can error out. Lowering it is a safe adjustment.

---

## Critical Rules

1. **Only apply SMOTE to the training set — never before the split.** SMOTE only runs inside the pipeline's `.fit()`, which only sees `X_train`/`y_train`. Doing it before splitting lets synthetic points leak into your test set and inflates your scores.
2. **Apply it after preprocessing, not before** — it needs numeric, imputed, scaled data to compute distances.
3. **Don't combine it with `class_weight='balanced'`.** Both fix the same problem differently (more data vs. reweighted loss); stacking them usually over-corrects and tanks precision. Pick one, compare, keep the better one.
4. **Watch out for very small minority classes** — CV folds might leave too few minority rows for SMOTE's neighbor search. Lower `k_neighbors`, or use a variant below.

---

## Alternatives Worth Knowing

| Technique | What it does differently | When to reach for it |
|---|---|---|
| **BorderlineSMOTE** | Only generates points near the decision boundary | Minority points near the boundary are hardest to classify |
| **ADASYN** | Generates more synthetic points in the hardest-to-learn minority regions | Some minority sub-regions are harder than others |
| **SMOTETomek** (`imblearn.combine`) | SMOTE + removes ambiguous majority points near the boundary | Class boundaries are noisy/overlapping |
| **SMOTEENN** (`imblearn.combine`) | SMOTE + stronger boundary cleanup | You want more aggressive noise removal |
| **Threshold tuning** (no resampling) | Lower the classification threshold for the minority class (e.g. 0.3 instead of 0.5) | Zero-risk alternative — worth trying before/alongside SMOTE |

---

## Quick Reference

| Question | Answer |
|---|---|
| Does SMOTE create fake target values or fake rows? | Entire fake rows — all features, interpolated between two real minority rows |
| Does it touch the majority class? | No |
| Where in the pipeline does it go? | After preprocessing, before the classifier |
| Which pipeline class? | `imblearn.pipeline.Pipeline` (skips resampling during `.predict()`) |
| Combine with `class_weight='balanced'`? | No — pick one, compare, keep the better one |
| Minority class very small (< 10 in a fold)? | Lower `k_neighbors`, or use BorderlineSMOTE/ADASYN |
