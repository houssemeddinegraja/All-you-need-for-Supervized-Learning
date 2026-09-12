"""
Reusable Ridge regression pipeline (post data-cleaning/EDA).
Assumes X has already been cleaned/feature-engineered upstream if needed.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    root_mean_squared_error,
    r2_score,
    mean_absolute_error,
    median_absolute_error,
)

# ------------------------------------------------------------------
# CONFIG — edit these two lines per dataset
# ------------------------------------------------------------------
DATA_PATH = "your_housing_or_sales_data.csv"
TARGET_COLUMN = "target_column_name"

# 1. LOAD & PRE-CLEAN
df = pd.read_csv(DATA_PATH)
df.replace('?', np.nan, inplace=True)
df = df.infer_objects()

# 2. SEPARATE FEATURES & TARGET
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# 3. TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. IDENTIFY COLUMNS
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

# 5. PREPROCESSING ("Mini-Pipelines")
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# 6. COLUMN TRANSFORMER
preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_cols),
    ('cat', cat_transformer, categorical_cols)
])

# 7. BASELINE — what's the floor we need to beat?
baseline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', DummyRegressor(strategy='mean'))
])
baseline.fit(X_train, y_train)
baseline_r2 = baseline.score(X_test, y_test)
print(f"Baseline (predict mean) R^2: {baseline_r2:.4f}\n")

# 8. MASTER PIPELINE (Preprocessing + Regression Model)
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge())
])

# 9. HYPERPARAMETER TUNING (Grid Search)
param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    'regressor__alpha': [0.1, 1.0, 10.0, 100.0]
}

grid_search = GridSearchCV(full_pipeline, param_grid, cv=5, scoring='r2')

# 10. EXECUTE
grid_search.fit(X_train, y_train)

# 11. INSPECT THE SEARCH ITSELF, not just the final score
print("Best params:", grid_search.best_params_)
print(f"Best CV R^2: {grid_search.best_score_:.4f}\n")
cv_results = pd.DataFrame(grid_search.cv_results_).sort_values('rank_test_score')
print("Top 5 parameter combinations:")
print(cv_results[['params', 'mean_test_score', 'std_test_score']].head(5).to_string(index=False))
print()

# 12. RESULTS & REGRESSION PERFORMANCE DASHBOARD
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

r2 = r2_score(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
medae = median_absolute_error(y_test, predictions)

print("\n" + "=" * 55)
print("REGRESSION PERFORMANCE METRICS")
print("=" * 55)
print(f"R-squared Score (R^2)       : {r2:.4f}  (baseline: {baseline_r2:.4f})")
print(f"Root Mean Squared Error     : {rmse:.2f}")
print(f"Mean Absolute Error (MAE)   : {mae:.2f}")
print(f"Median Absolute Error       : {medae:.2f}")
print("=" * 55)
print("SAMPLE PREDICTIONS VS ACTUALS (Evaluation Check)")
print("=" * 55)
comparison_df = pd.DataFrame({'Actual Value': y_test, 'Predicted Value': predictions})
print(comparison_df.head(10).to_string(index=False))
print("=" * 55 + "\n")

# 13. DIAGNOSTIC PLOTS — catch non-linearity / heteroscedasticity the metrics hide
residuals = y_test - predictions

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(predictions, y_test, alpha=0.5)
lims = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
axes[0].plot(lims, lims, 'r--', linewidth=1)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_title("Predicted vs Actual")

axes[1].scatter(predictions, residuals, alpha=0.5)
axes[1].axhline(0, color='r', linestyle='--', linewidth=1)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Residual (Actual - Predicted)")
axes[1].set_title("Residuals vs Predicted")

plt.tight_layout()
plt.savefig("regression_diagnostics.png", dpi=150)
plt.show()

# 14. FEATURE COEFFICIENTS (linear model — directly interpretable)
feature_names = best_model.named_steps['preprocessor'].get_feature_names_out()
coefs = best_model.named_steps['regressor'].coef_
coef_df = pd.DataFrame({'feature': feature_names, 'coefficient': coefs})
coef_df = coef_df.reindex(coef_df.coefficient.abs().sort_values(ascending=False).index)
print("Top features by |coefficient|:")
print(coef_df.head(15).to_string(index=False))

# 15. PERSIST THE MODEL
joblib.dump(best_model, "ridge_regression_model.pkl")
print("\nModel saved to ridge_regression_model.pkl")
