import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

# ==============================================================================
# 1. LOAD YOUR DATASET
# ==============================================================================
# Replace 'your_dataset.csv' with your actual file path
df = pd.read_csv("your_dataset.csv")

TARGET_COLUMN = "your_target_column_name"

# ==============================================================================
# 2. AUTOMATED EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print("Generating comprehensive EDA profile report...")

# Create the profile report
profile = ProfileReport(
    df, 
    title="Pre-Modeling Data Profile", 
    explorative=True
)

# Save to an HTML file
profile.to_file("eda_report.html")
print("EDA Report saved as 'eda_report.html'. Open it to decide your pipeline mappings!\n")

# ==============================================================================
# 3. DATA PREPARATION & SPLITTING
# ==============================================================================
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Handle missing target rows (cannot train on missing labels)
valid_target_idx = y.dropna().index
X, y = X.loc[valid_target_idx], y.loc[valid_target_idx]

# Train/Val/Test Split (Prevent Data Leakage)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42
)

# ==============================================================================
# 4. DEFINING TRANSFORMATION PIPELINES
# ==============================================================================
# Option A: Z-Score Standardization (Bell-curve data)
standard_num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
])

# Option B: Log Scaling (Right-skewed / Exponential data)
log_scale_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("log_transform", FunctionTransformer(np.log1p, validate=True)),
    ("scaler", StandardScaler()),
])

# Option C: Robust Scaling (Data with extreme outliers)
robust_scale_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])

# Option D: Binning (Continuous data with non-linear trends)
binning_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("binner", KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile")),
])

# Option E: One-Hot Encoding (Unordered Categorical data)
onehot_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

# Option F: Ordinal Encoding (Ordered Categorical data)
custom_order = [["Low", "Medium", "High"]] 
ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(categories=custom_order)),
    ("scaler", MinMaxScaler()), 
])

# ==============================================================================
# 5. MASTER PREPROCESSOR (ColumnTransformer Routing)
# ==============================================================================
preprocessor = ColumnTransformer(
    transformers=[
        ("zscore_num", standard_num_pipeline, ["normal_col_1"]),
        ("log_num", log_scale_pipeline, ["skewed_col_1"]),
        ("robust_num", robust_scale_pipeline, ["outlier_heavy_col"]),
        ("binned_num", binning_pipeline, ["latitude_col"]),
        ("nominal_cat", onehot_pipeline, ["categorical_col_1"]),
        ("ordinal_cat", ordinal_pipeline, ["ranked_col_1"]),
    ],
    remainder="drop" 
)

# ==============================================================================
# 6. MASTER MODEL PIPELINE & AUTOMATED HYPERPARAMETER TUNING
# ==============================================================================
master_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", SGDRegressor(random_state=42)),
])

param_grid = {
    "model__alpha": [0.0001, 0.001, 0.01],
    "model__learning_rate": ["constant", "adaptive"],
    "model__eta0": [0.01, 0.05],
    "model__max_iter": [1000, 2000],
}

grid_search = GridSearchCV(
    master_pipeline,
    param_grid,
    cv=3,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)

print("Training models...")
grid_search.fit(X_train, y_train)

# ==============================================================================
# 7. EVALUATION & METRICS SUMMARY
# ==============================================================================
best_model = grid_search.best_estimator_

# Generate Predictions
val_predictions = best_model.predict(X_val)
test_predictions = best_model.predict(X_test)

# Calculate Metrics
val_rmse = root_mean_squared_error(y_val, val_predictions)
val_mae = mean_absolute_error(y_val, val_predictions)

test_rmse = root_mean_squared_error(y_test, test_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)

# Build Formatted Metrics Table
metrics_summary = pd.DataFrame(
    {
        "RMSE (Root Mean Squared Error)": [val_rmse, test_rmse],
        "MAE (Mean Absolute Error)": [val_mae, test_mae],
    },
    index=["Validation Set", "Test Set"],
)

# Display Best Model Hyperparameters
print("\n" + "=" * 65)
print("             BEST MODEL HYPERPARAMETERS")
print("=" * 65)
for key, value in grid_search.best_params_.items():
    print(f" {key.replace('model__', ''):<20} : {value}")

# Display Formatted Metrics Summary
print("\n" + "=" * 65)
print("            MODEL PERFORMANCE EVALUATION SUMMARY")
print("=" * 65)
print(
    metrics_summary.to_string(
        formatters={
            "RMSE (Root Mean Squared Error)": "{:,.4f}".format,
            "MAE (Mean Absolute Error)": "{:,.4f}".format,
        }
    )
)

# ==============================================================================
# 8. FEATURE IMPORTANCE (TOP DRIVERS)
# ==============================================================================
# Extract the trained components from the master pipeline
trained_preprocessor = best_model.named_steps["preprocessor"]
trained_model = best_model.named_steps["model"]

# Retrieve the dynamically generated feature names (e.g., one-hot encoded categories)
feature_names = trained_preprocessor.get_feature_names_out()

# Retrieve model weights (coefficients)
weights = trained_model.coef_

# Compile into a DataFrame and sort by the absolute magnitude of the weight
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Weight": weights,
    "Absolute_Importance": np.abs(weights)
}).sort_values(by="Absolute_Importance", ascending=False)

print("\n" + "=" * 65)
print("             TOP 10 MOST IMPORTANT FEATURES")
print("=" * 65)
# Display top 10 without the internal absolute sorting column
display_df = importance_df[["Feature", "Weight"]].head(10)
print(display_df.to_string(index=False, formatters={"Weight": "{:,.4f}".format}))
print("=" * 65 + "\n")
