import numpy as np
import pandas as pd
from ydata_profiling import ProfileReport

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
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
# 1. LOAD YOUR DATASET (BINARY CLASSIFICATION)
# ==============================================================================
# Replace 'your_dataset.csv' with your actual file path
df = pd.read_csv("your_classification_dataset.csv")

# Target must be binary (0 or 1)
TARGET_COLUMN = "your_binary_target_column"

# ==============================================================================
# 2. AUTOMATED EXPLORATORY DATA ANALYSIS (EDA)
# ==============================================================================
print("Generating comprehensive EDA profile report...")
profile = ProfileReport(
    df, 
    title="Pre-Modeling Classification Profile", 
    explorative=True
)
profile.to_file("classification_eda_report.html")
print("EDA Report saved as 'classification_eda_report.html'.\n")

# ==============================================================================
# 3. DATA PREPARATION & STRATIFIED SPLITTING
# ==============================================================================
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# Handle missing target rows
valid_target_idx = y.dropna().index
X, y = X.loc[valid_target_idx], y.loc[valid_target_idx]

# IMPORTANT: stratify=y ensures the 0/1 class ratio is identical across all splits
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

# ==============================================================================
# 4. DEFINING TRANSFORMATION PIPELINES
# ==============================================================================
standard_num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
])

log_scale_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("log_transform", FunctionTransformer(np.log1p, validate=True)),
    ("scaler", StandardScaler()),
])

robust_scale_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])

binning_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("binner", KBinsDiscretizer(n_bins=5, encode="onehot", strategy="quantile")),
])

onehot_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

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
    # loss='log_loss' configures this to be a Logistic Regression model
    ("model", SGDClassifier(loss='log_loss', random_state=42)),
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
    scoring="roc_auc", # Optimizing for Area Under the ROC Curve
    n_jobs=-1,
)

print("Training models...")
grid_search.fit(X_train, y_train)

# ==============================================================================
# 7. EVALUATION WITH FORMATTED CLASSIFICATION METRICS
# ==============================================================================
best_model = grid_search.best_estimator_

# Get raw probabilities for ROC-AUC (Probability of class 1)
val_probs = best_model.predict_proba(X_val)[:, 1]
test_probs = best_model.predict_proba(X_test)[:, 1]

# Get hard class predictions (0 or 1) based on default 0.5 threshold
val_preds = best_model.predict(X_val)
test_preds = best_model.predict(X_test)

# Calculate Metrics
metrics_summary = pd.DataFrame(
    {
        "Accuracy (Overall Correct)": [
            accuracy_score(y_val, val_preds), 
            accuracy_score(y_test, test_preds)
        ],
        "Precision (Quality of Positive Preds)": [
            precision_score(y_val, val_preds, zero_division=0), 
            precision_score(y_test, test_preds, zero_division=0)
        ],
        "Recall (Quantity of Positives Found)": [
            recall_score(y_val, val_preds, zero_division=0), 
            recall_score(y_test, test_preds, zero_division=0)
        ],
        "ROC-AUC (Separation Quality)": [
            roc_auc_score(y_val, val_probs), 
            roc_auc_score(y_test, test_probs)
        ],
    },
    index=["Validation Set", "Test Set"],
)

print("\n" + "=" * 65)
print("             BEST MODEL HYPERPARAMETERS")
print("=" * 65)
for key, value in grid_search.best_params_.items():
    print(f" {key.replace('model__', ''):<20} : {value}")

print("\n" + "=" * 65)
print("            CLASSIFICATION PERFORMANCE METRICS")
print("=" * 65)
print(
    metrics_summary.to_string(
        formatters={
            "Accuracy (Overall Correct)": "{:,.4f}".format,
            "Precision (Quality of Positive Preds)": "{:,.4f}".format,
            "Recall (Quantity of Positives Found)": "{:,.4f}".format,
            "ROC-AUC (Separation Quality)": "{:,.4f}".format,
        }
    )
)

print("\n" + "=" * 65)
print("          TEST SET CONFUSION MATRIX (0.5 THRESHOLD)")
print("=" * 65)
cm = confusion_matrix(y_test, test_preds)
cm_df = pd.DataFrame(
    cm, 
    index=["Actual Negative (0)", "Actual Positive (1)"], 
    columns=["Predicted Negative (0)", "Predicted Positive (1)"]
)
print(cm_df)

# ==============================================================================
# 8. FEATURE IMPORTANCE (TOP DRIVERS FOR CLASS 1)
# ==============================================================================
trained_preprocessor = best_model.named_steps["preprocessor"]
trained_model = best_model.named_steps["model"]

feature_names = trained_preprocessor.get_feature_names_out()
weights = trained_model.coef_[0] # Extract classification weights

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Weight": weights,
    "Absolute_Importance": np.abs(weights)
}).sort_values(by="Absolute_Importance", ascending=False)

print("\n" + "=" * 65)
print("    TOP 10 FEATURES (Positive weight = Predicts Class 1)")
print("=" * 65)
display_df = importance_df[["Feature", "Weight"]].head(10)
print(display_df.to_string(index=False, formatters={"Weight": "{:,.4f}".format}))
print("=" * 65 + "\n")
