import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
# Import reporting tools
from sklearn.metrics import classification_report, confusion_matrix

# 1. LOAD & PRE-CLEAN
df = pd.read_csv("your_data.csv")
df.replace('?', np.nan, inplace=True)
df = df.infer_objects() 

# 2. SEPARATE FEATURES & TARGET
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 3. TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. IDENTIFY COLUMNS
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object']).columns

# 5. PREPROCESSING (The "Mini-Pipelines")
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# 6. THE COLUMN TRANSFORMER (Regrouping Preprocessing)
preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_cols),
    ('cat', cat_transformer, categorical_cols)
])

# 7. THE MASTER PIPELINE (Preprocessing + Model)
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# 8. HYPERPARAMETER TUNING (Grid Search)
param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    'classifier__C': [0.1, 1, 10]
}

grid_search = GridSearchCV(full_pipeline, param_grid, cv=5, scoring='f1_weighted')  # or 'roc_auc', 'recall', etc.

# 9. EXECUTE EVERYTHING
grid_search.fit(X_train, y_train)

# 10. RESULTS & FORMATTED EVALUATION (Matching your image layout)
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)
test_accuracy = best_model.score(X_test, y_test)

print("\n" + "="*55)
print(f"Test Accuracy : {test_accuracy:.4f}")
print("="*55)
print(classification_report(y_test, predictions))
print("="*55)
print("CONFUSION MATRIX:")
print("="*55)
print(confusion_matrix(y_test, predictions))
print("="*55 + "\n")
