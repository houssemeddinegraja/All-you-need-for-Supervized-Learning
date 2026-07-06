import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
# Import complete regression breakdown tools
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, median_absolute_error

# 2. LOAD & PRE-CLEAN
df = pd.read_csv("your_housing_or_sales_data.csv")

# 3. SEPARATE FEATURES & TARGET 
X = df.drop('target_column_name', axis=1)
y = df['target_column_name']

# 4. TRAIN/TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. IDENTIFY COLUMNS
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

# 6. PREPROCESSING (The "Mini-Pipelines")
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')), 
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# 7. THE COLUMN TRANSFORMER
preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, numeric_cols),
    ('cat', cat_transformer, categorical_cols)
])

# 8. THE MASTER PIPELINE (Preprocessing + Regression Model)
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

# 10. EXECUTE EVERYTHING
grid_search.fit(X_train, y_train)

# 11. RESULTS & REGRESSION PERFORMANCE DASHBOARD
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

r2 = r2_score(y_test, predictions)
rmse = mean_squared_error(y_test, predictions, squared=False)
mae = mean_absolute_error(y_test, predictions)
medae = median_absolute_error(y_test, predictions)

print("\n" + "="*55)
print("REGRESSION PERFORMANCE METRICS")
print("="*55)
print(f"R-squared Score (R²)        : {r2:.4f}")
print(f"Root Mean Squared Error     : {rmse:.2f}")
print(f"Mean Absolute Error (MAE)   : {mae:.2f}")
print(f"Median Absolute Error       : {medae:.2f}")
print("="*55)
print("SAMPLE PREDICTIONS VS ACTUALS (Evaluation Check)")
print("="*55)
comparison_df = pd.DataFrame({'Actual Value': y_test, 'Predicted Value': predictions})
print(comparison_df.head(10).to_string(index=False))
print("="*55 + "\n")
