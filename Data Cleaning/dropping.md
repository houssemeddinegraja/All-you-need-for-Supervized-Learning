Here are the standard percentage thresholds developers use to decide whether to drop or impute:

### 1. The Target Variable: 0% Tolerance
* **The Rule:** If the row is missing the answer key (the target column you are trying to predict), drop the row immediately.
* **Why:** You can never impute or guess the target variable. If the model doesn't have the real answer to learn from, that row is completely useless for training.

### 2. Dropping Rows: The < 5% Rule
* **The Rule:** If a column is missing 1% to 5% of its data, it is usually safe to simply drop those specific rows.
* **Why:** If you have 10,000 houses and 100 of them are missing the "Year Built" value (1%), deleting those 100 rows won't hurt your dataset. You still have 9,900 perfectly clean rows to train on. 
* **The Python Syntax:** `df.dropna(subset=['Year Built'], inplace=True)`

### 3. Dropping Entire Columns: The > 50% Rule
* **The Rule:** If a single column is missing 50% to 60% (or more) of its data, you generally drop the entire column.
* **Why:** If a column is 60% blank, and you use `SimpleImputer` to fill it, you are literally making up more than half of the data! Your model will end up finding patterns in the fake data you created, not the real world. It is safer to just throw the column away.
* **The Python Syntax:** `df.dropna(thresh=len(df)*0.5, axis=1, inplace=True)` *(This keeps columns with at least 50% valid data).*

### 4. The "Imputation Zone": 5% to 50%
* **The Rule:** If a column is missing between 5% and 50% of its data, you do not drop anything. This is where you use your `SimpleImputer` inside your Pipeline.
* **Why:** Losing 20% of your rows is too destructive to your dataset, but dropping the column entirely means throwing away 80% of perfectly good information. Filling the blanks with the Mean, Median, or Most Frequent value is the safest compromise.
