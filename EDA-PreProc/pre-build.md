### 1. Structural Fixes & Formatting
These methods ensure the physical structure of your dataset is readable and Pandas is interpreting the data types correctly.

* **Method:** Drop Duplicate Rows
    * **Task Type:** Both (Classification & Regression)
    * **Description:** Removes accidentally duplicated entries that could artificially bias your model.
    ```python
    df = df.drop_duplicates()
    ```

* **Method:** Drop Useless Columns
    * **Task Type:** Both
    * **Description:** Removes columns that offer zero predictive value (e.g., User IDs, randomly generated names, or unique serial numbers).
    ```python
    df.drop(columns=['user_id', 'first_name'], inplace=True)
    ```

* **Method:** Fix Data Types (String to Float)
    * **Task Type:** Both (Crucial for Regression targets)
    * **Description:** Cleans numerical columns that Pandas accidentally misread as text because of symbols like `$` or `,`.
    ```python
    df['price'] = df['price'].astype(str).str.replace('$', '').str.replace(',', '').astype(float)
    ```

### 2. Handling Missing Data (Pre-Pipeline)
Since your Pipeline's `SimpleImputer` will guess the missing values for your *features*, you only use Pandas to delete things that are completely broken and cannot be learned from.

* **Method:** Drop Rows Missing the Target Variable
    * **Task Type:** Both
    * **Description:** If the answer key is missing, the model cannot learn from the row. You must drop it.
    ```python
    df.dropna(subset=['target_column_name'], inplace=True)
    ```

* **Method:** Drop Mostly Empty Columns
    * **Task Type:** Both
    * **Description:** If a column is 80% blank, imputing it will just create fake data. It is safer to delete the whole column. The `thresh` argument sets the minimum number of non-blank values required to keep the column.
    ```python
    # Keep columns that have at least 50% valid data
    threshold = len(df) * 0.5 
    df.dropna(thresh=threshold, axis=1, inplace=True)
    ```

### 3. Taming Outliers
These methods stop extreme, one-in-a-million data points from destroying your math.

* **Method:** Outlier Filtering (Dropping)
    * **Task Type:** Heavily used in Regression (Sometimes in Classification features)
    * **Description:** Completely deletes rows that fall outside a realistic or acceptable mathematical range.
    ```python
    # Example: Only keep cars priced strictly under $100,000
    df = df[df['price'] < 100000]
    ```

* **Method:** Outlier Clipping (Winsorizing)
    * **Task Type:** Heavily used in Regression
    * **Description:** Instead of deleting the extreme row, it forces the extreme value down to a maximum limit (or up to a minimum limit) so you don't lose the rest of the row's valuable data.
    ```python
    # Example: Any price over 100k is forced to become exactly 100k
    df['price'] = df['price'].clip(upper=100000)
    ```

### 4. Feature Engineering
This is the creative phase where you build smarter columns out of messy ones to make the model's job easier.

* **Method:** Math Combinations (Ratios & Percentages)
    * **Task Type:** Both
    * **Description:** Combines two numerical columns into a ratio, which often reveals stronger patterns than the raw numbers.
    ```python
    df['bedroom_ratio'] = df['total_bedrooms'] / df['total_rooms']
    ```

* **Method:** Date Parsing
    * **Task Type:** Both
    * **Description:** ML algorithms cannot read string dates (e.g., "2023-10-05"). You must force Pandas to read the date, extract the numbers into new columns, and delete the original text column.
    ```python
    df['date'] = pd.to_datetime(df['date']) # Convert string to Pandas Datetime
    df['year'] = df['date'].dt.year         # Extract Year
    df['month'] = df['date'].dt.month       # Extract Month
    df.drop(columns=['date'], inplace=True) # Drop original text column
    ```

* **Method:** Text Extraction (Binary Flagging)
    * **Task Type:** Both
    * **Description:** Searches messy text columns for a specific, important keyword and creates a clean 1 (True) or 0 (False) column based on whether the word was found.
    ```python
    # Creates a 1 if "V8" is in the string, otherwise 0
    df['is_v8'] = df['engine'].str.contains('V8', case=False, na=False).astype(int)
    ```
