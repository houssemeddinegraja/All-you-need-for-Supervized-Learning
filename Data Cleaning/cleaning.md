# Data Cleaning in Python — Cheat Sheet
Cleaning Data in Python (All 4 Chapters)

---

## Imports

```python
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
import missingno as msno
from thefuzz import fuzz, process
import recordlinkage
```

---

## Chapter 1 — Common Data Problems

### Exploring the DataFrame

```python
df.head(n)               # First n rows
df.tail(n)               # Last n rows
df.dtypes                # Data types of all columns
df.info()                # Summary: dtypes, non-null counts, memory
df.describe()            # Statistical summary (numeric columns)
df.shape                 # (rows, columns)
```

---

### Data Type Conversion

```python
# Convert column to a specific type
df['col'] = df['col'].astype('int')
df['col'] = df['col'].astype('float')
df['col'] = df['col'].astype('str')
df['col'] = df['col'].astype('bool')
df['col'] = df['col'].astype('category')

# Strip a character then convert (e.g. "23153$" → 23153)
df['Revenue'] = df['Revenue'].str.strip('$')
df['Revenue'] = df['Revenue'].astype('int')

# Verify conversion with assert
assert df['Revenue'].dtype == 'int'
```

---

### Data Range Constraints

```python
# Find out-of-range values
df[df['col'] > max_val]

# Drop out-of-range rows — method 1: filtering
df = df[df['col'] <= max_val]

# Drop out-of-range rows — method 2: .drop()
df.drop(df[df['col'] > max_val].index, inplace=True)

# Cap values at a limit instead of dropping
df.loc[df['col'] > max_val, 'col'] = max_val

# Assert range is correct
assert df['col'].max() <= max_val
assert df['col'].min() >= min_val
```

#### Date Range Constraints

```python
import datetime as dt

# Convert string column to datetime
df['date_col'] = pd.to_datetime(df['date_col']).dt.date

today = dt.date.today()

# Find future dates
df[df['date_col'] > today]

# Drop future dates
df = df[df['date_col'] < today]
df.drop(df[df['date_col'] > today].index, inplace=True)

# Cap future dates at today
df.loc[df['date_col'] > today, 'date_col'] = today

# Assert
assert df['date_col'].max() <= today
```

---

### Duplicate Values

```python
# Detect duplicates (all columns)
duplicates = df.duplicated()

# Detect duplicates on specific columns
duplicates = df.duplicated(subset=['col1', 'col2'], keep=False)
# keep='first' → mark all but first as duplicate
# keep='last'  → mark all but last as duplicate
# keep=False   → mark all duplicates

# View duplicate rows
df[duplicates]

# Sort to compare duplicate rows side by side
df[duplicates].sort_values(by='col1')

# Drop exact duplicates
df.drop_duplicates(inplace=True)

# Drop duplicates on specific columns
df.drop_duplicates(subset=['col1', 'col2'], keep='first', inplace=True)

# Aggregate duplicates (keep max height, mean weight)
summaries = {'height': 'max', 'weight': 'mean'}
df = df.groupby(by=['col1', 'col2']).agg(summaries).reset_index()
```

---

## Chapter 2 — Text & Categorical Data Problems

### Membership Constraints (Invalid Categories)

```python
# Find values not in the allowed category list
inconsistent_cats = set(df['col']).difference(categories['col'])

# Get rows with inconsistent values
inconsistent_rows = df['col'].isin(inconsistent_cats)
df[inconsistent_rows]

# Drop inconsistent rows, keep consistent ones
consistent_data = df[~inconsistent_rows]
```

---

### Categorical Value Consistency

```python
# Check value counts
df['col'].value_counts()
df.groupby('col').count()

# Fix capitalization inconsistency
df['col'] = df['col'].str.upper()
df['col'] = df['col'].str.lower()

# Remove leading/trailing whitespace
df['col'] = df['col'].str.strip()
```

---

### Collapsing Categories

```python
# Create categories from continuous data using quantiles (equal-sized groups)
group_names = ['0-200K', '200K-500K', '500K+']
df['income_group'] = pd.qcut(df['income'], q=3, labels=group_names)

# Create categories from continuous data using custom ranges
ranges = [0, 200000, 500000, np.inf]
group_names = ['0-200K', '200K-500K', '500K+']
df['income_group'] = pd.cut(df['income'], bins=ranges, labels=group_names)

# Map/collapse existing categories to fewer ones
mapping = {
    'Microsoft': 'DesktopOS', 'MacOS': 'DesktopOS', 'Linux': 'DesktopOS',
    'IOS': 'MobileOS', 'Android': 'MobileOS'
}
df['col'] = df['col'].replace(mapping)

# Check unique values after mapping
df['col'].unique()
```

---

### Cleaning Text Data

```python
# Replace a specific character/substring
df['col'] = df['col'].str.replace('+', '00')
df['col'] = df['col'].str.replace('-', '')

# Get string length of each value
df['col'].str.len()

# Set short strings to NaN
digits = df['col'].str.len()
df.loc[digits < 10, 'col'] = np.nan

# Check if column contains a pattern
df['col'].str.contains(r'\+|-')

# Use regex to remove all non-digit characters
df['col'] = df['col'].str.replace(r'\D+', '')

# Assert text data is clean
assert df['col'].str.len().min() >= 10
assert df['col'].str.contains(r'\+|-').any() == False
```

---

## Chapter 3 — Advanced Data Problems

### Uniformity (Unit Consistency)

```python
# Convert Fahrenheit to Celsius for values that are clearly in °F
temp_fah = df.loc[df['Temperature'] > 40, 'Temperature']
temp_cel = (temp_fah - 32) * (5/9)
df.loc[df['Temperature'] > 40, 'Temperature'] = temp_cel

assert df['Temperature'].max() < 40
```

#### Date Uniformity

```python
# Convert mixed date formats to datetime (coerce errors to NaT)
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Reformat datetime to a consistent string format
df['date'] = df['date'].dt.strftime('%d-%m-%Y')

# Common datetime format codes:
# %d = day, %m = month, %Y = 4-digit year
# %y = 2-digit year, %H = hour, %M = minute, %S = second
```

---

### Cross Field Validation

```python
# Sum across columns and compare to a total column
sum_classes = df[['col_A', 'col_B', 'col_C']].sum(axis=1)
is_equal = sum_classes == df['total_col']

# Find inconsistent rows
inconsistent = df[~is_equal]
consistent   = df[is_equal]

# Date-based cross field validation (age vs birthday)
df['Birthday'] = pd.to_datetime(df['Birthday'])
today = dt.date.today()
age_manual = today.year - df['Birthday'].dt.year
age_equ = age_manual == df['Age']
inconsistent_age = df[~age_equ]
consistent_age   = df[age_equ]
```

---

### Missing Data

```python
# Detect missing values
df.isna()
df.isna().sum()           # Count missing per column

# Visualize missingness pattern
msno.matrix(df)
plt.show()

# Sort by a column to reveal patterns in missingness
msno.matrix(df.sort_values(by='col'))
plt.show()

# Separate missing and complete rows
missing  = df[df['col'].isna()]
complete = df[~df['col'].isna()]

# Drop rows with missing values in specific columns
df_dropped = df.dropna(subset=['col'])

# Impute missing values with mean / median / mode
col_mean   = df['col'].mean()
col_median = df['col'].median()
col_mode   = df['col'].mode()[0]

df_imputed = df.fillna({'col': col_mean})

# Impute in-place
df['col'].fillna(col_mean, inplace=True)
```

---

## Chapter 4 — Record Linkage

### String Similarity (thefuzz)

```python
from thefuzz import fuzz, process

# Compare two strings (returns score 0–100)
fuzz.WRatio('Reeding', 'Reading')        # → 86

# Partial string matching
fuzz.WRatio('Houston Rockets', 'Rockets')  # → 90

# Find best matches from a list/Series
string = 'Houston Rockets vs Los Angeles Lakers'
choices = pd.Series(['Rockets vs Lakers', 'Lakers vs Rockets', 'Heat vs Bulls'])
process.extract(string, choices, limit=2)
# → [('Rockets vs Lakers', 86, 0), ('Lakers vs Rockets', 86, 1)]
```

#### Fix Typos in Categorical Column Using String Similarity

```python
# For each correct category, find and replace close matches in the data
for category in categories['col']:
    matches = process.extract(category, df['col'], limit=df.shape[0])
    for match, score, _ in matches:
        if score >= 80:
            df.loc[df['col'] == match, 'col'] = category
```

---

### Record Linkage (recordlinkage)

```python
import recordlinkage

# Step 1 — Generate candidate pairs (blocked on a column to reduce comparisons)
indexer = recordlinkage.Index()
indexer.block('state')
pairs = indexer.index(df_A, df_B)

# Step 2 — Compare pairs across columns
compare = recordlinkage.Compare()

# Exact match
compare.exact('date_of_birth', 'date_of_birth', label='date_of_birth')
compare.exact('state', 'state', label='state')

# Fuzzy string match (threshold = similarity cutoff)
compare.string('surname',   'surname',   threshold=0.85, label='surname')
compare.string('address_1', 'address_1', threshold=0.85, label='address_1')

# Step 3 — Compute matches
potential_matches = compare.compute(pairs, df_A, df_B)

# Step 4 — Filter to probable matches (≥ N matching fields)
matches = potential_matches[potential_matches.sum(axis=1) >= 3]

# Step 5 — Get duplicate indices from df_B
duplicate_rows = matches.index.get_level_values(1)

# Step 6 — Remove duplicates and link DataFrames
df_B_new    = df_B[~df_B.index.isin(duplicate_rows)]
full_census = pd.concat([df_A, df_B_new])
```
