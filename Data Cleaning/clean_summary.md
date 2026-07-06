## Quick Reference — Methods Summary
 
| Task | Method |
|---|---|
| Check data types | `df.dtypes` / `df.info()` |
| Convert type | `df['col'].astype('type')` |
| Strip characters | `df['col'].str.strip('$')` |
| String to upper/lower | `df['col'].str.upper()` / `.str.lower()` |
| Replace in string | `df['col'].str.replace('old', 'new')` |
| String length | `df['col'].str.len()` |
| String contains pattern | `df['col'].str.contains(r'pattern')` |
| Regex replace | `df['col'].str.replace(r'\D+', '')` |
| Count unique values | `df['col'].value_counts()` |
| Unique values | `df['col'].unique()` |
| Find duplicates | `df.duplicated(subset=[...], keep=False)` |
| Drop duplicates | `df.drop_duplicates(inplace=True)` |
| Aggregate duplicates | `df.groupby([...]).agg({...}).reset_index()` |
| Filter rows | `df[df['col'] > value]` |
| Set values conditionally | `df.loc[condition, 'col'] = value` |
| Drop rows | `df.drop(df[condition].index, inplace=True)` |
| Convert to datetime | `pd.to_datetime(df['col'], errors='coerce')` |
| Format datetime | `df['col'].dt.strftime('%d-%m-%Y')` |
| Today's date | `dt.date.today()` |
| Find missing values | `df.isna()` / `df.isna().sum()` |
| Drop missing rows | `df.dropna(subset=['col'])` |
| Fill missing values | `df.fillna({'col': value})` |
| Assert condition | `assert condition` |
| Cut into bins | `pd.cut(df['col'], bins=[...], labels=[...])` |
| Cut into quantiles | `pd.qcut(df['col'], q=N, labels=[...])` |
| Replace with mapping | `df['col'].replace({...})` |
| Set difference | `set(df['col']).difference(categories['col'])` |
| Check membership | `df['col'].isin(set_of_values)` |
| Cross-field sum | `df[['c1','c2','c3']].sum(axis=1)` |
| Visualize missingness | `msno.matrix(df)` |
| Fuzzy string match | `fuzz.WRatio('str1', 'str2')` |
| Fuzzy match from list | `process.extract(string, choices, limit=N)` |
