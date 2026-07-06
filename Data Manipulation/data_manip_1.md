# Data manipulation with pandas
---
# Transforming Dataframes
---
## Information about the dataframe:
```python
df.head() #or df.head(n)
df.info()
df.describe()
df.shape
df.columns
df.index
```
---
## Sorting values:
```python
df.sort_values("col_name" """, ascending=False""" ) #ascending by default
df.sort_values(["col1", "col2"] """, ascending=[True,False]""")
```
## Subsetting columns:
```python
df["col_name"]
df[["col1","col2"]]
```
## Subsetting rows:
```python
df["col_name"] > 10 #returns something like:
"""
0     True
1    False
2    False
3    False
4     True
5    False
6     True
Name: height_cm, dtype: bool
"""
```
```python
#to get the actual rows:
df[df["col_name"] > 10]

#multiple conditions
cond1 = df["col1"] == "x"
cond2 = df["col2"] == "y"

df[cond1 & cond2]
```
### Subsetting with .isin():
```python
df[df["col_name"].isin(["""list"""])]
```
## New columns (created from existing columns):
```python
df["new_col"] = df["old_col"] / 10 #just an example
