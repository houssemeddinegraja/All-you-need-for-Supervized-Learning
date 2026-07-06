# Data Manipulation with Pandas
---
# Aggregating Dataframes - Summary Statistics, Counting, Grouping, Pivot tables:
---
## Summarizing numerical data
```python
df["col_name"].mean() # .median(), .mode(), .min(), .max(), .sum(), .quantile(), .var(), .std()
# for dates, only max and min
```
## Aggregation for custom summary statistics
We define a function that takes a column as an argument and returns a custom summary statistic
```python
def pct30 (column):
  return column.quantile(0.3)

df["col_name"].agg(pct30) # can use on more than one column
```
## Multiple aggregation
```python
df["col_name"].agg([func1,func2 """,..."""])
```
## Cumulative statistics
```python
df["col_name"].cumsum() # .cummin(), .cummax(), .cumprod()
```
## Dropping duplicates
```python
df.drop_duplicates(subset="col_name")
# or (subset = ["col1","col2"]) to drop duplicate pairs
```
## Counting
```python
df["col_name"].value_counts( """sort=True""" """normalize=True #to turn values into proportions""" )
```
## Grouped summary statistics
```python
df.groupby("col1")["col2"].mean() #or any other statistical function
# this one gives the mean [col2] for each [col1]
# grouping also by multiple columns
df.groupby(["col1","col2"])["col3"].mean()
```
### Multiple aggregate functions
```python
df.groupby("col1")["col2"].agg([min,max,sum])
```
We can also do multiple summaries with multiple groups.

## Pivot tables:

Equivalent to grouping that goes like:
```python
df.groupby("col1")["col2"].mean()
```
Pivot tables go like:
```python
df.pivot_table(values="col2", index="col1") #by default takes the mean
#to add a summary statistic
df.pivot_table(values="col2", index="col1", aggfunc="function") # or aggfunc = ["func1","func2"]
```
### Pivot on multiple variables
```python
df.pivot_table(values="col2", index="col1", columns="extra_col")
```
### Filling missing values *in* pivot tables
```python
df.pivot_table(values="col2", index="col1", columns="extra_col" fill_value=0)
```
### Margins argument
The last row and last column of the pivot table contain the mean of all the values in the column or row, not including the missing values that were filled in with Os.
```python
df.pivot_table(values="col2", index="col1", columns="extra_col", fill_value=0, margins=True)
```
