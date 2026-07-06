# Data manipulation with Pandas
---
# Slicing and Indexing
---
## Setting a column as an index
```python
indexed_df = df.set_index("col_name")
```
## Removing an index
```python
df.reset_index()
```
## Dropping
```python
df.reset_index(drop=True)
```
## Indexing makes subsetting easier
Instead of
```python
df[df["index_col"]. isin(["col1", "col2"])]
```
with *index_col* as the index, we use
```python
indexed_df.loc[["col1", "col2"]]
```
*Index values don't need to be unique*
## Multilevel indexes = Hierarchical indexes
```python
indexed_df2 = df.set_index(["col1","col2"])
```
## Subsetting the outer index
```python
indexed_df2. loc[["val_of_outer_col", "val_of_inner_col"]]
```
## Subsetting the inner index
```python
indexed_df2. loc[[("val1_of_outer_col","val1_of_inner_col"),("val2_of_outer_col","val2_of_inner_col")]]
```
## Sorting by index values
```python
indexed_df.sort_index()
```
## Controlling index sorting
```python
indexed_df.sort_index(level=["col1","col2"], ascending=[True,False])
```
## Slicing and subsetting
```python
df[start:end_excluded]
df[:end_excluded] #from the beginning
```
### Sort the index before slicing
```python
indexed_df2 = df.set_index(["col1","col2]).sort_values()
indexed_df2.loc["val1_of_outer_col" : "val2_of_outer_col] # <-- final value included
```
Doesn't work on inner index unless we use this:
```python
dogs_srt.loc[("val1_of_outer_col", "val1_of_inner_col"): ("val2_of_outer_col", "val2_of_inner_col")]
```
## Slicing columns
```python
sorted_indexed_df.loc["row1":"row2", "col1":"col2"]
```
### It's possible to combine all types of slicing

## Slicing by dates
```python
df.loc["2014-08-25": "2016-09-16"]
df.loc["2014": "2016"] #slicing by partial dates
```
## Subsetting by row/column number
```python
df.iloc[2:5, 1:4]
```
## Working with pivot tables
```python
pivoted_df = df.pivot_table("col1", index="col2", columns="extra_col")
pivoted_df.loc["col1_of_index_arg":"col2_of_index_arg"]
```
## .loc + Slicing
Pivot tables are just DataFrames with sorted indexes
```python
pivoted_df.loc["val1_of_index_arg_col":"val2_of_index_arg_col"]
```
## The axis argument
```python
pivoted_df.mean(axis="index") #default, calculates mean across thr rows (the index argument in the pivot table)
pivoted_df.mean(axis="columns") #calculates mean across the columns (the columns argument in the pivot table)
```
