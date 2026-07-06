# Data Manipulation with pandas
---
# Creating and Visualizing Dataframes
---
### What we need in this
```python
import matplotlib.pyplot as plt
```
---
## Histograms:
```python
df["col_name"].hist()
df["col_name"].hist(bins=5)
```
## Bar plots:
```python
grouped_df = df.groupby("col1")["col2"]
grouped_df.plot(kind="bar")
grouped_df.plot(kind="bar", title="Plot Title")
```
## Line plots:
```python
df.plot(x="x_col",y="y_col",kind="line")
df.plot(x="x_col", y="y_col", kind="line", rot=45)
```
## Scatter plots:
```python
df.plot(x="x_col",y="y_col",kind="scatter")
df.plot(x="x_col", y="y_col", kind="line", rot=45)
```
## Layering plots:
```python
df[df["cond_col"] """condition1"""]["plot_col"].hist(alpha=0.7)
df[df["cond_col"] """condition2"""]["plot_col"].hist(alpha=0.7)
```
## Legends:
```python
plt.legend(["plot1","plot2"])
```
--- 
## Detecting missing values:
```python
df.isna()
"""
  returns something like:
    name  breed  color  height_cm  weight_kg  date_of_birth
0  False  False  False      False       True          False
1  False  False  False      False      False          False
2  False  False  False      False      False          False
3  False  False  False      False       True          False
"""
```
## Detecting any missing values:
```python
df.isna().any()
"""
  returns something like:
  name             False
  breed            False
  color            False
  height_cm        False
  weight_kg         True
  date_of_birth    False
  dtype: bool
"""
```
## Counting missing values:
```python
df.isna().sum()
```
## Plotting missing values:
```python
import matplotlib.pyplot as plt
df.isna().sum().plot(kind="bar")
plt.show()
```
## Removing missing values:
```python
import matplotlib.pyplot as plt
df.isna().sum().plot(kind="bar")
plt.show()
```python
df.dropna()
```
## Replacing missing values:
```python
df.fillna(0)
```
