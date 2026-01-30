<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 📊 Data Manipulation with NumPy & Pandas

> **Author:** Kelavath Balaji Naik

<div align="center">

![Data](https://img.shields.io/badge/Level-Beginner-brightgreen)
![Duration](https://img.shields.io/badge/Duration-1%20Week-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Python%20Basics-lightgrey)

</div>

---

## 📋 Overview

**Why Data Manipulation Skills Matter?**

In the real world, data is **messy, incomplete, and unstructured**. Before any ML model can learn, data must be cleaned, transformed, and prepared. NumPy and Pandas are the **backbone** of data manipulation in Python:

- **NumPy**: High-performance numerical computing with arrays
- **Pandas**: Data analysis and manipulation with DataFrames

> "Data scientists spend 80% of their time cleaning and preparing data. Mastering these tools makes you dramatically more efficient."

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

- ✅ Create and manipulate NumPy arrays efficiently
- ✅ Perform vectorized operations (avoiding slow loops)
- ✅ Load, clean, and transform data with Pandas
- ✅ Handle missing values and duplicates
- ✅ Merge, join, and reshape DataFrames
- ✅ Apply group-by operations and aggregations
- ✅ Work with time series data

---

## 📚 Topics Covered

### Part 1: NumPy Fundamentals (3-4 days)

NumPy provides the foundation for all numerical computing in Python.

| Topic | Description | Notebook |
|-------|-------------|----------|
| Array Creation | Creating arrays from lists, ranges, random | [01_array_creation.ipynb](./notebooks/01_array_creation.ipynb) |
| Array Operations | Arithmetic, broadcasting, vectorization | [02_array_operations.ipynb](./notebooks/02_array_operations.ipynb) |
| Indexing & Slicing | Accessing and modifying elements | [03_indexing_slicing.ipynb](./notebooks/03_indexing_slicing.ipynb) |
| Array Manipulation | Reshape, concatenate, split | [04_array_manipulation.ipynb](./notebooks/04_array_manipulation.ipynb) |
| Linear Algebra | Matrix operations, solving equations | [05_linear_algebra.ipynb](./notebooks/05_linear_algebra.ipynb) |
| Random & Statistics | Random numbers, statistical functions | [06_random_statistics.ipynb](./notebooks/06_random_statistics.ipynb) |

#### NumPy Key Concepts

```python
import numpy as np

# Creating arrays
arr = np.array([1, 2, 3, 4, 5])
zeros = np.zeros((3, 4))           # 3x4 matrix of zeros
ones = np.ones((2, 3))             # 2x3 matrix of ones
random = np.random.randn(100, 10)  # 100 samples, 10 features (standard normal)

# Vectorized operations (100x faster than loops!)
# BAD: Using loops
result_slow = []
for i in range(len(arr)):
    result_slow.append(arr[i] ** 2)

# GOOD: Vectorized
result_fast = arr ** 2  # Entire operation in one line

# Broadcasting (operating on arrays of different shapes)
matrix = np.random.randn(1000, 784)  # Batch of images
mean = matrix.mean(axis=0)           # Mean per feature (784,)
centered = matrix - mean             # Broadcasts mean to each row

# Advanced indexing
data = np.random.randn(100, 10)
mask = data[:, 0] > 0                # Boolean mask: first column > 0
filtered = data[mask]                # Keep only rows where condition is True

# Useful statistical operations
print(f"Mean: {data.mean():.4f}")
print(f"Std: {data.std():.4f}")
print(f"Max: {data.max():.4f}")
print(f"Argmax: {data.argmax()}")    # Index of maximum value
```

### Part 2: Pandas Fundamentals (3-4 days)

Pandas is built on NumPy and provides high-level data structures for analysis.

| Topic | Description | Notebook |
|-------|-------------|----------|
| DataFrame Basics | Creating, inspecting DataFrames | [07_dataframe_basics.ipynb](./notebooks/07_dataframe_basics.ipynb) |
| Data Selection | loc, iloc, boolean indexing | [08_data_selection.ipynb](./notebooks/08_data_selection.ipynb) |
| Data Cleaning | Missing values, duplicates, dtypes | [09_data_cleaning.ipynb](./notebooks/09_data_cleaning.ipynb) |
| Data Transformation | Apply, map, string operations | [10_data_transformation.ipynb](./notebooks/10_data_transformation.ipynb) |
| Grouping & Aggregation | GroupBy operations | [11_groupby.ipynb](./notebooks/11_groupby.ipynb) |
| Merging & Joining | Combining DataFrames | [12_merging_joining.ipynb](./notebooks/12_merging_joining.ipynb) |
| Time Series | Working with dates and times | [13_time_series.ipynb](./notebooks/13_time_series.ipynb) |

#### Pandas Key Concepts

```python
import pandas as pd
import numpy as np

# Creating DataFrames
df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie', 'Diana'],
    'age': [25, 30, 35, 28],
    'salary': [50000, 60000, 75000, 55000],
    'department': ['Engineering', 'Marketing', 'Engineering', 'Sales']
})

# Reading data from files
# df = pd.read_csv('data.csv')
# df = pd.read_excel('data.xlsx')
# df = pd.read_json('data.json')

# Basic inspection
print(df.head())           # First 5 rows
print(df.info())           # Data types and memory
print(df.describe())       # Statistical summary
print(df.shape)            # (rows, columns)

# Selection
df['name']                 # Select column (Series)
df[['name', 'salary']]     # Select multiple columns (DataFrame)
df.loc[0]                  # Select row by label
df.iloc[0:3]               # Select rows by position
df.loc[df['age'] > 28]     # Boolean selection

# Data Cleaning
df['salary'].fillna(df['salary'].mean(), inplace=True)  # Fill missing with mean
df.dropna()                                              # Drop rows with missing
df.drop_duplicates()                                     # Remove duplicates

# Transformations
df['salary_in_thousands'] = df['salary'] / 1000
df['name_upper'] = df['name'].str.upper()
df['age_group'] = df['age'].apply(lambda x: 'Young' if x < 30 else 'Senior')

# GroupBy operations
dept_stats = df.groupby('department').agg({
    'salary': ['mean', 'max', 'min'],
    'age': 'mean'
})
print(dept_stats)

# Merging DataFrames
departments = pd.DataFrame({
    'department': ['Engineering', 'Marketing', 'Sales'],
    'budget': [1000000, 500000, 750000]
})
merged = pd.merge(df, departments, on='department', how='left')
```

---

## 🛠️ Practical Data Pipeline

Here's a complete example of a data preprocessing pipeline:

```python
import pandas as pd
import numpy as np

def preprocess_ml_dataset(filepath):
    """
    Complete data preprocessing pipeline for ML.
    
    Steps:
    1. Load data
    2. Handle missing values
    3. Encode categorical variables
    4. Scale numerical features
    5. Split into features and target
    """
    
    # 1. Load data
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # 2. Handle missing values
    # For numerical: fill with median (robust to outliers)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # For categorical: fill with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    
    # 3. Encode categorical variables
    # One-hot encoding for low cardinality
    for col in categorical_cols:
        if df[col].nunique() < 10:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
            df.drop(col, axis=1, inplace=True)
    
    # 4. Scale numerical features (StandardScaler approach)
    for col in numerical_cols:
        if col != 'target':  # Don't scale target variable
            mean = df[col].mean()
            std = df[col].std()
            df[col] = (df[col] - mean) / std
    
    # 5. Split features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    return X, y

# Usage
# X, y = preprocess_ml_dataset('training_data.csv')
```

---

## 🎯 Common Operations Cheatsheet

### NumPy Quick Reference

| Operation | Code |
|-----------|------|
| Create array | `np.array([1, 2, 3])` |
| Zeros/Ones | `np.zeros((3, 4))`, `np.ones((2, 2))` |
| Range | `np.arange(0, 10, 2)` |
| Linspace | `np.linspace(0, 1, 100)` |
| Random | `np.random.randn(100, 10)` |
| Reshape | `arr.reshape(2, 3)` |
| Transpose | `arr.T` |
| Dot product | `np.dot(a, b)` or `a @ b` |
| Sum | `arr.sum(axis=0)` |
| Mean | `arr.mean()` |
| Argmax | `arr.argmax()` |
| Where | `np.where(arr > 0, arr, 0)` |

### Pandas Quick Reference

| Operation | Code |
|-----------|------|
| Read CSV | `pd.read_csv('file.csv')` |
| Select column | `df['column']` |
| Select rows | `df.loc[0:5]`, `df.iloc[0:5]` |
| Filter | `df[df['col'] > 10]` |
| Missing values | `df.isna().sum()` |
| Fill missing | `df.fillna(0)` |
| Drop missing | `df.dropna()` |
| Group by | `df.groupby('col').mean()` |
| Merge | `pd.merge(df1, df2, on='key')` |
| Pivot | `df.pivot_table(values, index, columns)` |
| Apply function | `df['col'].apply(func)` |
| Value counts | `df['col'].value_counts()` |

---

## 📖 Resources

### Official Documentation
- [NumPy Documentation](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)

### Tutorials
- [NumPy Tutorial - W3Schools](https://www.w3schools.com/python/numpy/)
- [Pandas Tutorial - W3Schools](https://www.w3schools.com/python/pandas/)
- [10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html)

### Books
- "Python for Data Analysis" by Wes McKinney (creator of Pandas)

---

## ✅ Checklist

Before moving to the next module, ensure you can:

- [ ] Create NumPy arrays and perform vectorized operations
- [ ] Use broadcasting to operate on arrays of different shapes
- [ ] Load data into Pandas DataFrames from various formats
- [ ] Clean data: handle missing values, remove duplicates
- [ ] Transform data: apply functions, encode categories
- [ ] Aggregate data using groupby operations
- [ ] Merge multiple DataFrames

---

## ➡️ Next Steps

Once you've completed this module, proceed to:
- [04-data-visualization](../04-data-visualization/) - Visualizing data with Matplotlib, Seaborn, and Plotly
