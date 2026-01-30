<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🏠 House Price Prediction

<div align="center">

![Project](https://img.shields.io/badge/Difficulty-Beginner-brightgreen)
![Duration](https://img.shields.io/badge/Duration-2--3%20Days-blue)
![Skills](https://img.shields.io/badge/Skills-Linear%20Regression-orange)

</div>

---

## 📋 Problem Statement

Build a machine learning model to **predict house prices** based on various features like size, location, number of bedrooms, etc. This classic regression problem will teach you the fundamentals of supervised learning.

---

## 🎯 Learning Objectives

By completing this project, you will:

- ✅ Perform exploratory data analysis (EDA)
- ✅ Handle missing values and outliers
- ✅ Engineer meaningful features
- ✅ Train and evaluate regression models
- ✅ Compare multiple algorithms
- ✅ Interpret model coefficients

---

## 📊 Dataset

**California Housing Dataset** (built into scikit-learn)

Features:
- `MedInc`: Median income in block group
- `HouseAge`: Median house age in block group
- `AveRooms`: Average number of rooms per household
- `AveBedrms`: Average number of bedrooms per household
- `Population`: Block group population
- `AveOccup`: Average number of household members
- `Latitude`: Block group latitude
- `Longitude`: Block group longitude

Target: `MedHouseVal` - Median house value (in $100,000s)

---

## 🔧 Setup

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## 📝 Tasks

### Task 1: Data Loading & Exploration (30 min)

1. Load the California Housing dataset
2. Examine the shape, data types, and statistics
3. Check for missing values
4. Visualize the target distribution

```python
# Starter code
from sklearn.datasets import fetch_california_housing
import pandas as pd

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target

# Your code here: Explore the data
```

### Task 2: Exploratory Data Analysis (1 hour)

1. Create correlation heatmap
2. Visualize feature distributions
3. Create scatter plots of features vs target
4. Identify potential outliers
5. Analyze geographical patterns (lat/long)

### Task 3: Data Preprocessing (1 hour)

1. Handle outliers (if any)
2. Feature scaling (StandardScaler)
3. Train-test split (80/20)
4. Create any useful derived features

### Task 4: Model Training (1-2 hours)

Train and compare these models:

1. **Linear Regression** (baseline)
2. **Ridge Regression** (L2 regularization)
3. **Lasso Regression** (L1 regularization)
4. **Random Forest Regressor**
5. **Gradient Boosting Regressor**

### Task 5: Model Evaluation (1 hour)

1. Calculate metrics: MSE, RMSE, MAE, R²
2. Create residual plots
3. Compare actual vs predicted values
4. Perform cross-validation
5. Analyze feature importance

### Task 6: Model Interpretation (30 min)

1. Interpret Linear Regression coefficients
2. Identify most important features
3. Discuss model limitations

---

## 💡 Hints

<details>
<summary>Hint 1: Handling Outliers</summary>

The `AveOccup` feature has some extreme values. Consider capping at a reasonable percentile:

```python
df['AveOccup'] = df['AveOccup'].clip(upper=df['AveOccup'].quantile(0.99))
```
</details>

<details>
<summary>Hint 2: Feature Engineering</summary>

Create new features that might be useful:
- Rooms per person: `AveRooms / AveOccup`
- Bedroom ratio: `AveBedrms / AveRooms`
</details>

<details>
<summary>Hint 3: Model Comparison</summary>

Use a function to evaluate multiple models:

```python
from sklearn.metrics import mean_squared_error, r2_score

def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }
```
</details>

---

## ✅ Expected Results

A good solution should achieve:
- **R² Score**: > 0.70
- **RMSE**: < 0.55 (in $100,000s)

---

## 📁 Deliverables

1. Jupyter notebook with complete analysis
2. Trained model saved as pickle file
3. Summary of findings and recommendations

---

## 🎓 Extension Challenges

1. Deploy the model as a web app with Streamlit
2. Implement polynomial features
3. Try XGBoost or LightGBM
4. Create an interactive prediction interface

---

## 📚 Resources

- [Scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [Feature Engineering Guide](https://www.kaggle.com/learn/feature-engineering)

---

## ➡️ Solution

See [notebooks/solution.ipynb](./notebooks/solution.ipynb) for the complete implementation.

**Remember**: Try to solve it yourself first! 🚀
