<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🎯 Supervised Learning

<div align="center">

![Supervised](https://img.shields.io/badge/Level-Beginner--Intermediate-yellow)
![Duration](https://img.shields.io/badge/Duration-2--3%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-ML%20Fundamentals-lightgrey)

</div>

---

## 📋 Overview

**What is Supervised Learning?**

Supervised learning is the most common type of ML where we train models on **labeled data** - data where we know the correct answers. The model learns to map inputs to outputs by finding patterns in examples.

### Two Main Types

| Type | Target Variable | Example | Algorithms |
|------|-----------------|---------|------------|
| **Regression** | Continuous | Predicting house prices | Linear Regression, Random Forest |
| **Classification** | Categorical | Spam detection | Logistic Regression, SVM, Decision Trees |

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

- ✅ Implement linear and polynomial regression
- ✅ Understand and apply logistic regression for classification
- ✅ Use decision trees and random forests
- ✅ Apply support vector machines (SVM)
- ✅ Choose the right algorithm for your problem
- ✅ Tune hyperparameters effectively

---

## � Visual Guide to Supervised Learning Algorithms

### Linear Regression: Line of Best Fit

Linear regression finds the line (or hyperplane) that best fits your data by minimizing the sum of squared errors.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              LINEAR REGRESSION                                          │
│                         "Finding the Line of Best Fit"                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘

    y (Target)
    │
    │                                              ╭── Predicted value (ŷᵢ)
    │                                      ●      ╯
    │                                    ╱│●    ╱     Actual value (yᵢ)
    │                               ●  ╱  │   ╱
    │                              │ ╱    │  ╱ ← Best fit line: ŷ = β₀ + β₁x
    │                        ●    │╱  ●   │ ╱
    │                       │    ╱│      ╱
    │                  ●   │   ╱ │  ●  ╱
    │                 │   │  ╱   │   ╱
    │            ●   │   │ ╱    ╱
    │           │   │   │╱  ● ╱
    │      ●   │   │   ╱│   ╱       ↑ Error (residual) = yᵢ - ŷᵢ
    │     │   │   │  ╱  │  ╱        │ Goal: Minimize Σ(yᵢ - ŷᵢ)²
    │    │   │   │ ╱   │╱
    │   │   │   │╱    ╱
    │  │   │   ╱│   ╱
    │ │   │  ╱  │  ╱
    │     │ ╱   │ ╱
    │    │╱    │╱
    └─────────────────────────────────────────────────────────────────────────────────► x (Feature)

    Mathematical Formula:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │  ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ                                     │
    │                                                                          │
    │  Where:  β₀ = intercept (where line crosses y-axis)                     │
    │          β₁...βₙ = coefficients (slope for each feature)                │
    │                                                                          │
    │  Loss Function (MSE): L = (1/n) × Σ(yᵢ - ŷᵢ)²                          │
    └─────────────────────────────────────────────────────────────────────────┘
```

### Multiple Linear Regression: Adding More Features

```
    Single Feature                          Multiple Features
    
    Price                                   Price
      │                                       │
      │         ●                             │     ┌─────────────────────┐
      │       ●  ╱                            │     │  ŷ = β₀ + β₁(size) │
      │     ●  ╱                              │     │     + β₂(bedrooms) │
      │    ● ╱                                │     │     + β₃(location) │
      │   ●╱                                  │     │     + ...          │
      │  ╱●                                   │     └─────────────────────┘
      │ ╱ ●                                   │
      │╱   ●                                  │     Hyperplane in n-dimensions
      └───────────► Size                      └───────────► Features (n)
    
    R² (Coefficient of Determination):
    ┌───────────────────────────────────────────────────────────────────┐
    │  R² = 1 - (SS_res / SS_tot)                                      │
    │                                                                   │
    │  R² = 1.0  → Perfect fit (explains 100% of variance)            │
    │  R² = 0.0  → Model explains nothing (same as mean baseline)     │
    │  R² < 0    → Model is worse than just predicting the mean       │
    └───────────────────────────────────────────────────────────────────┘
```

---

### Logistic Regression: The Sigmoid Curve

Logistic regression uses the sigmoid function to output probabilities between 0 and 1.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              LOGISTIC REGRESSION                                        │
│                         "Probability with Sigmoid Function"                             │
└────────────────────────────────────────────────────────────────────────────────────────┘

    P(y=1)                    SIGMOID FUNCTION: σ(z) = 1 / (1 + e⁻ᶻ)
    │
  1 ├──────────────────────────────────────────────●●●●●●●●●●●●●●
    │                                          ●●●
    │                                        ●●
    │                                      ●●
    │                                    ●●
    │                                  ●●
    │                                ●●
  0.5├ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─●● ─ ─ ─ ─ ─ ─ ─ ← Decision boundary (default)
    │                            ●●                  Predict 1 if P > 0.5
    │                          ●●                    Predict 0 if P ≤ 0.5
    │                        ●●
    │                      ●●
    │                    ●●
    │                  ●●
    │               ●●●
  0 ├●●●●●●●●●●●●●●●
    └───────────┬───────────┬───────────┬───────────┬───────────────► z (linear combination)
              -4          -2           0           2           4

    ┌─────────────────────────────────────────────────────────────────────────────┐
    │  z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ     (Linear combination)                │
    │                                                                              │
    │  P(y=1|x) = σ(z) = 1 / (1 + e⁻ᶻ)       (Probability of positive class)     │
    │                                                                              │
    │  Loss: Binary Cross-Entropy = -[y·log(ŷ) + (1-y)·log(1-ŷ)]                 │
    └─────────────────────────────────────────────────────────────────────────────┘

    Classification Example (Spam Detection):
    
    Input Features (x)              Linear            Sigmoid           Prediction
    ┌─────────────────────┐       Combination       Transform
    │ word_count: 150     │                                              
    │ has_links: 1        │───────► z = 2.3 ───────► P = 0.91 ─────────► SPAM ✓
    │ caps_ratio: 0.4     │
    │ suspicious_words: 5 │        (weighted         (probability        (P > 0.5)
    └─────────────────────┘         sum)              0 to 1)
```

---

### Decision Tree: Visual Structure

Decision trees make predictions by asking a series of yes/no questions.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              DECISION TREE STRUCTURE                                    │
│                         "If-Then Rules Learned from Data"                               │
└────────────────────────────────────────────────────────────────────────────────────────┘

                                    ┌─────────────────────┐
                                    │   Is Income > 50K?  │ ← Root Node
                                    │    (Best Split)     │   (Most informative feature)
                                    └──────────┬──────────┘
                                               │
                              ┌────────────────┴────────────────┐
                              │                                 │
                         Yes ↓                                 ↓ No
                    ┌─────────────────┐                ┌─────────────────┐
                    │  Age > 35?      │                │  Has Degree?    │ ← Internal Nodes
                    └────────┬────────┘                └────────┬────────┘   (More splits)
                             │                                  │
                    ┌────────┴────────┐                ┌────────┴────────┐
                    │                 │                │                 │
               Yes ↓                 ↓ No         Yes ↓                 ↓ No
          ┌──────────────┐    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
          │   APPROVED   │    │   Review     │  │   Review     │  │   DENIED     │ ← Leaf Nodes
          │   (85%)      │    │   (60%)      │  │   (55%)      │  │   (90%)      │   (Predictions)
          └──────────────┘    └──────────────┘  └──────────────┘  └──────────────┘

    How Splits Are Chosen:
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  GINI IMPURITY (most common):     Gini = 1 - Σ(pᵢ)²                                │
    │  ─────────────────────────────                                                      │
    │  • Measures how often a randomly chosen element would be incorrectly classified    │
    │  • Gini = 0 means perfectly pure (all same class)                                  │
    │  • Gini = 0.5 means maximum impurity for binary classification                     │
    │                                                                                      │
    │  INFORMATION GAIN:                 IG = Entropy(parent) - Weighted_Avg(children)   │
    │  ─────────────────────────────                                                      │
    │  • Entropy = -Σ pᵢ × log₂(pᵢ)                                                      │
    │  • Choose split that maximizes information gain                                     │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    Example: Predicting if someone will play tennis
    
              ┌────────────────────┐
              │   Outlook?         │
              └─────────┬──────────┘
                        │
         ┌──────────────┼──────────────┐
         │              │              │
      Sunny         Overcast        Rainy
         │              │              │
         ▼              ▼              ▼
    ┌─────────┐   ┌─────────┐   ┌─────────┐
    │Humidity?│   │  PLAY   │   │  Windy? │
    └────┬────┘   │   ✓     │   └────┬────┘
         │        └─────────┘        │
    ┌────┴────┐                 ┌────┴────┐
  High       Normal           Yes        No
    │          │               │          │
    ▼          ▼               ▼          ▼
┌───────┐  ┌───────┐      ┌───────┐  ┌───────┐
│DON'T  │  │ PLAY  │      │DON'T  │  │ PLAY  │
│PLAY ✗ │  │  ✓    │      │PLAY ✗ │  │  ✓    │
└───────┘  └───────┘      └───────┘  └───────┘
```

---

### Support Vector Machine (SVM): Maximum Margin

SVMs find the hyperplane that maximizes the margin between classes.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         SUPPORT VECTOR MACHINE (SVM)                                    │
│                         "Maximum Margin Classifier"                                     │
└────────────────────────────────────────────────────────────────────────────────────────┘

                                    LINEARLY SEPARABLE DATA
    
    Feature 2 (x₂)
         │
         │     ○ ○                                    
         │   ○   ○ ○              Margin              
         │  ○  ○   ○    ╱─────────────────╲          ○ = Class 0
         │ ○    ○     ╱                    ╲         ● = Class 1
         │   ○ ○ ○   ╱                      ╲
         │    ◎    ╱   Optimal Hyperplane    ╲      ◎ = Support Vectors
         │   ○    ╱   (Decision Boundary)     ╲       (Points closest to
         │      ╱═══════════════════════════════╲     the boundary)
         │    ╱                                   ╲
         │  ╱    ●                                 ╲
         │ ╱   ●   ◎                                ╲
         │╱  ●  ● ●  ●                               ╲
         │  ● ●   ●                                   
         │    ● ●  ●  ●
         │   ●    ●
         └─────────────────────────────────────────────────────► Feature 1 (x₁)

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │  MARGIN = Distance between hyperplane and nearest data points (support vectors)    │
    │                                                                                      │
    │  Goal: Maximize the margin while correctly classifying all points                   │
    │        Larger margin = Better generalization to new data                            │
    │                                                                                      │
    │  Decision Function: f(x) = sign(w·x + b)                                           │
    │                     • w·x + b > 0  →  Class 1 (●)                                  │
    │                     • w·x + b < 0  →  Class 0 (○)                                  │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    THE KERNEL TRICK: Handling Non-Linear Data
    ═══════════════════════════════════════════

    ORIGINAL SPACE (2D)                    TRANSFORMED SPACE (3D)
    (Not linearly separable)               (Now linearly separable!)

         │  ● ● ●                                    │     ○ ○ ○
         │ ●     ●                                   │   ○       ○
         │●  ○○○  ●                                  │  ────────────── ← Hyperplane
         │● ○   ○ ●     ─── Kernel ───►              │ ●  ●  ●  ●  ●
         │●  ○○○  ●         Transform                │   ●  ●  ●
         │ ●     ●                                   │     ●  ●
         │  ● ● ●                                   └─────────────────
         └───────────

    Common Kernels:
    ┌───────────────────────────────────────────────────────────────────────────────────┐
    │  LINEAR:       K(x, x') = x · x'                  For linearly separable data    │
    │  POLYNOMIAL:   K(x, x') = (x · x' + c)ᵈ           For polynomial boundaries      │
    │  RBF (Gaussian): K(x, x') = exp(-γ||x - x'||²)    For complex, non-linear data   │
    │  SIGMOID:      K(x, x') = tanh(αx·x' + c)         Similar to neural networks     │
    └───────────────────────────────────────────────────────────────────────────────────┘
```

---

### Algorithm Selection Flowchart

Use this flowchart to choose the right algorithm for your problem:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                    SUPERVISED LEARNING ALGORITHM SELECTION                              │
└────────────────────────────────────────────────────────────────────────────────────────┘

                                    START
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   What type is your target (y)?    │
                    └───────────────────┬─────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    │                                       │
                    ▼                                       ▼
            ┌───────────────┐                       ┌───────────────┐
            │  CONTINUOUS   │                       │  CATEGORICAL  │
            │  (Regression) │                       │(Classification)│
            └───────┬───────┘                       └───────┬───────┘
                    │                                       │
                    ▼                                       ▼
    ┌───────────────────────────────┐       ┌───────────────────────────────┐
    │  Is the relationship linear?  │       │  How many classes?            │
    └───────────────┬───────────────┘       └───────────────┬───────────────┘
                    │                                       │
            ┌───────┴───────┐                       ┌───────┴───────┐
            │               │                       │               │
           Yes             No                     2 Classes      3+ Classes
            │               │                       │               │
            ▼               ▼                       ▼               ▼
    ┌─────────────┐  ┌─────────────┐        ┌─────────────┐  ┌─────────────┐
    │   LINEAR    │  │  Need       │        │   BINARY    │  │ MULTICLASS  │
    │ REGRESSION  │  │  Flexibility│        │   PROBLEM   │  │   PROBLEM   │
    └─────────────┘  └──────┬──────┘        └──────┬──────┘  └──────┬──────┘
                            │                      │                │
                            ▼                      ▼                ▼
                    ┌───────────────┐       ┌─────────────────────────────┐
                    │ Is data size  │       │  Is interpretability        │
                    │ large (>10K)? │       │  important?                 │
                    └───────┬───────┘       └─────────────┬───────────────┘
                            │                             │
                    ┌───────┴───────┐             ┌───────┴───────┐
                    │               │             │               │
                   Yes             No            Yes             No
                    │               │             │               │
                    ▼               ▼             ▼               ▼
            ┌─────────────┐  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
            │   RANDOM    │  │  DECISION   │ │  LOGISTIC   │ │   RANDOM    │
            │   FOREST    │  │   TREE or   │ │ REGRESSION  │ │   FOREST    │
            │             │  │   FOREST    │ │     or      │ │     or      │
            └─────────────┘  └─────────────┘ │ DECISION    │ │   SVM       │
                                            │   TREE      │ │ (with RBF)  │
                                            └─────────────┘ └─────────────┘

    QUICK REFERENCE TABLE:
    ┌────────────────────┬──────────────────────────────────────────────────────────────┐
    │ ALGORITHM          │ BEST USE CASE                                                │
    ├────────────────────┼──────────────────────────────────────────────────────────────┤
    │ Linear Regression  │ Continuous target, linear relationships, interpretability   │
    │ Ridge/Lasso        │ Linear regression with regularization, feature selection    │
    │ Logistic Regression│ Binary classification, probability estimates, baseline      │
    │ Decision Tree      │ Non-linear data, interpretability, mixed feature types      │
    │ Random Forest      │ General purpose, robust, handles missing values             │
    │ Gradient Boosting  │ Best accuracy, competitions, sufficient data                │
    │ SVM                │ High-dimensional data, clear margin of separation           │
    │ KNN                │ Small datasets, simple baseline, anomaly detection          │
    │ Naive Bayes        │ Text classification, very fast, small datasets              │
    └────────────────────┴──────────────────────────────────────────────────────────────┘
```

---

### Regularization: Preventing Overfitting

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              REGULARIZATION TECHNIQUES                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘

    NO REGULARIZATION              L2 (RIDGE)                    L1 (LASSO)
    ─────────────────              ──────────                    ──────────
    
    y│     ╭─╮                     y│                            y│
     │    ╱   ╲                     │      ___                    │      ___
     │ ╭─╯     ╰─╮                  │    _╱   ╲_                  │    _╱   ╲_
     │╱  ●   ●   ╲                 │   ╱   ●   ╲                 │   ╱   ●   ╲
     │    ●   ●   │                │  ╱  ●   ●  ╲                │  ╱  ●   ●  ╲
     │  ●       ● │                │ ╱ ●       ● ╲               │ ╱ ●       ● ╲
     │●    ●  ●  ●│                │╱●    ●  ●  ●╲               │●    ●  ●  ●
     └─────────────►x              └─────────────────►x          └─────────────────►x
    
     Wiggly, overfits             Smoother curve                Smoother + some
                                   (shrinks coefficients)        coefficients = 0
    
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  Original Loss:   L = Σ(yᵢ - ŷᵢ)²                                                  │
    │                                                                                      │
    │  Ridge (L2):      L = Σ(yᵢ - ŷᵢ)² + λ × Σ(βⱼ)²      ← Shrinks coefficients        │
    │                                                                                      │
    │  Lasso (L1):      L = Σ(yᵢ - ŷᵢ)² + λ × Σ|βⱼ|       ← Can zero out coefficients   │
    │                                                         (Feature Selection!)        │
    │                                                                                      │
    │  Elastic Net:     L = Σ(yᵢ - ŷᵢ)² + λ₁×Σ|βⱼ| + λ₂×Σ(βⱼ)²    ← Best of both       │
    │                                                                                      │
    │  λ = Regularization strength (hyperparameter to tune)                              │
    │      • λ = 0: No regularization (may overfit)                                      │
    │      • λ → ∞: Coefficients → 0 (may underfit)                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## �📚 Topics Covered

### Part 1: Regression (1 week)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Linear Regression | Simple and multiple linear regression | [01_linear_regression.ipynb](./notebooks/01_linear_regression.ipynb) |
| Polynomial Regression | Non-linear relationships | [02_polynomial_regression.ipynb](./notebooks/02_polynomial_regression.ipynb) |
| Regularization | Ridge, Lasso, Elastic Net | [03_regularization.ipynb](./notebooks/03_regularization.ipynb) |
| Regression Metrics | MSE, MAE, R², RMSE | [04_regression_metrics.ipynb](./notebooks/04_regression_metrics.ipynb) |

#### Linear Regression Explained

```python
"""
LINEAR REGRESSION
=================
Goal: Find the best line (hyperplane) that minimizes the distance 
between predictions and actual values.

Mathematical Form:
    ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ

Where:
    ŷ = Predicted value
    β₀ = Intercept (bias)
    β₁...βₙ = Coefficients (weights)
    x₁...xₙ = Features

Loss Function (Mean Squared Error):
    MSE = (1/n) Σ(yᵢ - ŷᵢ)²
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Generate sample data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)  # y = 4 + 3x + noise

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
print(f"Intercept (β₀): {model.intercept_[0]:.4f}")
print(f"Coefficient (β₁): {model.coef_[0][0]:.4f}")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")

# Visualize
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Actual')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Predicted')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.title('Linear Regression')
plt.show()
```

### Part 2: Classification (1-2 weeks)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Logistic Regression | Binary and multiclass classification | [05_logistic_regression.ipynb](./notebooks/05_logistic_regression.ipynb) |
| Decision Trees | Tree-based classification | [06_decision_trees.ipynb](./notebooks/06_decision_trees.ipynb) |
| Random Forest | Ensemble of decision trees | [07_random_forest.ipynb](./notebooks/07_random_forest.ipynb) |
| Support Vector Machines | Maximum margin classifier | [08_svm.ipynb](./notebooks/08_svm.ipynb) |
| K-Nearest Neighbors | Instance-based learning | [09_knn.ipynb](./notebooks/09_knn.ipynb) |
| Naive Bayes | Probabilistic classifier | [10_naive_bayes.ipynb](./notebooks/10_naive_bayes.ipynb) |
| Classification Metrics | Accuracy, Precision, Recall, F1 | [11_classification_metrics.ipynb](./notebooks/11_classification_metrics.ipynb) |

#### Logistic Regression Explained

```python
"""
LOGISTIC REGRESSION
===================
Despite its name, used for CLASSIFICATION, not regression!

Key Insight: Uses the sigmoid function to squash outputs to [0, 1]
representing probability of belonging to a class.

Mathematical Form:
    P(y=1|x) = σ(z) = 1 / (1 + e^(-z))
    where z = β₀ + β₁x₁ + ... + βₙxₙ

Decision Rule:
    Predict class 1 if P(y=1|x) > 0.5
    Predict class 0 otherwise
"""

from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

# Generate synthetic classification data
X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                           n_redundant=5, n_classes=2, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Logistic Regression
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of class 1

# Evaluation
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
```

#### Decision Trees Explained

```python
"""
DECISION TREES
==============
A tree-like model that makes decisions based on feature values.

How it works:
1. Find the best feature and threshold to split data
2. Create a node with that split
3. Recursively repeat for child nodes
4. Stop when criteria are met (max depth, min samples, etc.)

Key Concepts:
- Gini Impurity: Measures how often a randomly chosen element would 
  be incorrectly classified
- Information Gain: Reduction in entropy after a split
"""

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Decision Tree
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)

# Evaluate
accuracy = tree.score(X_test, y_test)
print(f"Decision Tree Accuracy: {accuracy:.4f}")

# Visualize the tree
plt.figure(figsize=(20, 10))
plot_tree(tree, feature_names=iris.feature_names, class_names=iris.target_names,
          filled=True, rounded=True, fontsize=10)
plt.title('Decision Tree Visualization')
plt.show()

# Feature importance
importance = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': tree.feature_importances_
}).sort_values('importance', ascending=False)
print(f"\nFeature Importance:\n{importance}")
```

#### Random Forest Explained

```python
"""
RANDOM FOREST
=============
An ensemble of decision trees that reduces overfitting through:
1. Bagging: Each tree trained on random subset of data
2. Feature randomness: Each split considers random subset of features

Key Benefits:
- Reduces variance (less overfitting)
- Handles non-linear relationships
- Provides feature importance
- Works well with default parameters
"""

from sklearn.ensemble import RandomForestClassifier

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)

# Evaluate
accuracy = rf.score(X_test, y_test)
print(f"Random Forest Accuracy: {accuracy:.4f}")

# Feature importance
importance = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
plt.barh(importance['feature'], importance['importance'])
plt.xlabel('Importance')
plt.title('Random Forest Feature Importance')
plt.show()
```

---

## 📊 Algorithm Comparison

| Algorithm | Pros | Cons | Best For |
|-----------|------|------|----------|
| **Linear Regression** | Simple, interpretable, fast | Assumes linearity | Linear relationships |
| **Logistic Regression** | Probabilistic, interpretable | Linear decision boundary | Binary classification |
| **Decision Tree** | Interpretable, handles non-linear | Prone to overfitting | Quick prototyping |
| **Random Forest** | Robust, handles non-linear | Slower, less interpretable | General purpose |
| **SVM** | Works well in high dimensions | Memory intensive, slow | Text classification |
| **KNN** | No training, simple | Slow prediction, curse of dimensionality | Small datasets |
| **Naive Bayes** | Fast, works with small data | Assumes feature independence | Text, spam filtering |

---

## 📏 Evaluation Metrics

### Regression Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MSE** | $\frac{1}{n}\sum(y_i - \hat{y}_i)^2$ | Lower is better |
| **RMSE** | $\sqrt{MSE}$ | Same units as target |
| **MAE** | $\frac{1}{n}\sum|y_i - \hat{y}_i|$ | Less sensitive to outliers |
| **R²** | $1 - \frac{SS_{res}}{SS_{tot}}$ | 1 = perfect, 0 = baseline |

### Classification Metrics

| Metric | Formula | When to Use |
|--------|---------|-------------|
| **Accuracy** | $\frac{TP + TN}{Total}$ | Balanced classes |
| **Precision** | $\frac{TP}{TP + FP}$ | Minimize false positives |
| **Recall** | $\frac{TP}{TP + FN}$ | Minimize false negatives |
| **F1-Score** | $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$ | Imbalanced classes |
| **AUC-ROC** | Area under ROC curve | Ranking quality |

---

## ✅ Checklist

Before moving to the next module:

- [ ] Implement linear regression from scratch
- [ ] Understand regularization (Ridge, Lasso)
- [ ] Apply logistic regression for classification
- [ ] Train and visualize decision trees
- [ ] Use random forests and understand feature importance
- [ ] Evaluate models using appropriate metrics
- [ ] Handle imbalanced datasets

---

## ➡️ Next Steps

Proceed to:
- [03-unsupervised-learning](../03-unsupervised-learning/) - Clustering and Dimensionality Reduction
