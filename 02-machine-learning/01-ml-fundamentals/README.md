<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🤖 Machine Learning Fundamentals

> **Author:** Kelavath Balaji Naik

<div align="center">

![ML](https://img.shields.io/badge/Level-Beginner--Intermediate-yellow)
![Duration](https://img.shields.io/badge/Duration-1--2%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Phase%201%20Complete-lightgrey)

</div>

---

## 📋 Overview

**What is Machine Learning?**

Machine Learning is a subset of Artificial Intelligence that enables computers to **learn from data** without being explicitly programmed. Instead of writing rules manually, we provide data and let algorithms discover patterns.

### The Three Pillars of ML

```
┌─────────────────────────────────────────────────────────────────────┐
│                    MACHINE LEARNING PARADIGMS                       │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   🎯 SUPERVISED LEARNING                                            │
│   ├── Learn from labeled examples                                   │
│   ├── Predict outcomes for new data                                 │
│   └── Examples: Classification, Regression                          │
│                                                                     │
│   🔍 UNSUPERVISED LEARNING                                          │
│   ├── Find patterns in unlabeled data                               │
│   ├── Discover hidden structure                                     │
│   └── Examples: Clustering, Dimensionality Reduction                │
│                                                                     │
│   🎮 REINFORCEMENT LEARNING                                         │
│   ├── Learn through trial and error                                 │
│   ├── Maximize cumulative reward                                    │
│   └── Examples: Game AI, Robotics, Trading                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 Learning Objectives

By the end of this module, you will understand:

- ✅ The difference between supervised, unsupervised, and reinforcement learning
- ✅ The machine learning workflow (data → model → prediction)
- ✅ Key concepts: features, labels, training, testing, validation
- ✅ Overfitting, underfitting, and the bias-variance tradeoff
- ✅ How to frame real-world problems as ML problems

---

## � The Complete ML Pipeline

Understanding the end-to-end machine learning workflow is crucial for building successful models:

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                           MACHINE LEARNING PIPELINE                                       │
└──────────────────────────────────────────────────────────────────────────────────────────┘

  ┌─────────┐     ┌──────────────┐     ┌───────────┐     ┌────────────┐     ┌────────────┐
  │  DATA   │────▶│ PREPROCESSING│────▶│ TRAINING  │────▶│ EVALUATION │────▶│ DEPLOYMENT │
  │COLLECTION│     │              │     │           │     │            │     │            │
  └─────────┘     └──────────────┘     └───────────┘     └────────────┘     └────────────┘
       │                 │                   │                 │                  │
       ▼                 ▼                   ▼                 ▼                  ▼
  ┌─────────────┐  ┌───────────────┐  ┌─────────────┐  ┌─────────────┐  ┌──────────────┐
  │ • Databases │  │ • Cleaning    │  │ • Algorithm │  │ • Accuracy  │  │ • API/Web    │
  │ • APIs      │  │ • Encoding    │  │   Selection │  │ • Precision │  │ • Batch      │
  │ • Surveys   │  │ • Scaling     │  │ • Fitting   │  │ • Recall    │  │ • Real-time  │
  │ • Sensors   │  │ • Feature Eng │  │ • Tuning    │  │ • F1-Score  │  │ • Monitoring │
  └─────────────┘  └───────────────┘  └─────────────┘  └─────────────┘  └──────────────┘

                                    ITERATIVE PROCESS
                          ◀──────────────────────────────────────▶
                          (Go back and improve based on results)
```

### Pipeline Stage Details

| Stage | Key Activities | Tools/Techniques |
|-------|---------------|------------------|
| **Data Collection** | Gather raw data from various sources | SQL, APIs, Web Scraping, Sensors |
| **Preprocessing** | Clean, transform, and prepare data | Pandas, NumPy, Scikit-learn |
| **Training** | Fit model to learn patterns | Train-test split, Cross-validation |
| **Evaluation** | Assess model performance | Metrics, Confusion Matrix, ROC |
| **Deployment** | Put model into production | Flask, FastAPI, Docker, Cloud |

---

## 📊 Train / Validation / Test Split

Proper data splitting is essential to prevent overfitting and get reliable performance estimates:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              YOUR COMPLETE DATASET                                      │
│                                   (100% of data)                                        │
└────────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
         ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
         │   TRAINING SET   │  │  VALIDATION SET  │  │    TEST SET      │
         │     (60-70%)     │  │     (15-20%)     │  │    (15-20%)      │
         │                  │  │                  │  │                  │
         │  ┌────────────┐  │  │  ┌────────────┐  │  │  ┌────────────┐  │
         │  │ Learn      │  │  │  │ Tune       │  │  │  │ Final      │  │
         │  │ Patterns   │  │  │  │ Hyper-     │  │  │  │ Evaluation │  │
         │  │            │  │  │  │ parameters │  │  │  │ (Once!)    │  │
         │  └────────────┘  │  │  └────────────┘  │  │  └────────────┘  │
         └──────────────────┘  └──────────────────┘  └──────────────────┘
                 │                      │                      │
                 ▼                      ▼                      ▼
           Model sees this         Model tuned           NEVER touched
           data during             using this            until final
           training                data                  evaluation

💡 KEY INSIGHT: The test set should NEVER influence any modeling decisions!
```

### When to Use Each Split

| Split | Purpose | When Model Sees It | Example Use |
|-------|---------|-------------------|-------------|
| **Training** | Learn patterns | Every epoch | Gradient descent updates |
| **Validation** | Tune hyperparameters | After each experiment | Choosing learning rate |
| **Test** | Final performance | Only once at the end | Reporting results |

> ⚠️ **Common Mistake**: Using test data to make decisions, then reporting "test accuracy" - this leads to overly optimistic results!

---

## ⚖️ Bias-Variance Tradeoff (Visual Guide)

The bias-variance tradeoff is one of the most fundamental concepts in machine learning:

```
    Total Error = Bias² + Variance + Irreducible Noise

    ERROR
      ▲
      │
  High│   ╲                          ╱
      │    ╲    TOTAL ERROR        ╱
      │     ╲    (U-shaped)       ╱
      │      ╲                  ╱
      │       ╲    ┌─────┐    ╱
      │        ╲   │SWEET│   ╱
      │         ╲  │SPOT │  ╱       ← VARIANCE
      │          ╲ │     │ ╱         (increases with
      │           ╲└─────┘╱           model complexity)
      │            ╲     ╱
      │             ╲   ╱
      │    BIAS² →   ╲ ╱
      │  (decreases   ╳
      │   with       ╱ ╲
   Low│  complexity)╱   ╲
      │            ╱     ╲
      └───────────┴───────┴───────────────────────▶
                  Low    Optimal    High
                        MODEL COMPLEXITY

         ◄─────────────────┼─────────────────►
          UNDERFITTING     │     OVERFITTING
          (High Bias)      │    (High Variance)
```

### Understanding Bias and Variance

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                           BIAS vs VARIANCE - DART ANALOGY                               │
└────────────────────────────────────────────────────────────────────────────────────────┘

        HIGH BIAS              LOW BIAS               HIGH BIAS             LOW BIAS
       LOW VARIANCE          LOW VARIANCE           HIGH VARIANCE        HIGH VARIANCE

       ┌─────────┐           ┌─────────┐           ┌─────────┐           ┌─────────┐
       │  ╭───╮  │           │  ╭───╮  │           │  ╭───╮  │           │  ╭───╮  │
       │ ╱     ╲ │           │ ╱ ●●● ╲ │           │ ╱     ╲ │           │ ╱● ● ●╲ │
       ││ ●●●●● ││           ││  ◎   ││           ││ ●  ●  ││           ││  ◎   ││
       │ ╲     ╱ │           │ ╲     ╱ │           │ ╲●   ● ╱ │           │ ╲●   ●╱ │
       │  ╰───╯  │           │  ╰───╯  │           │  ╰───╯  │           │  ╰───╯  │
       └─────────┘           └─────────┘           └─────────┘           └─────────┘
         Consistent            ★ IDEAL ★            Scattered            Scattered
         but wrong             On target!           and wrong            around target

   Model: Too simple       Model: Just right     Model: Inconsistent    Model: Too complex
   Result: Underfitting    Result: Good fit      Result: Unreliable     Result: Overfitting
```

### Practical Symptoms and Solutions

| Symptom | Diagnosis | Solution |
|---------|-----------|----------|
| High train error, High test error | **Underfitting** (High Bias) | More complex model, more features, less regularization |
| Low train error, High test error | **Overfitting** (High Variance) | Simpler model, more data, regularization, dropout |
| Low train error, Low test error | **Good Fit** | 🎉 You're doing great! |

---

## 📈 Overfitting vs Underfitting Visualization

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        FITTING DATA: THREE SCENARIOS                                    │
└────────────────────────────────────────────────────────────────────────────────────────┘

   UNDERFITTING                GOOD FIT                   OVERFITTING
   (Too Simple)              (Just Right)                (Too Complex)

       y│                        y│                           y│
        │    ●  ●                 │    ●  ●                    │    ●  ●
        │  ●      ●               │  ●      ●                  │  ●  ╲╱  ●
        │●──────────●             │ ╱  ╲                       │ ╱╲  ╱╲  ╱╲
        │  ●     ●                │╱●   ╲●                     │╱ ●╲╱ ●╲╱ ●╲
        │    ● ●                  │  ●  ●                      │   ╲╱   ╲╱
        └─────────────▶x          └─────────────▶x             └─────────────▶x

      Straight line            Smooth curve             Wiggly line through
      misses pattern           captures trend           every point

   Training Accuracy: 60%    Training Accuracy: 85%    Training Accuracy: 99%
   Test Accuracy:     58%    Test Accuracy:     83%    Test Accuracy:     60%

   ❌ Model too simple        ✅ Generalizes well       ❌ Memorized training data

```

### Learning Curves: Diagnosing Fit Problems

```
    UNDERFITTING                 GOOD FIT                   OVERFITTING

    Error │                      Error │                    Error │
          │════════════════            │                          │╲
          │                            │                          │ ╲
          │────────────────            │══════════════            │  ╲═══════ Training
          │                            │──────────────            │   ╲────── Validation
          │                            │                          │
          └─────────────▶              └─────────────▶            └─────────────▶
          Training Size                Training Size              Training Size

     Both curves high             Curves converge            Large gap between
     and plateau                  at low error               train and validation

     Solution: More               Solution: You're           Solution: More data,
     complex model               done! 🎉                    regularization
```

---

## 📉 Loss Functions Explained

Loss functions measure how wrong our model's predictions are:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                           COMMON LOSS FUNCTIONS                                         │
└────────────────────────────────────────────────────────────────────────────────────────┘

                    REGRESSION LOSSES                    CLASSIFICATION LOSSES
              ┌───────────────────────────┐        ┌───────────────────────────┐
              │                           │        │                           │
              │  MSE (Mean Squared Error) │        │  Cross-Entropy Loss       │
              │                           │        │                           │
              │  L = 1/n Σ(yᵢ - ŷᵢ)²     │        │  L = -Σ yᵢ log(ŷᵢ)       │
              │                           │        │                           │
              │    Loss                   │        │    Loss                   │
              │      │                    │        │      │ ╲                  │
              │      │    ╱               │        │      │  ╲                 │
              │      │   ╱                │        │      │   ╲                │
              │      │  ╱                 │        │      │    ╲               │
              │      │ ╱                  │        │      │     ───────        │
              │      │╱                   │        │      │                    │
              │      └────────▶           │        │      └────────────▶       │
              │         Error             │        │         Probability       │
              │                           │        │                           │
              │  • Penalizes large errors │        │  • Used for probability   │
              │  • Sensitive to outliers  │        │  • Outputs between 0-1    │
              └───────────────────────────┘        └───────────────────────────┘

              ┌───────────────────────────┐        ┌───────────────────────────┐
              │                           │        │                           │
              │  MAE (Mean Absolute Error)│        │  Hinge Loss (SVM)         │
              │                           │        │                           │
              │  L = 1/n Σ|yᵢ - ŷᵢ|      │        │  L = max(0, 1 - y·ŷ)     │
              │                           │        │                           │
              │    Loss                   │        │    Loss                   │
              │      │  ╱                 │        │      │╲                   │
              │      │ ╱                  │        │      │ ╲                  │
              │      │╱                   │        │      │  ╲                 │
              │      │╲                   │        │      │   ╲────────        │
              │      │ ╲                  │        │      │                    │
              │      └────────▶           │        │      └────────────▶       │
              │         Error             │        │         Margin            │
              │                           │        │                           │
              │  • Robust to outliers     │        │  • Maximum margin         │
              │  • Linear penalty         │        │  • Used in SVMs           │
              └───────────────────────────┘        └───────────────────────────┘
```

### Loss Function Selection Guide

| Problem Type | Recommended Loss | When to Use |
|--------------|-----------------|-------------|
| Regression | MSE | When outliers are important |
| Regression | MAE | When outliers should be ignored |
| Regression | Huber | Balanced approach |
| Binary Classification | Binary Cross-Entropy | Probability outputs |
| Multi-class Classification | Categorical Cross-Entropy | Multiple classes |
| Ranking/SVM | Hinge Loss | Maximum margin classification |

---

## 🎓 Practical Tips for Beginners

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              ML BEST PRACTICES                                          │
└────────────────────────────────────────────────────────────────────────────────────────┘

    ✅ DO                                    ❌ DON'T
    ──────────────────────────               ──────────────────────────────
    • Start with simple models               • Jump to deep learning first
    • Always have a baseline                 • Skip exploratory data analysis
    • Use cross-validation                   • Tune on test data
    • Scale/normalize features               • Forget to handle missing values
    • Check for data leakage                 • Ignore class imbalance
    • Version your data and models           • Use accuracy for imbalanced data
    • Document experiments                   • Train on all your data

    🔑 GOLDEN RULE: Always keep test data completely separate until final evaluation!
```

---

## �📚 Topics Covered

### 1. Core Concepts

| Topic | Description | Notebook |
|-------|-------------|----------|
| ML Fundamentals | What is ML, types, terminology | [01_ml_fundamentals.ipynb](./notebooks/01_ml_fundamentals.ipynb) |
| ML Workflow | End-to-end pipeline | [02_ml_workflow.ipynb](./notebooks/02_ml_workflow.ipynb) |
| Train-Test Split | Why and how to split data | [03_train_test_split.ipynb](./notebooks/03_train_test_split.ipynb) |
| Bias-Variance Tradeoff | Understanding model errors | [04_bias_variance.ipynb](./notebooks/04_bias_variance.ipynb) |

### Key Terminology

| Term | Definition | Example |
|------|------------|---------|
| **Feature** | Input variable used for prediction | House size, number of bedrooms |
| **Target/Label** | Output variable to predict | House price |
| **Training Set** | Data used to train the model | 80% of your dataset |
| **Test Set** | Data used to evaluate performance | 20% of your dataset |
| **Overfitting** | Model memorizes training data | High train accuracy, low test accuracy |
| **Underfitting** | Model is too simple | Low accuracy on both train and test |
| **Hyperparameter** | Settings you choose before training | Learning rate, tree depth |

---

## 🔄 The ML Workflow

```python
"""
Complete Machine Learning Pipeline
==================================
This is the standard workflow for any ML project.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ============================================
# STEP 1: DATA COLLECTION & UNDERSTANDING
# ============================================
# Load your dataset
df = pd.read_csv('your_data.csv')

# Explore the data
print(f"Shape: {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nStatistics:\n{df.describe()}")

# ============================================
# STEP 2: DATA PREPROCESSING
# ============================================
# Handle missing values
df.fillna(df.median(), inplace=True)

# Encode categorical variables
df = pd.get_dummies(df, columns=['category_column'], drop_first=True)

# Separate features and target
X = df.drop('target', axis=1)
y = df['target']

# ============================================
# STEP 3: TRAIN-TEST SPLIT
# ============================================
# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ============================================
# STEP 4: FEATURE SCALING
# ============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Fit on train only!
X_test_scaled = scaler.transform(X_test)         # Transform test

# ============================================
# STEP 5: MODEL TRAINING
# ============================================
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# ============================================
# STEP 6: PREDICTION & EVALUATION
# ============================================
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy:.4f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
```

---

## ⚖️ Bias-Variance Tradeoff

One of the most important concepts in ML:

```
                     MODEL COMPLEXITY
           Low ◄─────────────────────────► High
           
    Error  │
      ▲    │   ╲               Variance
      │    │    ╲             ↗
      │    │     ╲          ↗
      │    │      ╲       ↗   Total Error
      │    │       ╲    ↗
      │    │     ___╲↗___
      │    │   ↗         ╲
      │    │ ↗     Bias    ╲
      │    │↗               ╲
      └────┼─────────────────────────────►
           │     SWEET SPOT
           
    UNDERFITTING ──────── OPTIMAL ──────── OVERFITTING
    (High Bias)                          (High Variance)
```

### Practical Example

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# Generate synthetic data
np.random.seed(42)
X = np.sort(np.random.rand(50, 1) * 10, axis=0)
y = np.sin(X).ravel() + np.random.randn(50) * 0.3

# Try different model complexities
degrees = [1, 4, 15]  # Underfitting, Good, Overfitting
titles = ['Underfitting (degree=1)', 'Good Fit (degree=4)', 'Overfitting (degree=15)']

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, degree, title in zip(axes, degrees, titles):
    # Create polynomial regression model
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)
    
    # Predict on smooth line
    X_plot = np.linspace(0, 10, 100).reshape(-1, 1)
    y_plot = model.predict(X_plot)
    
    # Plot
    ax.scatter(X, y, color='blue', alpha=0.5, label='Data')
    ax.plot(X_plot, y_plot, color='red', linewidth=2, label='Model')
    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.show()
```

---

## 🎯 How to Frame ML Problems

### Decision Framework

| Question | Answer | ML Approach |
|----------|--------|-------------|
| Do you have labeled data? | Yes | Supervised Learning |
| Do you have labeled data? | No | Unsupervised Learning |
| Is the target continuous? | Yes | Regression |
| Is the target categorical? | Yes | Classification |
| Do you need to group similar items? | Yes | Clustering |
| Do you have too many features? | Yes | Dimensionality Reduction |

### Real-World Examples

| Problem | Type | Target | Features |
|---------|------|--------|----------|
| Predict house prices | Regression | Price (continuous) | Size, location, rooms |
| Detect spam emails | Classification | Spam/Not Spam | Words, sender, length |
| Customer segmentation | Clustering | None (discover groups) | Purchase history, demographics |
| Fraud detection | Classification | Fraud/Legitimate | Transaction amount, location, time |
| Stock price prediction | Regression/Time Series | Future price | Historical prices, volume, news |

---

## 📖 Resources

### Books
- "Hands-On Machine Learning" by Aurélien Géron
- "The Hundred-Page Machine Learning Book" by Andriy Burkov
- "Pattern Recognition and Machine Learning" by Christopher Bishop

### Courses
- [Andrew Ng's Machine Learning Course](https://www.coursera.org/learn/machine-learning)
- [StatQuest Machine Learning Playlist](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF)

### Documentation
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

---

## ✅ Checklist

Before moving to the next module, ensure you understand:

- [ ] The three types of machine learning
- [ ] What features, labels, and predictions are
- [ ] Why we split data into train and test sets
- [ ] The concept of overfitting and underfitting
- [ ] The bias-variance tradeoff
- [ ] How to frame a problem as an ML problem

---

## ➡️ Next Steps

Proceed to:
- [02-supervised-learning](../02-supervised-learning/) - Regression and Classification algorithms
