<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 📊 Model Evaluation & Selection

> **Author:** Kelavath Balaji Naik

<div align="center">

![Evaluation](https://img.shields.io/badge/Module-Model%20Evaluation-blue)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)
![Time](https://img.shields.io/badge/Time-1%20week-blue)

**Master the art of measuring and improving model performance**

</div>

---

## 📋 Overview

**Why is Model Evaluation Important?**

A model is only as good as its ability to generalize to unseen data. Proper evaluation helps you:
- Understand if your model is actually learning meaningful patterns
- Compare different algorithms objectively
- Detect overfitting and underfitting
- Make confident decisions about deploying models to production

---

## 🎯 Learning Objectives

By the end of this module, you will:
- Understand and interpret the confusion matrix
- Calculate and apply precision, recall, and F1-score
- Use ROC curves and AUC for model comparison
- Implement cross-validation strategies
- Choose appropriate metrics for different problems
- Avoid common evaluation pitfalls

---

## 📊 The Confusion Matrix: Foundation of Classification Metrics

The confusion matrix is the starting point for understanding classification performance.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              CONFUSION MATRIX                                           │
│                         "What Did Our Model Predict vs Reality?"                        │
└────────────────────────────────────────────────────────────────────────────────────────┘

                                    ACTUAL CLASS
                         ┌─────────────────┬─────────────────┐
                         │   POSITIVE (1)  │   NEGATIVE (0)  │
          ┌──────────────┼─────────────────┼─────────────────┤
          │              │                 │                 │
          │  POSITIVE    │      TP         │       FP        │
  PREDICTED  (1)         │  True Positive  │  False Positive │
    CLASS  │              │                 │   (Type I Error)│
          │              │  "Correct Hit"  │  "False Alarm"  │
          ├──────────────┼─────────────────┼─────────────────┤
          │              │                 │                 │
          │  NEGATIVE    │      FN         │       TN        │
          │  (0)         │ False Negative  │  True Negative  │
          │              │ (Type II Error) │                 │
          │              │    "Miss"       │ "Correct Reject"│
          └──────────────┴─────────────────┴─────────────────┘


    EXAMPLE: SPAM EMAIL DETECTION
    
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │   TP (True Positive):   Email is SPAM → Model predicts SPAM      ✓ Correct!        │
    │                         "Spam correctly caught"                                     │
    │                                                                                      │
    │   TN (True Negative):   Email is NOT SPAM → Model predicts NOT SPAM  ✓ Correct!   │
    │                         "Good email correctly delivered"                            │
    │                                                                                      │
    │   FP (False Positive):  Email is NOT SPAM → Model predicts SPAM  ✗ Wrong!         │
    │                         "Good email wrongly sent to spam folder"                    │
    │                         TYPE I ERROR - "False Alarm"                               │
    │                                                                                      │
    │   FN (False Negative):  Email is SPAM → Model predicts NOT SPAM  ✗ Wrong!         │
    │                         "Spam email reached inbox"                                  │
    │                         TYPE II ERROR - "Missed Detection"                         │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    VISUALIZING THE CONFUSION MATRIX WITH NUMBERS:

                                 ACTUAL
                         ┌───────┬───────┐
                         │ Spam  │Not Spam│
              ┌──────────┼───────┼────────┤
              │ Spam     │  85   │   5    │   ← 90 emails predicted as spam
    PREDICTED │          │ (TP)  │  (FP)  │      85 correct, 5 wrong
              ├──────────┼───────┼────────┤
              │ Not Spam │  10   │  895   │   ← 905 emails predicted as not spam
              │          │ (FN)  │  (TN)  │      895 correct, 10 wrong
              └──────────┴───────┴────────┘
                           ↓        ↓
                      95 actual  900 actual
                        spam     not spam

    Total emails: 1000
    Correctly classified: 85 + 895 = 980 (98% accuracy)
    Misclassified: 5 + 10 = 15
```

---

## 📈 Classification Metrics Explained

### All Metrics Derived from Confusion Matrix

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         CLASSIFICATION METRICS                                          │
└────────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  ACCURACY = (TP + TN) / (TP + TN + FP + FN)                                        │
    │  ─────────────────────────────────────────────                                      │
    │  "Of all predictions, how many were correct?"                                       │
    │                                                                                      │
    │  Example: (85 + 895) / 1000 = 98%                                                  │
    │                                                                                      │
    │  ⚠️ WARNING: Can be misleading with imbalanced classes!                            │
    │     If 99% are not spam, predicting "not spam" always gives 99% accuracy          │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  PRECISION = TP / (TP + FP)                                                         │
    │  ────────────────────────────                                                       │
    │  "Of all POSITIVE predictions, how many were actually positive?"                    │
    │                                                                                      │
    │  Example: 85 / (85 + 5) = 94.4%                                                    │
    │                                                                                      │
    │  💡 USE WHEN: False Positives are costly                                            │
    │     • Spam: Don't want to lose important emails                                    │
    │     • Medical: Don't want unnecessary treatments                                    │
    │                                                                                      │
    │        PRECISION VISUALIZATION:                                                     │
    │                                                                                      │
    │        All PREDICTED Positive                                                       │
    │        ┌─────────────────────────┐                                                  │
    │        │ ● ● ● ● ● ● ○ ○ ○ ○     │  ● = Actually Positive (TP)                    │
    │        │ ● ● ● ● ● ● ● ● ● ○     │  ○ = Actually Negative (FP)                    │
    │        └─────────────────────────┘                                                  │
    │        Precision = ● / (● + ○) = 17/20 = 85%                                       │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  RECALL (Sensitivity/TPR) = TP / (TP + FN)                                         │
    │  ────────────────────────────────────────────                                       │
    │  "Of all ACTUAL positives, how many did we find?"                                   │
    │                                                                                      │
    │  Example: 85 / (85 + 10) = 89.5%                                                   │
    │                                                                                      │
    │  💡 USE WHEN: False Negatives are costly                                            │
    │     • Cancer detection: Don't want to miss any cancer cases                        │
    │     • Fraud detection: Don't want to miss fraudulent transactions                  │
    │                                                                                      │
    │        RECALL VISUALIZATION:                                                        │
    │                                                                                      │
    │        All ACTUAL Positive                                                          │
    │        ┌─────────────────────────┐                                                  │
    │        │ ● ● ● ● ● ● ● ● ✗ ✗     │  ● = Correctly Found (TP)                      │
    │        │ ● ● ● ● ● ● ● ✗ ✗ ✗     │  ✗ = Missed (FN)                               │
    │        └─────────────────────────┘                                                  │
    │        Recall = ● / (● + ✗) = 15/20 = 75%                                          │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  F1-SCORE = 2 × (Precision × Recall) / (Precision + Recall)                        │
    │  ─────────────────────────────────────────────────────────────                      │
    │  "Harmonic mean of Precision and Recall"                                           │
    │                                                                                      │
    │  Example: 2 × (0.944 × 0.895) / (0.944 + 0.895) = 91.9%                           │
    │                                                                                      │
    │  💡 USE WHEN: You need a balance between Precision and Recall                       │
    │               Especially useful with imbalanced classes                             │
    │                                                                                      │
    │        WHY HARMONIC MEAN?                                                           │
    │        • Penalizes extreme values                                                   │
    │        • If either P or R is 0, F1 = 0                                             │
    │        • Requires both metrics to be good                                           │
    │                                                                                      │
    │        Example: P = 1.0, R = 0.01                                                   │
    │        • Arithmetic mean: (1.0 + 0.01)/2 = 0.505 (misleadingly high)              │
    │        • Harmonic mean (F1): 2(1.0×0.01)/(1.0+0.01) = 0.02 (reflects reality)     │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  SPECIFICITY (TNR) = TN / (TN + FP)                                                │
    │  ────────────────────────────────────                                               │
    │  "Of all ACTUAL negatives, how many did we correctly identify?"                    │
    │                                                                                      │
    │  Example: 895 / (895 + 5) = 99.4%                                                  │
    │                                                                                      │
    │  💡 Important in medical testing (healthy people correctly identified)              │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

### Quick Reference Table

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                     METRICS QUICK REFERENCE                                             │
├──────────────────┬────────────────────────┬─────────────────────────────────────────────┤
│ METRIC           │ FORMULA                │ WHEN TO USE                                │
├──────────────────┼────────────────────────┼─────────────────────────────────────────────┤
│ Accuracy         │ (TP+TN) / Total        │ Balanced classes, equal error costs        │
│ Precision        │ TP / (TP+FP)           │ FP is costly (spam, recommendations)       │
│ Recall           │ TP / (TP+FN)           │ FN is costly (cancer, fraud)               │
│ F1-Score         │ 2PR / (P+R)            │ Imbalanced data, need both P and R         │
│ Specificity      │ TN / (TN+FP)           │ Important to identify negatives            │
│ FPR              │ FP / (FP+TN)           │ ROC curve construction                     │
└──────────────────┴────────────────────────┴─────────────────────────────────────────────┘
```

---

## 📉 Precision-Recall Tradeoff

Understanding the tradeoff between precision and recall is crucial for tuning your model.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         PRECISION-RECALL TRADEOFF                                       │
└────────────────────────────────────────────────────────────────────────────────────────┘

    As you adjust the classification threshold, precision and recall move in opposite directions:

    Score Distribution:
    
    NOT SPAM ◀───────────────────────────────────────────────▶ SPAM
    
             TN    │    FN    ║    FP    │    TP
                   │          ║          │
    ▁▂▃▅▆▇█▇▆▅▃▂▁  │  ▁▂▃▅▆▇█▇▆▅▃▂▁     ▁▂▃▅▆▇█▇▆▅▃▂▁
                   │          ║          │
    ───────────────┴──────────╫──────────┴─────────────────►  Probability Score
     0            0.3         ║ 0.5      0.7              1
                              ║
                      Threshold = 0.5


    LOW THRESHOLD (0.3)                    HIGH THRESHOLD (0.7)
    ══════════════════                     ══════════════════

         RECALL: HIGH ↑                         RECALL: LOW ↓
         "Catch more positives"                 "Miss some positives"

         PRECISION: LOW ↓                       PRECISION: HIGH ↑
         "More false alarms"                    "Very confident predictions"

    Example:                               Example:
    Threshold = 0.3                        Threshold = 0.7
    Recall = 95%                           Recall = 60%
    Precision = 70%                        Precision = 98%

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │     Precision                        PRECISION-RECALL CURVE                         │
    │         │                                                                           │
    │     1.0 ●                                                                           │
    │         │╲                                                                          │
    │     0.8 │ ╲                                                                         │
    │         │  ╲                                                                        │
    │     0.6 │   ╲                          ┌──────────────────────────────┐            │
    │         │    ╲                         │ Higher curve = Better model  │            │
    │     0.4 │     ╲                        │                              │            │
    │         │      ╲                       │ AUC-PR = Area under curve    │            │
    │     0.2 │       ╲___                   │ (higher is better)           │            │
    │         │           ╲____              └──────────────────────────────┘            │
    │     0.0 └───────────────────────────►                                              │
    │         0.0  0.2  0.4  0.6  0.8  1.0                                               │
    │                    Recall                                                           │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    WHICH TO PRIORITIZE?
    
    ┌────────────────────────┬───────────────────────────┬───────────────────────────────┐
    │ SCENARIO               │ PRIORITY                  │ REASONING                     │
    ├────────────────────────┼───────────────────────────┼───────────────────────────────┤
    │ Email Spam Filter      │ PRECISION                 │ Don't lose important emails   │
    │ Cancer Detection       │ RECALL                    │ Don't miss any cancer cases   │
    │ Fraud Detection        │ RECALL (then Precision)   │ Catch frauds, then reduce FP  │
    │ Product Recommendations│ PRECISION                 │ Relevant suggestions only     │
    │ Search Results         │ PRECISION@K               │ Top results must be relevant  │
    └────────────────────────┴───────────────────────────┴───────────────────────────────┘
```

---

## 📈 ROC Curve and AUC

The ROC curve helps compare models and choose optimal thresholds.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         ROC CURVE (Receiver Operating Characteristic)                   │
└────────────────────────────────────────────────────────────────────────────────────────┘

    The ROC curve plots True Positive Rate vs False Positive Rate at various thresholds.

    TPR (Recall)
         │
     1.0 ├────────────────────────────────────────────● (1,1)
         │                                        ●●●│
         │                                    ●●●    │
         │                                ●●●        │
     0.8 ├                            ●●●            │
         │                        ●●●                │
         │                    ●●●                    │
     0.6 ├               ●●●                         │   ← GOOD MODEL
         │           ●●●    ╱                        │
         │       ●●●       ╱                         │
     0.4 ├   ●●●          ╱                          │
         │●●●            ╱                           │
         │              ╱  ← Random classifier       │
     0.2 ├            ╱      (diagonal line)         │
         │          ╱                                │
         │        ╱                                  │
     0.0 ├──────●────────────────────────────────────┤
         0.0    0.2    0.4    0.6    0.8    1.0
                False Positive Rate (FPR = 1 - Specificity)

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  AUC (Area Under Curve) INTERPRETATION:                                             │
    │                                                                                      │
    │  AUC = 1.0    Perfect classifier (top-left corner)                                 │
    │  AUC = 0.9    Excellent                                                            │
    │  AUC = 0.8    Good                                                                 │
    │  AUC = 0.7    Fair                                                                 │
    │  AUC = 0.5    Random (diagonal line) - model has no discriminative power           │
    │  AUC < 0.5    Worse than random (flip predictions!)                                │
    │                                                                                      │
    │  💡 AUC = Probability that model ranks a random positive higher than random negative│
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    COMPARING MODELS WITH ROC CURVES:

    TPR │
        │              ╭────────● Model A (AUC = 0.95)
    1.0 │           ╭─╯     ╭───● Model B (AUC = 0.85)
        │        ╭─╯     ╭─╯
    0.8 │      ╭╯     ╭─╯
        │    ╭╯    ╭─╯         ╭────● Model C (AUC = 0.70)
    0.6 │  ╭╯   ╭─╯         ╭─╯
        │╭╯  ╭─╯         ╭─╯
    0.4 │  ╭╯         ╭─╯
        │╭╯        ╭─╯         ╱ Random (AUC = 0.50)
    0.2 │       ╭─╯          ╱
        │    ╭─╯           ╱
    0.0 │───╯────────────╱─────────────────────────►
        0.0  0.2  0.4  0.6  0.8  1.0   FPR

    Model A is clearly the best! 🏆
```

### ROC vs Precision-Recall: When to Use Which?

```
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  USE ROC-AUC WHEN:                      USE PR-AUC WHEN:                            │
    │  ──────────────────                      ─────────────────                          │
    │  • Classes are balanced                  • Classes are imbalanced                   │
    │  • Both classes are equally important    • Positive class is more important         │
    │  • General model comparison              • Rare event detection (fraud, disease)    │
    │                                                                                      │
    │  EXAMPLE:                                EXAMPLE:                                   │
    │  50% spam, 50% not spam                  1% fraud, 99% legitimate                   │
    │  → ROC-AUC is appropriate                → PR-AUC is more informative               │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Cross-Validation: Robust Model Evaluation

Cross-validation provides a more reliable estimate of model performance.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         K-FOLD CROSS-VALIDATION                                         │
│                         "Testing Your Model K Times"                                    │
└────────────────────────────────────────────────────────────────────────────────────────┘

    WHY CROSS-VALIDATION?
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │  Single train-test split can be misleading:                                         │
    │  • Lucky/unlucky split might give overly optimistic/pessimistic results            │
    │  • Doesn't use all data for both training and testing                              │
    │  • Results depend heavily on which examples end up in test set                     │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    5-FOLD CROSS-VALIDATION EXAMPLE:

    ORIGINAL DATA
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │ Sample 1 │ Sample 2 │ Sample 3 │ Sample 4 │ Sample 5 │ ... │ Sample N             │
    └─────────────────────────────────────────────────────────────────────────────────────┘
                                           │
                         Split into 5 equal folds
                                           │
                                           ▼
    
    FOLD 1: ████████████████████████████████████████████████████████████████  ░░░░░░░░░░░░
            │◄──────────────── TRAIN (80%) ────────────────►│  │◄─TEST (20%)─►│
            Score₁ = 0.85
    
    FOLD 2: ░░░░░░░░░░░░  ████████████████████████████████████████████████████████████████
            │◄TEST (20%)►│  │◄──────────────── TRAIN (80%) ────────────────►│
            Score₂ = 0.82
    
    FOLD 3: ████████████████████  ░░░░░░░░░░░░  ████████████████████████████████████████
            │◄─TRAIN─►│           │◄TEST►│       │◄────────── TRAIN ──────────►│
            Score₃ = 0.88
    
    FOLD 4: ████████████████████████████████████  ░░░░░░░░░░░░  ██████████████████████████
            │◄──────── TRAIN ────────►│          │◄TEST►│       │◄──── TRAIN ────►│
            Score₄ = 0.84
    
    FOLD 5: ████████████████████████████████████████████████████████  ░░░░░░░░░░░░
            │◄──────────────── TRAIN (80%) ────────────────►│  │◄─TEST (20%)─►│
            Score₅ = 0.86
    
                                           │
                                           ▼
    
    FINAL RESULT:
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  Mean Score = (0.85 + 0.82 + 0.88 + 0.84 + 0.86) / 5 = 0.85 ± 0.02                │
    │                                                                                      │
    │  This is more reliable than a single 0.85 from one train-test split!               │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    TYPES OF CROSS-VALIDATION:

    ┌───────────────────────┬───────────────────────────────────────────────────────────────┐
    │ TYPE                  │ USE CASE                                                      │
    ├───────────────────────┼───────────────────────────────────────────────────────────────┤
    │ K-Fold (k=5 or 10)    │ Standard choice, good balance                                │
    │                       │                                                               │
    │ Stratified K-Fold     │ Imbalanced classification (preserves class distribution)     │
    │                       │                                                               │
    │ Leave-One-Out (LOO)   │ Very small datasets (k=n, expensive)                         │
    │                       │                                                               │
    │ Time Series Split     │ Sequential/temporal data (no future leakage)                 │
    │                       │                                                               │
    │ Group K-Fold          │ When samples from same group shouldn't be split             │
    │                       │ (e.g., multiple images from same patient)                    │
    └───────────────────────┴───────────────────────────────────────────────────────────────┘


    TIME SERIES CROSS-VALIDATION (No Future Leakage!):

    TIME ═══════════════════════════════════════════════════════════════════════════════►

    Fold 1: [TRAIN████]  [TEST░░]
    Fold 2: [TRAIN████████████]  [TEST░░]
    Fold 3: [TRAIN████████████████████]  [TEST░░]
    Fold 4: [TRAIN████████████████████████████]  [TEST░░]
    
    💡 KEY: Training data always comes BEFORE test data (respects time order)
```

---

## 📊 Regression Metrics

For regression problems, we use different metrics:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         REGRESSION METRICS                                              │
└────────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  MAE (Mean Absolute Error) = (1/n) × Σ|yᵢ - ŷᵢ|                                    │
    │  ─────────────────────────────────────────────────                                  │
    │  • Average of absolute differences                                                  │
    │  • Same units as target variable                                                    │
    │  • Robust to outliers                                                               │
    │                                                                                      │
    │  Interpretation: "On average, predictions are off by MAE units"                     │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  MSE (Mean Squared Error) = (1/n) × Σ(yᵢ - ŷᵢ)²                                    │
    │  ───────────────────────────────────────────────                                    │
    │  • Squares the errors (penalizes large errors more)                                │
    │  • Units are squared (harder to interpret)                                         │
    │  • Sensitive to outliers                                                            │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  RMSE (Root Mean Squared Error) = √MSE = √[(1/n) × Σ(yᵢ - ŷᵢ)²]                   │
    │  ─────────────────────────────────────────────────────────────────                  │
    │  • Same units as target variable (interpretable)                                   │
    │  • Most common regression metric                                                    │
    │  • Penalizes large errors more than MAE                                            │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  R² (Coefficient of Determination) = 1 - (SS_res / SS_tot)                         │
    │  ──────────────────────────────────────────────────────────                         │
    │  • Proportion of variance explained by model                                        │
    │  • R² = 1: Perfect fit                                                             │
    │  • R² = 0: Model explains nothing (same as predicting mean)                        │
    │  • R² < 0: Model is worse than predicting mean                                      │
    │                                                                                      │
    │  Interpretation: "Model explains X% of variance in target"                          │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    VISUAL COMPARISON: MAE vs RMSE

    Actual values:     ●   ●   ●   ●   ●       (yᵢ)
    Predicted values:  ○   ○   ○   ○   ○       (ŷᵢ)

    y │                        ●
      │              ●       ╱│╲ Large error
      │            ╱│╲     ╱  │  ╲           ● Actual
      │    ●     ╱  │  ╲  ○   │   ○          ○ Predicted
      │   ╱│╲   ○   │   ○     │
      │  ○ │ ○      │                        MAE: Treats all errors equally
      │    │                                 RMSE: Penalizes large errors more
      └────┴─────────────────────────► x

    Same MAE, different RMSE:
    Errors: [2, 2, 2, 2]  →  MAE = 2,  RMSE = 2
    Errors: [1, 1, 1, 5]  →  MAE = 2,  RMSE = 2.65  ← Large error penalized!
```

---

## ⚠️ Common Evaluation Pitfalls

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         COMMON EVALUATION MISTAKES                                      │
└────────────────────────────────────────────────────────────────────────────────────────┘

    ❌ MISTAKE 1: DATA LEAKAGE
    ═══════════════════════════
    
    WRONG:                                   RIGHT:
    ┌─────────────────────────┐              ┌─────────────────────────┐
    │ 1. Scale ALL data       │              │ 1. Split data first     │
    │ 2. Split into train/test│              │ 2. Scale TRAIN only     │
    │ 3. Train model          │              │ 3. Apply scaler to TEST │
    └─────────────────────────┘              │ 4. Train model          │
    ⚠️ Test set info leaked                  └─────────────────────────┘
       into training!                         ✓ No information leakage


    ❌ MISTAKE 2: USING ACCURACY FOR IMBALANCED DATA
    ═══════════════════════════════════════════════════
    
    Dataset: 99% Negative, 1% Positive
    
    NAIVE MODEL: Always predict "Negative"
    Accuracy = 99%  ← Looks great!
    Recall = 0%     ← Catches NO positives!
    
    💡 Use F1-Score, AUC-PR, or balanced accuracy instead


    ❌ MISTAKE 3: TUNING ON TEST DATA
    ══════════════════════════════════
    
    WRONG:                                   RIGHT:
    Train → Test → Tune → Test               Train → Val → Tune → Val → Final Test
              ↑         ↓                                              ↓
              └─────────┘                                    (Only once at end!)
    Repeatedly testing = overfitting 
    to test set!


    ❌ MISTAKE 4: IGNORING VARIANCE IN RESULTS
    ════════════════════════════════════════════
    
    WRONG:                                   RIGHT:
    "Model A: 85%"                           "Model A: 85% ± 3%"
    "Model B: 84%"                           "Model B: 84% ± 1%"
    "Model A is better!"                     "Model B might be more reliable!"
    
    💡 Always report confidence intervals or standard deviation


    ❌ MISTAKE 5: WRONG METRIC FOR THE PROBLEM
    ════════════════════════════════════════════
    
    ┌─────────────────┬────────────────────┬────────────────────────────────────┐
    │ PROBLEM         │ WRONG METRIC       │ BETTER METRIC                      │
    ├─────────────────┼────────────────────┼────────────────────────────────────┤
    │ Fraud Detection │ Accuracy           │ Recall, AUC-PR                     │
    │ House Prices    │ MSE (hard to       │ RMSE, MAE, MAPE                    │
    │                 │ interpret)         │                                    │
    │ Search Results  │ Overall Accuracy   │ Precision@K, NDCG                  │
    │ Medical         │ Accuracy           │ Recall (don't miss disease)        │
    └─────────────────┴────────────────────┴────────────────────────────────────┘
```

---

## 📖 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| Confusion Matrix | Understanding TP, TN, FP, FN | [01_confusion_matrix.ipynb](./notebooks/01_confusion_matrix.ipynb) |
| Classification Metrics | Precision, Recall, F1 | [02_classification_metrics.ipynb](./notebooks/02_classification_metrics.ipynb) |
| ROC and AUC | Threshold analysis | [03_roc_auc.ipynb](./notebooks/03_roc_auc.ipynb) |
| Cross-Validation | K-Fold and variants | [04_cross_validation.ipynb](./notebooks/04_cross_validation.ipynb) |
| Regression Metrics | MAE, MSE, RMSE, R² | [05_regression_metrics.ipynb](./notebooks/05_regression_metrics.ipynb) |
| Model Selection | Comparing and choosing models | [06_model_selection.ipynb](./notebooks/06_model_selection.ipynb) |

---

## 🛠️ Hands-On Exercises

### Exercise 1: Confusion Matrix Analysis
Build a spam classifier and analyze its confusion matrix. Calculate all metrics manually.

### Exercise 2: ROC Curve Comparison
Train 3 different models and compare them using ROC curves. Which has the best AUC?

### Exercise 3: Cross-Validation
Implement 5-fold cross-validation from scratch and compare to sklearn's implementation.

### Exercise 4: Metric Selection
Given a medical diagnosis problem, justify which metrics to prioritize and why.

---

## 📖 Resources

### Further Reading
- [Scikit-learn Metrics Documentation](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Google's ML Crash Course - Classification](https://developers.google.com/machine-learning/crash-course/classification)
- [ROC Curves Explained](https://towardsdatascience.com/understanding-auc-roc-curve-68b2303cc9c5)

### Books
- "Hands-On Machine Learning" - Chapter 3: Classification
- "The Elements of Statistical Learning" - Chapter 7: Model Assessment

---

## ✅ Checklist

Before moving to the next module:

- [ ] Can explain all terms in a confusion matrix
- [ ] Know when to use precision vs recall
- [ ] Understand ROC curves and AUC interpretation
- [ ] Can implement k-fold cross-validation
- [ ] Know which metrics to use for different problems
- [ ] Understand common evaluation pitfalls

---

## ➡️ Next Steps

Proceed to:
- [Advanced Topics](../../03-deep-learning/) - Deep Learning and Neural Networks

