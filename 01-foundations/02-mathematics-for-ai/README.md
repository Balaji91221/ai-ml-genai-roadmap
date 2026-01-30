<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 📐 Mathematics for AI/ML

> **Author:** Kelavath Balaji Naik

<div align="center">

![Math](https://img.shields.io/badge/Level-Beginner--Intermediate-yellow)
![Duration](https://img.shields.io/badge/Duration-2--3%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Basic%20Math-lightgrey)

</div>

---

## 📋 Overview

**Why Mathematics for AI/ML?**

Mathematics is the **foundation** upon which all machine learning algorithms are built. Understanding the math behind ML allows you to:

1. **Understand Algorithms**: Know why algorithms work, not just how to use them
2. **Debug Models**: Identify issues by understanding the underlying mathematics
3. **Innovate**: Create new algorithms or modify existing ones
4. **Read Research**: Understand cutting-edge papers and implementations
5. **Optimize**: Make informed decisions about hyperparameters and architectures

> "Machine learning is essentially applied mathematics. The more math you know, the more powerful your ML toolkit becomes."

---

## 🎯 Learning Objectives

By the end of this module, you will understand:

- ✅ Linear Algebra: Vectors, matrices, eigenvalues, and decompositions
- ✅ Calculus: Derivatives, gradients, chain rule, and optimization
- ✅ Probability: Distributions, Bayes' theorem, expectations
- ✅ Statistics: Hypothesis testing, confidence intervals, regression
- ✅ Information Theory: Entropy, KL divergence, cross-entropy

---

## 📚 Topics Covered

### 1. Linear Algebra (1 week)

Linear algebra is **essential** for understanding neural networks, dimensionality reduction, and recommender systems.

| Topic | Why It Matters | Notebook |
|-------|---------------|----------|
| Vectors | Feature representation, word embeddings | [01_vectors.ipynb](./notebooks/01_vectors.ipynb) |
| Matrices | Data representation, transformations | [02_matrices.ipynb](./notebooks/02_matrices.ipynb) |
| Matrix Operations | Forward/backward propagation | [03_matrix_operations.ipynb](./notebooks/03_matrix_operations.ipynb) |
| Eigenvalues & Eigenvectors | PCA, stability analysis | [04_eigen.ipynb](./notebooks/04_eigen.ipynb) |
| Matrix Decomposition | SVD for recommendations, compression | [05_decomposition.ipynb](./notebooks/05_decomposition.ipynb) |
| Norms & Distances | Loss functions, regularization | [06_norms_distances.ipynb](./notebooks/06_norms_distances.ipynb) |

#### Key Concepts

**Vectors in Machine Learning:**
```python
import numpy as np

# A data point as a vector (features)
house_features = np.array([1500, 3, 2, 2020])  # sqft, bedrooms, bathrooms, year

# Word embedding (semantic representation)
word_king = np.array([0.5, 0.3, 0.8, ...])  # 300-dimensional vector
word_queen = np.array([0.52, 0.31, 0.79, ...])

# Vector operations
similarity = np.dot(word_king, word_queen) / (np.linalg.norm(word_king) * np.linalg.norm(word_queen))
```

**Matrices in Neural Networks:**
```python
# Neural network layer as matrix multiplication
# Input: batch of 32 samples, 784 features (28x28 image)
X = np.random.randn(32, 784)

# Weight matrix: 784 inputs -> 256 hidden units
W = np.random.randn(784, 256) * 0.01

# Bias vector
b = np.zeros(256)

# Forward pass (matrix multiplication + broadcast addition)
hidden = X @ W + b  # Shape: (32, 256)
```

### 2. Calculus (1 week)

Calculus enables **optimization** - the process of finding the best model parameters.

| Topic | Why It Matters | Notebook |
|-------|---------------|----------|
| Derivatives | Rate of change, gradients | [07_derivatives.ipynb](./notebooks/07_derivatives.ipynb) |
| Partial Derivatives | Multi-variable functions | [08_partial_derivatives.ipynb](./notebooks/08_partial_derivatives.ipynb) |
| Chain Rule | Backpropagation in neural networks | [09_chain_rule.ipynb](./notebooks/09_chain_rule.ipynb) |
| Gradients | Direction of steepest ascent | [10_gradients.ipynb](./notebooks/10_gradients.ipynb) |
| Optimization | Gradient descent, learning | [11_optimization.ipynb](./notebooks/11_optimization.ipynb) |

#### Key Concepts

**Gradient Descent Visualization:**
```python
def gradient_descent(f, df, x0, learning_rate=0.1, iterations=100):
    """
    Find minimum of function f using gradient descent.
    
    Args:
        f: Function to minimize
        df: Derivative of f
        x0: Starting point
        learning_rate: Step size
        iterations: Number of steps
    
    Returns:
        Final x value and history
    """
    x = x0
    history = [x]
    
    for _ in range(iterations):
        gradient = df(x)
        x = x - learning_rate * gradient  # Move opposite to gradient
        history.append(x)
    
    return x, history

# Example: Minimize f(x) = x^2
# Derivative: f'(x) = 2x
f = lambda x: x**2
df = lambda x: 2*x

minimum, history = gradient_descent(f, df, x0=5)
print(f"Minimum found at x = {minimum:.4f}")  # Should approach 0
```

**Chain Rule for Backpropagation:**
```python
# Forward pass: y = sigmoid(wx + b)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = 2.0    # Input
w = 0.5    # Weight
b = 0.1    # Bias

# Forward pass
z = w * x + b       # Linear combination
y = sigmoid(z)      # Activation

# Backward pass (Chain Rule)
# dy/dw = dy/dz * dz/dw
# dy/dz = sigmoid(z) * (1 - sigmoid(z))  (derivative of sigmoid)
# dz/dw = x

dy_dz = y * (1 - y)  # Sigmoid derivative
dz_dw = x
dy_dw = dy_dz * dz_dw  # Chain rule!

print(f"Gradient of y with respect to w: {dy_dw:.4f}")
```

### 3. Probability & Statistics (1 week)

Probability helps us **quantify uncertainty** and make predictions with confidence.

| Topic | Why It Matters | Notebook |
|-------|---------------|----------|
| Probability Basics | Foundations for ML | [12_probability_basics.ipynb](./notebooks/12_probability_basics.ipynb) |
| Distributions | Normal, Bernoulli, Poisson | [13_distributions.ipynb](./notebooks/13_distributions.ipynb) |
| Bayes' Theorem | Bayesian inference, Naive Bayes | [14_bayes_theorem.ipynb](./notebooks/14_bayes_theorem.ipynb) |
| Expectation & Variance | Model behavior analysis | [15_expectation_variance.ipynb](./notebooks/15_expectation_variance.ipynb) |
| Maximum Likelihood | Parameter estimation | [16_maximum_likelihood.ipynb](./notebooks/16_maximum_likelihood.ipynb) |
| Hypothesis Testing | Model validation | [17_hypothesis_testing.ipynb](./notebooks/17_hypothesis_testing.ipynb) |

#### Key Concepts

**Bayes' Theorem in Classification:**
```python
# Naive Bayes Classifier Example
# P(Class | Features) = P(Features | Class) * P(Class) / P(Features)

def naive_bayes_classify(email_features, spam_priors, ham_priors):
    """
    Classify email as spam or ham using Naive Bayes.
    
    P(spam | email) ∝ P(email | spam) * P(spam)
    """
    # Prior probabilities
    p_spam = 0.3  # 30% of emails are spam
    p_ham = 0.7   # 70% are ham
    
    # Calculate likelihood (product of individual probabilities)
    p_features_given_spam = 1.0
    p_features_given_ham = 1.0
    
    for feature, present in email_features.items():
        if present:
            p_features_given_spam *= spam_priors.get(feature, 0.01)
            p_features_given_ham *= ham_priors.get(feature, 0.01)
    
    # Apply Bayes' theorem
    p_spam_given_features = p_features_given_spam * p_spam
    p_ham_given_features = p_features_given_ham * p_ham
    
    # Normalize
    total = p_spam_given_features + p_ham_given_features
    p_spam_given_features /= total
    
    return 'spam' if p_spam_given_features > 0.5 else 'ham', p_spam_given_features
```

**Gaussian Distribution in ML:**
```python
import numpy as np
from scipy import stats

# Many ML algorithms assume data is normally distributed
# Understanding distributions helps with:
# 1. Data preprocessing (normalization)
# 2. Model selection
# 3. Anomaly detection

# Generate normal data
data = np.random.normal(loc=100, scale=15, size=1000)  # Mean=100, Std=15

# Fit distribution
mu, std = stats.norm.fit(data)

# Calculate probability of a value
value = 130
probability = stats.norm.cdf(value, mu, std)
print(f"P(X < {value}) = {probability:.2%}")

# Anomaly detection: values beyond 3 standard deviations
anomaly_threshold = 3
anomalies = data[np.abs(data - mu) > anomaly_threshold * std]
print(f"Found {len(anomalies)} anomalies")
```

### 4. Information Theory (Optional, 2-3 days)

Information theory concepts are crucial for understanding **loss functions** and **model evaluation**.

| Topic | Why It Matters | Notebook |
|-------|---------------|----------|
| Entropy | Uncertainty measurement | [18_entropy.ipynb](./notebooks/18_entropy.ipynb) |
| Cross-Entropy | Classification loss function | [19_cross_entropy.ipynb](./notebooks/19_cross_entropy.ipynb) |
| KL Divergence | Distribution comparison | [20_kl_divergence.ipynb](./notebooks/20_kl_divergence.ipynb) |

#### Key Concepts

```python
import numpy as np

def cross_entropy_loss(y_true, y_pred):
    """
    Calculate cross-entropy loss (used in classification).
    
    Lower cross-entropy = better predictions
    
    H(p, q) = -Σ p(x) * log(q(x))
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    
    # Cross-entropy formula
    loss = -np.sum(y_true * np.log(y_pred))
    return loss

# Example: Binary classification
y_true = np.array([1, 0, 1, 1, 0])  # Actual labels
y_pred_good = np.array([0.9, 0.1, 0.8, 0.95, 0.2])  # Good predictions
y_pred_bad = np.array([0.5, 0.5, 0.5, 0.5, 0.5])   # Bad predictions

print(f"Good predictions loss: {cross_entropy_loss(y_true, y_pred_good):.4f}")
print(f"Bad predictions loss: {cross_entropy_loss(y_true, y_pred_bad):.4f}")
```

---

## 🔗 How Math Connects to ML

| Math Concept | ML Application |
|--------------|----------------|
| Matrix Multiplication | Neural network forward pass |
| Eigendecomposition | PCA, spectral clustering |
| SVD | Recommender systems, dimensionality reduction |
| Gradient | Backpropagation, optimization |
| Chain Rule | Computing gradients in deep networks |
| Probability Distributions | Generative models, VAEs |
| Bayes' Theorem | Naive Bayes, Bayesian networks |
| Cross-Entropy | Classification loss function |
| KL Divergence | VAE loss, distribution matching |

---

## 📖 Resources

### Textbooks
- "Linear Algebra and Its Applications" by Gilbert Strang
- "Calculus" by Michael Spivak
- "Pattern Recognition and Machine Learning" by Christopher Bishop

### Online Courses
- [3Blue1Brown - Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- [3Blue1Brown - Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- [Khan Academy - Statistics and Probability](https://www.khanacademy.org/math/statistics-probability)
- [MIT OpenCourseWare - Linear Algebra](https://ocw.mit.edu/courses/mathematics/18-06-linear-algebra-spring-2010/)

### Interactive Tools
- [Seeing Theory - Visual Probability](https://seeing-theory.brown.edu/)
- [Immersive Math - Linear Algebra](http://immersivemath.com/ila/index.html)

---

## ✅ Checklist

Before moving to the next module, ensure you can:

- [ ] Perform vector and matrix operations (dot product, multiplication)
- [ ] Calculate eigenvalues and understand their meaning
- [ ] Compute derivatives and partial derivatives
- [ ] Apply the chain rule for composite functions
- [ ] Understand and apply Bayes' theorem
- [ ] Work with normal and other distributions
- [ ] Calculate cross-entropy loss

---

## ➡️ Next Steps

Once you've completed this module, proceed to:
- [03-data-manipulation](../03-data-manipulation/) - NumPy and Pandas fundamentals
