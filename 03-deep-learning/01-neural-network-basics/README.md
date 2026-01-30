<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🧠 Neural Network Basics

<div align="center">

![Deep Learning](https://img.shields.io/badge/Level-Intermediate-orange)
![Duration](https://img.shields.io/badge/Duration-2%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-ML%20Fundamentals-lightgrey)

</div>

---

## 📋 Overview

**What are Neural Networks?**

Neural networks are computing systems inspired by the **biological neural networks** in the human brain. They consist of interconnected nodes (neurons) that process information using mathematical functions.

### Why Neural Networks Matter

1. **Universal Approximators**: Can learn any function given enough data and capacity
2. **Feature Learning**: Automatically discover relevant features from raw data
3. **State-of-the-Art**: Power modern AI systems (GPT, DALL-E, self-driving cars)
4. **Scalability**: Performance improves with more data and compute

---

## 🧬 Neural Network Architecture

```
                        NEURAL NETWORK ARCHITECTURE
                        
    Input Layer          Hidden Layers           Output Layer
    
       ○                    ○                        
      x₁ ──────────────►   h₁ ──────────────►       ○
       ○         w₁         ○         w₅           ŷ₁
      x₂ ──────────────►   h₂ ──────────────►       ○
       ○         w₂         ○         w₆           ŷ₂
      x₃ ──────────────►   h₃ ──────────────►       
       ○         w₃         ○         w₇
      x₄ ──────────────►   h₄ ──────────────►
                 w₄
    
    FEATURES           LEARNED FEATURES         PREDICTIONS
    (Raw Data)         (Representations)        (Output)
```

---

## 🎯 Learning Objectives

By the end of this module, you will understand:

- ✅ The structure and components of neural networks
- ✅ Forward propagation and how predictions are made
- ✅ Backpropagation and how networks learn
- ✅ Activation functions and their purposes
- ✅ Loss functions for different tasks
- ✅ Gradient descent and optimizers
- ✅ How to build neural networks from scratch and with frameworks

---

## 🧩 Visual Guide to Neural Networks

### 1. The Single Neuron (Perceptron)

The **perceptron** is the fundamental building block of neural networks. It mimics how a biological neuron works.

```
                    THE PERCEPTRON (Single Neuron)
    ═══════════════════════════════════════════════════════════════
    
         INPUTS           WEIGHTS          SUMMATION      ACTIVATION
         ──────           ───────          ─────────      ──────────
    
           x₁ ─────────► w₁ ──┐
              ╲                │
           x₂ ─────────► w₂ ──┼──► Σ(wᵢxᵢ) + b ──► σ(z) ──► OUTPUT (ŷ)
              ╲                │        ↑            ↑
           x₃ ─────────► w₃ ──┤        │            │
              ╲                │      BIAS       ACTIVATION
           xₙ ─────────► wₙ ──┘       (b)        FUNCTION
    
    
    ┌─────────────────────────────────────────────────────────────────┐
    │  Mathematical Formula:                                          │
    │                                                                 │
    │    z = Σ(wᵢ × xᵢ) + b = w₁x₁ + w₂x₂ + ... + wₙxₙ + b          │
    │                                                                 │
    │    ŷ = σ(z)    where σ is the activation function              │
    │                                                                 │
    │  Example with 3 inputs:                                         │
    │    Inputs:  x = [0.5, 0.3, 0.8]                                │
    │    Weights: w = [0.4, 0.6, 0.2]                                │
    │    Bias:    b = 0.1                                            │
    │                                                                 │
    │    z = (0.5×0.4) + (0.3×0.6) + (0.8×0.2) + 0.1                │
    │    z = 0.2 + 0.18 + 0.16 + 0.1 = 0.64                         │
    │    ŷ = sigmoid(0.64) = 0.655                                   │
    └─────────────────────────────────────────────────────────────────┘
```

### 2. Multi-Layer Perceptron (MLP) Architecture

```
              MULTI-LAYER PERCEPTRON (DEEP NEURAL NETWORK)
    ═══════════════════════════════════════════════════════════════════
    
       INPUT          HIDDEN           HIDDEN          OUTPUT
       LAYER          LAYER 1          LAYER 2         LAYER
       ─────          ────────         ────────        ──────
                     (Feature          (Higher-        (Final
       (Raw           Learning)        Level           Prediction)
        Data)                          Features)
    
         ●                ●                ●              
        x₁ ─────────────► h₁⁽¹⁾──────────► h₁⁽²⁾─────────► ŷ₁
             ╲          ╱    ╲          ╱    ╲          ╱
              ╲        ╱      ╲        ╱      ╲        ╱
         ●     ╲      ╱        ╲      ╱        ╲      ╱    ●
        x₂ ─────────────► h₂⁽¹⁾──────────► h₂⁽²⁾─────────► ŷ₂
             ╲   ╲    ╱    ╲    ╲   ╱    ╲    ╲      ╱
              ╲   ╲  ╱      ╲    ╲ ╱      ╲    ╲    ╱
         ●     ╲   ╲╱        ╲   ╲╱        ╲    ╲  ╱    
        x₃ ─────────────► h₃⁽¹⁾──────────► h₃⁽²⁾──────────►
             ╲    ╱╲          ╱╲           ╱╲
              ╲  ╱  ╲        ╱  ╲         ╱  ╲
         ●     ╲╱    ╲      ╱    ╲       ╱    ╲
        x₄ ─────────────► h₄⁽¹⁾──────────► h₄⁽²⁾──────────►
    
           │            │              │             │
           │    W⁽¹⁾    │      W⁽²⁾    │     W⁽³⁾    │
           │   WEIGHTS  │    WEIGHTS   │   WEIGHTS   │
           └────────────┴──────────────┴─────────────┘
    
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  LAYER DIMENSIONS EXAMPLE (Image Classification):                │
    │                                                                  │
    │  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐       │
    │  │ INPUT   │    │ HIDDEN  │    │ HIDDEN  │    │ OUTPUT  │       │
    │  │  784    │───►│   256   │───►│   128   │───►│   10    │       │
    │  │ neurons │    │ neurons │    │ neurons │    │ classes │       │
    │  └─────────┘    └─────────┘    └─────────┘    └─────────┘       │
    │   (28×28       (Learned       (More          (Digit 0-9)        │
    │    pixels)      patterns)     abstract)                         │
    │                                                                  │
    │  Total Parameters:                                               │
    │  • W⁽¹⁾: 784 × 256 = 200,704 weights + 256 biases               │
    │  • W⁽²⁾: 256 × 128 = 32,768 weights + 128 biases                │
    │  • W⁽³⁾: 128 × 10 = 1,280 weights + 10 biases                   │
    │  • Total: 235,146 learnable parameters                          │
    └──────────────────────────────────────────────────────────────────┘
```

### 3. Activation Functions Comparison

```
              ACTIVATION FUNCTIONS - VISUAL COMPARISON
    ═══════════════════════════════════════════════════════════════════
    
    
    SIGMOID: σ(x) = 1/(1 + e⁻ˣ)              TANH: tanh(x) = (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)
    Output: (0, 1)                            Output: (-1, 1)
    Use: Binary classification output         Use: Hidden layers (zero-centered)
    
        1 ─┬─────────────────────────            1 ─┬─────────────────────────
           │                  ╭────────             │                  ╭───────
           │                ╭╯                      │                ╭╯
      0.5 ─┼──────────────╭╯                   0 ──┼───────────────╮
           │            ╭╯                          │              │
           │          ╭╯                            │            ╭╯
        0 ─┼────────╯─────────────────          -1 ─┼──────────╯────────────
           └──┬────┬────┬────┬────┬──►             └──┬────┬────┬────┬────┬──►
             -4   -2    0    2    4  x               -4   -2    0    2    4  x
    
    ⚠️ Problem: Gradients → 0 for           ✓ Better: Zero-centered, but still
       large |x| (vanishing gradient)          suffers from vanishing gradient
    
    
    ReLU: f(x) = max(0, x)                   LEAKY ReLU: f(x) = max(αx, x)
    Output: [0, ∞)                           Output: (-∞, ∞), α ≈ 0.01
    Use: Hidden layers (most popular!)       Use: Fixes "dying ReLU" problem
    
        4 ─┬─────────────────────╱             4 ─┬─────────────────────╱
           │                   ╱                  │                   ╱
        3 ─┼─────────────────╱                 3 ─┼─────────────────╱
           │               ╱                      │               ╱
        2 ─┼─────────────╱                     2 ─┼─────────────╱
           │           ╱                          │           ╱
        1 ─┼─────────╱                         1 ─┼─────────╱
           │       ╱                              │       ╱
        0 ─┼─────●━━━━━━━━━━━━━━━━━             0 ─┼─────╮
           │                                      │  ╲
       -1 ─┼───────────────────────            -1 ─┼────╲─────────────────
           └──┬────┬────┬────┬────┬──►            └──┬────┬────┬────┬────┬──►
             -4   -2    0    2    4  x               -4   -2    0    2    4  x
    
    ✓ Fast computation, no vanishing         ✓ Allows small negative gradient
      gradient for positive values           ⚠️ α is hyperparameter to tune
    ⚠️ "Dying ReLU": neurons can die
    
    
    SOFTMAX: σ(xᵢ) = eˣⁱ / Σⱼeˣʲ (for output layer, multi-class)
    
    ┌────────────────────────────────────────────────────────────────┐
    │  Example: Raw outputs → Probabilities                          │
    │                                                                │
    │  Input logits: [2.0, 1.0, 0.1]                                │
    │                                                                │
    │  Step 1: e^x    → [7.39, 2.72, 1.11]                          │
    │  Step 2: Sum    → 11.22                                        │
    │  Step 3: Divide → [0.659, 0.242, 0.099]  ← Sums to 1.0!       │
    │                                                                │
    │  Interpretation: 65.9% Class 0, 24.2% Class 1, 9.9% Class 2   │
    └────────────────────────────────────────────────────────────────┘
```

### 4. Backpropagation: The Chain Rule in Action

```
              BACKPROPAGATION - COMPUTING GRADIENTS
    ═══════════════════════════════════════════════════════════════════
    
    The Chain Rule allows us to compute how changes in weights affect the loss.
    
    
    FORWARD PASS (Computing Output):
    ────────────────────────────────
    
     x ──────► W₁ ──► z₁ ──► σ ──► a₁ ──► W₂ ──► z₂ ──► σ ──► ŷ ──► Loss
     Input          Linear    ReLU      Linear   Softmax   Cross-Entropy
                    Transform           Transform
    
    
    BACKWARD PASS (Computing Gradients):
    ─────────────────────────────────────
    
    ∂L     ∂L   ∂ŷ   ∂z₂   ∂a₁   ∂z₁
    ── = ── × ── × ─── × ─── × ───  ◄── CHAIN RULE!
    ∂W₁   ∂ŷ   ∂z₂   ∂a₁   ∂z₁   ∂W₁
    
    
                            ∂L/∂ŷ (Error)
                                │
                   ◄────────────┼────────────►
                                │
                                ▼
    ┌──────────────────────────────────────────────────────────────────┐
    │                  GRADIENT FLOW BACKWARD                          │
    │                                                                  │
    │   ∂L/∂W₁    ∂L/∂z₁    ∂L/∂a₁    ∂L/∂z₂    ∂L/∂ŷ     LOSS        │
    │      │         │         │         │         │         │         │
    │      ●─────────●─────────●─────────●─────────●─────────●         │
    │      │         │         │         │         │                   │
    │   Update    Error ×    Error ×    Error    Prediction            │
    │   Weights   ReLU'      Weight    Signal    - Target              │
    │             derivative  W₂                  (ŷ - y)              │
    └──────────────────────────────────────────────────────────────────┘
    
    
    CONCRETE EXAMPLE:
    ─────────────────
    
        Layer 1        Layer 2        Output
        ───────        ───────        ──────
    
    x = [1.0] ──► W₁=2.0 ──► z₁=2.0 ──► ReLU ──► a₁=2.0 ──► W₂=0.5 ──► ŷ=1.0
                                                                        │
                                                              y = 2.0 ◄─┘
                                                           (target)
    
    Loss = (ŷ - y)² = (1.0 - 2.0)² = 1.0
    
    Backward:
    • ∂L/∂ŷ = 2(ŷ - y) = 2(1.0 - 2.0) = -2.0
    • ∂L/∂W₂ = ∂L/∂ŷ × a₁ = -2.0 × 2.0 = -4.0
    • ∂L/∂a₁ = ∂L/∂ŷ × W₂ = -2.0 × 0.5 = -1.0
    • ∂L/∂z₁ = ∂L/∂a₁ × ReLU'(z₁) = -1.0 × 1 = -1.0
    • ∂L/∂W₁ = ∂L/∂z₁ × x = -1.0 × 1.0 = -1.0
    
    Weight Update (learning_rate = 0.1):
    • W₂_new = W₂ - 0.1 × (-4.0) = 0.5 + 0.4 = 0.9
    • W₁_new = W₁ - 0.1 × (-1.0) = 2.0 + 0.1 = 2.1
```

### 5. Gradient Descent: Navigating the Loss Landscape

```
              GRADIENT DESCENT - FINDING THE MINIMUM
    ═══════════════════════════════════════════════════════════════════
    
    
    LOSS LANDSCAPE (2D View - One Weight):
    ──────────────────────────────────────
    
     Loss │
          │    ╭──╮
      4.0 ┼    │  │
          │   ╱    ╲
      3.0 ┼  ╱      ╲        Local
          │ ╱        ╲       Minimum
      2.0 ┼╱          ╲    ↓  ╭──╮
          │            ╲  ╱    ╲  ╲
      1.0 ┼             ╲╱      ╲  ╲          Global
          │            Start    ╲  ╲        Minimum
      0.0 ┼─────────────●────────╲──●─────────────────►
          │             ↓         ↓               Weight
          │          Gradient    Goal!
          │          Points
          │          Downhill
    
    
    GRADIENT DESCENT STEPS:
    ───────────────────────
    
         Step 1          Step 2          Step 3          Step 4
           ●               ●               ●               ●
            ╲               ╲               ╲               │
             ╲               ╲               ╲              ▼
              ╲               ╲               ▼          Minimum!
               ▼               ▼
    
    Rule: w_new = w_old - learning_rate × gradient
    
    
    LEARNING RATE EFFECTS:
    ──────────────────────
    
    TOO SMALL (lr=0.001)         JUST RIGHT (lr=0.01)      TOO LARGE (lr=0.5)
    
     ●                            ●                         ●
      ╲                            ╲                        │
       ╲                            ╲                       │
        ╲                            ╲                      ▼
         ╲                            ╲                 ╭───●───╮
          ╲                            ╲               ╱         ╲
           ╲                            ▼             ●           ●
            ╲                         ─●─          DIVERGES!
    Converges slowly!              Converges!
    
    
    GRADIENT DESCENT VARIANTS:
    ──────────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  BATCH GRADIENT DESCENT                                          │
    │  • Uses ALL training examples for each update                    │
    │  • Stable but slow for large datasets                           │
    │  • w = w - lr × (1/N) × Σᵢ ∇L(xᵢ, yᵢ)                          │
    ├──────────────────────────────────────────────────────────────────┤
    │  STOCHASTIC GRADIENT DESCENT (SGD)                               │
    │  • Uses ONE random example per update                            │
    │  • Fast but noisy updates                                        │
    │  • w = w - lr × ∇L(xᵢ, yᵢ)                                      │
    ├──────────────────────────────────────────────────────────────────┤
    │  MINI-BATCH GRADIENT DESCENT                                     │
    │  • Uses a BATCH of examples (e.g., 32, 64, 128)                 │
    │  • Best of both worlds: stable + fast                           │
    │  • w = w - lr × (1/B) × Σᵢ∈batch ∇L(xᵢ, yᵢ)                    │
    └──────────────────────────────────────────────────────────────────┘
    
    
    ADVANCED OPTIMIZERS:
    ────────────────────
    
           SGD              SGD + Momentum           Adam
           ════              ═════════════           ════
    
         ●                      ●                    ●
        ╱│                     ╱│                   ╱│
       ╱ │                    ╱ │╲                 ╱ │
      ╱  ▼                   ╱  ▼ ╲               ╱  ▼
     ╱   ●                  ╱   ● ─╲─►           ╱   ●───►
    ╱    │                 ╱       ╲            ╱     ╲
   ╱     ▼                ╱        ▼           ╱       ▼
  ╱      ●               ╱        ─●─         ╱       ─●─
        (zigzag)        (smoother path)      (adaptive + momentum)
```

### 6. Weight Initialization Strategies

```
              WEIGHT INITIALIZATION - WHY IT MATTERS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM WITH POOR INITIALIZATION:
    ─────────────────────────────────────
    
    TOO SMALL (W ≈ 0)                    TOO LARGE (W >> 1)
    
    Layer 1 → Layer 2 → Layer 3          Layer 1 → Layer 2 → Layer 3
       │         │         │                │         │         │
       1.0 ──►  0.01 ──►  0.0001            1.0 ──► 1000 ──► 1e9
                                           
    SIGNAL VANISHES! ✗                   SIGNAL EXPLODES! ✗
    (Activations → 0)                    (Activations → ∞)
    
    
    PROPER INITIALIZATION STRATEGIES:
    ─────────────────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  XAVIER/GLOROT INITIALIZATION (for Sigmoid/Tanh)                 │
    │  ─────────────────────────────────────────────────               │
    │                                                                  │
    │  W ~ N(0, σ²)  where  σ = √(2 / (n_in + n_out))                 │
    │                                                                  │
    │  Or uniform: W ~ U(-a, a)  where  a = √(6 / (n_in + n_out))     │
    │                                                                  │
    │  Example: Layer with 256 inputs, 128 outputs                     │
    │           σ = √(2 / (256 + 128)) = √(2/384) ≈ 0.072             │
    └──────────────────────────────────────────────────────────────────┘
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  HE/KAIMING INITIALIZATION (for ReLU)                            │
    │  ────────────────────────────────────                            │
    │                                                                  │
    │  W ~ N(0, σ²)  where  σ = √(2 / n_in)                           │
    │                                                                  │
    │  ReLU kills half the neurons (negative → 0), so we need         │
    │  larger weights to compensate!                                   │
    │                                                                  │
    │  Example: Layer with 256 inputs                                  │
    │           σ = √(2 / 256) = √0.0078 ≈ 0.088                      │
    └──────────────────────────────────────────────────────────────────┘
    
    
    VISUALIZATION OF ACTIVATION DISTRIBUTIONS:
    ──────────────────────────────────────────
    
    Good Initialization (He)              Bad Initialization (Random)
    
         Layer 5 Activations                   Layer 5 Activations
    
         │    ████                             │
         │   ██████                            │
         │  ████████                           ████████████████████████
         │ ██████████                          │
         │████████████                         │
         └───────────►                         └───────────────────────►
           -2  0  2                              0 (everything dead!)
    
         Healthy spread!                       All neurons dead! ✗
```

### 7. The Vanishing and Exploding Gradient Problem

```
              VANISHING / EXPLODING GRADIENTS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM IN DEEP NETWORKS:
    ─────────────────────────────
    
    In a deep network, gradients are multiplied at each layer (chain rule).
    
    
    VANISHING GRADIENTS (with Sigmoid/Tanh):
    ─────────────────────────────────────────
    
    Sigmoid derivative: σ'(x) = σ(x)(1 - σ(x))  ──► MAX VALUE = 0.25
    
    Layer:    1        2        3        4        5        6
              │        │        │        │        │        │
    Gradient: 1.0  × 0.25  × 0.25  × 0.25  × 0.25  × 0.25 = 0.001
                  ╲      ╲      ╲      ╲      ╲
                   ╲      ╲      ╲      ╲      ╲
                    ╲      ╲      ╲      ╲      ╲
                     GRADIENT SHRINKS EXPONENTIALLY! 📉
    
    Effect: Early layers learn EXTREMELY slowly (or not at all)
    
    │ Gradient │          Layer 6: ████████████ 1.0
    │   Size   │          Layer 5: ██████ 0.25
    │          │          Layer 4: ███ 0.0625
    │          │          Layer 3: █ 0.0156
    │          │          Layer 2: . 0.0039
    │          │          Layer 1: . 0.001  (almost nothing!)
    └──────────┴─────────────────────────────────────────────►
    
    
    EXPLODING GRADIENTS:
    ────────────────────
    
    If weights > 1 and multiply through many layers:
    
    Layer:    1        2        3        4        5
              │        │        │        │        │
    Gradient: 1.0  × 1.5   × 1.5   × 1.5   × 1.5  = 5.06
                  × 1.5   × 1.5   × 1.5   × 1.5  = 25.6
                                              ... = ∞ (NaN!)
    
    Effect: Weights become NaN, training fails completely
    
    
    SOLUTIONS:
    ──────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. USE ReLU ACTIVATION                                         │
    │     • Derivative is 1 for positive inputs                       │
    │     • No multiplication < 1, gradients don't vanish             │
    │                                                                 │
    │  2. PROPER WEIGHT INITIALIZATION                                │
    │     • He initialization for ReLU networks                       │
    │     • Xavier for Sigmoid/Tanh                                   │
    │                                                                 │
    │  3. BATCH NORMALIZATION                                         │
    │     • Normalize activations at each layer                       │
    │     • Keeps values in good range for gradients                  │
    │                                                                 │
    │  4. RESIDUAL CONNECTIONS (Skip Connections)                     │
    │     • Add shortcuts for gradients to flow directly              │
    │     • Enables training of very deep networks (100+ layers)      │
    │                                                                 │
    │  5. GRADIENT CLIPPING (for exploding gradients)                 │
    │     • Clip gradients if ||∇|| > threshold                       │
    │     • Common in RNNs: clip to 1.0 or 5.0                        │
    └─────────────────────────────────────────────────────────────────┘
    
    
    RESIDUAL CONNECTION EXAMPLE:
    ────────────────────────────
    
    Without Skip Connection:           With Skip Connection (ResNet):
    
         x                                  x ─────────────────┐
         │                                  │                  │
         ▼                                  ▼                  │
      ┌─────┐                           ┌─────┐                │
      │ F(x)│                           │ F(x)│                │
      └──┬──┘                           └──┬──┘                │
         │                                  │                  │
         ▼                                  ▼                  │
         y = F(x)                        ┌─────┐               │
                                         │  +  │◄──────────────┘
                                         └──┬──┘
                                            │
                                            ▼
                                         y = F(x) + x
    
    Gradient can flow directly through the skip connection!
```

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| Perceptron | Single neuron, linear classifier | [01_perceptron.ipynb](./notebooks/01_perceptron.ipynb) |
| Activation Functions | ReLU, Sigmoid, Tanh, Softmax | [02_activations.ipynb](./notebooks/02_activations.ipynb) |
| Forward Propagation | Computing predictions | [03_forward_prop.ipynb](./notebooks/03_forward_prop.ipynb) |
| Loss Functions | MSE, Cross-Entropy | [04_loss_functions.ipynb](./notebooks/04_loss_functions.ipynb) |
| Backpropagation | Computing gradients | [05_backpropagation.ipynb](./notebooks/05_backpropagation.ipynb) |
| Optimizers | SGD, Adam, RMSprop | [06_optimizers.ipynb](./notebooks/06_optimizers.ipynb) |
| From Scratch | Building a neural network | [07_nn_from_scratch.ipynb](./notebooks/07_nn_from_scratch.ipynb) |
| PyTorch Basics | Using deep learning framework | [08_pytorch_basics.ipynb](./notebooks/08_pytorch_basics.ipynb) |

---

## 🔬 Deep Dive: How Neural Networks Work

### 1. The Neuron (Perceptron)

```python
"""
A SINGLE NEURON
===============
The basic building block of neural networks.

Input → Weighted Sum → Activation → Output

Mathematical Form:
    z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b  (weighted sum + bias)
    a = σ(z)                           (activation function)
"""

import numpy as np

class Neuron:
    def __init__(self, n_inputs):
        # Initialize weights randomly (small values)
        self.weights = np.random.randn(n_inputs) * 0.01
        self.bias = 0
    
    def forward(self, x):
        # Weighted sum
        z = np.dot(x, self.weights) + self.bias
        # Activation (using sigmoid)
        a = 1 / (1 + np.exp(-z))
        return a

# Example
neuron = Neuron(n_inputs=3)
x = np.array([1.0, 2.0, 3.0])
output = neuron.forward(x)
print(f"Neuron output: {output:.4f}")
```

### 2. Activation Functions

```python
"""
ACTIVATION FUNCTIONS
====================
Non-linear functions that allow neural networks to learn complex patterns.
Without them, a neural network would just be a linear model!
"""

import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    """Maps any value to (0, 1). Used for binary classification output."""
    return 1 / (1 + np.exp(-x))

def relu(x):
    """Rectified Linear Unit. Most popular for hidden layers."""
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    """ReLU variant that allows small negative values."""
    return np.where(x > 0, x, alpha * x)

def tanh(x):
    """Maps to (-1, 1). Zero-centered, better than sigmoid for hidden layers."""
    return np.tanh(x)

def softmax(x):
    """Converts vector to probability distribution. Used for multi-class output."""
    exp_x = np.exp(x - np.max(x))  # Subtract max for numerical stability
    return exp_x / exp_x.sum()

# Visualize
x = np.linspace(-5, 5, 100)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].plot(x, sigmoid(x), label='Sigmoid')
axes[0, 0].set_title('Sigmoid: σ(x) = 1/(1+e⁻ˣ)')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(x, relu(x), label='ReLU')
axes[0, 1].set_title('ReLU: max(0, x)')
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(x, tanh(x), label='Tanh')
axes[1, 0].set_title('Tanh: (eˣ - e⁻ˣ)/(eˣ + e⁻ˣ)')
axes[1, 0].legend()
axes[1, 0].grid(True)

axes[1, 1].plot(x, leaky_relu(x), label='Leaky ReLU')
axes[1, 1].set_title('Leaky ReLU: max(αx, x)')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()
```

### 3. Forward Propagation

```python
"""
FORWARD PROPAGATION
===================
The process of computing the output of a neural network given an input.

For each layer:
    1. Compute weighted sum: z = Wx + b
    2. Apply activation: a = σ(z)
    3. Pass to next layer
"""

class NeuralNetwork:
    def __init__(self, layer_sizes):
        """
        Initialize neural network with given architecture.
        
        layer_sizes: list of layer sizes, e.g., [784, 256, 128, 10]
                    Input: 784 features
                    Hidden 1: 256 neurons
                    Hidden 2: 128 neurons
                    Output: 10 classes
        """
        self.weights = []
        self.biases = []
        
        # Initialize weights for each layer
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward(self, X):
        """Forward pass through the network."""
        self.activations = [X]
        self.z_values = []
        
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(a, w) + b
            self.z_values.append(z)
            
            # Use ReLU for hidden layers, Softmax for output
            if i < len(self.weights) - 1:
                a = self.relu(z)
            else:
                a = self.softmax(z)
            
            self.activations.append(a)
        
        return a

# Example
nn = NeuralNetwork([784, 256, 128, 10])
X = np.random.randn(32, 784)  # Batch of 32 images
output = nn.forward(X)
print(f"Output shape: {output.shape}")  # (32, 10)
print(f"Sum of probabilities (should be 1): {output[0].sum():.4f}")
```

### 4. Loss Functions

```python
"""
LOSS FUNCTIONS
==============
Measure how wrong our predictions are. The goal of training is to minimize loss.

Common Loss Functions:
1. MSE (Mean Squared Error) - For regression
2. Cross-Entropy - For classification
"""

def mean_squared_error(y_true, y_pred):
    """
    MSE = (1/n) Σ(y - ŷ)²
    
    Used for regression tasks.
    Heavily penalizes large errors (due to squaring).
    """
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy_loss(y_true, y_pred, epsilon=1e-15):
    """
    CE = -Σ y_true * log(y_pred)
    
    Used for classification tasks.
    y_true: one-hot encoded labels
    y_pred: predicted probabilities
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

# Example
y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # One-hot encoded
y_pred_good = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9]])
y_pred_bad = np.array([[0.33, 0.33, 0.34], [0.33, 0.34, 0.33], [0.34, 0.33, 0.33]])

print(f"Good predictions loss: {cross_entropy_loss(y_true, y_pred_good):.4f}")
print(f"Bad predictions loss: {cross_entropy_loss(y_true, y_pred_bad):.4f}")
```

### 5. Backpropagation

```python
"""
BACKPROPAGATION
===============
The algorithm for computing gradients of the loss with respect to weights.
Uses the chain rule to propagate errors backward through the network.

Key Idea:
∂Loss/∂w = ∂Loss/∂output × ∂output/∂z × ∂z/∂w

Steps:
1. Forward pass: Compute and store all activations
2. Compute output error: δ_output = ŷ - y (for softmax + cross-entropy)
3. Backpropagate error: δ_hidden = δ_next × W_next^T × activation_derivative
4. Compute gradients: ∂Loss/∂W = a_prev^T × δ
"""

def relu_derivative(z):
    """Derivative of ReLU: 1 if z > 0, else 0"""
    return (z > 0).astype(float)

def backward(self, X, y_true, learning_rate=0.01):
    """Backpropagation algorithm."""
    m = X.shape[0]  # Batch size
    
    # Output layer error (for softmax + cross-entropy, this simplifies nicely!)
    delta = self.activations[-1] - y_true  # ŷ - y
    
    gradients_w = []
    gradients_b = []
    
    # Backpropagate through layers
    for i in reversed(range(len(self.weights))):
        # Gradient for weights and biases
        dw = np.dot(self.activations[i].T, delta) / m
        db = np.sum(delta, axis=0, keepdims=True) / m
        
        gradients_w.insert(0, dw)
        gradients_b.insert(0, db)
        
        # Propagate error to previous layer (if not first layer)
        if i > 0:
            delta = np.dot(delta, self.weights[i].T) * relu_derivative(self.z_values[i-1])
    
    # Update weights
    for i in range(len(self.weights)):
        self.weights[i] -= learning_rate * gradients_w[i]
        self.biases[i] -= learning_rate * gradients_b[i]
```

### 6. Complete Neural Network from Scratch

```python
"""
COMPLETE NEURAL NETWORK IMPLEMENTATION
======================================
A fully working neural network for classification.
"""

import numpy as np

class NeuralNetworkComplete:
    def __init__(self, layer_sizes):
        self.layer_sizes = layer_sizes
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        return (z > 0).astype(float)
    
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    def forward(self, X):
        self.activations = [X]
        self.z_values = []
        
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(a, w) + b
            self.z_values.append(z)
            
            if i < len(self.weights) - 1:
                a = self.relu(z)
            else:
                a = self.softmax(z)
            
            self.activations.append(a)
        
        return a
    
    def compute_loss(self, y_true, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    
    def backward(self, y_true, learning_rate):
        m = y_true.shape[0]
        
        delta = self.activations[-1] - y_true
        
        for i in reversed(range(len(self.weights))):
            dw = np.dot(self.activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i-1])
            
            self.weights[i] -= learning_rate * dw
            self.biases[i] -= learning_rate * db
    
    def train(self, X, y, epochs, learning_rate, batch_size=32, verbose=True):
        """Train the network using mini-batch gradient descent."""
        history = {'loss': [], 'accuracy': []}
        n_samples = X.shape[0]
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                # Forward pass
                y_pred = self.forward(X_batch)
                
                # Backward pass
                self.backward(y_batch, learning_rate)
            
            # Compute metrics on full dataset
            y_pred_full = self.forward(X)
            loss = self.compute_loss(y, y_pred_full)
            accuracy = np.mean(np.argmax(y_pred_full, axis=1) == np.argmax(y, axis=1))
            
            history['loss'].append(loss)
            history['accuracy'].append(accuracy)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return history

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)


# Usage Example with MNIST-like data
if __name__ == "__main__":
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    # Load data
    digits = load_digits()
    X, y = digits.data, digits.target
    
    # Preprocess
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # One-hot encode labels
    y_onehot = np.zeros((y.shape[0], 10))
    y_onehot[np.arange(y.shape[0]), y] = 1
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2)
    
    # Create and train network
    nn = NeuralNetworkComplete([64, 128, 64, 10])
    history = nn.train(X_train, y_train, epochs=100, learning_rate=0.1, batch_size=32)
    
    # Evaluate
    y_pred = nn.predict(X_test)
    y_true = np.argmax(y_test, axis=1)
    accuracy = np.mean(y_pred == y_true)
    print(f"\nTest Accuracy: {accuracy:.4f}")
```

---

## 🔧 Using PyTorch

```python
"""
NEURAL NETWORK WITH PYTORCH
===========================
Building the same network using PyTorch framework.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

class NeuralNetworkPyTorch(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

# Training loop
def train_pytorch(model, train_loader, criterion, optimizer, epochs):
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, '
                  f'Accuracy: {100 * correct / total:.2f}%')

# Example usage
# model = NeuralNetworkPyTorch(input_size=784, hidden_sizes=[256, 128], output_size=10)
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# train_pytorch(model, train_loader, criterion, optimizer, epochs=50)
```

---

## 📖 Resources

### Tutorials
- [3Blue1Brown - Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [PyTorch Official Tutorials](https://pytorch.org/tutorials/)

### Books
- "Deep Learning" by Ian Goodfellow
- "Neural Networks and Deep Learning" by Michael Nielsen (free online)

---

## ✅ Checklist

Before moving on:

- [ ] Understand what a neuron/perceptron does
- [ ] Know the purpose of different activation functions
- [ ] Implement forward propagation
- [ ] Understand loss functions (MSE, Cross-Entropy)
- [ ] Implement backpropagation
- [ ] Build a neural network from scratch
- [ ] Use PyTorch to build and train networks

---

## ➡️ Next Steps

Proceed to:
- [02-cnn-computer-vision](../02-cnn-computer-vision/) - Convolutional Neural Networks
