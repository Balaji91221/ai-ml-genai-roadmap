<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# Attention Mechanisms

> **Author:** Kelavath Balaji Naik

<div align="center">

![Attention](https://img.shields.io/badge/Module-Attention-orange)
![Level](https://img.shields.io/badge/Level-Intermediate/Advanced-yellow)
![Time](https://img.shields.io/badge/Time-1.5%20weeks-blue)

**Master the mechanism that revolutionized NLP and powers modern AI**

</div>

---

## 📋 Overview

**What is Attention?**

Attention is a mechanism that allows neural networks to focus on relevant parts of the input when producing an output. Instead of compressing all information into a fixed-size vector, attention creates dynamic connections between input and output positions.

> "Attention Is All You Need" - Vaswani et al. (2017)

---

## 🎯 Why Attention?

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    THE PROBLEM WITH SEQ2SEQ (RNN/LSTM)                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Traditional Encoder-Decoder (without attention):                          │
│  ─────────────────────────────────────────────────                         │
│                                                                             │
│    Input: "The cat sat on the mat"                                         │
│                                                                             │
│    ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐                          │
│    │The│──►│cat│──►│sat│──►│on │──►│the│──►│mat│──► [context]             │
│    └───┘   └───┘   └───┘   └───┘   └───┘   └───┘      vector               │
│                                                          │                  │
│                                                          ▼                  │
│                              BOTTLENECK: All info squeezed into one vector! │
│                                                          │                  │
│                                                          ▼                  │
│                                  [context] ──► Decoder ──► Output          │
│                                                                             │
│  Problems:                                                                 │
│    ✗ Information loss for long sequences                                   │
│    ✗ No direct access to individual input tokens                           │
│    ✗ Gradient vanishing through long chains                                │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                    THE SOLUTION: ATTENTION                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  With Attention:                                                           │
│  ─────────────────                                                         │
│                                                                             │
│    ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐   ┌───┐                          │
│    │The│   │cat│   │sat│   │on │   │the│   │mat│                          │
│    └─┬─┘   └─┬─┘   └─┬─┘   └─┬─┘   └─┬─┘   └─┬─┘                          │
│      │       │       │       │       │       │                              │
│      │       │       │       │       │       │                              │
│      ▼       ▼       ▼       ▼       ▼       ▼                              │
│    ┌─────────────────────────────────────────────┐                         │
│    │         A T T E N T I O N   S C O R E S     │                         │
│    │     (dynamic weights based on relevance)     │                         │
│    └─────────────────────────────────────────────┘                         │
│                         │                                                   │
│                         ▼                                                   │
│               Weighted sum of all inputs                                   │
│                         │                                                   │
│                         ▼                                                   │
│                      Decoder                                               │
│                                                                             │
│  Benefits:                                                                 │
│    ✓ Direct access to ALL input positions                                  │
│    ✓ Dynamic focus on relevant parts                                       │
│    ✓ Solves long-range dependency problem                                  │
│    ✓ Parallelizable (unlike RNNs)                                          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand different types of attention mechanisms
- Implement scaled dot-product attention from scratch
- Build multi-head attention
- Understand self-attention vs cross-attention
- Apply attention to various NLP tasks

---

## 🔑 Query, Key, Value (Q, K, V)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    THE QKV INTUITION                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Analogy: Library Search System                                            │
│  ──────────────────────────────────                                        │
│                                                                             │
│    📖 Books in library (Values - V)                                        │
│    🏷️  Book labels/index cards (Keys - K)                                   │
│    🔍 Your search query (Query - Q)                                        │
│                                                                             │
│    Search Process:                                                         │
│    1. You have a Query (what you're looking for)                           │
│    2. Compare Query with Keys (index cards) to find relevance              │
│    3. Use relevance scores to retrieve weighted Values (actual content)    │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  In Transformers:                                                          │
│  ────────────────                                                          │
│                                                                             │
│    Input sequence: ["The", "cat", "sat"]                                   │
│                         │                                                  │
│                         ▼                                                  │
│    ┌──────────────────────────────────────────────────────┐               │
│    │              Embedding Layer                          │               │
│    │         X = [x₁, x₂, x₃] (d_model dim each)          │               │
│    └──────────────────────────────────────────────────────┘               │
│                         │                                                  │
│           ┌─────────────┼─────────────┐                                   │
│           ▼             ▼             ▼                                   │
│      ┌─────────┐   ┌─────────┐   ┌─────────┐                             │
│      │  W_Q    │   │  W_K    │   │  W_V    │   (Learned weight matrices) │
│      │(d×d_k)  │   │(d×d_k)  │   │(d×d_v)  │                             │
│      └────┬────┘   └────┬────┘   └────┬────┘                             │
│           ▼             ▼             ▼                                   │
│      ┌─────────┐   ┌─────────┐   ┌─────────┐                             │
│      │ Query   │   │  Key    │   │ Value   │                             │
│      │Q = X·W_Q│   │K = X·W_K│   │V = X·W_V│                             │
│      └─────────┘   └─────────┘   └─────────┘                             │
│                                                                             │
│  Shapes:                                                                   │
│    X:     (seq_len, d_model)                                              │
│    W_Q:   (d_model, d_k)                                                  │
│    W_K:   (d_model, d_k)                                                  │
│    W_V:   (d_model, d_v)                                                  │
│    Q, K:  (seq_len, d_k)                                                  │
│    V:     (seq_len, d_v)                                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📐 Scaled Dot-Product Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SCALED DOT-PRODUCT ATTENTION                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Formula:                                                                  │
│  ────────                                                                  │
│                         ┌─────────────────────────────────┐                │
│                         │                                 │                │
│                         │   Attention(Q, K, V) =          │                │
│                         │                                 │                │
│                         │              Q · Kᵀ             │                │
│                         │   softmax( ────────── ) · V     │                │
│                         │              √d_k               │                │
│                         │                                 │                │
│                         └─────────────────────────────────┘                │
│                                                                             │
│  Step-by-Step Computation:                                                 │
│  ─────────────────────────                                                 │
│                                                                             │
│  Step 1: Compute Attention Scores                                          │
│                                                                             │
│    Q (3×4)            Kᵀ (4×3)              Scores (3×3)                   │
│    ┌─────────────┐    ┌─────────────┐       ┌─────────────┐               │
│    │ q₁         │    │ k₁  k₂  k₃ │       │ s₁₁ s₁₂ s₁₃│               │
│    │ q₂         │  · │             │   =   │ s₂₁ s₂₂ s₂₃│               │
│    │ q₃         │    │             │       │ s₃₁ s₃₂ s₃₃│               │
│    └─────────────┘    └─────────────┘       └─────────────┘               │
│                                                                             │
│    sᵢⱼ = qᵢ · kⱼ  (dot product = similarity)                              │
│                                                                             │
│  Step 2: Scale by √d_k                                                     │
│                                                                             │
│    Why scale? Large d_k → large dot products → softmax saturates           │
│                                                                             │
│    Scores_scaled = Scores / √d_k                                           │
│                                                                             │
│    Example: d_k = 64 → √64 = 8                                             │
│    [16, 24, 8] / 8 = [2, 3, 1]                                             │
│                                                                             │
│  Step 3: Apply Softmax (row-wise)                                          │
│                                                                             │
│    Attention_weights = softmax(Scores_scaled)                              │
│                                                                             │
│    ┌───────────────────┐                                                   │
│    │ 0.2  0.7  0.1    │  Each row sums to 1                               │
│    │ 0.1  0.1  0.8    │  (probability distribution)                        │
│    │ 0.5  0.3  0.2    │                                                    │
│    └───────────────────┘                                                   │
│                                                                             │
│  Step 4: Weighted Sum of Values                                            │
│                                                                             │
│    Weights (3×3)      V (3×4)              Output (3×4)                    │
│    ┌─────────────┐    ┌─────────────┐      ┌─────────────┐                │
│    │ 0.2 0.7 0.1│    │ v₁          │      │ 0.2v₁+0.7v₂+│                │
│    │ 0.1 0.1 0.8│  · │ v₂          │  =   │ 0.1v₃       │                │
│    │ 0.5 0.3 0.2│    │ v₃          │      │ ...         │                │
│    └─────────────┘    └─────────────┘      └─────────────┘                │
│                                                                             │
│    Each output row is weighted combination of all value vectors!           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🎭 Attention Visualization Example

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    ATTENTION IN ACTION                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Sentence: "The cat sat on the mat"                                        │
│  Query position: "sat" (What should "sat" attend to?)                      │
│                                                                             │
│           The    cat    sat    on     the    mat                           │
│            │      │      │      │      │      │                            │
│            ▼      ▼      ▼      ▼      ▼      ▼                            │
│          ┌────┬────┬────┬────┬────┬────┐                                  │
│    sat → │0.05│0.40│1.00│0.10│0.05│0.15│ ← Attention weights              │
│          └────┴────┴────┴────┴────┴────┘                                  │
│                  ▲                   ▲                                     │
│                  │                   │                                     │
│            High attention      Moderate attention                          │
│             (subject)          (location context)                          │
│                                                                             │
│  Visualization (attention heatmap):                                        │
│  ──────────────────────────────────                                        │
│                                                                             │
│         The   cat   sat   on    the   mat                                  │
│        ┌─────────────────────────────────┐                                 │
│   The  │  ██   ░░   ░░   ░░   ██   ░░   │                                 │
│   cat  │  ░░   ██   ▓▓   ░░   ░░   ░░   │                                 │
│   sat  │  ░░   ▓▓   ██   ░░   ░░   ▒▒   │                                 │
│   on   │  ░░   ░░   ▒▒   ██   ▒▒   ▓▓   │                                 │
│   the  │  ██   ░░   ░░   ▒▒   ██   ▓▓   │                                 │
│   mat  │  ░░   ░░   ▒▒   ▓▓   ▓▓   ██   │                                 │
│        └─────────────────────────────────┘                                 │
│                                                                             │
│   Legend: ██ = high attention, ▓▓ = medium, ▒▒ = low, ░░ = very low       │
│                                                                             │
│   Diagonal = self-attention (always high)                                  │
│   Off-diagonal = cross-token relationships                                 │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Multi-Head Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MULTI-HEAD ATTENTION                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Idea: Instead of one attention, use h parallel attention "heads"          │
│        Each head can learn different relationships!                        │
│                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────┐ │
│  │                                                                        │ │
│  │                          Input (Q, K, V)                              │ │
│  │                               │                                        │ │
│  │          ┌────────────────────┼────────────────────┐                  │ │
│  │          ▼                    ▼                    ▼                  │ │
│  │    ┌──────────┐         ┌──────────┐         ┌──────────┐            │ │
│  │    │  Head 1  │         │  Head 2  │   ...   │  Head h  │            │ │
│  │    │ (W_Q¹,   │         │ (W_Q²,   │         │ (W_Qʰ,   │            │ │
│  │    │  W_K¹,   │         │  W_K²,   │         │  W_Kʰ,   │            │ │
│  │    │  W_V¹)   │         │  W_V²)   │         │  W_Vʰ)   │            │ │
│  │    └────┬─────┘         └────┬─────┘         └────┬─────┘            │ │
│  │         │                    │                    │                   │ │
│  │         ▼                    ▼                    ▼                   │ │
│  │    ┌──────────┐         ┌──────────┐         ┌──────────┐            │ │
│  │    │ Attention│         │ Attention│         │ Attention│            │ │
│  │    │(d_model/h│         │(d_model/h│         │(d_model/h│            │ │
│  │    │   dim)   │         │   dim)   │         │   dim)   │            │ │
│  │    └────┬─────┘         └────┬─────┘         └────┬─────┘            │ │
│  │         │                    │                    │                   │ │
│  │         └────────────────────┼────────────────────┘                   │ │
│  │                              │                                        │ │
│  │                              ▼                                        │ │
│  │                     ┌────────────────┐                                │ │
│  │                     │   Concatenate  │                                │ │
│  │                     │  all heads     │                                │ │
│  │                     └───────┬────────┘                                │ │
│  │                             │                                         │ │
│  │                             ▼                                         │ │
│  │                     ┌────────────────┐                                │ │
│  │                     │  Linear (W_O)  │                                │ │
│  │                     │ (h*d_v → d_model)│                              │ │
│  │                     └───────┬────────┘                                │ │
│  │                             │                                         │ │
│  │                             ▼                                         │ │
│  │                     Multi-Head Output                                 │ │
│  │                     (d_model dim)                                     │ │
│  │                                                                        │ │
│  └───────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  Parameters:                                                               │
│    d_model = 512, h = 8 heads                                             │
│    d_k = d_v = d_model / h = 64 per head                                  │
│                                                                             │
│  What each head might learn:                                               │
│    Head 1: Syntactic relationships (subject-verb)                          │
│    Head 2: Coreference (pronouns to nouns)                                 │
│    Head 3: Positional patterns (adjacent words)                            │
│    Head 4: Semantic similarity                                             │
│    ...                                                                     │
│                                                                             │
│  Formula:                                                                  │
│    MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) · W_O                   │
│    where headᵢ = Attention(Q·W_Qⁱ, K·W_Kⁱ, V·W_Vⁱ)                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🎭 Self-Attention vs Cross-Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    SELF-ATTENTION vs CROSS-ATTENTION                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  SELF-ATTENTION (Encoder, Decoder self-attention):                         │
│  ─────────────────────────────────────────────────                         │
│    Q, K, V all come from the SAME sequence                                 │
│                                                                             │
│    Input: "The cat sat"                                                    │
│                │                                                           │
│                ▼                                                           │
│    ┌───────────────────────┐                                              │
│    │ Q = X · W_Q          │                                              │
│    │ K = X · W_K          │  ◄── Same input X for all                    │
│    │ V = X · W_V          │                                              │
│    └───────────────────────┘                                              │
│                │                                                           │
│                ▼                                                           │
│    Each token attends to ALL tokens in same sequence                       │
│    (including itself)                                                      │
│                                                                             │
│    Use case: Understanding relationships within a sentence                 │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  CROSS-ATTENTION (Encoder-Decoder attention):                              │
│  ─────────────────────────────────────────────                             │
│    Q from one sequence, K and V from ANOTHER sequence                      │
│                                                                             │
│    Encoder output: "Le chat assis"                                         │
│    Decoder input: "The cat"                                                │
│                                                                             │
│    ┌───────────────────────────────────────┐                              │
│    │ Q = Decoder_hidden · W_Q             │                              │
│    │ K = Encoder_output · W_K             │  ◄── Different sources!      │
│    │ V = Encoder_output · W_V             │                              │
│    └───────────────────────────────────────┘                              │
│                │                                                           │
│                ▼                                                           │
│    Decoder queries attend to all encoder positions                         │
│                                                                             │
│    Use case: Translation, where decoder needs to look at source            │
│                                                                             │
│    Translation example:                                                    │
│                                                                             │
│       Encoder (French): "Le   chat  est   assis"                          │
│                          │     │     │      │                             │
│                          ▼     ▼     ▼      ▼                             │
│                     ┌──────────────────────────┐                          │
│                     │     Attention Scores      │                          │
│                     └──────────────────────────┘                          │
│                               ▲    ▲                                      │
│                               │    │                                      │
│       Decoder (English):   "The"  "cat"                                   │
│                                                                             │
│    "The" attends strongly to "Le"                                          │
│    "cat" attends strongly to "chat"                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🎭 Causal (Masked) Self-Attention

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CAUSAL MASKING (For Autoregressive Models)               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem: During generation, we can't look at future tokens!               │
│  Solution: Mask future positions in attention scores                       │
│                                                                             │
│  Unmasked Attention Scores:           Causal Mask:                         │
│                                                                             │
│       I     love   cats   .              I    love  cats    .              │
│      ┌───────────────────────┐         ┌───────────────────────┐          │
│   I  │ 0.5   0.3   0.1  0.1 │      I  │  1    -∞    -∞    -∞  │          │
│  love│ 0.2   0.4   0.2  0.2 │  +   love│  1     1    -∞    -∞  │          │
│  cats│ 0.1   0.3   0.4  0.2 │      cats│  1     1     1    -∞  │          │
│   .  │ 0.1   0.2   0.3  0.4 │       .  │  1     1     1     1  │          │
│      └───────────────────────┘         └───────────────────────┘          │
│                                                                             │
│                        ║                                                   │
│                        ▼                                                   │
│                                                                             │
│         Masked Attention Scores (before softmax):                          │
│                                                                             │
│               I     love   cats   .                                        │
│              ┌───────────────────────┐                                    │
│           I  │ 0.5   -∞    -∞    -∞  │                                    │
│          love│ 0.2   0.4   -∞    -∞  │                                    │
│          cats│ 0.1   0.3   0.4   -∞  │                                    │
│           .  │ 0.1   0.2   0.3   0.4 │                                    │
│              └───────────────────────┘                                    │
│                        ║                                                   │
│                        ▼                                                   │
│                                                                             │
│         After Softmax (rows sum to 1):                                     │
│                                                                             │
│               I     love   cats   .                                        │
│              ┌───────────────────────┐                                    │
│           I  │ 1.0   0.0   0.0   0.0 │  ← "I" only sees itself           │
│          love│ 0.33  0.67  0.0   0.0 │  ← "love" sees "I" and itself     │
│          cats│ 0.17  0.33  0.50  0.0 │  ← "cats" sees I, love, cats      │
│           .  │ 0.10  0.20  0.30  0.40│  ← "." sees everything            │
│              └───────────────────────┘                                    │
│                                                                             │
│  This is how GPT generates text one token at a time!                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 💻 Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    """
    Scaled Dot-Product Attention
    
    Attention(Q, K, V) = softmax(QK^T / √d_k) V
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: (batch, seq_len, d_k)
            key: (batch, seq_len, d_k)
            value: (batch, seq_len, d_v)
            mask: Optional mask tensor
        
        Returns:
            output: (batch, seq_len, d_v)
            attention_weights: (batch, seq_len, seq_len)
        """
        d_k = query.size(-1)
        
        # Step 1: Compute attention scores
        # Q @ K^T -> (batch, seq_len, seq_len)
        scores = torch.matmul(query, key.transpose(-2, -1))
        
        # Step 2: Scale by sqrt(d_k)
        scores = scores / math.sqrt(d_k)
        
        # Step 3: Apply mask (optional)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Step 4: Softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Step 5: Weighted sum of values
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention
    
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_O
    where head_i = Attention(Q W_Q^i, K W_K^i, V W_V^i)
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections for Q, K, V, and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention(dropout)
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.W_q(query)  # (batch, seq_len, d_model)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # Reshape for multi-head: (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        output, attention_weights = self.attention(Q, K, V, mask)
        
        # Concatenate heads: (batch, seq_len, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Final linear projection
        output = self.W_o(output)
        
        return output, attention_weights


# Example usage
d_model = 512
num_heads = 8
seq_len = 10
batch_size = 2

mha = MultiHeadAttention(d_model, num_heads)

# Self-attention: Q, K, V all from same input
x = torch.randn(batch_size, seq_len, d_model)
output, weights = mha(x, x, x)
print(f"Output shape: {output.shape}")  # (2, 10, 512)
print(f"Attention weights shape: {weights.shape}")  # (2, 8, 10, 10)

# Create causal mask for autoregressive attention
def create_causal_mask(seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

causal_mask = create_causal_mask(seq_len)
output_masked, _ = mha(x, x, x, mask=causal_mask)
```

---

## 📚 Resources

### Notebooks
| Topic | Description | Notebook |
|-------|-------------|----------|
| Attention Basics | Scaled dot-product attention | [01_attention_basics.ipynb](./notebooks/01_attention_basics.ipynb) |
| Multi-Head Attention | Implementation from scratch | [02_multi_head.ipynb](./notebooks/02_multi_head.ipynb) |
| Attention Visualization | Visualizing attention patterns | [03_visualization.ipynb](./notebooks/03_visualization.ipynb) |

### Papers
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)](https://arxiv.org/abs/1409.0473)

---

<div align="center">

**[← Previous: Prompt Engineering](../03-prompt-engineering/README.md)** | **[Next: RAG →](../04-rag/README.md)**

</div>
