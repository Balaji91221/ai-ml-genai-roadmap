<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# Transformer Architecture Deep Dive

<div align="center">

![Transformers](https://img.shields.io/badge/Module-Transformers-green)
![Level](https://img.shields.io/badge/Level-Intermediate/Advanced-orange)
![Time](https://img.shields.io/badge/Time-2%20weeks-blue)

**Understand the architecture that powers modern AI**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand self-attention mechanism in detail
- Implement transformer components from scratch
- Know the differences between encoder and decoder architectures
- Understand how BERT, GPT, and T5 work

---

## 🏗️ Complete Transformer Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TRANSFORMER ARCHITECTURE (Encoder-Decoder)               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│         ENCODER                                    DECODER                  │
│    (Processes Input)                          (Generates Output)            │
│                                                                             │
│    ┌─────────────────┐                        ┌─────────────────┐          │
│    │  Input Embedding │                        │ Output Embedding│          │
│    │  + Positional   │                        │  + Positional   │          │
│    │    Encoding     │                        │    Encoding     │          │
│    └────────┬────────┘                        └────────┬────────┘          │
│             │                                          │                    │
│             ▼                                          ▼                    │
│    ┌─────────────────┐                        ┌─────────────────┐          │
│    │                 │                        │ Masked Multi-   │          │
│    │   Multi-Head    │                        │ Head Self-      │          │
│    │  Self-Attention │                        │ Attention       │          │
│    │                 │                        │ (Causal)        │          │
│    └────────┬────────┘                        └────────┬────────┘          │
│             │                                          │                    │
│    ┌────────┴────────┐                        ┌────────┴────────┐          │
│    │  Add & Norm     │                        │  Add & Norm     │          │
│    └────────┬────────┘                        └────────┬────────┘          │
│             │                                          │                    │
│             │                                          ▼                    │
│             │                                 ┌─────────────────┐          │
│             │                                 │   Multi-Head    │          │
│             │                                 │ Cross-Attention │◄─────┐   │
│             │                                 │  (Encoder-      │      │   │
│             │─────────────────────────────────│   Decoder)      │      │   │
│             │         K, V from Encoder       └────────┬────────┘      │   │
│             │                                          │               │   │
│             │                                 ┌────────┴────────┐      │   │
│             │                                 │  Add & Norm     │      │   │
│             │                                 └────────┬────────┘      │   │
│             │                                          │               │   │
│             ▼                                          ▼               │   │
│    ┌─────────────────┐                        ┌─────────────────┐      │   │
│    │  Feed-Forward   │                        │  Feed-Forward   │      │   │
│    │    Network      │                        │    Network      │      │   │
│    └────────┬────────┘                        └────────┬────────┘      │   │
│             │                                          │               │   │
│    ┌────────┴────────┐                        ┌────────┴────────┐      │   │
│    │  Add & Norm     │                        │  Add & Norm     │      │   │
│    └────────┬────────┘                        └────────┬────────┘      │   │
│             │                                          │               │   │
│             │         ×N Layers                        │   ×N Layers   │   │
│    └────────┼────────┘                        └────────┼────────┘      │   │
│             │                                          │               │   │
│             │                                          ▼               │   │
│             │                                 ┌─────────────────┐      │   │
│    Encoder Output ────────────────────────────│     Linear      │      │   │
│    (for Cross-Attention)                      │    + Softmax    │      │   │
│                                               └────────┬────────┘      │   │
│                                                        │               │   │
│                                                        ▼               │   │
│                                                  Output Tokens         │   │
│                                               (Auto-regressive) ───────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📍 Positional Encoding

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    POSITIONAL ENCODING                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Why needed? Self-attention is permutation invariant!                      │
│  Without position info: "cat sat mat" = "mat sat cat" (same attention)     │
│                                                                             │
│  Solution: Add position information to embeddings                          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Sinusoidal Positional Encoding (Original Transformer)              │   │
│  │                                                                      │   │
│  │  PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))                      │   │
│  │  PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))                      │   │
│  │                                                                      │   │
│  │  pos = position in sequence (0, 1, 2, ...)                          │   │
│  │  i = dimension index                                                 │   │
│  │  d_model = embedding dimension (e.g., 512)                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Visualization (d_model = 8):                                              │
│                                                                             │
│         dim0   dim1   dim2   dim3   dim4   dim5   dim6   dim7             │
│         (sin)  (cos)  (sin)  (cos)  (sin)  (cos)  (sin)  (cos)            │
│        ──────────────────────────────────────────────────────────          │
│  pos=0 │ 0.00   1.00   0.00   1.00   0.00   1.00   0.00   1.00 │          │
│  pos=1 │ 0.84   0.54   0.16   0.99   0.03   1.00   0.01   1.00 │          │
│  pos=2 │ 0.91  -0.42   0.31   0.95   0.06   1.00   0.01   1.00 │          │
│  pos=3 │ 0.14  -0.99   0.46   0.89   0.09   1.00   0.02   1.00 │          │
│  pos=4 │-0.76  -0.65   0.59   0.81   0.12   0.99   0.02   1.00 │          │
│        ──────────────────────────────────────────────────────────          │
│                                                                             │
│  Properties:                                                               │
│    ✓ Unique encoding for each position                                     │
│    ✓ Can extrapolate to longer sequences than seen in training            │
│    ✓ Relative positions: PE(pos+k) can be linear function of PE(pos)      │
│                                                                             │
│  Final Input = Token Embedding + Positional Encoding                       │
│                                                                             │
│    Token:    [0.2, 0.5, -0.1, ...]   (learned)                            │
│              +                                                              │
│    Position: [0.84, 0.54, 0.16, ...] (fixed or learned)                   │
│              =                                                              │
│    Input:    [1.04, 1.04, 0.06, ...]                                       │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  Modern Alternatives:                                                      │
│    • RoPE (Rotary Position Embedding) - LLaMA, Mistral                    │
│    • ALiBi (Attention with Linear Biases) - BLOOM                         │
│    • Learned Absolute Positions - BERT, GPT-2                             │
│    • Relative Position Embeddings - T5, DeBERTa                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Layer Normalization and Residual Connections

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LAYER NORM + RESIDUAL CONNECTIONS                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  RESIDUAL CONNECTION (Skip Connection):                                    │
│  ──────────────────────────────────────                                    │
│                                                                             │
│  Why? Deep networks suffer from vanishing gradients                        │
│  Solution: Add input directly to output → gradients flow easier            │
│                                                                             │
│                    ┌───────────────────┐                                   │
│         x ────────►│  Sub-Layer        │                                   │
│         │          │  (Attention/FFN)  │                                   │
│         │          └─────────┬─────────┘                                   │
│         │                    │                                              │
│         │            sublayer_output                                        │
│         │                    │                                              │
│         │                    ▼                                              │
│         └──────────────►(  +  )                                            │
│                              │                                              │
│                              ▼                                              │
│                      output = x + sublayer_output                          │
│                                                                             │
│  LAYER NORMALIZATION:                                                      │
│  ────────────────────                                                      │
│                                                                             │
│  Normalizes across feature dimension (not batch)                           │
│                                                                             │
│    LayerNorm(x) = γ · (x - μ) / √(σ² + ε) + β                             │
│                                                                             │
│    μ = mean across features                                                │
│    σ² = variance across features                                           │
│    γ, β = learnable scale and shift                                        │
│                                                                             │
│  Example (d_model = 4):                                                    │
│                                                                             │
│    Input x:    [2.0, 4.0, 6.0, 8.0]                                       │
│    Mean μ:     5.0                                                         │
│    Variance:   5.0                                                         │
│    Normalized: [-1.34, -0.45, 0.45, 1.34]                                 │
│    With γ, β:  [-1.34γ + β, -0.45γ + β, 0.45γ + β, 1.34γ + β]            │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  TRANSFORMER SUB-LAYER PATTERN:                                            │
│                                                                             │
│  Original (Post-LN):              Pre-LN (More stable):                    │
│                                                                             │
│       x                                x                                   │
│       │                                │                                   │
│       ▼                                ▼                                   │
│  ┌─────────┐                      ┌─────────┐                              │
│  │SubLayer │                      │LayerNorm│                              │
│  └────┬────┘                      └────┬────┘                              │
│       │                                │                                   │
│       ▼                                ▼                                   │
│   (Add x)                         ┌─────────┐                              │
│       │                           │SubLayer │                              │
│       ▼                           └────┬────┘                              │
│  ┌─────────┐                           │                                   │
│  │LayerNorm│                       (Add x)                                 │
│  └────┬────┘                           │                                   │
│       │                                ▼                                   │
│       ▼                             output                                 │
│    output                                                                  │
│                                                                             │
│  Pre-LN is now standard (LLaMA, GPT-3, etc.) - more training stable       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🆚 BERT vs GPT Architecture Comparison

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    BERT vs GPT ARCHITECTURE COMPARISON                      │
├────────────────────────────────┬────────────────────────────────────────────┤
│            BERT                │                GPT                         │
│    (Bidirectional Encoder)     │    (Unidirectional Decoder)               │
├────────────────────────────────┼────────────────────────────────────────────┤
│                                │                                            │
│  Architecture: Encoder Only    │  Architecture: Decoder Only                │
│                                │                                            │
│    "The [MASK] sat"            │    "The cat"                               │
│         │   │   │              │         │   │                              │
│         ▼   ▼   ▼              │         ▼   ▼                              │
│    ┌────────────────┐          │    ┌─────────────┐                        │
│    │   Bi-directional│          │    │ Left-to-right│                       │
│    │   Self-Attention│          │    │ Self-Attention│                      │
│    │   (sees all)    │          │    │ (causal mask)│                       │
│    └────────────────┘          │    └─────────────┘                        │
│                                │                                            │
│  Attention Pattern:            │  Attention Pattern:                        │
│  ┌─────────────┐               │  ┌─────────────┐                          │
│  │ The ███████ │               │  │ The █░░░░░░ │                          │
│  │ cat ███████ │               │  │ cat ██░░░░░ │                          │
│  │ sat ███████ │               │  │ sat ███░░░░ │                          │
│  └─────────────┘               │  └─────────────┘                          │
│  (attends everywhere)          │  (attends left only)                      │
│                                │                                            │
├────────────────────────────────┼────────────────────────────────────────────┤
│                                │                                            │
│  Pre-training Objective:       │  Pre-training Objective:                   │
│  ─────────────────────         │  ─────────────────────                     │
│  • Masked Language Model (MLM) │  • Next Token Prediction                   │
│    "The [MASK] sat on mat"     │    "The cat" → "sat"                      │
│    Predict: "cat"              │    "The cat sat" → "on"                   │
│                                │                                            │
│  • Next Sentence Prediction    │  • Auto-regressive                        │
│    (NSP) - optional            │    Generation                              │
│                                │                                            │
├────────────────────────────────┼────────────────────────────────────────────┤
│                                │                                            │
│  Best For:                     │  Best For:                                 │
│  ─────────                     │  ─────────                                 │
│  • Classification              │  • Text Generation                         │
│  • Named Entity Recognition    │  • Completion                              │
│  • Question Answering          │  • Conversation                            │
│  • Sentence Similarity         │  • Code Generation                         │
│  • Token Classification        │  • Instruction Following                   │
│                                │                                            │
├────────────────────────────────┼────────────────────────────────────────────┤
│                                │                                            │
│  Example Models:               │  Example Models:                           │
│  ───────────────               │  ───────────────                           │
│  • BERT (Google)               │  • GPT-2, GPT-3, GPT-4 (OpenAI)           │
│  • RoBERTa (Meta)              │  • LLaMA (Meta)                            │
│  • ALBERT (Google)             │  • Mistral, Mixtral                        │
│  • DistilBERT                  │  • Claude (Anthropic)                      │
│  • DeBERTa (Microsoft)         │  • PaLM, Gemini (Google)                   │
│                                │                                            │
└────────────────────────────────┴────────────────────────────────────────────┘
```

---

## 🌳 Transformer Variants Family Tree

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TRANSFORMER FAMILY TREE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│                         ┌─────────────────────┐                            │
│                         │    Transformer      │                            │
│                         │  (Vaswani 2017)     │                            │
│                         │  Encoder-Decoder    │                            │
│                         └──────────┬──────────┘                            │
│                                    │                                        │
│            ┌───────────────────────┼───────────────────────┐               │
│            │                       │                       │               │
│            ▼                       ▼                       ▼               │
│   ┌────────────────┐     ┌────────────────┐     ┌────────────────┐        │
│   │  ENCODER-ONLY  │     │ENCODER-DECODER │     │  DECODER-ONLY  │        │
│   │ (Bidirectional)│     │  (Seq2Seq)     │     │(Auto-regressive)│        │
│   └───────┬────────┘     └───────┬────────┘     └───────┬────────┘        │
│           │                      │                      │                  │
│           ▼                      ▼                      ▼                  │
│   ┌───────────────┐     ┌───────────────┐     ┌───────────────┐           │
│   │  BERT (2018)  │     │   T5 (2019)   │     │  GPT (2018)   │           │
│   │  Google       │     │   Google      │     │  OpenAI       │           │
│   └───────┬───────┘     └───────┬───────┘     └───────┬───────┘           │
│           │                     │                     │                    │
│     ┌─────┴─────┐               │               ┌─────┴─────┐              │
│     │           │               │               │           │              │
│     ▼           ▼               ▼               ▼           ▼              │
│ ┌───────┐  ┌────────┐    ┌──────────┐    ┌─────────┐  ┌─────────┐        │
│ │RoBERTa│  │ALBERT  │    │ FLAN-T5  │    │ GPT-2   │  │ GPT-3   │        │
│ │(Meta) │  │(Google)│    │  (2022)  │    │ (2019)  │  │ (2020)  │        │
│ └───────┘  └────────┘    └──────────┘    └─────────┘  └────┬────┘        │
│     │           │                              │           │              │
│     ▼           ▼                              │     ┌─────┴─────┐        │
│ ┌───────┐  ┌────────┐                          │     │           │        │
│ │DeBERTa│  │DistilB │                          ▼     ▼           ▼        │
│ │(MSFT) │  │  ERT   │                    ┌─────────┐       ┌─────────┐   │
│ └───────┘  └────────┘                    │InstructGPT│     │ChatGPT  │   │
│                                          │ (RLHF)   │      │  (2022) │   │
│                                          └─────────┘       └────┬────┘   │
│                                                                  │        │
│   OPEN SOURCE MODELS:                                      ┌─────┴────┐   │
│   ──────────────────                                       │          │   │
│                                                            ▼          ▼   │
│   ┌─────────────────────────────────────────┐       ┌─────────┐ ┌───────┐│
│   │ LLaMA (Meta) → LLaMA 2 → LLaMA 3       │       │ GPT-4   │ │GPT-4o ││
│   │ Mistral → Mixtral (MoE)                │       │ (2023)  │ │(2024) ││
│   │ Falcon (TII)                           │       └─────────┘ └───────┘│
│   │ Qwen (Alibaba)                         │                             │
│   │ Gemma (Google)                         │                             │
│   │ Phi (Microsoft)                        │                             │
│   └─────────────────────────────────────────┘                            │
│                                                                             │
│   SPECIALIZED MODELS:                                                      │
│   ───────────────────                                                      │
│   • Code: CodeLlama, StarCoder, DeepSeek-Coder                            │
│   • Math: Llemma, DeepSeek-Math                                           │
│   • Vision: CLIP, BLIP, LLaVA                                             │
│   • Multimodal: GPT-4V, Gemini, Claude 3                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📖 Topics Covered

### 1. Self-Attention Mechanism

```
       Query (Q)    Key (K)    Value (V)
          │           │           │
          ▼           ▼           ▼
    ┌───────────────────────────────┐
    │    Scaled Dot-Product         │
    │    Attention                  │
    │                               │
    │  Attention(Q,K,V) =           │
    │  softmax(QK^T / √d_k) · V     │
    └───────────────────────────────┘
                    │
                    ▼
              Attention Output
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Compute scaled dot-product attention.
    
    Args:
        query: (batch, seq_len, d_k)
        key: (batch, seq_len, d_k)
        value: (batch, seq_len, d_v)
        mask: Optional mask for causal attention
    
    Returns:
        attention_output, attention_weights
    """
    d_k = query.size(-1)
    
    # Compute attention scores
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # scores shape: (batch, seq_len, seq_len)
    
    # Apply mask (for decoder self-attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Softmax to get attention weights
    attention_weights = F.softmax(scores, dim=-1)
    
    # Apply attention to values
    output = torch.matmul(attention_weights, value)
    
    return output, attention_weights

# Example
batch_size, seq_len, d_model = 2, 10, 64
q = torch.randn(batch_size, seq_len, d_model)
k = torch.randn(batch_size, seq_len, d_model)
v = torch.randn(batch_size, seq_len, d_model)

output, weights = scaled_dot_product_attention(q, k, v)
print(f"Output shape: {output.shape}")  # (2, 10, 64)
print(f"Attention weights shape: {weights.shape}")  # (2, 10, 10)
```

### 2. Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention allows the model to jointly attend to 
    information from different representation subspaces.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Linear projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections and reshape for multi-head
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # Shape: (batch, num_heads, seq_len, d_k)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attention = F.softmax(scores, dim=-1)
        context = torch.matmul(attention, V)
        
        # Concatenate heads and project
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)
        
        return output

# Example
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)
output = mha(x, x, x)
print(f"Output shape: {output.shape}")  # (2, 10, 512)
```

### 3. Position-wise Feed-Forward Network

```python
class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    FFN(x) = max(0, xW1 + b1)W2 + b2
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))
```

### 4. Positional Encoding

```python
class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding from "Attention Is All You Need".
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
```

### 5. Transformer Encoder Layer

```python
class TransformerEncoderLayer(nn.Module):
    """Single encoder layer with self-attention and feed-forward."""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output = self.self_attention(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x
```

### 6. Complete Transformer

```python
class Transformer(nn.Module):
    """Complete Transformer for sequence-to-sequence tasks."""
    
    def __init__(self, src_vocab, tgt_vocab, d_model=512, num_heads=8,
                 num_encoder_layers=6, num_decoder_layers=6, d_ff=2048, dropout=0.1):
        super().__init__()
        
        # Embeddings
        self.src_embedding = nn.Embedding(src_vocab, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        
        # Encoder
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Decoder (simplified - would need cross-attention in full implementation)
        self.decoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])
        
        # Output projection
        self.output = nn.Linear(d_model, tgt_vocab)
    
    def encode(self, src, src_mask=None):
        x = self.pos_encoding(self.src_embedding(src))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x
    
    def decode(self, tgt, memory, tgt_mask=None):
        x = self.pos_encoding(self.tgt_embedding(tgt))
        for layer in self.decoder_layers:
            x = layer(x, tgt_mask)
        return self.output(x)
```

---

## 🏗️ Architecture Comparison

| Model | Type | Pre-training Task | Best For |
|-------|------|-------------------|----------|
| BERT | Encoder-only | Masked LM + NSP | Classification, NER |
| GPT | Decoder-only | Causal LM | Text generation |
| T5 | Encoder-Decoder | Denoising | All tasks |
| LLaMA | Decoder-only | Causal LM | General purpose |

---

## 📓 Notebooks

- `01-attention-mechanism.ipynb` - Self-attention from scratch
- `02-multi-head-attention.ipynb` - Multi-head implementation
- `03-positional-encoding.ipynb` - Positional encoding visualization
- `04-transformer-encoder.ipynb` - Building the encoder
- `05-full-transformer.ipynb` - Complete transformer

---

## 📚 Resources

- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)
- [Attention Is All You Need (Original Paper)](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

---

**Next Module:** [Large Language Models →](../02-large-language-models/)
