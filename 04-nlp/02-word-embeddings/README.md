<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# Word Embeddings

> **Author:** Kelavath Balaji Naik

<div align="center">

![Embeddings](https://img.shields.io/badge/Module-Word_Embeddings-orange)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)
![Time](https://img.shields.io/badge/Time-1.5%20weeks-blue)

**Learn to represent words as dense vectors capturing semantic meaning**

</div>

---

## 📋 Overview

**What are Word Embeddings?**

Word embeddings are dense vector representations of words that capture semantic and syntactic relationships. Unlike sparse representations (like one-hot encoding), embeddings place similar words close together in a continuous vector space.

> "You shall know a word by the company it keeps" - J.R. Firth (1957)

---

## 🎨 Word Embedding Concept

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FROM SPARSE TO DENSE REPRESENTATIONS                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ONE-HOT ENCODING (Sparse, High-Dimensional)                               │
│  ─────────────────────────────────────────────                             │
│  Vocabulary: [cat, dog, king, queen, man, woman]                           │
│                                                                             │
│  "cat"   → [1, 0, 0, 0, 0, 0]                                              │
│  "dog"   → [0, 1, 0, 0, 0, 0]                                              │
│  "king"  → [0, 0, 1, 0, 0, 0]                                              │
│  "queen" → [0, 0, 0, 1, 0, 0]                                              │
│                                                                             │
│  Problems: ✗ No semantic similarity                                        │
│            ✗ Very high dimensional (vocab size)                            │
│            ✗ cos(cat, dog) = 0 (orthogonal!)                               │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  WORD EMBEDDINGS (Dense, Low-Dimensional)                                  │
│  ────────────────────────────────────────────                              │
│  "cat"   → [0.2, -0.4, 0.7, 0.1, ...]  (300 dims)                         │
│  "dog"   → [0.3, -0.3, 0.8, 0.2, ...]                                      │
│  "king"  → [0.5, 0.9, -0.2, 0.6, ...]                                      │
│  "queen" → [0.4, 0.8, -0.1, 0.7, ...]                                      │
│                                                                             │
│  Benefits: ✓ Captures semantic similarity                                  │
│            ✓ Fixed low dimension (50-300)                                  │
│            ✓ cos(cat, dog) ≈ 0.9 (similar!)                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧮 Famous Example: Word Analogies

```
┌─────────────────────────────────────────────────────────────────────────────┐
│              KING - MAN + WOMAN ≈ QUEEN                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│            "king"                         "queen"                           │
│               ●─────────────────────────────●                               │
│               │                             │                               │
│               │      gender vector          │                               │
│               │      ─────────────►         │                               │
│               │                             │                               │
│            "man"                          "woman"                           │
│               ●─────────────────────────────●                               │
│                                                                             │
│  In vector space:                                                          │
│                                                                             │
│     vec("king") - vec("man") + vec("woman") ≈ vec("queen")                 │
│                                                                             │
│  More examples:                                                            │
│     Paris - France + Italy = Rome        (capitals)                        │
│     walking - walk + swim = swimming     (verb forms)                      │
│     bigger - big + small = smaller       (comparatives)                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand word embedding concepts and intuition
- Implement Word2Vec (CBOW and Skip-gram)
- Work with GloVe embeddings
- Use FastText for subword embeddings
- Apply pre-trained embeddings to NLP tasks

---

## 🔬 Word2Vec Architectures

### 1. CBOW (Continuous Bag of Words)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CBOW: Predict Center from Context                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Sentence: "The quick brown [fox] jumps over"                              │
│  Context words: [the, quick, brown, jumps, over]  →  Predict: "fox"        │
│                                                                             │
│      Context Words                  Hidden Layer              Target        │
│      ─────────────                  ────────────              ──────        │
│                                                                             │
│     ┌─────────┐                                                            │
│     │  "the"  │──┐                                                         │
│     └─────────┘  │                                                         │
│     ┌─────────┐  │    ┌──────────────┐     ┌──────────────┐                │
│     │ "quick" │──┼───►│   AVERAGE    │────►│    Output    │────► "fox"     │
│     └─────────┘  │    │   Pooling    │     │   Softmax    │                │
│     ┌─────────┐  │    └──────────────┘     └──────────────┘                │
│     │ "brown" │──┤          ▲                                              │
│     └─────────┘  │          │                                              │
│     ┌─────────┐  │    Word Embeddings                                      │
│     │ "jumps" │──┤    (shared W matrix)                                    │
│     └─────────┘  │                                                         │
│     ┌─────────┐  │                                                         │
│     │ "over"  │──┘                                                         │
│     └─────────┘                                                            │
│                                                                             │
│  Architecture:                                                             │
│    Input:  One-hot vectors (V × 1) for each context word                   │
│    W:      Embedding matrix (V × D)                                        │
│    Hidden: Average of context embeddings (D × 1)                           │
│    W':     Output matrix (D × V)                                           │
│    Output: Softmax over vocabulary → predicted word                        │
│                                                                             │
│  Training: Minimize cross-entropy loss                                     │
│            L = -log P(target | context)                                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2. Skip-gram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   SKIP-GRAM: Predict Context from Center                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Sentence: "The quick brown [fox] jumps over"                              │
│  Center word: "fox"  →  Predict: [the, quick, brown, jumps, over]          │
│                                                                             │
│    Center Word              Hidden Layer           Context Words           │
│    ───────────              ────────────           ─────────────           │
│                                                                             │
│                         ┌──────────────┐          ┌─────────────┐          │
│                         │              │─────────►│   "the"     │          │
│                         │              │          └─────────────┘          │
│   ┌─────────────┐       │              │          ┌─────────────┐          │
│   │    "fox"    │──────►│  Embedding   │─────────►│  "quick"    │          │
│   │  (one-hot)  │       │   Lookup     │          └─────────────┘          │
│   └─────────────┘       │              │          ┌─────────────┐          │
│                         │              │─────────►│  "brown"    │          │
│         │               │              │          └─────────────┘          │
│         │               │              │          ┌─────────────┐          │
│         ▼               │              │─────────►│  "jumps"    │          │
│    W: V × D             │              │          └─────────────┘          │
│    (embedding           └──────────────┘          ┌─────────────┐          │
│     matrix)                   │                   │  "over"     │          │
│                               │                   └─────────────┘          │
│                               ▼                                            │
│                          W': D × V                                         │
│                        (output matrix)                                     │
│                                                                             │
│  For each (center, context) pair:                                          │
│    Training objective: Maximize P(context | center)                        │
│    Loss = -Σ log P(context_word | center_word)                            │
│                                                                             │
│  Skip-gram works better for:                                               │
│    ✓ Rare words (more training examples)                                   │
│    ✓ Larger datasets                                                       │
│    ✓ Capturing syntactic patterns                                          │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3. Negative Sampling Optimization

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         NEGATIVE SAMPLING                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem: Full softmax over vocab is expensive (O(V) per sample)           │
│  Solution: Approximate with binary classification                          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │  Original: P(context | center) = softmax over all V words       │       │
│  │                                                                  │       │
│  │  Negative Sampling: Binary classification                        │       │
│  │    - Positive pair: (fox, quick) → label = 1                    │       │
│  │    - Negative pairs: (fox, random_word) → label = 0             │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
│  Training Example:                                                         │
│  ─────────────────                                                         │
│  Center word: "fox"                                                        │
│                                                                             │
│    Positive sample:  (fox, quick)   → P = σ(v_fox · v_quick)  → 1         │
│    Negative samples: (fox, table)   → P = σ(-v_fox · v_table) → 0         │
│                      (fox, banana)  → P = σ(-v_fox · v_banana)→ 0         │
│                      (fox, cloud)   → P = σ(-v_fox · v_cloud) → 0         │
│                                                                             │
│  Loss function:                                                            │
│    L = -log σ(v_c · v_w) - Σᵢ log σ(-v_c · v_nᵢ)                          │
│                                                                             │
│  Negative sampling probability:                                            │
│    P(wᵢ) = f(wᵢ)^0.75 / Σⱼ f(wⱼ)^0.75                                     │
│    (raises probability of rare words)                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🌐 GloVe: Global Vectors for Word Representation

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    GloVe: Co-occurrence Matrix Factorization                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Step 1: Build Co-occurrence Matrix X                                      │
│  ────────────────────────────────────────                                  │
│                                                                             │
│  Corpus: "the cat sat", "the cat meowed", "the dog barked"                 │
│                                                                             │
│                 the   cat   sat   dog  meowed barked                       │
│           ┌──────────────────────────────────────────┐                     │
│     the   │   0     3     1     1     1      1      │                     │
│     cat   │   3     0     1     0     1      0      │                     │
│     sat   │   1     1     0     0     0      0      │                     │
│     dog   │   1     0     0     0     0      1      │                     │
│     meowed│   1     1     0     0     0      0      │                     │
│     barked│   1     0     0     1     0      0      │                     │
│           └──────────────────────────────────────────┘                     │
│                                                                             │
│  X[i,j] = Number of times word j appears in context of word i              │
│                                                                             │
│  Step 2: Learn embeddings to approximate log co-occurrence                 │
│  ─────────────────────────────────────────────────────────                 │
│                                                                             │
│  Objective: wᵢᵀ · w̃ⱼ + bᵢ + b̃ⱼ ≈ log(Xᵢⱼ)                                 │
│                                                                             │
│  Loss function (weighted least squares):                                   │
│    J = Σᵢⱼ f(Xᵢⱼ)(wᵢᵀw̃ⱼ + bᵢ + b̃ⱼ - log Xᵢⱼ)²                             │
│                                                                             │
│  Weighting function f(x):                                                  │
│         ┌ (x/xₘₐₓ)^α  if x < xₘₐₓ                                          │
│    f(x)=│                                                                  │
│         └ 1           otherwise                                            │
│                                                                             │
│  Final embedding: w_final = w + w̃  (average of both matrices)             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 FastText: Subword Embeddings

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FastText: Character N-gram Embeddings                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem: Word2Vec/GloVe can't handle out-of-vocabulary (OOV) words        │
│  Solution: Represent words as bag of character n-grams                     │
│                                                                             │
│  Example: "where" with n=3                                                 │
│  ─────────────────────────────                                             │
│                                                                             │
│    Add boundary markers: <where>                                           │
│                                                                             │
│    Character 3-grams:                                                      │
│    ┌─────┬─────┬─────┬─────┬─────┬─────┐                                  │
│    │ <wh │ whe │ her │ ere │ re> │<where>│                                │
│    └─────┴─────┴─────┴─────┴─────┴─────┘                                  │
│                                                                             │
│    Word embedding = Σ (n-gram embeddings) + whole word embedding           │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐       │
│  │                                                                  │       │
│  │    v("where") = v(<wh) + v(whe) + v(her) + v(ere) + v(re>)      │       │
│  │                 + v(<where>) + v(where)                          │       │
│  │                                                                  │       │
│  └─────────────────────────────────────────────────────────────────┘       │
│                                                                             │
│  Benefits:                                                                 │
│  ─────────                                                                 │
│  ✓ Handles OOV words (e.g., "whereabouts" shares n-grams with "where")    │
│  ✓ Better for morphologically rich languages                               │
│  ✓ Captures prefixes/suffixes (un-, -ing, -tion)                          │
│  ✓ Works well with misspellings                                           │
│                                                                             │
│  Example: Computing OOV word "wherefores"                                  │
│  ─────────────────────────────────────────                                 │
│    Even though "wherefores" wasn't in training data:                       │
│    v("wherefores") = v(<wh) + v(whe) + v(her) + v(ere) + v(ref) + ...     │
│    Shared n-grams give it meaningful representation!                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Embedding Lookup Table

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         EMBEDDING LOOKUP TABLE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Vocabulary (V=6)          Embedding Matrix E (V × D, D=4)                 │
│  ─────────────────         ─────────────────────────────────               │
│                                                                             │
│  Index │ Word              dim1    dim2    dim3    dim4                    │
│  ──────┼──────            ─────────────────────────────────                │
│    0   │ cat               0.2     0.5    -0.1     0.3     ← E[0]         │
│    1   │ dog               0.3     0.4    -0.2     0.4     ← E[1]         │
│    2   │ king              0.8     0.1     0.6     0.2     ← E[2]         │
│    3   │ queen             0.7     0.2     0.7     0.3     ← E[3]         │
│    4   │ man               0.6     0.0     0.4     0.1     ← E[4]         │
│    5   │ woman             0.5     0.1     0.5     0.2     ← E[5]         │
│                                                                             │
│  Lookup Operation:                                                         │
│  ─────────────────                                                         │
│                                                                             │
│    word_index = 2  ("king")                                                │
│           │                                                                │
│           ▼                                                                │
│    ┌─────────────────────────────┐                                        │
│    │   embedding = E[2]          │                                        │
│    │   = [0.8, 0.1, 0.6, 0.2]   │                                        │
│    └─────────────────────────────┘                                        │
│                                                                             │
│  Sentence Embedding (mean pooling):                                        │
│  ──────────────────────────────────                                        │
│                                                                             │
│    "the king and queen"                                                    │
│    indices: [?, 2, ?, 3]  →  embeddings: [E[?], E[2], E[?], E[3]]         │
│    sentence_vec = mean([E[2], E[3]]) = [(0.8+0.7)/2, ...]                  │
│                 = [0.75, 0.15, 0.65, 0.25]                                 │
│                                                                             │
│  In PyTorch:                                                               │
│  ───────────                                                               │
│    embedding = nn.Embedding(num_embeddings=V, embedding_dim=D)             │
│    input_ids = torch.tensor([2, 3])  # "king", "queen"                    │
│    vectors = embedding(input_ids)    # Shape: (2, D)                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 💻 Implementation Examples

### Word2Vec with Gensim

```python
from gensim.models import Word2Vec
import numpy as np

# Sample corpus (list of tokenized sentences)
sentences = [
    ["the", "quick", "brown", "fox", "jumps"],
    ["the", "lazy", "dog", "sleeps"],
    ["a", "quick", "brown", "dog", "runs"],
    ["the", "fox", "is", "quick", "and", "brown"]
]

# Train Word2Vec model
model = Word2Vec(
    sentences,
    vector_size=100,    # Embedding dimension
    window=5,           # Context window size
    min_count=1,        # Min word frequency
    workers=4,          # Parallel threads
    sg=1,               # 1=Skip-gram, 0=CBOW
    epochs=100          # Training iterations
)

# Get word vector
fox_vector = model.wv['fox']
print(f"Vector for 'fox': {fox_vector[:5]}...")  # First 5 dims

# Find similar words
similar_words = model.wv.most_similar('fox', topn=3)
print(f"Similar to 'fox': {similar_words}")

# Word analogies (king - man + woman = ?)
result = model.wv.most_similar(
    positive=['king', 'woman'],
    negative=['man'],
    topn=1
)
print(f"king - man + woman = {result}")
```

### Using Pre-trained Embeddings

```python
import gensim.downloader as api

# Load pre-trained Word2Vec (Google News, 3M words, 300 dims)
word2vec = api.load('word2vec-google-news-300')

# Load pre-trained GloVe
glove = api.load('glove-wiki-gigaword-100')

# Word similarity
similarity = word2vec.similarity('cat', 'dog')
print(f"Similarity(cat, dog): {similarity:.3f}")

# Analogy: king - man + woman
result = word2vec.most_similar(
    positive=['king', 'woman'],
    negative=['man'],
    topn=1
)
print(f"king - man + woman = {result[0][0]}")  # Output: queen
```

### PyTorch Embedding Layer

```python
import torch
import torch.nn as nn

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, pretrained_embeddings=None):
        super().__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Load pretrained embeddings if provided
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False  # Freeze embeddings
        
        # Classification layers
        self.fc = nn.Linear(embed_dim, num_classes)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        pooled = embedded.mean(dim=1)  # Mean pooling: (batch_size, embed_dim)
        output = self.fc(pooled)       # (batch_size, num_classes)
        return output

# Example usage
vocab_size = 10000
embed_dim = 300
num_classes = 5

model = TextClassifier(vocab_size, embed_dim, num_classes)

# Sample input (batch of 2 sentences, each 10 tokens)
input_ids = torch.randint(0, vocab_size, (2, 10))
output = model(input_ids)
print(f"Output shape: {output.shape}")  # (2, 5)
```

---

## 📖 Comparison of Embedding Methods

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    EMBEDDING METHODS COMPARISON                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Method      │ Training    │ OOV     │ Semantic │ Speed   │ Memory         │
│              │ Approach    │ Handling│ Quality  │         │                │
│  ────────────┼─────────────┼─────────┼──────────┼─────────┼───────────     │
│  Word2Vec    │ Prediction  │ ✗       │ Good     │ Fast    │ Medium         │
│  (CBOW)      │ (local)     │         │          │         │                │
│  ────────────┼─────────────┼─────────┼──────────┼─────────┼───────────     │
│  Word2Vec    │ Prediction  │ ✗       │ Better   │ Slower  │ Medium         │
│  (Skip-gram) │ (local)     │         │          │         │                │
│  ────────────┼─────────────┼─────────┼──────────┼─────────┼───────────     │
│  GloVe       │ Matrix      │ ✗       │ Best     │ Fast    │ High           │
│              │ Factorization│        │(global)  │(once)   │(matrix)        │
│  ────────────┼─────────────┼─────────┼──────────┼─────────┼───────────     │
│  FastText    │ Prediction  │ ✓       │ Good     │ Slower  │ Higher         │
│              │ + subwords  │         │          │         │(n-grams)       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📚 Resources

### Notebooks
| Topic | Description | Notebook |
|-------|-------------|----------|
| Word2Vec Basics | CBOW and Skip-gram implementation | [01_word2vec.ipynb](./notebooks/01_word2vec.ipynb) |
| GloVe Embeddings | Using pre-trained GloVe | [02_glove.ipynb](./notebooks/02_glove.ipynb) |
| FastText | Subword embeddings | [03_fasttext.ipynb](./notebooks/03_fasttext.ipynb) |
| Embedding Visualization | t-SNE and PCA plots | [04_visualization.ipynb](./notebooks/04_visualization.ipynb) |

### Papers
- [Word2Vec (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781)
- [GloVe (Pennington et al., 2014)](https://nlp.stanford.edu/pubs/glove.pdf)
- [FastText (Bojanowski et al., 2017)](https://arxiv.org/abs/1607.04606)

---

<div align="center">

**[← Previous: Text Processing](../01-text-processing/README.md)** | **[Next: Language Models →](../03-language-models/README.md)**

</div>
