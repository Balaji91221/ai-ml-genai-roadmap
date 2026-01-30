<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🔍 RAG Systems (Retrieval-Augmented Generation)

<div align="center">

![RAG](https://img.shields.io/badge/Level-Advanced-red)
![Duration](https://img.shields.io/badge/Duration-2--3%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-LLMs%20%2B%20Embeddings-lightgrey)

</div>

---

## 📋 Overview

**What is RAG?**

Retrieval-Augmented Generation (RAG) is a technique that **combines the power of LLMs with external knowledge bases**. Instead of relying solely on the model's training data, RAG retrieves relevant information from a knowledge base and uses it to generate more accurate, up-to-date, and verifiable responses.

### Why RAG?

| Problem with Pure LLMs | RAG Solution |
|----------------------|--------------|
| Knowledge cutoff (training date) | Access real-time information |
| Hallucinations | Ground responses in facts |
| No source attribution | Provide references |
| Limited to training data | Use any document corpus |
| Expensive fine-tuning | No retraining needed |

---

## 🏗️ Complete RAG Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPLETE RAG ARCHITECTURE                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║                    PHASE 1: INDEXING (Offline)                        ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                                             │
│    Documents              Chunking              Embedding           Vector DB│
│  ┌───────────┐         ┌───────────┐        ┌───────────┐       ┌─────────┐│
│  │ 📄 PDF    │         │ Chunk 1   │        │ [0.2, 0.5,│       │ ┌─────┐ ││
│  │ 📄 Word   │ ──────► │ Chunk 2   │ ─────► │  0.1, ...]│ ────► │ │█████│ ││
│  │ 📄 HTML   │  Split  │ Chunk 3   │ Embed  │ [0.8, 0.2,│ Store │ │█████│ ││
│  │ 📄 Text   │         │ ...       │        │  0.9, ...]│       │ └─────┘ ││
│  └───────────┘         └───────────┘        └───────────┘       └─────────┘│
│                                                                             │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║                    PHASE 2: RETRIEVAL (Online)                        ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                                             │
│   User Query              Embed Query            Similarity Search          │
│  ┌───────────┐         ┌───────────┐        ┌───────────────────┐          │
│  │"What is   │         │ [0.3, 0.7,│        │ Query ●           │          │
│  │ the       │ ──────► │  0.2, ...]│ ─────► │       ╲           │          │
│  │ capital   │  Embed  │           │ Search │   Doc1 ●  Doc2 ●  │          │
│  │ of France?"│        │           │        │        ╲          │          │
│  └───────────┘         └───────────┘        │    Doc3 ● ← closest│         │
│                                             └───────────────────┘          │
│                                                        │                    │
│                                                        ▼                    │
│                                              ┌───────────────────┐          │
│                                              │ Top-K Retrieved   │          │
│                                              │ • Chunk about Paris│         │
│                                              │ • Chunk about France│        │
│                                              │ • Chunk about capitals│      │
│                                              └───────────────────┘          │
│                                                        │                    │
│  ╔═══════════════════════════════════════════════════════════════════════╗ │
│  ║                    PHASE 3: GENERATION (Online)                       ║ │
│  ╚═══════════════════════════════════════════════════════════════════════╝ │
│                                                        │                    │
│                                                        ▼                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PROMPT CONSTRUCTION                                                 │   │
│  │  ────────────────────                                                │   │
│  │                                                                      │   │
│  │  System: You are a helpful assistant. Answer based on the context.  │   │
│  │                                                                      │   │
│  │  Context:                                                           │   │
│  │  [Retrieved Chunk 1: Paris is the capital of France...]             │   │
│  │  [Retrieved Chunk 2: France is a country in Western Europe...]      │   │
│  │                                                                      │   │
│  │  Question: What is the capital of France?                           │   │
│  │                                                                      │   │
│  │  Answer:                                                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                          │                                  │
│                                          ▼                                  │
│                                    ┌───────────┐                           │
│                                    │    LLM    │                           │
│                                    │ (GPT-4,   │                           │
│                                    │  Claude)  │                           │
│                                    └─────┬─────┘                           │
│                                          │                                  │
│                                          ▼                                  │
│                                 ┌───────────────────┐                      │
│                                 │ "The capital of   │                      │
│                                 │  France is Paris."│                      │
│                                 └───────────────────┘                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🗄️ Vector Database Concept

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    VECTOR DATABASE STORAGE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  How Text Becomes Vectors:                                                 │
│  ─────────────────────────                                                 │
│                                                                             │
│    Text: "Paris is the capital of France"                                  │
│                    │                                                       │
│                    ▼                                                       │
│           ┌───────────────┐                                                │
│           │   Embedding   │  (OpenAI, Sentence Transformers, etc.)         │
│           │     Model     │                                                │
│           └───────┬───────┘                                                │
│                   │                                                        │
│                   ▼                                                        │
│    Vector: [0.023, -0.156, 0.891, ..., 0.445]  (1536 dimensions)          │
│                                                                             │
│  Vector Database Structure:                                                │
│  ──────────────────────────                                                │
│                                                                             │
│    ┌────────────────────────────────────────────────────────────────────┐  │
│    │  ID   │        Vector (1536-d)        │       Metadata              │  │
│    ├───────┼───────────────────────────────┼────────────────────────────┤  │
│    │ doc_1 │ [0.02, -0.15, 0.89, ...]     │ {source: "wiki", page: 1}  │  │
│    │ doc_2 │ [0.45, 0.23, -0.67, ...]     │ {source: "pdf", page: 5}   │  │
│    │ doc_3 │ [-0.12, 0.78, 0.34, ...]     │ {source: "web", url: "..."}│  │
│    │  ...  │           ...                 │           ...              │  │
│    └───────┴───────────────────────────────┴────────────────────────────┘  │
│                                                                             │
│  Similarity Search:                                                        │
│  ──────────────────                                                        │
│                                                                             │
│    Query: "What is France's capital?"                                      │
│    Query Vector: [0.03, -0.14, 0.88, ...]                                 │
│                                                                             │
│    Cosine Similarity Calculation:                                          │
│    ┌─────────────────────────────────────────────────────────────────┐    │
│    │  sim(query, doc_1) = 0.95  ← Highest! About Paris/France        │    │
│    │  sim(query, doc_2) = 0.23                                        │    │
│    │  sim(query, doc_3) = 0.67                                        │    │
│    └─────────────────────────────────────────────────────────────────┘    │
│                                                                             │
│    Return Top-K (e.g., K=3) most similar documents                        │
│                                                                             │
│  Popular Vector Databases:                                                 │
│  ─────────────────────────                                                 │
│                                                                             │
│    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│    │   Pinecone   │  │   Weaviate   │  │    Chroma    │  │    FAISS     │ │
│    │   (Cloud)    │  │   (Hybrid)   │  │   (Local)    │  │   (Library)  │ │
│    │              │  │              │  │              │  │              │ │
│    │ • Managed    │  │ • Open source│  │ • Lightweight│  │ • Facebook   │ │
│    │ • Scalable   │  │ • GraphQL    │  │ • Easy setup │  │ • Very fast  │ │
│    │ • Production │  │ • Filters    │  │ • Good for   │  │ • Billion+   │ │
│    │   ready      │  │              │  │   prototypes │  │   vectors    │ │
│    └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## ✂️ Chunking Strategies

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DOCUMENT CHUNKING STRATEGIES                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Why Chunk? LLMs have context limits & embeddings work better on focused  │
│             text. We need to split documents into smaller pieces.          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. FIXED-SIZE CHUNKING                                              │   │
│  │  ─────────────────────                                               │   │
│  │                                                                      │   │
│  │  Document: [████████████████████████████████████████████████]        │   │
│  │                                                                      │   │
│  │  Chunks:   [████████] [████████] [████████] [████████] [████]       │   │
│  │            └─ 500 ─┘  └─ 500 ─┘  └─ 500 ─┘  └─ 500 ─┘               │   │
│  │                                                                      │   │
│  │  With Overlap (recommended):                                        │   │
│  │  Chunks:   [████████████]                                           │   │
│  │                 [████████████]                                       │   │
│  │                      [████████████]                                  │   │
│  │            └── 500 ──┘└ 100 overlap                                 │   │
│  │                                                                      │   │
│  │  ✓ Simple, predictable size                                         │   │
│  │  ✗ May split mid-sentence                                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  2. RECURSIVE CHARACTER SPLITTING (Most Common)                      │   │
│  │  ──────────────────────────────────────────────                      │   │
│  │                                                                      │   │
│  │  Split hierarchy: ["\n\n", "\n", " ", ""]                           │   │
│  │                                                                      │   │
│  │  1. Try splitting by paragraphs (\n\n)                              │   │
│  │  2. If chunk too big, split by lines (\n)                           │   │
│  │  3. If still too big, split by spaces                               │   │
│  │  4. Last resort: split by characters                                │   │
│  │                                                                      │   │
│  │  ✓ Respects natural boundaries                                      │   │
│  │  ✓ Most versatile                                                   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  3. SEMANTIC CHUNKING                                                │   │
│  │  ────────────────────                                                │   │
│  │                                                                      │   │
│  │  Split based on meaning/topic changes                               │   │
│  │                                                                      │   │
│  │  Document:    [Topic A    |   Topic B       |  Topic C ]            │   │
│  │  Embeddings:  ● ● ● ● ●       ● ● ● ●           ● ● ●              │   │
│  │               ↓ similar ↓     ↓ similar ↓       ↓ similar ↓          │   │
│  │                                                                      │   │
│  │  When similarity drops significantly → new chunk                    │   │
│  │                                                                      │   │
│  │  ✓ Best semantic coherence                                          │   │
│  │  ✗ More complex, requires embeddings                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  CHUNK SIZE GUIDELINES:                                                    │
│  ──────────────────────                                                    │
│                                                                             │
│    Chunk Size   │ Use Case                    │ Trade-offs                 │
│    ─────────────┼─────────────────────────────┼───────────────────────     │
│    100-200      │ Q&A, precise retrieval      │ More chunks, less context  │
│    500-1000     │ General RAG (recommended)   │ Balanced                   │
│    1000-2000    │ Summarization, long context │ Fewer chunks, more context │
│                                                                             │
│    Overlap: 10-20% of chunk size (e.g., 100 overlap for 500 chunks)       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📏 RAG Evaluation Metrics

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    RAG EVALUATION FRAMEWORK                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    RETRIEVAL METRICS                                 │   │
│  │              (How good is your search?)                              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    1. RETRIEVAL PRECISION                                                  │
│       ───────────────────                                                  │
│       Of retrieved docs, how many are relevant?                            │
│                                                                             │
│       Precision = Relevant Retrieved / Total Retrieved                     │
│                                                                             │
│       Retrieved: [✓ ✓ ✗ ✓ ✗]  →  Precision = 3/5 = 60%                    │
│                                                                             │
│    2. RETRIEVAL RECALL                                                     │
│       ────────────────                                                     │
│       Of all relevant docs, how many did we retrieve?                      │
│                                                                             │
│       Recall = Relevant Retrieved / Total Relevant                         │
│                                                                             │
│       All relevant: 4 docs, Retrieved 3  →  Recall = 3/4 = 75%            │
│                                                                             │
│    3. MEAN RECIPROCAL RANK (MRR)                                          │
│       ───────────────────────────                                          │
│       How high is the first relevant result?                               │
│                                                                             │
│       MRR = 1/rank of first relevant result                               │
│       [✗ ✓ ✗ ✗ ✗]  →  MRR = 1/2 = 0.5                                    │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    GENERATION METRICS                                │   │
│  │            (How good is the final answer?)                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    1. FAITHFULNESS (Groundedness)                                          │
│       ─────────────────────────────                                        │
│       Is the answer supported by retrieved context?                        │
│       Prevents hallucination!                                              │   │
│                                                                             │
│       Context: "Paris is the capital of France"                            │
│       Answer: "Paris is the capital of France" ✓ Faithful                 │
│       Answer: "Paris has 10 million people" ✗ Not in context              │
│                                                                             │
│    2. ANSWER RELEVANCE                                                     │
│       ───────────────────                                                  │
│       Does the answer address the question?                                │
│                                                                             │
│       Question: "What is France's capital?"                                │
│       Answer: "Paris is the capital of France" ✓ Relevant                 │
│       Answer: "France is in Europe" ✗ Doesn't answer question             │
│                                                                             │
│    3. CONTEXT RELEVANCE                                                    │
│       ───────────────────                                                  │
│       Are the retrieved chunks relevant to the question?                   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    RAGAS FRAMEWORK                                   │   │
│  │           (Popular RAG Evaluation Library)                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    from ragas import evaluate                                              │
│    from ragas.metrics import (                                             │
│        faithfulness,       # Is answer grounded in context?               │
│        answer_relevancy,   # Does answer address question?                │
│        context_precision,  # Are retrieved contexts relevant?             │
│        context_recall      # Did we get all relevant contexts?            │
│    )                                                                        │
│                                                                             │
│    results = evaluate(                                                     │
│        dataset,                                                            │
│        metrics=[faithfulness, answer_relevancy, ...]                      │
│    )                                                                        │
│                                                                             │
│  BENCHMARK TARGETS:                                                        │
│  ──────────────────                                                        │
│    Faithfulness:      > 0.8  (critical for trust)                         │
│    Answer Relevancy:  > 0.8                                                │
│    Context Precision: > 0.7                                                │
│    Context Recall:    > 0.7                                                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ RAG Architecture

```
                            RAG PIPELINE
                            
┌─────────────────────────────────────────────────────────────────────┐
│                         INDEXING PHASE                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Documents    →    Chunking    →    Embedding    →    Vector DB    │
│   (PDF, Web)       (Split)          (Convert)         (Store)       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         RETRIEVAL PHASE                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   User Query  →   Embed Query   →   Similarity   →   Top K Chunks   │
│                                     Search                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        GENERATION PHASE                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   Query + Context  →   LLM Prompt   →   Generate   →   Response     │
│   (Retrieved docs)                      Answer                      │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 Learning Objectives

By the end of this module, you will:

- ✅ Understand the complete RAG pipeline
- ✅ Implement document chunking strategies
- ✅ Create and use embeddings effectively
- ✅ Work with vector databases (Chroma, Pinecone, Weaviate)
- ✅ Build production-ready RAG applications
- ✅ Evaluate and optimize RAG systems

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| RAG Fundamentals | Architecture, components, workflow | [01_rag_fundamentals.ipynb](./notebooks/01_rag_fundamentals.ipynb) |
| Document Loading | PDF, web, various formats | [02_document_loading.ipynb](./notebooks/02_document_loading.ipynb) |
| Chunking Strategies | Size, overlap, semantic chunking | [03_chunking.ipynb](./notebooks/03_chunking.ipynb) |
| Embeddings | OpenAI, Sentence Transformers, comparison | [04_embeddings.ipynb](./notebooks/04_embeddings.ipynb) |
| Vector Databases | Chroma, Pinecone, FAISS | [05_vector_databases.ipynb](./notebooks/05_vector_databases.ipynb) |
| Retrieval Strategies | Similarity, MMR, hybrid search | [06_retrieval.ipynb](./notebooks/06_retrieval.ipynb) |
| RAG with LangChain | Complete implementation | [07_langchain_rag.ipynb](./notebooks/07_langchain_rag.ipynb) |
| RAG Evaluation | Metrics, benchmarking | [08_rag_evaluation.ipynb](./notebooks/08_rag_evaluation.ipynb) |

---

## 🔬 Building a RAG System

### Step 1: Document Loading and Processing

```python
"""
DOCUMENT LOADING
================
Load documents from various sources.
"""

from langchain.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
    DirectoryLoader
)

# Load PDF
pdf_loader = PyPDFLoader("document.pdf")
pdf_docs = pdf_loader.load()

# Load from web
web_loader = WebBaseLoader("https://example.com/article")
web_docs = web_loader.load()

# Load multiple files from directory
dir_loader = DirectoryLoader(
    "./documents/",
    glob="**/*.txt",
    loader_cls=TextLoader
)
all_docs = dir_loader.load()

print(f"Loaded {len(all_docs)} documents")
```

### Step 2: Chunking Documents

```python
"""
DOCUMENT CHUNKING
=================
Split documents into smaller, retrievable chunks.

Key considerations:
- Chunk size: Balance between context and specificity
- Overlap: Maintain continuity between chunks
- Semantic boundaries: Respect document structure
"""

from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter
)

# Recursive Character Splitter (most common)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Target chunk size in characters
    chunk_overlap=200,    # Overlap between chunks
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # Split hierarchy
)

chunks = text_splitter.split_documents(all_docs)
print(f"Created {len(chunks)} chunks")

# Token-based splitting (better for LLM context limits)
token_splitter = TokenTextSplitter(
    chunk_size=500,       # Tokens, not characters
    chunk_overlap=50,
    encoding_name="cl100k_base"  # GPT-4 encoding
)

token_chunks = token_splitter.split_documents(all_docs)

# Example chunk
print(f"Sample chunk:\n{chunks[0].page_content[:200]}...")
print(f"Metadata: {chunks[0].metadata}")
```

### Step 3: Creating Embeddings

```python
"""
EMBEDDINGS
==========
Convert text to vector representations for similarity search.
"""

from langchain.embeddings import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer
import numpy as np

# Option 1: OpenAI Embeddings (best quality, API cost)
openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",  # or "text-embedding-3-large"
    dimensions=1536  # Can reduce for efficiency
)

# Option 2: Open Source (free, local)
class LocalEmbeddings:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text):
        return self.model.encode(text).tolist()

local_embeddings = LocalEmbeddings()

# Compare embeddings
text1 = "Machine learning is a subset of artificial intelligence."
text2 = "ML is part of AI."
text3 = "The weather is nice today."

emb1 = local_embeddings.embed_query(text1)
emb2 = local_embeddings.embed_query(text2)
emb3 = local_embeddings.embed_query(text3)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(f"Similarity (text1, text2): {cosine_similarity(emb1, emb2):.4f}")  # High
print(f"Similarity (text1, text3): {cosine_similarity(emb1, emb3):.4f}")  # Low
```

### Step 4: Vector Database

```python
"""
VECTOR DATABASES
================
Store and query embeddings efficiently.
"""

# Option 1: ChromaDB (simple, local)
import chromadb
from chromadb.config import Settings

client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_db"
))

collection = client.create_collection(
    name="my_documents",
    metadata={"hnsw:space": "cosine"}  # Distance metric
)

# Add documents
collection.add(
    documents=[chunk.page_content for chunk in chunks],
    metadatas=[chunk.metadata for chunk in chunks],
    ids=[f"doc_{i}" for i in range(len(chunks))]
)

# Query
results = collection.query(
    query_texts=["What is machine learning?"],
    n_results=5
)

# Option 2: LangChain integration
from langchain.vectorstores import Chroma

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=openai_embeddings,
    persist_directory="./langchain_chroma"
)

# Similarity search
docs = vectorstore.similarity_search("What is machine learning?", k=5)
```

### Step 5: Complete RAG Pipeline

```python
"""
COMPLETE RAG SYSTEM
===================
End-to-end implementation with LangChain.
"""

from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Initialize components
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",  # Maximum Marginal Relevance (diversity)
    search_kwargs={"k": 5, "fetch_k": 10}
)

# Custom prompt template
RAG_PROMPT = """Use the following context to answer the question. 
If you cannot answer based on the context, say "I don't have enough information."
Always cite which parts of the context you used.

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    template=RAG_PROMPT,
    input_variables=["context", "question"]
)

# Create RAG chain
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",  # Options: stuff, map_reduce, refine
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

# Query the system
def ask_question(question):
    result = rag_chain({"query": question})
    
    print(f"Question: {question}")
    print(f"\nAnswer: {result['result']}")
    print(f"\nSources:")
    for i, doc in enumerate(result['source_documents'], 1):
        print(f"  {i}. {doc.page_content[:100]}...")
    
    return result

# Example usage
ask_question("What are the main components of a neural network?")
```

---

## 🚀 Advanced RAG Techniques

### Hybrid Search (Dense + Sparse)

```python
"""
HYBRID SEARCH
=============
Combine semantic search with keyword search for better results.
"""

from langchain.retrievers import BM25Retriever, EnsembleRetriever

# BM25 (keyword-based)
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

# Dense retriever (embedding-based)
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Combine with weighted ensemble
hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.3, 0.7]  # Give more weight to semantic search
)

# Use in RAG chain
hybrid_results = hybrid_retriever.get_relevant_documents("neural network layers")
```

### Query Transformation

```python
"""
QUERY TRANSFORMATION
====================
Improve retrieval by reformulating queries.
"""

from langchain.retrievers.multi_query import MultiQueryRetriever

def generate_queries(question, llm, n=3):
    """Generate multiple query variations for better retrieval."""
    prompt = f"""Generate {n} different versions of this question that might 
    help retrieve relevant documents. Keep the meaning but vary the wording.
    
    Original question: {question}
    
    Alternative questions:"""
    
    response = llm.predict(prompt)
    return response.strip().split("\n")

# MultiQuery retriever (automatic)
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

# This automatically generates query variations and combines results
docs = multi_query_retriever.get_relevant_documents("How do transformers work?")
```

### Contextual Compression

```python
"""
CONTEXTUAL COMPRESSION
======================
Filter and compress retrieved documents to reduce noise.
"""

from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# Compressor extracts only relevant parts
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever()
)

# Retrieved docs will only contain relevant portions
compressed_docs = compression_retriever.get_relevant_documents(
    "What is the attention mechanism?"
)
```

---

## 📊 RAG Evaluation

```python
"""
RAG EVALUATION METRICS
======================
Measure and improve your RAG system.
"""

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

def evaluate_rag(questions, ground_truth_answers, rag_chain):
    """
    Evaluate RAG system quality.
    
    Metrics:
    - Faithfulness: Is the answer supported by the context?
    - Answer Relevancy: Does the answer address the question?
    - Context Precision: How relevant are the retrieved docs?
    - Context Recall: Are all needed docs retrieved?
    """
    
    results = []
    for q, gt in zip(questions, ground_truth_answers):
        response = rag_chain({"query": q})
        
        results.append({
            "question": q,
            "answer": response["result"],
            "contexts": [d.page_content for d in response["source_documents"]],
            "ground_truth": gt
        })
    
    # Evaluate with RAGAS
    from datasets import Dataset
    eval_dataset = Dataset.from_list(results)
    
    scores = evaluate(
        eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision]
    )
    
    return scores

# Manual evaluation checklist
def manual_evaluation(question, answer, context, ground_truth):
    """Checklist for manual RAG evaluation."""
    checks = {
        "answer_correct": answer == ground_truth or "similar enough",
        "answer_grounded": "answer supported by retrieved context",
        "no_hallucination": "no claims not in context",
        "context_relevant": "retrieved docs are relevant",
        "answer_complete": "answer fully addresses question"
    }
    return checks
```

---

## 🛠️ Best Practices

### 1. Chunking Strategy
- Start with 500-1000 characters
- Use 10-20% overlap
- Respect document structure (headers, paragraphs)
- Consider semantic chunking for complex documents

### 2. Retrieval Optimization
- Use hybrid search for best results
- Implement reranking for precision
- Use MMR to increase diversity
- Cache frequent queries

### 3. Prompt Engineering for RAG
- Always include "based on the context"
- Ask for citations
- Handle "I don't know" cases
- Set appropriate temperature (0-0.3)

---

## ✅ Checklist

Before moving on:

- [ ] Implement document loading and chunking
- [ ] Create and use embeddings
- [ ] Set up a vector database
- [ ] Build a complete RAG pipeline
- [ ] Implement hybrid search
- [ ] Evaluate RAG system quality
- [ ] Handle edge cases (no results, irrelevant context)

---

## ➡️ Next Steps

Proceed to:
- [06-ai-agents](../06-ai-agents/) - Build autonomous AI agents
