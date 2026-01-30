<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🤖 Large Language Models (LLMs)

<div align="center">

![LLMs](https://img.shields.io/badge/Level-Advanced-red)
![Duration](https://img.shields.io/badge/Duration-2--3%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Transformers-lightgrey)

</div>

---

## 📋 Overview

**What are Large Language Models?**

Large Language Models (LLMs) are neural networks trained on massive amounts of text data to understand and generate human-like language. They represent a paradigm shift in AI - instead of task-specific models, we now have **general-purpose** models that can handle diverse tasks through natural language.

### The LLM Revolution

| Era | Approach | Example |
|-----|----------|---------|
| **Pre-2018** | Task-specific models | Sentiment classifier, NER model |
| **2018-2022** | Fine-tuned transformers | BERT fine-tuned for classification |
| **2022+** | Foundation models + prompting | GPT-4, Claude, LLaMA |

---

## 🏗️ LLM Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LLM ARCHITECTURE (Decoder-Only)                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│    Input: "The capital of France is"                                       │
│                                                                             │
│    ┌───────────────────────────────────────────────────────────────────┐   │
│    │  TOKENIZATION                                                      │   │
│    │  "The capital of France is" → [464, 3139, 286, 4881, 318]         │   │
│    └───────────────────────────────────────────────────────────────────┘   │
│                                          │                                  │
│                                          ▼                                  │
│    ┌───────────────────────────────────────────────────────────────────┐   │
│    │  TOKEN EMBEDDING + POSITIONAL ENCODING                            │   │
│    │  Each token → d_model dimensional vector (e.g., 4096)             │   │
│    └───────────────────────────────────────────────────────────────────┘   │
│                                          │                                  │
│                                          ▼                                  │
│    ┌───────────────────────────────────────────────────────────────────┐   │
│    │  TRANSFORMER DECODER BLOCKS (×N layers, e.g., 32-80)             │   │
│    │  ┌─────────────────────────────────────────────────────────────┐ │   │
│    │  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │ │   │
│    │  │  │ Causal Self-  │  │   Add & Norm  │  │  Feed-Forward │   │ │   │
│    │  │  │  Attention    │→ │  (Residual)   │→ │    Network    │   │ │   │
│    │  │  │ (Multi-Head)  │  │               │  │   (MLP/FFN)   │   │ │   │
│    │  │  └───────────────┘  └───────────────┘  └───────────────┘   │ │   │
│    │  │                                              │              │ │   │
│    │  │                                    ┌─────────┴────────┐    │ │   │
│    │  │                                    │    Add & Norm    │    │ │   │
│    │  │                                    └──────────────────┘    │ │   │
│    │  └─────────────────────────────────────────────────────────────┘ │   │
│    └───────────────────────────────────────────────────────────────────┘   │
│                                          │                                  │
│                                          ▼                                  │
│    ┌───────────────────────────────────────────────────────────────────┐   │
│    │  OUTPUT HEAD                                                       │   │
│    │  Linear layer → Vocabulary size (e.g., 32000-128000)              │   │
│    │  Softmax → Probability distribution over all tokens               │   │
│    └───────────────────────────────────────────────────────────────────┘   │
│                                          │                                  │
│                                          ▼                                  │
│    Next Token Prediction: "Paris" (highest probability)                    │
│                                                                             │
│    Repeat auto-regressively:                                               │
│    "The capital of France is Paris" → predict "." ...                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Model Size Comparison

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LLM MODEL SIZE EVOLUTION                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Parameters (Billions)                                                      │
│  │                                                                          │
│  │ 1800B ─┤                                              ┌───────────────┐  │
│  │        │                                              │   GPT-4       │  │
│  │        │                                              │   (est.)      │  │
│  │        │                                              └───────────────┘  │
│  │        │                                                                 │
│  │  540B ─┤                              ┌────────────────────────┐         │
│  │        │                              │   PaLM   Megatron-Turing│        │
│  │        │                              └────────────────────────┘         │
│  │        │                                                                 │
│  │  405B ─┤                                              ┌─────────────┐    │
│  │        │                                              │ LLaMA 3.1   │    │
│  │        │                                              │   405B      │    │
│  │        │                                              └─────────────┘    │
│  │  175B ─┤                          ┌─────────────────┐                    │
│  │        │                          │     GPT-3       │                    │
│  │        │                          └─────────────────┘                    │
│  │        │                                                                 │
│  │   70B ─┤                      ┌─────────────────────────────┐            │
│  │        │                      │  LLaMA 2/3  │  Qwen 2.5    │            │
│  │        │                      └─────────────────────────────┘            │
│  │        │                                                                 │
│  │    7B ─┤          ┌──────────────────────────────────────────┐          │
│  │        │          │  Mistral  │  LLaMA 7B  │  Qwen 7B       │          │
│  │        │          └──────────────────────────────────────────┘          │
│  │        │                                                                 │
│  │  1.5B ─┤  ┌───────────────────────┐                                     │
│  │        │  │   GPT-2   │   Phi-2   │                                     │
│  │        │  └───────────────────────┘                                     │
│  │        │                                                                 │
│  └────────┴──────────────────────────────────────────────────────────►     │
│           2019    2020    2021    2022    2023    2024       Year          │
│                                                                             │
│  Key Insight: Bigger isn't always better!                                  │
│  • LLaMA 3.1 8B beats GPT-3 175B on many benchmarks                       │
│  • Efficient training + better data > more parameters                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📝 Tokenization and Vocabulary

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    TOKENIZATION IN LLMs                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Input Text: "Hello, how are you? I'm learning about LLMs! 🚀"             │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  GPT TOKENIZER (BPE - Byte Pair Encoding)                           │   │
│  │  Vocabulary: ~50,000 tokens                                         │   │
│  │                                                                      │   │
│  │  "Hello" "," " how" " are" " you" "?" " I" "'" "m" " learning"     │   │
│  │  " about" " LL" "Ms" "!" " 🚀"                                       │   │
│  │                                                                      │   │
│  │  → 15 tokens                                                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  LLaMA TOKENIZER (SentencePiece)                                    │   │
│  │  Vocabulary: ~32,000 tokens                                         │   │
│  │                                                                      │   │
│  │  "▁Hello" "," "▁how" "▁are" "▁you" "?" "▁I" "'" "m"               │   │
│  │  "▁learning" "▁about" "▁LL" "Ms" "!" "▁" "🚀"                      │   │
│  │                                                                      │   │
│  │  → 16 tokens (▁ = space indicator)                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Token to Index Mapping:                                                   │
│  ───────────────────────                                                   │
│    "Hello" → 15496                                                         │
│    "how"   → 3919                                                          │
│    "LLMs"  → [4344, 44, 5765] (3 tokens for rare word!)                   │
│                                                                             │
│  Important Implications:                                                   │
│  ───────────────────────                                                   │
│  • Token ≠ Word: "unbelievable" = ["un", "believ", "able"]                │
│  • Pricing by tokens, not words                                            │
│  • Context length = max tokens (not words)                                 │
│  • Rare words use more tokens (hence cost more)                            │
│  • Non-English often uses more tokens per word                             │
│                                                                             │
│  Vocabulary Sizes by Model:                                                │
│  ──────────────────────────                                                │
│  • GPT-2:        50,257 tokens                                             │
│  • GPT-4:        ~100,000 tokens                                           │
│  • LLaMA:        32,000 tokens                                             │
│  • LLaMA 3:      128,000 tokens                                            │
│  • Claude:       ~100,000 tokens                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Pre-training vs Fine-tuning

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PRE-TRAINING vs FINE-TUNING                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      PRE-TRAINING PHASE                              │   │
│  │                   (Expensive, done once by labs)                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    ┌───────────────────┐        ┌───────────────────┐                      │
│    │ Massive Corpus    │        │ Random Weights    │                      │
│    │ • Wikipedia       │        │ (Randomly         │                      │
│    │ • Books           │   →    │  Initialized)     │                      │
│    │ • Web pages       │        │                   │                      │
│    │ • Code            │        │ ┌───────────────┐ │                      │
│    │ • 1-10+ TB text   │        │ │ Transformer   │ │                      │
│    └───────────────────┘        │ │ (Untrained)   │ │                      │
│                                 │ └───────────────┘ │                      │
│                                 └─────────┬─────────┘                      │
│                                           │                                 │
│                              Next Token Prediction                         │
│                              (Self-supervised)                             │
│                                           │                                 │
│                                           ▼                                 │
│                                 ┌───────────────────┐                      │
│                                 │ BASE MODEL        │                      │
│                                 │ (Foundation Model)│                      │
│                                 │ • General knowledge│                     │
│                                 │ • Language patterns│                     │
│                                 │ • NOT helpful yet │                      │
│                                 └─────────┬─────────┘                      │
│                                           │                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      FINE-TUNING PHASE                               │   │
│  │              (Cheaper, customizes for specific use)                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                           │                                 │
│         ┌─────────────────────────────────┼─────────────────────────────┐  │
│         │                                 │                             │  │
│         ▼                                 ▼                             ▼  │
│  ┌──────────────┐               ┌──────────────┐              ┌──────────┐│
│  │ Instruction  │               │     RLHF     │              │  Domain  ││
│  │ Fine-Tuning  │               │  (Alignment) │              │ Specific ││
│  │              │               │              │              │          ││
│  │ Q&A pairs,   │               │ Human        │              │ Medical, ││
│  │ Chat format  │               │ preferences  │              │ Legal,   ││
│  └──────┬───────┘               └──────┬───────┘              │ Code     ││
│         │                              │                      └────┬─────┘│
│         ▼                              ▼                           │      │
│  ┌──────────────┐               ┌──────────────┐                   │      │
│  │Instruct Model│               │ Chat Model   │                   │      │
│  │(follows cmds)│               │(helpful,safe)│                   │      │
│  └──────────────┘               └──────────────┘                   │      │
│         │                              │                           │      │
│         └──────────────────────────────┼───────────────────────────┘      │
│                                        ▼                                   │
│                              ┌──────────────────┐                          │
│                              │   DEPLOYED LLM   │                          │
│                              │  (GPT-4, Claude, │                          │
│                              │   LLaMA-Chat)    │                          │
│                              └──────────────────┘                          │
│                                                                             │
│  Cost Comparison:                                                          │
│  ────────────────                                                          │
│  Pre-training LLaMA 70B:  ~$1-5 million (1000s of GPUs, weeks)            │
│  Fine-tuning with LoRA:   ~$100-1000 (1 GPU, hours)                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🎲 Inference: Temperature and Sampling

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    INFERENCE: TEMPERATURE & SAMPLING                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Context: "The weather today is"                                           │
│  Model output (logits before softmax):                                     │
│                                                                             │
│    sunny: 2.5,  rainy: 1.8,  cloudy: 1.5,  windy: 0.5,  snowy: 0.2        │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      TEMPERATURE SCALING                             │   │
│  │                                                                      │   │
│  │  softmax(logits / temperature)                                      │   │
│  │                                                                      │   │
│  │  T = 0 (Greedy/Deterministic)    T = 1.0 (Default)    T = 2.0       │   │
│  │  ─────────────────────────────   ───────────────────  ────────────  │   │
│  │  sunny:  1.00  ████████████     sunny:  0.50  █████  sunny: 0.30 ██│   │
│  │  rainy:  0.00                    rainy:  0.25  ██     rainy: 0.24 ██│   │
│  │  cloudy: 0.00                    cloudy: 0.18  █      cloudy:0.21 █ │   │
│  │  windy:  0.00                    windy:  0.05         windy: 0.14   │   │
│  │  snowy:  0.00                    snowy:  0.02         snowy: 0.11   │   │
│  │                                                                      │   │
│  │  ← More deterministic            Balanced        More random →      │   │
│  │  ← Same output every time        Creative        Very random       │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      SAMPLING STRATEGIES                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  1. GREEDY DECODING (T=0)                                                  │
│     Always pick highest probability token                                  │
│     ✓ Deterministic, fast                                                  │
│     ✗ Repetitive, boring                                                   │
│                                                                             │
│  2. TOP-K SAMPLING                                                         │
│     Sample from top K most likely tokens                                   │
│                                                                             │
│     K=3: [sunny, rainy, cloudy] → sample from these only                  │
│     K=50: More diversity, more risk of bad tokens                         │
│                                                                             │
│  3. TOP-P (NUCLEUS) SAMPLING                                               │
│     Sample from smallest set where cumulative prob ≥ p                    │
│                                                                             │
│     P=0.9:                                                                 │
│       sunny (0.50) → cumsum = 0.50                                        │
│       rainy (0.25) → cumsum = 0.75                                        │
│       cloudy(0.18) → cumsum = 0.93 ≥ 0.9 ✓                               │
│       Sample from: [sunny, rainy, cloudy]                                 │
│                                                                             │
│     ✓ Adapts to distribution shape                                        │
│     ✓ Confident → fewer options, uncertain → more options                 │
│                                                                             │
│  4. COMBINED (Most Common)                                                 │
│     temperature=0.7, top_p=0.9, top_k=40                                  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  WHEN TO USE WHAT:                                                   │   │
│  │                                                                      │   │
│  │  T=0-0.3   → Code generation, factual Q&A, math                     │   │
│  │  T=0.5-0.7 → General chat, balanced creativity                      │   │
│  │  T=0.8-1.0 → Creative writing, brainstorming                        │   │
│  │  T>1.0     → Very experimental, often nonsensical                   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🧬 LLM Families

### Encoder-Only Models (BERT Family)

**Best for**: Classification, NER, similarity tasks

```
Input: "The movie was [MASK] entertaining"
       ↓
   [ENCODER]
       ↓
Output: "very" (fills the mask)
```

| Model | Organization | Parameters | Key Features |
|-------|--------------|------------|--------------|
| BERT | Google | 110M-340M | Bidirectional, MLM pretraining |
| RoBERTa | Meta | 125M-355M | Better training, more data |
| DistilBERT | Hugging Face | 66M | Distilled, faster |
| ALBERT | Google | 12M-235M | Parameter sharing |

### Decoder-Only Models (GPT Family)

**Best for**: Text generation, chat, reasoning

```
Input: "Once upon a time"
       ↓
   [DECODER]
       ↓
Output: "Once upon a time, there was a dragon..."
```

#### 🏢 Proprietary Models (API Access)
| Model | Organization | Parameters | Key Features |
|-------|--------------|------------|--------------|
| GPT-4o | OpenAI | Unknown | Multimodal, fast, affordable |
| GPT-4 Turbo | OpenAI | ~1.7T (est.) | 128K context, vision |
| Claude 3.5 Sonnet | Anthropic | Unknown | Best balanced, 200K context |
| Claude 3 Opus | Anthropic | Unknown | Most capable |
| Gemini 2.0 | Google | Various | Multimodal, integrated |

#### 🆓 Open-Source Models (Run Locally!)
| Model | Organization | Sizes | Best For |
|-------|--------------|-------|----------|
| **LLaMA 3.1** | Meta | 8B, 70B, 405B | General purpose, multilingual |
| **LLaMA 3.2** | Meta | 1B, 3B, 11B, 90B | Vision + lightweight |
| **Mistral** | Mistral AI | 7B | Fast, efficient |
| **Mixtral** | Mistral AI | 8x7B, 8x22B | MoE, high quality |
| **Qwen 2.5** | Alibaba | 0.5B-72B | Multilingual, coding |
| **Phi-3/3.5** | Microsoft | 3.8B-14B | Small but powerful |
| **Gemma 2** | Google | 2B, 9B, 27B | Lightweight |
| **DeepSeek V2** | DeepSeek | 16B, 236B | Reasoning, code |
| **CodeLlama** | Meta | 7B-70B | Code generation |
| **StarCoder 2** | BigCode | 3B-15B | Code completion |

### Encoder-Decoder Models (T5 Family)

**Best for**: Translation, summarization, seq2seq tasks

```
Input: "Translate to French: Hello world"
       ↓
   [ENCODER] → [DECODER]
       ↓
Output: "Bonjour le monde"
```

---

## 🎯 Learning Objectives

By the end of this module, you will:

- ✅ Understand LLM architectures and training
- ✅ Use OpenAI, Anthropic, and open-source LLM APIs
- ✅ Choose the right model for your task
- ✅ Understand tokenization and context windows
- ✅ Implement basic LLM applications
- ✅ Handle rate limits, costs, and safety

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| LLM Overview | Architectures, families, capabilities | [01_llm_overview.ipynb](./notebooks/01_llm_overview.ipynb) |
| Tokenization | BPE, WordPiece, understanding tokens | [02_tokenization.ipynb](./notebooks/02_tokenization.ipynb) |
| OpenAI API | GPT-4, embeddings, best practices | [03_openai_api.ipynb](./notebooks/03_openai_api.ipynb) |
| Anthropic API | Claude models, system prompts | [04_anthropic_api.ipynb](./notebooks/04_anthropic_api.ipynb) |
| Open Source LLMs | LLaMA, Mistral, local deployment | [05_open_source_llms.ipynb](./notebooks/05_open_source_llms.ipynb) |
| Hugging Face | Model hub, transformers library | [06_hugging_face.ipynb](./notebooks/06_hugging_face.ipynb) |
| LLM Evaluation | Benchmarks, metrics | [07_llm_evaluation.ipynb](./notebooks/07_llm_evaluation.ipynb) |

---

## 🔬 Working with LLMs

### Using OpenAI API

```python
"""
OPENAI API BASICS
=================
Interacting with GPT models through the API.
"""

from openai import OpenAI
import os

# Initialize client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def chat_completion(messages, model="gpt-4", temperature=0.7, max_tokens=1000):
    """
    Send a chat completion request to OpenAI.
    
    Parameters:
        messages: List of message dicts with 'role' and 'content'
        model: Model to use
        temperature: Randomness (0=deterministic, 1=creative)
        max_tokens: Maximum response length
    
    Returns:
        Generated response text
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content

# Example: Simple chat
messages = [
    {"role": "system", "content": "You are a helpful AI assistant specialized in explaining machine learning concepts."},
    {"role": "user", "content": "Explain what a transformer is in simple terms."}
]

response = chat_completion(messages)
print(response)

# Example: With conversation history
conversation = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "How do I read a CSV file in Python?"},
    {"role": "assistant", "content": "You can use pandas: `pd.read_csv('file.csv')`"},
    {"role": "user", "content": "How do I filter rows where column 'age' is greater than 25?"}
]

response = chat_completion(conversation)
print(response)
```

### Using Anthropic (Claude)

```python
"""
ANTHROPIC CLAUDE API
====================
Working with Claude models for safe, helpful AI.
"""

from anthropic import Anthropic

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def claude_completion(prompt, system="You are a helpful assistant.", 
                     model="claude-3-sonnet-20240229", max_tokens=1000):
    """
    Send a completion request to Claude.
    
    Claude's system prompts are particularly effective for:
    - Setting persona and tone
    - Defining response format
    - Establishing safety guidelines
    """
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return message.content[0].text

# Example with detailed system prompt
system_prompt = """You are an expert Python developer. When answering:
1. Always provide working code examples
2. Explain your reasoning step by step
3. Mention potential edge cases
4. Follow PEP 8 style guidelines"""

response = claude_completion(
    prompt="How do I implement a binary search algorithm?",
    system=system_prompt
)
print(response)
```

### Using Open Source LLMs (Hugging Face)

```python
"""
OPEN SOURCE LLMS WITH HUGGING FACE
==================================
Running LLMs locally or through the Inference API.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# Option 1: Using the pipeline (easiest)
def generate_with_pipeline(prompt, model_name="mistralai/Mistral-7B-Instruct-v0.2"):
    """
    Generate text using Hugging Face pipeline.
    Great for quick experiments.
    """
    generator = pipeline(
        "text-generation",
        model=model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Format prompt for instruction-tuned model
    formatted_prompt = f"<s>[INST] {prompt} [/INST]"
    
    response = generator(
        formatted_prompt,
        max_new_tokens=500,
        temperature=0.7,
        do_sample=True,
        return_full_text=False
    )
    
    return response[0]['generated_text']

# Option 2: Direct model loading (more control)
class LocalLLM:
    def __init__(self, model_name="meta-llama/Llama-2-7b-chat-hf"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_8bit=True  # Quantization for memory efficiency
        )
    
    def generate(self, prompt, max_new_tokens=500, temperature=0.7):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(prompt):]  # Remove prompt from response

# Option 3: Using Hugging Face Inference API (cloud)
from huggingface_hub import InferenceClient

def hf_inference_api(prompt, model="mistralai/Mistral-7B-Instruct-v0.2"):
    """Use Hugging Face's hosted inference API."""
    client = InferenceClient(token=os.getenv("HF_TOKEN"))
    
    response = client.text_generation(
        prompt,
        model=model,
        max_new_tokens=500,
        temperature=0.7
    )
    return response
```

---

## 🎫 Understanding Tokenization

```python
"""
TOKENIZATION DEEP DIVE
======================
Understanding how LLMs process text.
"""

import tiktoken  # OpenAI's tokenizer

def analyze_tokens(text, model="gpt-4"):
    """
    Analyze how text is tokenized.
    
    Key insights:
    - 1 token ≈ 4 characters in English
    - Common words = 1 token
    - Rare words = multiple tokens
    - Numbers tokenize inconsistently
    """
    encoding = tiktoken.encoding_for_model(model)
    tokens = encoding.encode(text)
    
    print(f"Text: {text}")
    print(f"Number of tokens: {len(tokens)}")
    print(f"Tokens: {tokens}")
    print(f"Token strings: {[encoding.decode([t]) for t in tokens]}")
    print(f"Characters per token: {len(text) / len(tokens):.2f}")
    
    return tokens

# Examples
analyze_tokens("Hello, how are you today?")
print()
analyze_tokens("Pneumonoultramicroscopicsilicovolcanoconiosis")
print()
analyze_tokens("The answer is 1234567890")

# Why tokenization matters:
# 1. Cost: APIs charge per token
# 2. Context: Models have token limits (4K, 8K, 32K, 128K)
# 3. Performance: Efficient tokenization = better results

def estimate_cost(text, model="gpt-4", input_cost_per_1k=0.03, output_cost_per_1k=0.06):
    """Estimate API cost for a request."""
    encoding = tiktoken.encoding_for_model(model)
    input_tokens = len(encoding.encode(text))
    
    # Estimate output (typically similar to input for Q&A)
    estimated_output_tokens = input_tokens
    
    input_cost = (input_tokens / 1000) * input_cost_per_1k
    output_cost = (estimated_output_tokens / 1000) * output_cost_per_1k
    
    print(f"Input tokens: {input_tokens}")
    print(f"Estimated cost: ${input_cost + output_cost:.4f}")
    
    return input_tokens, input_cost + output_cost
```

---

## 📊 Model Selection Guide

| Use Case | Recommended Model | Why |
|----------|-------------------|-----|
| **Complex reasoning** | GPT-4, Claude 3 Opus | Best reasoning capabilities |
| **Chat applications** | GPT-3.5, Claude 3 Sonnet | Good quality, lower cost |
| **Code generation** | GPT-4, Claude, CodeLlama | Trained on code |
| **Embeddings** | text-embedding-3-small | Purpose-built for similarity |
| **Local/Private** | LLaMA 3, Mistral | Open weights, self-hosted |
| **Low latency** | GPT-3.5, Claude 3 Haiku | Faster inference |
| **Long documents** | Claude 3 (200K), GPT-4 (128K) | Extended context |
| **Cost-sensitive** | Mistral, open source | Free or low cost |

---

## 🔒 Best Practices

### 1. API Key Management
```python
# Never hardcode API keys!
import os
from dotenv import load_dotenv

load_dotenv()  # Load from .env file
api_key = os.getenv("OPENAI_API_KEY")

# .env file (add to .gitignore!)
# OPENAI_API_KEY=sk-xxx
# ANTHROPIC_API_KEY=sk-xxx
```

### 2. Error Handling & Retries
```python
import time
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=60)
)
def robust_api_call(messages, model="gpt-4"):
    """API call with automatic retries for rate limits."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error: {e}, retrying...")
        raise
```

### 3. Cost Control
```python
def cost_controlled_generation(prompt, max_budget=0.10):
    """Ensure API calls stay within budget."""
    encoding = tiktoken.encoding_for_model("gpt-4")
    input_tokens = len(encoding.encode(prompt))
    
    estimated_cost = input_tokens / 1000 * 0.03 + 1000 / 1000 * 0.06
    
    if estimated_cost > max_budget:
        raise ValueError(f"Estimated cost ${estimated_cost:.2f} exceeds budget ${max_budget}")
    
    return chat_completion([{"role": "user", "content": prompt}])
```

---

## ✅ Checklist

Before moving on:

- [ ] Understand different LLM architectures (encoder/decoder)
- [ ] Use OpenAI API for completions
- [ ] Use Claude API with effective system prompts
- [ ] Run open-source LLMs locally
- [ ] Understand tokenization and context windows
- [ ] Implement proper error handling
- [ ] Manage API costs effectively

---

## ➡️ Next Steps

Proceed to:
- [03-prompt-engineering](../03-prompt-engineering/) - Master the art of prompting
