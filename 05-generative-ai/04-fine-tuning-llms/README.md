<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# Fine-Tuning LLMs

<div align="center">

![Fine-Tuning](https://img.shields.io/badge/Module-Fine--Tuning-purple)
![Level](https://img.shields.io/badge/Level-Advanced-red)
![Time](https://img.shields.io/badge/Time-2%20weeks-blue)

**Customize large language models for your specific use cases**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand different fine-tuning approaches
- Implement LoRA and QLoRA for efficient training
- Prepare datasets for instruction tuning
- Apply RLHF concepts for alignment
- Deploy fine-tuned models

---

## 🎯 Full Fine-Tuning vs PEFT

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FINE-TUNING APPROACHES COMPARISON                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    FULL FINE-TUNING                                  │   │
│  │                  (All parameters updated)                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    Base Model (7B params)          Fine-tuned Model                        │
│    ┌───────────────────┐           ┌───────────────────┐                   │
│    │ ████████████████ │    →     │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │                   │
│    │ ████████████████ │  Train   │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │                   │
│    │ ████████████████ │  all     │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │                   │
│    │ ████████████████ │  params  │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │                   │
│    └───────────────────┘           └───────────────────┘                   │
│                                                                             │
│    ✓ Best quality                  ✗ Requires 4-8× GPU memory             │
│    ✓ Full adaptation               ✗ 7B model needs ~56GB VRAM            │
│    ✗ Catastrophic forgetting       ✗ Need to store full model copy        │
│    ✗ Expensive to train/store                                              │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    PEFT (Parameter-Efficient Fine-Tuning)            │   │
│  │                  (Only small % of parameters updated)                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    Base Model (frozen)    +    Adapter (trained)    =    Fine-tuned        │
│    ┌───────────────────┐      ┌─────────┐              ┌───────────────┐   │
│    │ ████████████████ │      │ ▓▓▓▓▓▓ │              │ ████████▓▓▓▓ │   │
│    │ ████████████████ │  +   │ ▓▓▓▓▓▓ │      =       │ ████████▓▓▓▓ │   │
│    │ ████████████████ │      │ (0.1%) │              │ ████████▓▓▓▓ │   │
│    │ ████████████████ │      └─────────┘              └───────────────┘   │
│    └───────────────────┘                                                   │
│                                                                             │
│    ✓ 10-100× less memory           ✓ Fast training                        │
│    ✓ Small adapter files (MB)      ✓ No catastrophic forgetting           │
│    ✓ Easy model switching          ✓ Consumer GPU friendly                │
│    ✗ Slightly lower quality        ✗ Not all tasks benefit equally        │
│                                                                             │
│  PEFT METHODS:                                                             │
│  ─────────────                                                             │
│                                                                             │
│    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│    │    LoRA      │  │   QLoRA      │  │   Prefix     │  │   Adapter    │ │
│    │  (0.1-1%)    │  │(4-bit+LoRA)  │  │   Tuning     │  │   Layers     │ │
│    │              │  │              │  │  (0.1%)      │  │   (1-5%)     │ │
│    │  Most        │  │  Most memory │  │  Prepend     │  │  Add small   │ │
│    │  popular     │  │  efficient   │  │  learnable   │  │  layers      │ │
│    │              │  │              │  │  tokens      │  │  between     │ │
│    └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔧 LoRA Architecture (Low-Rank Adaptation)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    LoRA: LOW-RANK ADAPTATION                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Key Insight: Weight updates during fine-tuning have LOW RANK              │
│  Instead of: W' = W + ΔW  (huge ΔW matrix)                                 │
│  LoRA does:  W' = W + BA  (B and A are small matrices)                     │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    ORIGINAL LAYER                                    │   │
│  │                                                                      │   │
│  │         Input x                                                      │   │
│  │            │                                                         │   │
│  │            ▼                                                         │   │
│  │    ┌───────────────┐                                                │   │
│  │    │   W (d × k)   │  ← Large weight matrix (frozen)                │   │
│  │    │  (4096×4096)  │     Millions of parameters                     │   │
│  │    └───────┬───────┘                                                │   │
│  │            │                                                         │   │
│  │            ▼                                                         │   │
│  │        Output h = Wx                                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    LoRA MODIFICATION                                 │   │
│  │                                                                      │   │
│  │         Input x                                                      │   │
│  │            │                                                         │   │
│  │       ┌────┴────┐                                                   │   │
│  │       │         │                                                   │   │
│  │       ▼         ▼                                                   │   │
│  │  ┌─────────┐   ┌─────────┐                                         │   │
│  │  │W (frozen)│   │ A (d×r) │  ← Down-projection                      │   │
│  │  │ (d × k) │   │(4096×16)│    r = rank (e.g., 8, 16, 64)           │   │
│  │  └────┬────┘   └────┬────┘                                         │   │
│  │       │             │                                               │   │
│  │       │             ▼                                               │   │
│  │       │        ┌─────────┐                                         │   │
│  │       │        │ B (r×k) │  ← Up-projection                        │   │
│  │       │        │ (16×4096)│    Initialized to zero                  │   │
│  │       │        └────┬────┘                                         │   │
│  │       │             │                                               │   │
│  │       │     × (α/r) │  ← Scaling factor                            │   │
│  │       │             │                                               │   │
│  │       ▼             ▼                                               │   │
│  │       └──────► + ◄──┘                                               │   │
│  │               │                                                     │   │
│  │               ▼                                                     │   │
│  │           Output h = Wx + (α/r)BAx                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  PARAMETER COMPARISON (7B model, d=4096):                                  │
│  ─────────────────────────────────────────                                 │
│                                                                             │
│    Full fine-tuning:  4096 × 4096 = 16,777,216 params per layer           │
│    LoRA (r=16):       4096 × 16 + 16 × 4096 = 131,072 params (0.8%)       │
│    LoRA (r=8):        4096 × 8 + 8 × 4096 = 65,536 params (0.4%)          │
│                                                                             │
│  KEY HYPERPARAMETERS:                                                      │
│  ────────────────────                                                      │
│                                                                             │
│    r (rank):      8-64 typical. Higher = more capacity, more params       │
│    α (alpha):     Scaling factor, often α = 2r or α = r                   │
│    target_modules: Which layers to adapt (q_proj, v_proj, etc.)           │
│    dropout:       0.05-0.1 for regularization                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 💾 QLoRA: Memory-Efficient Fine-Tuning

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    QLoRA: QUANTIZED LoRA                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Key Idea: Quantize base model to 4-bit, apply LoRA adapters              │
│                                                                             │
│  Memory Comparison (7B model):                                             │
│  ─────────────────────────────                                             │
│                                                                             │
│    Method           │ GPU Memory │ Where it fits                           │
│    ─────────────────┼────────────┼──────────────                           │
│    Full FP32        │   ~28 GB   │ A100 80GB only                          │
│    Full FP16        │   ~14 GB   │ A100 40GB, 2× RTX 3090                  │
│    LoRA FP16        │   ~14 GB   │ Same (base model still FP16)            │
│    QLoRA 8-bit      │    ~7 GB   │ RTX 3090 24GB                           │
│    QLoRA 4-bit      │   ~3.5 GB  │ RTX 3080 10GB, even laptops!            │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    QLoRA ARCHITECTURE                                │   │
│  │                                                                      │   │
│  │                    Input x                                           │   │
│  │                       │                                              │   │
│  │              ┌────────┴────────┐                                    │   │
│  │              │                 │                                    │   │
│  │              ▼                 ▼                                    │   │
│  │   ┌──────────────────┐   ┌──────────────┐                          │   │
│  │   │   W (4-bit NF4)  │   │  LoRA (FP16) │                          │   │
│  │   │                  │   │   A and B    │                          │   │
│  │   │  Quantized base  │   │   matrices   │                          │   │
│  │   │  model (frozen)  │   │  (trainable) │                          │   │
│  │   └────────┬─────────┘   └──────┬───────┘                          │   │
│  │            │                    │                                   │   │
│  │            │   ┌────────────────┘                                   │   │
│  │            │   │                                                    │   │
│  │            │   │  Dequantize on-the-fly for computation            │   │
│  │            ▼   ▼                                                    │   │
│  │          (  +  )                                                    │   │
│  │              │                                                      │   │
│  │              ▼                                                      │   │
│  │          Output                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  QLoRA INNOVATIONS:                                                        │
│  ──────────────────                                                        │
│                                                                             │
│  1. 4-bit NormalFloat (NF4)                                               │
│     Quantization format optimized for normally distributed weights         │
│     Better than INT4 for neural network weights                            │
│                                                                             │
│  2. Double Quantization                                                    │
│     Quantize the quantization constants too!                              │
│     Saves additional ~0.4 bits per parameter                              │
│                                                                             │
│  3. Paged Optimizers                                                       │
│     Use CPU memory for optimizer states when GPU runs out                 │
│     Enables training larger batch sizes                                    │
│                                                                             │
│  WHEN TO USE:                                                              │
│  ────────────                                                              │
│    ✓ Consumer GPUs (RTX 3080/4080/4090)                                   │
│    ✓ Fine-tuning 7B-70B models                                            │
│    ✓ Limited VRAM scenarios                                                │
│    ✓ Cost-effective training                                               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Training Pipeline Visualization

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FINE-TUNING TRAINING PIPELINE                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 1: LOAD BASE MODEL                                              │   │
│  │ ──────────────────────                                               │   │
│  │                                                                      │   │
│  │   model = AutoModelForCausalLM.from_pretrained(                     │   │
│  │       "meta-llama/Llama-2-7b-hf",                                   │   │
│  │       quantization_config=bnb_config,  # 4-bit for QLoRA           │   │
│  │       device_map="auto"                                             │   │
│  │   )                                                                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 2: CONFIGURE LoRA                                               │   │
│  │ ─────────────────────                                                │   │
│  │                                                                      │   │
│  │   lora_config = LoraConfig(                                         │   │
│  │       r=16,                    # Rank                               │   │
│  │       lora_alpha=32,           # Scaling (often 2×r)                │   │
│  │       target_modules=[         # Layers to adapt                    │   │
│  │           "q_proj", "v_proj",  # Attention                          │   │
│  │           "k_proj", "o_proj",                                       │   │
│  │           "gate_proj", "up_proj", "down_proj"  # FFN                │   │
│  │       ],                                                            │   │
│  │       lora_dropout=0.05                                             │   │
│  │   )                                                                 │   │
│  │   model = get_peft_model(model, lora_config)                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 3: PREPARE DATASET                                              │   │
│  │ ───────────────────────                                              │   │
│  │                                                                      │   │
│  │   Format data as instruction-response pairs:                        │   │
│  │                                                                      │   │
│  │   ### Instruction:                                                  │   │
│  │   Summarize the following article...                                │   │
│  │                                                                      │   │
│  │   ### Response:                                                     │   │
│  │   The article discusses...                                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 4: TRAIN                                                        │   │
│  │ ─────────────                                                        │   │
│  │                                                                      │   │
│  │   training_args = TrainingArguments(                                │   │
│  │       per_device_train_batch_size=4,                                │   │
│  │       gradient_accumulation_steps=4,  # Effective batch = 16        │   │
│  │       learning_rate=2e-4,                                           │   │
│  │       num_train_epochs=3,                                           │   │
│  │       fp16=True,                                                    │   │
│  │       optim="paged_adamw_8bit"                                      │   │
│  │   )                                                                 │   │
│  │                                                                      │   │
│  │   trainer = SFTTrainer(model, train_dataset, ...)                   │   │
│  │   trainer.train()                                                   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ STEP 5: SAVE & DEPLOY                                                │   │
│  │ ─────────────────────                                                │   │
│  │                                                                      │   │
│  │   # Save adapter only (small, ~100MB)                               │   │
│  │   model.save_pretrained("./my-adapter")                             │   │
│  │                                                                      │   │
│  │   # Or merge adapter into base model                                │   │
│  │   merged = model.merge_and_unload()                                 │   │
│  │   merged.save_pretrained("./my-full-model")                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Dataset Preparation Workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DATASET PREPARATION FOR FINE-TUNING                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    COMMON DATASET FORMATS                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  1. INSTRUCTION FORMAT (Alpaca-style):                                     │
│  ─────────────────────────────────────                                     │
│  {                                                                          │
│      "instruction": "Write a poem about AI",                               │
│      "input": "",  # Optional additional context                           │
│      "output": "Silicon dreams in circuits deep..."                        │
│  }                                                                          │
│                                                                             │
│  2. CHAT FORMAT (ShareGPT/OpenAI-style):                                   │
│  ───────────────────────────────────────                                   │
│  {                                                                          │
│      "conversations": [                                                    │
│          {"from": "human", "value": "What is machine learning?"},          │
│          {"from": "gpt", "value": "Machine learning is..."},               │
│          {"from": "human", "value": "Can you give an example?"},           │
│          {"from": "gpt", "value": "Sure! Consider..."}                     │
│      ]                                                                      │
│  }                                                                          │
│                                                                             │
│  3. COMPLETION FORMAT (Simple):                                            │
│  ──────────────────────────────                                            │
│  {                                                                          │
│      "text": "### Human: What is AI?\n### Assistant: AI is..."             │
│  }                                                                          │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    DATA QUALITY CHECKLIST                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│    ✓ Clean and consistent formatting                                       │
│    ✓ Diverse examples covering use cases                                   │
│    ✓ Balanced categories (if classification)                               │
│    ✓ Remove duplicates and near-duplicates                                 │
│    ✓ Check for harmful/biased content                                      │
│    ✓ Appropriate length (not too short/long)                               │
│    ✓ High-quality responses (accurate, helpful)                            │
│                                                                             │
│  DATASET SIZES:                                                            │
│  ──────────────                                                            │
│                                                                             │
│    100-500 examples:     Basic task adaptation (quick experiments)        │
│    1,000-5,000:          Good starting point for most tasks                │
│    10,000-50,000:        Comprehensive fine-tuning                         │
│    100,000+:             Domain-specific expert models                     │
│                                                                             │
│  POPULAR DATASETS:                                                         │
│  ─────────────────                                                         │
│                                                                             │
│    • Alpaca (52K)        - General instruction following                   │
│    • Dolly (15K)         - Databricks open dataset                         │
│    • OpenAssistant (160K) - Multi-turn conversations                      │
│    • CodeAlpaca (20K)    - Code instruction following                      │
│    • FLAN (1M+)          - Multi-task instruction tuning                   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📖 Topics Covered

### 1. Fine-Tuning Approaches

```
┌─────────────────────────────────────────────────────────────┐
│                    Fine-Tuning Spectrum                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Full Fine-Tuning ◄──────────────────────► Prompt Tuning   │
│  (All Parameters)                          (Few Parameters) │
│                                                             │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌──────────┐ │
│  │   Full    │  │   LoRA    │  │  Prefix   │  │  Prompt  │ │
│  │  Tuning   │  │ (0.1-1%)  │  │  Tuning   │  │  Tuning  │ │
│  └───────────┘  └───────────┘  └───────────┘  └──────────┘ │
│      100%          ~1%          ~0.1%          ~0.01%       │
│   parameters    parameters    parameters     parameters     │
└─────────────────────────────────────────────────────────────┘
```

### 2. LoRA (Low-Rank Adaptation)

```python
# LoRA decomposes weight updates into low-rank matrices
# Instead of updating W directly, we learn A and B where:
# W' = W + BA (B: d×r, A: r×k, r << min(d,k))

from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configure LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                       # Rank (lower = fewer parameters)
    lora_alpha=32,              # Scaling factor
    lora_dropout=0.1,           # Dropout for regularization
    target_modules=[            # Which layers to adapt
        "q_proj", "v_proj",     # Attention projections
        "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"  # FFN layers
    ],
    bias="none"
)

# Apply LoRA
model = get_peft_model(model, lora_config)

# Check trainable parameters
model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.0622
```

### 3. QLoRA (Quantized LoRA)

```python
from transformers import BitsAndBytesConfig
import torch

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # Normal Float 4-bit
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True        # Nested quantization
)

# Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

# Apply LoRA on top of quantized model
model = get_peft_model(model, lora_config)
```

### 4. Dataset Preparation

```python
from datasets import load_dataset

# Load instruction dataset
dataset = load_dataset("databricks/databricks-dolly-15k")

# Format for instruction tuning
def format_instruction(example):
    """Format as instruction-following prompt."""
    if example.get("context"):
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context.

### Instruction:
{example['instruction']}

### Input:
{example['context']}

### Response:
{example['response']}"""
    else:
        prompt = f"""Below is an instruction that describes a task.

### Instruction:
{example['instruction']}

### Response:
{example['response']}"""
    return {"text": prompt}

# Apply formatting
formatted_dataset = dataset.map(format_instruction)

# Tokenize
def tokenize(example):
    result = tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )
    result["labels"] = result["input_ids"].copy()
    return result

tokenized_dataset = formatted_dataset.map(tokenize, batched=True)
```

### 5. Training with SFTTrainer

```python
from trl import SFTTrainer
from transformers import TrainingArguments

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    weight_decay=0.01,
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="epoch",
    fp16=True,
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
    report_to="tensorboard"
)

# Initialize trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    tokenizer=tokenizer,
    dataset_text_field="text",
    max_seq_length=512,
    packing=True  # Pack multiple samples for efficiency
)

# Train
trainer.train()

# Save adapter weights only
model.save_pretrained("./lora-adapter")
```

### 6. Inference with Fine-Tuned Model

```python
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

# Load LoRA adapter
model = PeftModel.from_pretrained(base_model, "./lora-adapter")

# Merge weights for faster inference (optional)
model = model.merge_and_unload()

# Generate
def generate_response(instruction):
    prompt = f"""Below is an instruction that describes a task.

### Instruction:
{instruction}

### Response:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Test
response = generate_response("Explain quantum computing in simple terms")
print(response)
```

### 7. RLHF Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    RLHF Pipeline                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Step 1: Supervised Fine-Tuning (SFT)                       │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │ Base Model  │ ─▶ │ Train on    │ ─▶ │ SFT Model   │     │
│  │             │    │ Demonstrations│   │             │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                                                             │
│  Step 2: Reward Model Training                              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │ SFT Model   │ ─▶ │ Human       │ ─▶ │ Reward      │     │
│  │ Responses   │    │ Comparisons │    │ Model       │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
│                                                             │
│  Step 3: RL Fine-Tuning (PPO)                               │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │ SFT Model   │ ─▶ │ Optimize    │ ─▶ │ RLHF Model  │     │
│  │             │    │ with RM     │    │             │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
└─────────────────────────────────────────────────────────────┘
```

```python
# Simplified RLHF with TRL
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead

# Configure PPO
ppo_config = PPOConfig(
    model_name=model_name,
    learning_rate=1e-5,
    batch_size=16,
    mini_batch_size=4
)

# Load model with value head
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

# Initialize PPO trainer
ppo_trainer = PPOTrainer(
    config=ppo_config,
    model=model,
    tokenizer=tokenizer,
    dataset=dataset
)

# Training loop (simplified)
for batch in ppo_trainer.dataloader:
    # Generate responses
    responses = ppo_trainer.generate(batch["input_ids"])
    
    # Get rewards from reward model
    rewards = reward_model(batch["input_ids"], responses)
    
    # PPO update
    stats = ppo_trainer.step(batch["input_ids"], responses, rewards)
```

---

## 💡 Best Practices

| Practice | Recommendation |
|----------|----------------|
| Start small | Begin with LoRA r=8, increase if needed |
| Learning rate | Use 1e-4 to 2e-4 for LoRA |
| Batch size | Larger is better, use gradient accumulation |
| Evaluation | Always hold out test data |
| Checkpoints | Save regularly, models can diverge |

---

## 📓 Notebooks

- `01-lora-basics.ipynb` - LoRA implementation
- `02-qlora-finetuning.ipynb` - QLoRA with 4-bit quantization
- `03-dataset-preparation.ipynb` - Preparing instruction data
- `04-sft-training.ipynb` - Supervised fine-tuning
- `05-evaluation.ipynb` - Evaluating fine-tuned models

---

## 📚 Resources

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [TRL Library](https://huggingface.co/docs/trl)

---

**Next Module:** [RAG Systems →](../05-rag-systems/)
