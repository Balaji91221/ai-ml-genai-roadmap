# 🤖 Generative AI Complete Learning Module

<div align="center">

![GenAI](https://img.shields.io/badge/Level-Advanced-red)
![Duration](https://img.shields.io/badge/Duration-6--8%20Weeks-blue)
![Focus](https://img.shields.io/badge/Focus-LLMs%20%26%20Generation-purple)

</div>

---

## 📚 Module Overview

This module covers the complete generative AI stack - from transformer architecture to production applications. You'll learn everything needed to build cutting-edge AI applications.

```
┌──────────────────────────────────────────────────────────────────────────┐
│                   GENERATIVE AI LEARNING PATH (2026)                    │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Start Here                                                              │
│      ↓                                                                   │
│  01-transformer-deep-dive → Architecture fundamentals                   │
│      ↓                                                                   │
│  02-large-language-models → LLM theory & applications                   │
│      ↓                                                                   │
│  03-prompt-engineering → Effective prompting techniques                 │
│      ↓                                                                   │
│  04-fine-tuning-llms → LoRA, QLoRA, PEFT                               │
│      ↓                                                                   │
│  05-rag-systems → Retrieval-augmented generation + VannaAI + MindsDB    │
│      ↓                                                                   │
│  06-ai-agents → LangChain, CrewAI, AutoGen                              │
│      ↓                                                                   │
│  07-diffusion-models → Image generation, Stable Diffusion               │
│      ↓                                                                   │
│  08-multimodal-ai → Vision-language, audio models                       │
│      ↓                                                                   │
│  09-code-generation → Claude Code, specialized models                   │
│      ↓                                                                   │
│  Production Ready! Deploy to real applications                          │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 🧩 Module Structure

### Phase 5.1: Transformer Architecture Foundation

**📂 [01-transformer-deep-dive](./01-transformer-deep-dive/)**

- Complete transformer architecture breakdown
- Self-attention mechanism visualization
- Encoder/decoder architectures
- Multi-head attention explained
- Hands-on transformer implementation

### Phase 5.2: Large Language Models (Latest 2026)

**📂 [02-large-language-models](./02-large-language-models/)**

**Content:**
- LLM theory and architecture
- Model comparison (GPT, Claude, LLaMA, Mistral)
- API integration (OpenAI, Anthropic, LiteLLM)
- Tokenization and context windows
- Running local open-source models

**Latest Additions (2026):**
- **Lightweight Models**: Phi-4, TinyLLaMA, Gemma 2B
- **Quantization**: NF4 (best quality), INT4, BitNet
- **Specialized Models**: MedLLaMA, CodeLLaMA, Grok-1
- **Novel Architectures**: Mixture of Experts, State Space Models
- **Fine-Tuning**: QLoRA (99% memory reduction), Unsloth (2x faster)

**📓 NEW Notebook:** [06_latest_oss_experiments.ipynb](./02-large-language-models/notebooks/06_latest_oss_experiments.ipynb)
- Hands-on quantization techniques
- LoRA/QLoRA implementation
- Multimodal model experimentation
- Real-world use cases and comparisons

### Phase 5.3: Prompt Engineering Mastery

**📂 [03-prompt-engineering](./03-prompt-engineering/)**

- Prompt design principles
- Few-shot and zero-shot learning
- Chain-of-thought prompting
- Prompt injection and security
- Advanced techniques for 2026

### Phase 5.4: Fine-Tuning & Adaptation

**📂 [04-fine-tuning-llms](./04-fine-tuning-llms/)**

- Full vs parameter-efficient fine-tuning
- LoRA (Low-Rank Adaptation)
- QLoRA with quantization
- PEFT framework
- Domain adaptation

### Phase 5.5: RAG Systems (Retrieval-Augmented Generation)

**📂 [05-rag-systems](./05-rag-systems/)**

**Includes Latest (2026):**

**VannaAI - Natural Language to SQL:**
- Convert questions to SQL queries automatically
- Works with any database (PostgreSQL, MySQL, Snowflake, etc.)
- Self-improves from feedback
- Perfect for business intelligence and analytics

**MindsDB - Database AI Integration:**
- Native SQL for AI operations
- Predictive analytics without ML expertise
- AutoML and custom model support
- Real-time predictions with sub-millisecond latency
- Supports LLM integration
- Time-series forecasting and anomaly detection

**Traditional RAG:**
- Vector databases (Pinecone, Weaviate, ChromaDB)
- Embedding models and similarity search
- Retrieval strategies

### Phase 5.6: AI Agents & Automation

**📂 [06-ai-agents](./06-ai-agents/)**

- LangChain framework mastery
- Agent design patterns
- Multi-agent coordination (CrewAI, AutoGen)
- Memory and context management
- Tool integration and APIs

### Phase 5.7: Image Generation & Diffusion

**📂 [07-diffusion-models](./07-diffusion-models/)**

- Diffusion process theory
- Stable Diffusion architecture
- DALL-E and alternatives
- Fine-tuning with LoRA
- Image-to-image translation

### Phase 5.8: Multimodal AI Systems

**📂 [08-multimodal-ai](./08-multimodal-ai/)**

**Includes:**

**Vision Models:**
- LLaVA and BakLLaVA (open-source)
- GPT-4V and Claude 3.5 Vision
- Image understanding and captioning

**Audio Models:**
- Text-to-Speech (TTS): Eleven Labs, Microsoft Azure, StyleTTS2
- Speech-to-Text: Whisper, Conformer, Wav2Vec2
- Music Generation: MusicGen, Audiocraft
- Voice Cloning: ElevenLabs, Descript, OpenVoice

**Video Understanding:**
- Video analysis and summarization
- Motion understanding
- Temporal reasoning

### Phase 5.9: Code Generation (NEW!)

**📂 [09-code-generation](./09-code-generation/) - Latest 2026**

**Claude Code (Latest 2026):**
- Multifile editing capabilities
- Project-aware code understanding
- Test generation and refactoring
- Architecture suggestions
- Debugging assistance

**Other Code Models:**
- GitHub Copilot
- Code Llama
- StarCoder
- DeepSeek Coder
- Cursor IDE

---

## 🚀 Quick Start Guide

### 1. Prerequisites

```bash
# Create virtual environment
python -m venv genai-env
source genai-env/bin/activate  # On Windows: genai-env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Learning Path

**Week 1-2:** Start with [01-transformer-deep-dive](./01-transformer-deep-dive/)
- Understand the fundamental architecture
- Hands-on transformer implementation

**Week 2-3:** [02-large-language-models](./02-large-language-models/)
- Compare different LLM approaches
- Run local models with quantization
- Try the new experiments notebook

**Week 3-4:** [03-prompt-engineering](./03-prompt-engineering/)
- Master prompt design
- Test advanced techniques

**Week 4-5:** [04-fine-tuning-llms](./04-fine-tuning-llms/)
- Implement LoRA/QLoRA
- Fine-tune on custom data

**Week 5-6:** [05-rag-systems](./05-rag-systems/)
- Build RAG pipelines
- Integrate VannaAI for SQL
- Use MindsDB for predictions

**Week 6-7:** [06-ai-agents](./06-ai-agents/) + [07-diffusion-models](./07-diffusion-models/)
- Create autonomous agents
- Generate images

**Week 7-8:** [08-multimodal-ai](./08-multimodal-ai/) + [09-code-generation](./09-code-generation/)
- Combine modalities
- Build AI development tools

---

## 📊 Latest Models & Tools (January 2026)

### Text Models

| Category | Models | Best For |
|----------|--------|----------|
| **Proprietary** | Claude 3.5, GPT-4, Gemini | Production applications |
| **Open Source** | Qwen 2.5, LLaMA 3.1, Mistral NeMo | Custom fine-tuning |
| **Efficient** | Phi-4, Gemma 2B, TinyLLaMA | Edge/Mobile deployment |
| **Specialized** | CodeLLaMA, MedLLaMA | Domain-specific tasks |

### Embedding Models

| Model | Dimensions | Speed | Use Case |
|-------|-----------|-------|----------|
| text-embedding-3-large | 3072 | Medium | High precision |
| all-MiniLM-L6-v2 | 384 | Fast | CPU inference |
| jina-embeddings-v2 | 768 | Fast | Multilingual |
| bge-base-en-v1.5 | 768 | Fast | English focus |

### Image Models

- **Generation**: Stable Diffusion 3.5, DALL-E 3, Flux, Midjourney
- **Understanding**: GPT-4V, Claude 3.5 Vision, LLaVA-NeXT

### Audio Models

- **TTS**: Eleven Labs, Azure TTS, StyleTTS2
- **STT**: Whisper, Conformer, Wav2Vec2
- **Music**: MusicGen, Audiocraft

### Data & SQL

- **VannaAI**: Natural language SQL generation
- **MindsDB**: AI layer for databases with predictive analytics

---

## 🧪 Latest Open-Source Experiments

### Efficient Model Loading
```python
# INT4 + NF4 Quantization (8x memory reduction, ~3% quality loss)
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",  # Novel Format - best quality!
)
```

### Fast Fine-Tuning
```python
# QLoRA - Run 65B model on single GPU!
# 99% memory reduction + 5-10x faster training
from peft import LoraConfig, get_peft_model
```

### Multimodal Models
```python
# LLaVA - Vision + Language understanding
# BakLLaVA - Better efficiency
```

### Novel Architectures
- **Mixture of Experts**: Sparse routing (Mistral MoE)
- **State Space Models**: Mamba (O(n) complexity)
- **Hybrid Transformers**: Combining strengths

---

## ✅ Learning Objectives

After completing this module, you'll be able to:

- ✅ Understand and implement transformer architectures
- ✅ Use and fine-tune large language models
- ✅ Design effective prompts for various tasks
- ✅ Implement efficient fine-tuning with LoRA/QLoRA
- ✅ Build RAG systems with retrieval
- ✅ Create autonomous AI agents
- ✅ Generate images with diffusion models
- ✅ Work with multimodal AI systems
- ✅ Generate and understand code
- ✅ Deploy models to production
- ✅ Convert natural language to SQL (VannaAI)
- ✅ Predict & analyze with database AI (MindsDB)

---

## 🔧 Tools & Frameworks

### Core Frameworks
- `transformers` - HuggingFace library
- `torch` - PyTorch deep learning
- `langchain` - Agent and RAG framework
- `llama-index` - RAG indexing

### Optimization
- `bitsandbytes` - Quantization
- `peft` - Parameter-efficient fine-tuning
- `unsloth` - 2x faster training
- `accelerate` - Multi-GPU support

### APIs & Services
- OpenAI API
- Anthropic Claude API
- HuggingFace Inference
- LiteLLM (multi-provider)

### Specialized Tools
- `VannaAI` - SQL generation
- `MindsDB` - Database AI
- `Eleven Labs` - TTS/Voice
- `Stable Diffusion` - Image generation

---

## 📖 Resources

### Official Documentation
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [LangChain Docs](https://python.langchain.com/)
- [PyTorch Docs](https://pytorch.org/docs/)

### Benchmarks & Leaderboards
- [Open LLM Leaderboard](https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard)
- [Hugging Face Models](https://huggingface.co/models)
- [MMLU Benchmark](https://github.com/hendrycks/test)

### Learning Resources
- Parameter-Efficient Fine-Tuning Guide
- Prompt Engineering Best Practices
- RAG Tutorial
- Multi-Agent System Design

---

## 🎯 Next Steps

1. **Start**: [01-transformer-deep-dive](./01-transformer-deep-dive/README.md)
2. **Explore**: [02-large-language-models/notebooks/06_latest_oss_experiments.ipynb](./02-large-language-models/notebooks/06_latest_oss_experiments.ipynb)
3. **Build**: Create a RAG system with VannaAI or MindsDB
4. **Deploy**: Make your first GenAI application

---

## 📬 Support

- ⭐ Found this helpful? Star the repo!
- 🐛 Issues? Report them on GitHub
- 💡 Suggestions? Open a PR
- 📧 Questions? Create a discussion

---

**Made with ❤️ for the GenAI Community**

*Your journey to mastering Generative AI starts here!* 🚀
