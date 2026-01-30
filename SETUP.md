# 🔧 Environment Setup Guide

<div align="center">

**Get your development environment ready for AI/ML learning**

</div>

---

## 📋 Prerequisites

Before you begin, ensure you have:

- **Operating System**: Windows 10+, macOS 10.15+, or Ubuntu 18.04+
- **RAM**: Minimum 8GB (16GB recommended for deep learning)
- **Storage**: At least 20GB free space
- **Python**: Version 3.9+ (3.10 recommended)

---

## 🐍 Python Installation

### Option 1: Anaconda (Recommended for Beginners)

1. Download [Anaconda](https://www.anaconda.com/download)
2. Install with default settings
3. Open Anaconda Navigator or Anaconda Prompt

### Option 2: Python + pip

1. Download [Python](https://www.python.org/downloads/)
2. During installation, check "Add Python to PATH"
3. Verify installation:
   ```bash
   python --version
   pip --version
   ```

---

## 🏗️ Project Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/ai-ml-genai-roadmap.git
cd ai-ml-genai-roadmap
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
.\venv\Scripts\activate
```

Or with Conda:
```bash
conda create -n aiml python=3.10
conda activate aiml
```

### 3. Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# For GPU support (if you have NVIDIA GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 4. Install Jupyter

```bash
pip install jupyter
jupyter notebook
```

---

## 🔑 API Keys Setup

Create a `.env` file in the project root:

```bash
# .env file
# OpenAI API Key (for GPT models)
OPENAI_API_KEY=sk-your-key-here

# Anthropic API Key (for Claude)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Hugging Face Token (for model downloads)
HF_TOKEN=hf_your-token-here

# Optional: Vector Database Keys
PINECONE_API_KEY=your-key-here
```

**Getting API Keys:**
- OpenAI: https://platform.openai.com/api-keys
- Anthropic: https://console.anthropic.com/
- Hugging Face: https://huggingface.co/settings/tokens

**⚠️ Important**: Never commit `.env` to git! It's in `.gitignore` by default.

---

## 🖥️ IDE Setup

### VS Code (Recommended)

1. Install [VS Code](https://code.visualstudio.com/)
2. Install extensions:
   - Python (Microsoft)
   - Jupyter (Microsoft)
   - GitHub Copilot (optional)
   - Pylance

3. Configure Python interpreter:
   - Open Command Palette (`Cmd+Shift+P` / `Ctrl+Shift+P`)
   - Type "Python: Select Interpreter"
   - Choose your virtual environment

### Jupyter Notebooks

```bash
# Start Jupyter
jupyter notebook

# Or JupyterLab
pip install jupyterlab
jupyter lab
```

---

## 🎮 GPU Setup (Optional)

For deep learning, a GPU significantly speeds up training.

### NVIDIA GPU

1. Install [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
2. Install [cuDNN](https://developer.nvidia.com/cudnn)
3. Verify:
   ```python
   import torch
   print(torch.cuda.is_available())  # Should print True
   print(torch.cuda.device_count())  # Number of GPUs
   ```

### Google Colab (Free GPU)

1. Go to [Google Colab](https://colab.research.google.com/)
2. Create new notebook
3. Runtime → Change runtime type → GPU

---

## ✅ Verification

Run this script to verify your setup:

```python
# verify_setup.py
import sys
print(f"Python version: {sys.version}")

# Check core libraries
import numpy as np
print(f"✓ NumPy {np.__version__}")

import pandas as pd
print(f"✓ Pandas {pd.__version__}")

import sklearn
print(f"✓ Scikit-learn {sklearn.__version__}")

import torch
print(f"✓ PyTorch {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")

import transformers
print(f"✓ Transformers {transformers.__version__}")

try:
    import openai
    print(f"✓ OpenAI library installed")
except ImportError:
    print("✗ OpenAI not installed")

try:
    import langchain
    print(f"✓ LangChain {langchain.__version__}")
except ImportError:
    print("✗ LangChain not installed")

print("\n🎉 Setup complete! You're ready to learn AI/ML!")
```

Run it:
```bash
python verify_setup.py
```

---

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `pip install` fails | Try `pip install --upgrade pip` first |
| CUDA not found | Reinstall PyTorch with correct CUDA version |
| Import errors | Ensure virtual environment is activated |
| Memory errors | Close other applications or use Google Colab |
| API key errors | Check `.env` file and key format |

### Getting Help

1. Check the error message carefully
2. Search on Stack Overflow
3. Open an issue in this repository
4. Join our community Discord

---

## 🚀 Next Steps

1. Start with [01-foundations/01-python-essentials](./01-foundations/01-python-essentials/)
2. Work through the roadmap in order
3. Complete the hands-on projects
4. Build your portfolio!

**Happy Learning!** 🎓
