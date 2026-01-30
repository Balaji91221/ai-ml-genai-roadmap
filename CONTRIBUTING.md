# Contributing to AI/ML/GenAI Roadmap

Thank you for your interest in contributing! This document provides guidelines for contributing to this repository.

## 📋 Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How to Contribute](#how-to-contribute)
- [Contribution Types](#contribution-types)
- [Style Guidelines](#style-guidelines)
- [Pull Request Process](#pull-request-process)

---

## Code of Conduct

This project adheres to a Code of Conduct. By participating, you are expected to:

- Be respectful and inclusive
- Provide constructive feedback
- Focus on what is best for the community
- Show empathy towards others

---

## How to Contribute

### 1. Fork the Repository

```bash
# Fork via GitHub UI, then clone your fork
git clone https://github.com/YOUR_USERNAME/ai-ml-genai-roadmap.git
cd ai-ml-genai-roadmap
```

### 2. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-fix-name
```

### 3. Make Your Changes

- Follow the style guidelines
- Test your changes
- Update documentation if needed

### 4. Commit Your Changes

```bash
git add .
git commit -m "feat: add new module on XYZ"
```

Use conventional commit messages:
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation changes
- `style:` - Formatting changes
- `refactor:` - Code refactoring
- `test:` - Adding tests
- `chore:` - Maintenance tasks

### 5. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request via GitHub.

---

## Contribution Types

### 🆕 New Content

- **New modules**: Additional topics not covered
- **New notebooks**: Hands-on examples
- **New projects**: Practice projects with solutions
- **Translations**: Content in other languages

### 📝 Improvements

- **Fix errors**: Typos, code bugs, inaccuracies
- **Clarify content**: Better explanations
- **Update outdated**: Keep content current
- **Add examples**: More code samples

### 🔧 Technical

- **Improve code**: Better implementations
- **Add tests**: Testing notebooks/code
- **Update dependencies**: Keep libraries current

---

## Style Guidelines

### Documentation

- Use clear, simple English
- Include code examples
- Add diagrams where helpful
- Link to resources

### Notebooks

```python
# Cell 1: Imports and setup
import numpy as np
import pandas as pd

# Cell 2: Clear section header with explanation
"""
## Section Title

Explanation of what this section covers.
"""

# Cell 3: Code with comments
# Descriptive comment
result = some_function(data)
result
```

### Code

- Follow PEP 8
- Add type hints
- Include docstrings
- Keep functions focused

---

## Pull Request Process

1. Ensure your PR description clearly describes:
   - What changes were made
   - Why the changes were made
   - Any related issues

2. Ensure all tests pass

3. Update the README if needed

4. Request review from maintainers

5. Address any feedback

---

## Questions?

Open an issue with the "question" label.

**Thank you for contributing!** 🙏
