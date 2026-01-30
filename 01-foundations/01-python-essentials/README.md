<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🐍 Python Essentials for AI/ML

<div align="center">

![Python](https://img.shields.io/badge/Level-Beginner-brightgreen)
![Duration](https://img.shields.io/badge/Duration-1--2%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-None-lightgrey)

</div>

---

## 📋 Overview

**Why Python for AI/ML?**

Python is the **undisputed leader** in AI and Machine Learning for several compelling reasons:

1. **Simplicity**: Clean syntax that reads like English, allowing you to focus on concepts rather than code complexity
2. **Rich Ecosystem**: Extensive libraries (NumPy, Pandas, TensorFlow, PyTorch) built specifically for AI/ML
3. **Community Support**: Largest community of data scientists and ML engineers
4. **Versatility**: From data preprocessing to model deployment, Python handles it all
5. **Industry Standard**: Used by Google, Meta, OpenAI, and virtually every AI company

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

- ✅ Write clean, Pythonic code following best practices
- ✅ Use Python data structures effectively (lists, dictionaries, sets, tuples)
- ✅ Implement control flow and functions
- ✅ Work with classes and object-oriented programming
- ✅ Handle files and exceptions properly
- ✅ Use list comprehensions and generators
- ✅ Understand Python's memory management and optimization

---

## 📚 Topics Covered

### 1. Python Fundamentals (2-3 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Variables & Data Types | int, float, str, bool, None | [01_variables_datatypes.ipynb](./notebooks/01_variables_datatypes.ipynb) |
| Operators | Arithmetic, comparison, logical, bitwise | [02_operators.ipynb](./notebooks/02_operators.ipynb) |
| Strings | Manipulation, formatting, methods | [03_strings.ipynb](./notebooks/03_strings.ipynb) |
| Type Conversion | Casting between types | [04_type_conversion.ipynb](./notebooks/04_type_conversion.ipynb) |

### 2. Data Structures (2-3 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Lists | Ordered, mutable sequences | [05_lists.ipynb](./notebooks/05_lists.ipynb) |
| Tuples | Ordered, immutable sequences | [06_tuples.ipynb](./notebooks/06_tuples.ipynb) |
| Dictionaries | Key-value pairs | [07_dictionaries.ipynb](./notebooks/07_dictionaries.ipynb) |
| Sets | Unordered, unique elements | [08_sets.ipynb](./notebooks/08_sets.ipynb) |

### 3. Control Flow (1-2 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Conditionals | if, elif, else statements | [09_conditionals.ipynb](./notebooks/09_conditionals.ipynb) |
| Loops | for, while, break, continue | [10_loops.ipynb](./notebooks/10_loops.ipynb) |
| Comprehensions | List, dict, set comprehensions | [11_comprehensions.ipynb](./notebooks/11_comprehensions.ipynb) |

### 4. Functions & Modules (2-3 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Functions | Defining, calling, arguments | [12_functions.ipynb](./notebooks/12_functions.ipynb) |
| Lambda Functions | Anonymous functions | [13_lambda.ipynb](./notebooks/13_lambda.ipynb) |
| Decorators | Function wrappers | [14_decorators.ipynb](./notebooks/14_decorators.ipynb) |
| Modules & Packages | Importing, creating modules | [15_modules.ipynb](./notebooks/15_modules.ipynb) |

### 5. Object-Oriented Programming (2-3 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| Classes & Objects | OOP fundamentals | [16_classes.ipynb](./notebooks/16_classes.ipynb) |
| Inheritance | Class hierarchies | [17_inheritance.ipynb](./notebooks/17_inheritance.ipynb) |
| Polymorphism | Method overriding | [18_polymorphism.ipynb](./notebooks/18_polymorphism.ipynb) |
| Magic Methods | `__init__`, `__str__`, `__repr__` | [19_magic_methods.ipynb](./notebooks/19_magic_methods.ipynb) |

### 6. Advanced Topics (1-2 days)

| Topic | Description | Notebook |
|-------|-------------|----------|
| File Handling | Reading, writing files | [20_file_handling.ipynb](./notebooks/20_file_handling.ipynb) |
| Exception Handling | try, except, finally | [21_exceptions.ipynb](./notebooks/21_exceptions.ipynb) |
| Generators | yield, memory efficiency | [22_generators.ipynb](./notebooks/22_generators.ipynb) |
| Context Managers | with statement | [23_context_managers.ipynb](./notebooks/23_context_managers.ipynb) |

---

## 💻 Code Examples

### Example 1: Essential Data Structures

```python
# Lists - Ordered, mutable, allows duplicates
numbers = [1, 2, 3, 4, 5]
numbers.append(6)           # Add element
numbers.extend([7, 8, 9])   # Add multiple elements
sliced = numbers[2:5]       # Slicing: [3, 4, 5]

# Dictionaries - Key-value pairs, fast lookup O(1)
model_params = {
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100
}
model_params['optimizer'] = 'adam'  # Add new key

# List Comprehension - Pythonic way to create lists
squares = [x**2 for x in range(10)]
even_squares = [x**2 for x in range(10) if x % 2 == 0]
```

### Example 2: Functions for ML

```python
def preprocess_data(data, normalize=True, remove_outliers=False):
    """
    Preprocess data for machine learning.
    
    Args:
        data: Input data (list or array)
        normalize: Whether to normalize data (default: True)
        remove_outliers: Whether to remove outliers (default: False)
    
    Returns:
        Preprocessed data
    """
    result = data.copy()
    
    if remove_outliers:
        # Remove values outside 2 standard deviations
        mean = sum(result) / len(result)
        std = (sum((x - mean)**2 for x in result) / len(result))**0.5
        result = [x for x in result if abs(x - mean) < 2 * std]
    
    if normalize:
        min_val, max_val = min(result), max(result)
        result = [(x - min_val) / (max_val - min_val) for x in result]
    
    return result

# Usage
raw_data = [1, 2, 3, 100, 4, 5, 6]  # 100 is an outlier
clean_data = preprocess_data(raw_data, normalize=True, remove_outliers=True)
```

### Example 3: Classes for ML Models

```python
class NeuralNetworkLayer:
    """A simple representation of a neural network layer."""
    
    def __init__(self, input_size, output_size, activation='relu'):
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.weights = None
        self.biases = None
    
    def initialize_weights(self):
        """Initialize weights using Xavier initialization."""
        import random
        scale = (2 / (self.input_size + self.output_size)) ** 0.5
        self.weights = [
            [random.gauss(0, scale) for _ in range(self.output_size)]
            for _ in range(self.input_size)
        ]
        self.biases = [0] * self.output_size
    
    def __repr__(self):
        return f"Layer({self.input_size} -> {self.output_size}, {self.activation})"


# Usage
layer1 = NeuralNetworkLayer(784, 256, 'relu')
layer2 = NeuralNetworkLayer(256, 10, 'softmax')
print(layer1)  # Layer(784 -> 256, relu)
```

---

## 🧪 Practice Exercises

### Exercise 1: Data Processing
Implement a function that reads a CSV-like string and returns statistics.

### Exercise 2: Matrix Operations
Create a `Matrix` class with addition, multiplication, and transpose methods.

### Exercise 3: Data Pipeline
Build a data preprocessing pipeline using generators for memory efficiency.

See [exercises/](./exercises/) folder for complete exercise descriptions and solutions.

---

## 📖 Resources

### Official Documentation
- [Python Official Documentation](https://docs.python.org/3/)
- [Python Tutorial](https://docs.python.org/3/tutorial/)

### Recommended Reading
- "Fluent Python" by Luciano Ramalho
- "Python Tricks" by Dan Bader
- "Effective Python" by Brett Slatkin

### Online Courses
- [Python for Everybody (Coursera)](https://www.coursera.org/specializations/python)
- [Real Python Tutorials](https://realpython.com/)

---

## ✅ Checklist

Before moving to the next module, ensure you can:

- [ ] Create and manipulate all Python data structures
- [ ] Write functions with *args, **kwargs, and default parameters
- [ ] Use list comprehensions and generator expressions
- [ ] Create classes with inheritance and magic methods
- [ ] Handle files and exceptions properly
- [ ] Understand variable scope and memory management

---

## ➡️ Next Steps

Once you've completed this module, proceed to:
- [02-mathematics-for-ai](../02-mathematics-for-ai/) - Mathematical foundations for AI/ML
