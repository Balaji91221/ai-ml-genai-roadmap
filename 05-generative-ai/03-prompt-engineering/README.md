<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🎯 Prompt Engineering

<div align="center">

![Prompting](https://img.shields.io/badge/Level-Intermediate--Advanced-orange)
![Duration](https://img.shields.io/badge/Duration-1--2%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-LLM%20Basics-lightgrey)

</div>

---

## 📋 Overview

**What is Prompt Engineering?**

Prompt engineering is the art and science of **crafting effective inputs** to get desired outputs from language models. It's how we communicate with AI to get the best results.

> "The quality of your prompts determines the quality of your AI outputs. A well-crafted prompt can be the difference between a useless response and a brilliant one."

### Why It Matters

- **No training required**: Get better results instantly
- **Cost-effective**: Reduce API calls and tokens
- **Flexible**: Adapt models to any task
- **Essential skill**: Required for building AI applications

---

## 🎯 Prompt Engineering Techniques Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PROMPT ENGINEERING TECHNIQUES                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│                              ┌─────────────────┐                            │
│                              │   YOUR PROMPT   │                            │
│                              └────────┬────────┘                            │
│                                       │                                     │
│       ┌───────────────────────────────┼───────────────────────────────┐    │
│       │                               │                               │    │
│       ▼                               ▼                               ▼    │
│  ┌─────────┐                    ┌─────────┐                    ┌─────────┐ │
│  │ ZERO-   │                    │  FEW-   │                    │ CHAIN   │ │
│  │  SHOT   │                    │  SHOT   │                    │   OF    │ │
│  │         │                    │         │                    │THOUGHT  │ │
│  └────┬────┘                    └────┬────┘                    └────┬────┘ │
│       │                              │                              │      │
│       ▼                              ▼                              ▼      │
│  No examples                   Provide 2-5                    "Let's think │
│  Just describe                 examples of                    step by step"│
│  the task                      input→output                                │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                      ADVANCED TECHNIQUES                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   TREE OF    │  │    SELF-     │  │   REACT      │  │   PROMPT     │   │
│  │   THOUGHT    │  │ CONSISTENCY  │  │  (Reasoning  │  │   CHAINING   │   │
│  │              │  │              │  │  + Acting)   │  │              │   │
│  │  Explore     │  │  Sample N    │  │              │  │  Break into  │   │
│  │  multiple    │  │  responses,  │  │  Thought →   │  │  subtasks,   │   │
│  │  reasoning   │  │  majority    │  │  Action →    │  │  chain       │   │
│  │  paths       │  │  vote        │  │  Observation │  │  together    │   │
│  └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 💬 System/User/Assistant Message Structure

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CHAT MESSAGE STRUCTURE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  SYSTEM MESSAGE (Sets behavior, persona, rules)                     │   │
│  │  ──────────────────────────────────────────────                     │   │
│  │                                                                      │   │
│  │  "You are a helpful Python programming assistant. You:              │   │
│  │   - Write clean, well-documented code                               │   │
│  │   - Follow PEP 8 style guidelines                                   │   │
│  │   - Explain your code with comments                                 │   │
│  │   - Ask clarifying questions when needed                            │   │
│  │                                                                      │   │
│  │   Constraints:                                                       │   │
│  │   - Only provide Python solutions                                   │   │
│  │   - Never execute code that could be harmful                        │   │
│  │   - If unsure, acknowledge limitations"                             │   │
│  │                                                                      │   │
│  │  🎯 Purpose: Defines WHO the model is and HOW it should behave      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  USER MESSAGE (Your request/question)                               │   │
│  │  ────────────────────────────────────                               │   │
│  │                                                                      │   │
│  │  "Write a function to check if a string is a palindrome."           │   │
│  │                                                                      │   │
│  │  🎯 Purpose: The actual task or question you want answered          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  ASSISTANT MESSAGE (Model's response)                               │   │
│  │  ────────────────────────────────────                               │   │
│  │                                                                      │   │
│  │  "Here's a Python function to check palindromes:                    │   │
│  │                                                                      │   │
│  │   def is_palindrome(s: str) -> bool:                                │   │
│  │       '''Check if a string is a palindrome.'''                      │   │
│  │       cleaned = s.lower().replace(' ', '')                          │   │
│  │       return cleaned == cleaned[::-1]"                              │   │
│  │                                                                      │   │
│  │  🎯 Purpose: Previous responses (for context in multi-turn)         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  In Code (OpenAI API):                                                     │
│  ─────────────────────                                                     │
│                                                                             │
│    messages = [                                                            │
│        {"role": "system", "content": "You are a Python expert..."},       │
│        {"role": "user", "content": "Write a palindrome checker"},          │
│        {"role": "assistant", "content": "Here's the function..."},        │
│        {"role": "user", "content": "Can you add type hints?"}              │
│    ]                                                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔗 Chain-of-Thought Prompting

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    CHAIN-OF-THOUGHT (CoT) PROMPTING                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Problem: "A store had 45 apples. They sold 20% of them and then           │
│            received a shipment of 15 more. How many apples now?"           │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  WITHOUT CoT (Direct answer - often wrong)                          │   │
│  │  ─────────────────────────────────────────                          │   │
│  │                                                                      │   │
│  │  Prompt: "Answer: How many apples?"                                 │   │
│  │  Response: "51 apples" ❌ (Incorrect!)                               │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  WITH CoT (Step-by-step reasoning)                                  │   │
│  │  ─────────────────────────────────                                  │   │
│  │                                                                      │   │
│  │  Prompt: "Let's solve this step by step:"                           │   │
│  │                                                                      │   │
│  │  Response:                                                          │   │
│  │  Step 1: Start with 45 apples                                       │   │
│  │  Step 2: Calculate 20% of 45 = 0.20 × 45 = 9 apples sold           │   │
│  │  Step 3: Remaining = 45 - 9 = 36 apples                            │   │
│  │  Step 4: Add shipment = 36 + 15 = 51 apples                        │   │
│  │                                                                      │   │
│  │  Answer: 51 apples ✓                                                │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  COT TRIGGER PHRASES:                                                      │
│  ────────────────────                                                      │
│                                                                             │
│    • "Let's think step by step"                                            │
│    • "Let's work through this carefully"                                   │
│    • "First, ... Then, ... Finally, ..."                                   │
│    • "Let's break this down"                                               │
│    • "Show your reasoning"                                                 │
│                                                                             │
│  WHEN TO USE CoT:                                                          │
│  ────────────────                                                          │
│                                                                             │
│    ✓ Math problems                  ✗ Simple factual questions            │
│    ✓ Logic puzzles                  ✗ Translation                          │
│    ✓ Multi-step reasoning           ✗ Simple classification              │
│    ✓ Code debugging                 ✗ When speed is critical              │
│    ✓ Complex analysis                                                      │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📝 Few-Shot Learning Examples

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FEW-SHOT PROMPTING                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Concept: Show the model examples of the task before asking it to perform  │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  ZERO-SHOT (No examples)                                            │   │
│  │  ───────────────────────                                            │   │
│  │                                                                      │   │
│  │  "Classify the sentiment: 'This movie was terrible'"                │   │
│  │  → May output: "negative", "Negative", "bad", "1 star" (inconsistent)│  │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  FEW-SHOT (With examples)                                           │   │
│  │  ───────────────────────                                            │   │
│  │                                                                      │   │
│  │  "Classify the sentiment of movie reviews.                          │   │
│  │                                                                      │   │
│  │   Review: 'An absolute masterpiece of cinema!'                      │   │
│  │   Sentiment: positive                                               │   │
│  │                                                                      │   │
│  │   Review: 'Waste of time, boring plot.'                             │   │
│  │   Sentiment: negative                                               │   │
│  │                                                                      │   │
│  │   Review: 'It was okay, nothing special.'                           │   │
│  │   Sentiment: neutral                                                │   │
│  │                                                                      │   │
│  │   Review: 'This movie was terrible'                                 │   │
│  │   Sentiment:"                                                       │   │
│  │                                                                      │   │
│  │  → Output: "negative" (consistent format!) ✓                        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  HOW MANY EXAMPLES?                                                        │
│  ──────────────────                                                        │
│                                                                             │
│    1-2 examples: Basic format guidance                                     │
│    3-5 examples: Optimal for most tasks (recommended)                      │
│    5+ examples:  Diminishing returns, uses more tokens                     │
│                                                                             │
│  BEST PRACTICES:                                                           │
│  ───────────────                                                           │
│                                                                             │
│    ✓ Use diverse examples (cover edge cases)                               │
│    ✓ Keep examples similar in format                                       │
│    ✓ Order can matter (put hardest last)                                   │
│    ✓ Match examples to your actual use case                                │
│    ✗ Don't use conflicting examples                                        │
│    ✗ Don't use examples with errors                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 📋 Prompt Templates and Best Practices

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PROMPT TEMPLATES & BEST PRACTICES                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  UNIVERSAL PROMPT STRUCTURE:                                               │
│  ──────────────────────────                                                │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. CONTEXT (Optional)                                              │   │
│  │     Background information the model needs                          │   │
│  │                                                                      │   │
│  │  2. INSTRUCTION                                                     │   │
│  │     Clear task description                                          │   │
│  │                                                                      │   │
│  │  3. INPUT                                                           │   │
│  │     The specific data to process                                    │   │
│  │                                                                      │   │
│  │  4. OUTPUT FORMAT                                                   │   │
│  │     How you want the response structured                            │   │
│  │                                                                      │   │
│  │  5. EXAMPLES (Optional)                                             │   │
│  │     Few-shot demonstrations                                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  EXAMPLE TEMPLATE:                                                         │
│  ─────────────────                                                         │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  You are a {role} expert.                           ← Context       │   │
│  │                                                                      │   │
│  │  Task: {task_description}                           ← Instruction   │   │
│  │                                                                      │   │
│  │  Input: {user_input}                                ← Input         │   │
│  │                                                                      │   │
│  │  Requirements:                                      ← Constraints   │   │
│  │  - {requirement_1}                                                  │   │
│  │  - {requirement_2}                                                  │   │
│  │                                                                      │   │
│  │  Output format: {format_specification}              ← Format        │   │
│  │                                                                      │   │
│  │  Example:                                           ← Few-shot      │   │
│  │  Input: {example_input}                                             │   │
│  │  Output: {example_output}                                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  DO's AND DON'Ts:                                                          │
│  ───────────────                                                           │
│                                                                             │
│  ✅ DO:                              ❌ DON'T:                              │
│  ─────                               ───────                               │
│  • Be specific and clear             • Be vague ("make it good")          │
│  • Provide context                   • Assume the model knows context     │
│  • Specify output format             • Leave format ambiguous             │
│  • Use delimiters for input          • Mix instructions with data         │
│  • Test and iterate                  • Use first draft in production      │
│  • Handle edge cases                 • Assume perfect behavior            │
│                                                                             │
│  DELIMITERS (Separate input from instructions):                            │
│  ──────────────────────────────────────────────                            │
│                                                                             │
│    ```text```    or    """text"""    or    <text>text</text>              │
│    ---           or    ###           or    Input:                          │
│                                                                             │
│  Example:                                                                  │
│    "Summarize the following text delimited by triple quotes:               │
│     '''                                                                    │
│     {long_text_here}                                                       │
│     '''                                                                    │
│     Summary:"                                                              │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 Learning Objectives

By the end of this module, you will master:

- ✅ Core prompting techniques (zero-shot, few-shot)
- ✅ Chain-of-thought reasoning
- ✅ System prompt design
- ✅ Output formatting and control
- ✅ Handling edge cases and errors
- ✅ Advanced techniques (tree-of-thought, self-consistency)

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| Prompting Basics | Zero-shot, few-shot, instruction | [01_prompting_basics.ipynb](./notebooks/01_prompting_basics.ipynb) |
| Chain of Thought | Step-by-step reasoning | [02_chain_of_thought.ipynb](./notebooks/02_chain_of_thought.ipynb) |
| System Prompts | Persona, format, constraints | [03_system_prompts.ipynb](./notebooks/03_system_prompts.ipynb) |
| Output Formatting | JSON, structured data | [04_output_formatting.ipynb](./notebooks/04_output_formatting.ipynb) |
| Advanced Techniques | ToT, self-consistency, decomposition | [05_advanced_techniques.ipynb](./notebooks/05_advanced_techniques.ipynb) |
| Prompt Templates | Reusable patterns | [06_prompt_templates.ipynb](./notebooks/06_prompt_templates.ipynb) |

---

## 🔬 Prompting Techniques

### 1. Zero-Shot Prompting

Directly ask the model without examples.

```python
# Basic zero-shot
prompt = "Translate the following English text to French: 'Hello, how are you?'"

# Better zero-shot with clear instruction
prompt = """Task: Translate English to French
Input: Hello, how are you?
Output:"""

# Even better with context
prompt = """You are a professional translator specializing in English-French translation.

Translate the following text to French, maintaining the tone and formality:
"Hello, how are you?"

French translation:"""
```

### 2. Few-Shot Prompting

Provide examples to guide the model.

```python
few_shot_prompt = """Classify the sentiment of the following movie reviews.

Review: "This movie was absolutely fantastic! Best film I've seen this year."
Sentiment: Positive

Review: "Terrible acting, boring plot. Waste of time."
Sentiment: Negative

Review: "It was okay, nothing special but not bad either."
Sentiment: Neutral

Review: "The cinematography was stunning but the story was confusing."
Sentiment:"""

# The model will respond: "Mixed" or "Neutral" based on the pattern
```

### 3. Chain-of-Thought (CoT) Prompting

Ask the model to show its reasoning step by step.

```python
# Without CoT (often gets wrong answer)
prompt = "If John has 3 apples and buys 2 more bags with 5 apples each, how many apples does he have?"

# With CoT (more reliable)
cot_prompt = """If John has 3 apples and buys 2 more bags with 5 apples each, how many apples does he have?

Let's think step by step:
1. John starts with 3 apples
2. He buys 2 bags, each containing 5 apples
3. Apples from bags: 2 × 5 = 10 apples
4. Total apples: 3 + 10 = 13 apples

Answer: 13 apples"""

# Trigger CoT with simple phrase
simple_cot_prompt = """Question: If John has 3 apples and buys 2 more bags with 5 apples each, how many apples does he have?

Let's work through this step by step:"""
```

### 4. System Prompts (For Chat Models)

Define the model's behavior, persona, and constraints.

```python
# Basic system prompt
system_prompt = "You are a helpful assistant."

# Detailed system prompt
system_prompt = """You are an expert Python developer with 10 years of experience.

Your responsibilities:
1. Write clean, efficient, well-documented code
2. Follow PEP 8 style guidelines
3. Include error handling and edge cases
4. Explain your code with comments

Your constraints:
- Only provide Python code (no other languages)
- Always use type hints
- Include docstrings for all functions
- If you're unsure, say so rather than guessing

Response format:
- Start with a brief explanation of your approach
- Provide the code in a code block
- End with usage examples"""

# Persona-based system prompt
system_prompt = """You are "CodeMentor", a friendly programming tutor who specializes in helping beginners.

Teaching style:
- Use simple analogies to explain complex concepts
- Break down problems into small steps
- Celebrate small wins and encourage questions
- Avoid jargon; if you must use technical terms, explain them

When answering:
- First acknowledge the student's question
- Explain the concept simply
- Provide a working code example
- Suggest a small exercise to practice"""
```

---

## 📐 Output Formatting

### Structured JSON Output

```python
json_prompt = """Extract information from the following text and return it as JSON.

Text: "John Smith, a 32-year-old software engineer from San Francisco, joined the company on March 15, 2023. He specializes in Python and machine learning."

Return a JSON object with these fields:
- name (string)
- age (integer)
- occupation (string)
- location (string)
- join_date (string, ISO format)
- skills (array of strings)

JSON Output:"""

# Expected response:
# {
#   "name": "John Smith",
#   "age": 32,
#   "occupation": "software engineer",
#   "location": "San Francisco",
#   "join_date": "2023-03-15",
#   "skills": ["Python", "machine learning"]
# }

# With explicit schema
schema_prompt = """Extract person information as JSON matching this schema:

Schema:
{
  "name": string,
  "age": number,
  "occupation": string,
  "location": string,
  "skills": string[]
}

Text: {text}

JSON (no markdown, just raw JSON):"""
```

### Forcing Specific Formats

```python
# Multiple choice
mc_prompt = """Answer the following question by responding with ONLY the letter (A, B, C, or D).

Question: What is the capital of France?
A) London
B) Berlin
C) Paris
D) Madrid

Answer:"""

# Yes/No questions
yn_prompt = """Answer the following question with ONLY "Yes" or "No".

Question: Is Python a programming language?

Answer:"""

# Numbered list
list_prompt = """List the top 5 machine learning algorithms for classification.

Format your response as a numbered list:
1. [Algorithm Name]: [One sentence description]"""
```

---

## 🚀 Advanced Techniques

### 1. Self-Consistency

Generate multiple reasoning paths and take majority vote.

```python
def self_consistency(prompt, n_samples=5, temperature=0.7):
    """
    Generate multiple responses and find consensus.
    More reliable for complex reasoning tasks.
    """
    responses = []
    
    for _ in range(n_samples):
        response = chat_completion(
            messages=[{"role": "user", "content": prompt + "\n\nLet's think step by step:"}],
            temperature=temperature
        )
        responses.append(response)
    
    # Extract final answers and find majority
    answers = [extract_final_answer(r) for r in responses]
    majority_answer = max(set(answers), key=answers.count)
    confidence = answers.count(majority_answer) / len(answers)
    
    return majority_answer, confidence, responses
```

### 2. Prompt Chaining

Break complex tasks into smaller prompts.

```python
def analyze_and_respond(user_query):
    """Chain multiple prompts for complex tasks."""
    
    # Step 1: Understand the query
    understanding_prompt = f"""Analyze this user query and identify:
    1. Main topic
    2. User intent (question, request, complaint, etc.)
    3. Key entities mentioned
    4. Required information to respond
    
    Query: {user_query}"""
    
    analysis = chat_completion([{"role": "user", "content": understanding_prompt}])
    
    # Step 2: Gather information (if needed)
    # This could involve RAG, database lookup, etc.
    
    # Step 3: Generate response based on analysis
    response_prompt = f"""Based on this analysis of a user query:
    
    {analysis}
    
    Original query: {user_query}
    
    Generate a helpful, accurate response:"""
    
    final_response = chat_completion([{"role": "user", "content": response_prompt}])
    
    return final_response
```

### 3. ReAct Pattern (Reasoning + Acting)

Combine reasoning with tool use.

```python
react_prompt = """You have access to these tools:
- search(query): Search the web for information
- calculate(expression): Perform mathematical calculations
- lookup(entity): Look up information about an entity

Use this format:
Thought: [Your reasoning about what to do next]
Action: [tool_name(arguments)]
Observation: [Result of the action]
... (repeat as needed)
Thought: I now have enough information
Answer: [Your final answer]

Question: What is the population of France multiplied by 2?

Thought: I need to find the population of France first.
Action: lookup("France population")
Observation: The population of France is approximately 67 million.
Thought: Now I need to multiply this by 2.
Action: calculate("67000000 * 2")
Observation: 134000000
Thought: I now have enough information.
Answer: The population of France multiplied by 2 is 134 million."""
```

---

## 📝 Prompt Templates Library

### Code Generation

```python
CODE_GENERATION_TEMPLATE = """Write a Python function that {task_description}.

Requirements:
{requirements}

The function should:
- Have a clear docstring explaining its purpose
- Include type hints for all parameters and return value
- Handle edge cases appropriately
- Be efficient and readable

```python
# Your code here
```

After the code, provide:
1. Example usage
2. Expected output
3. Any important notes or limitations"""
```

### Data Analysis

```python
DATA_ANALYSIS_TEMPLATE = """Analyze the following data and provide insights.

Data:
{data}

Please provide:
1. **Summary Statistics**: Key metrics and their values
2. **Patterns & Trends**: Notable patterns you observe
3. **Anomalies**: Any unusual data points or outliers
4. **Recommendations**: Actionable insights based on the data
5. **Limitations**: Any caveats or limitations in this analysis

Format your response with clear headers and bullet points."""
```

### Content Writing

```python
CONTENT_WRITING_TEMPLATE = """Write a {content_type} about {topic}.

Audience: {audience}
Tone: {tone}
Length: {length}

Requirements:
- {requirement_1}
- {requirement_2}
- {requirement_3}

Structure:
{structure}

Please write the content now:"""
```

---

## 🎓 Best Practices

### DO ✅

1. **Be specific**: Clearly state what you want
2. **Provide context**: Give relevant background
3. **Use examples**: Show the format you expect
4. **Iterate**: Refine prompts based on results
5. **Test edge cases**: Try unusual inputs

### DON'T ❌

1. **Be vague**: "Make it better" doesn't help
2. **Overload**: Too many instructions confuse the model
3. **Assume knowledge**: Be explicit about context
4. **Skip testing**: Always validate outputs
5. **Ignore errors**: Learn from failures

---

## ✅ Checklist

Before moving on:

- [ ] Master zero-shot and few-shot prompting
- [ ] Apply chain-of-thought for reasoning tasks
- [ ] Write effective system prompts
- [ ] Format outputs as JSON and structured data
- [ ] Use prompt chaining for complex tasks
- [ ] Create reusable prompt templates

---

## ➡️ Next Steps

Proceed to:
- [04-fine-tuning-llms](../04-fine-tuning-llms/) - Custom model training
