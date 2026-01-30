# 🤖 LLM & Prompt Engineering Cheatsheet

## OpenAI API
```python
from openai import OpenAI

client = OpenAI()

# Chat completion
response = client.chat.completions.create(
    model="gpt-4",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7,
    max_tokens=500
)
print(response.choices[0].message.content)

# With streaming
stream = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```

## Anthropic API
```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-3-opus-20240229",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Hello, Claude!"}
    ]
)
print(response.content[0].text)
```

## Prompt Patterns

### Zero-Shot
```
Classify this review as positive or negative:
"Great product, fast shipping!"
```

### Few-Shot
```
Classify reviews:
Review: "Loved it!" → Positive
Review: "Terrible quality" → Negative
Review: "Amazing service!" → ?
```

### Chain-of-Thought
```
Solve step by step:
Q: If John has 5 apples and gives 2 to Mary, 
   then buys 3 more, how many does he have?
A: Let's think step by step:
1. John starts with 5 apples
2. He gives 2 to Mary: 5 - 2 = 3 apples
3. He buys 3 more: 3 + 3 = 6 apples
Answer: 6 apples
```

### System Prompts
```python
system_prompt = """You are an expert Python developer.
Rules:
- Write clean, documented code
- Follow PEP 8 style guide
- Include error handling
- Add type hints"""
```

### Output Formatting
```
Extract information from this text and return as JSON:
{
  "name": "...",
  "age": ...,
  "occupation": "..."
}
```

## RAG Patterns

### Basic RAG
```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Create embeddings
embeddings = OpenAIEmbeddings()

# Create vector store
vectorstore = Chroma.from_documents(documents, embeddings)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# Create QA chain
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(),
    retriever=retriever
)

# Query
result = qa.invoke("What is...?")
```

### Chunking Strategies
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Recursive splitting (recommended)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
chunks = splitter.split_documents(documents)
```

## Agent Patterns

### ReAct Agent
```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain.tools import Tool

# Define tools
tools = [
    Tool(
        name="Search",
        func=search_function,
        description="Search for information"
    )
]

# Create agent
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)

# Run
result = executor.invoke({"input": "Find information about..."})
```

## Common Parameters

| Parameter | Description | Typical Range |
|-----------|-------------|---------------|
| temperature | Randomness | 0.0-1.0 |
| max_tokens | Max output length | 100-4000 |
| top_p | Nucleus sampling | 0.0-1.0 |
| frequency_penalty | Reduce repetition | 0.0-2.0 |
| presence_penalty | Encourage new topics | 0.0-2.0 |

## Token Counting
```python
import tiktoken

encoder = tiktoken.encoding_for_model("gpt-4")
tokens = encoder.encode("Hello, world!")
print(f"Token count: {len(tokens)}")
```

## Best Practices

1. **Be specific** - Clear instructions get better results
2. **Use delimiters** - Separate sections with `###` or `---`
3. **Specify format** - JSON, bullet points, numbered lists
4. **Give examples** - Few-shot prompting improves accuracy
5. **Ask for reasoning** - "Think step by step"
6. **Set constraints** - Length, tone, style
7. **Iterate** - Refine prompts based on outputs
