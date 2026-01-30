<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🤖 AI Agents

<div align="center">

![Agents](https://img.shields.io/badge/Level-Advanced-red)
![Duration](https://img.shields.io/badge/Duration-2%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-LLMs%20%2B%20RAG-lightgrey)

</div>

---

## 📋 Overview

**What are AI Agents?**

AI Agents are autonomous systems that use LLMs as their "brain" to **reason, plan, and take actions** to accomplish goals. Unlike simple chatbots, agents can:

- Break down complex tasks into steps
- Use tools (search, code execution, APIs)
- Learn from feedback and iterate
- Maintain memory across interactions

### The Agent Paradigm Shift

```
Traditional LLM:  Input → LLM → Output (one-shot)

AI Agent:         Goal → Plan → Execute → Observe → Reflect → Repeat
                         ↑                                    │
                         └────────────────────────────────────┘
```

---

## 🏗️ Agent Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         AI AGENT ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────┐                         ┌─────────────────────┐   │
│  │   MEMORY    │                         │       TOOLS         │   │
│  │ • Short-term│                         │ • Search            │   │
│  │ • Long-term │                         │ • Code Execution    │   │
│  │ • Episodic  │                         │ • APIs              │   │
│  └──────┬──────┘                         │ • File Operations   │   │
│         │                                └──────────┬──────────┘   │
│         │         ┌─────────────────┐              │              │
│         └────────►│   LLM BRAIN     │◄─────────────┘              │
│                   │ (Reasoning &    │                             │
│                   │  Planning)      │                             │
│                   └────────┬────────┘                             │
│                            │                                       │
│                   ┌────────▼────────┐                             │
│                   │  ACTION LOOP    │                             │
│                   │ Think→Act→Obs   │                             │
│                   └─────────────────┘                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🎯 Learning Objectives

By the end of this module, you will:

- ✅ Understand agent architectures (ReAct, Plan-and-Execute)
- ✅ Build agents with LangChain and LangGraph
- ✅ Create custom tools for agents
- ✅ Implement multi-agent systems
- ✅ Handle agent safety and reliability
- ✅ Deploy production-ready agents

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| Agent Fundamentals | Concepts, architectures, patterns | [01_agent_fundamentals.ipynb](./notebooks/01_agent_fundamentals.ipynb) |
| LangChain Agents | Building with LangChain | [02_langchain_agents.ipynb](./notebooks/02_langchain_agents.ipynb) |
| Custom Tools | Creating agent tools | [03_custom_tools.ipynb](./notebooks/03_custom_tools.ipynb) |
| ReAct Pattern | Reasoning + Acting | [04_react_agents.ipynb](./notebooks/04_react_agents.ipynb) |
| LangGraph | Stateful agent workflows | [05_langgraph.ipynb](./notebooks/05_langgraph.ipynb) |
| Multi-Agent Systems | CrewAI, AutoGen | [06_multi_agent.ipynb](./notebooks/06_multi_agent.ipynb) |
| Agent Memory | Short-term and long-term | [07_agent_memory.ipynb](./notebooks/07_agent_memory.ipynb) |
| Production Agents | Deployment, monitoring | [08_production_agents.ipynb](./notebooks/08_production_agents.ipynb) |

---

## 🔬 Building AI Agents

### Simple ReAct Agent with LangChain

```python
"""
REACT AGENT
===========
Reasoning + Acting pattern for tool-using agents.

Loop: Thought → Action → Observation → Thought → ...
"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool, tool
from langchain_openai import ChatOpenAI
from langchain import hub

# Initialize LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Define tools
@tool
def search(query: str) -> str:
    """Search the web for information. Use for current events or facts."""
    # In production, use actual search API
    return f"Search results for: {query}"

@tool  
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions. Input should be a valid math expression."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"

@tool
def get_weather(location: str) -> str:
    """Get current weather for a location."""
    # In production, use weather API
    return f"Weather in {location}: 72°F, Sunny"

tools = [search, calculator, get_weather]

# Get the ReAct prompt template
prompt = hub.pull("hwchase17/react")

# Create agent
agent = create_react_agent(llm, tools, prompt)

# Create executor with error handling
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

# Run agent
response = agent_executor.invoke({
    "input": "What's the weather in New York and what's 25 * 4?"
})
print(response["output"])
```

### Custom Tools

```python
"""
CUSTOM TOOLS
============
Create specialized tools for your agent.
"""

from langchain.tools import BaseTool, StructuredTool
from langchain.pydantic_v1 import BaseModel, Field
from typing import Type, Optional

# Method 1: Using @tool decorator (simple)
@tool
def get_stock_price(symbol: str) -> str:
    """Get the current stock price for a given symbol (e.g., AAPL, GOOGL)."""
    # Simulated - use actual API in production
    prices = {"AAPL": 175.50, "GOOGL": 140.25, "MSFT": 378.90}
    price = prices.get(symbol.upper(), "Unknown")
    return f"The current price of {symbol.upper()} is ${price}"

# Method 2: Using StructuredTool (with schema)
class SearchInput(BaseModel):
    query: str = Field(description="The search query")
    num_results: int = Field(default=5, description="Number of results to return")

def advanced_search(query: str, num_results: int = 5) -> str:
    """Perform an advanced search with configurable results."""
    return f"Found {num_results} results for '{query}'"

search_tool = StructuredTool.from_function(
    func=advanced_search,
    name="advanced_search",
    description="Search with configurable number of results",
    args_schema=SearchInput
)

# Method 3: Custom Tool Class (most control)
class DatabaseQueryTool(BaseTool):
    name = "database_query"
    description = "Query the company database for employee or product information"
    
    def _run(self, query: str) -> str:
        """Execute the database query."""
        # Simulated database query
        if "employee" in query.lower():
            return "Found 150 employees matching criteria"
        elif "product" in query.lower():
            return "Found 50 products in inventory"
        return "No results found"
    
    async def _arun(self, query: str) -> str:
        """Async version of run."""
        return self._run(query)

db_tool = DatabaseQueryTool()
```

### LangGraph for Complex Workflows

```python
"""
LANGGRAPH
=========
Build stateful, multi-step agent workflows with explicit control flow.
"""

from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
import operator

# Define state schema
class AgentState(TypedDict):
    messages: Annotated[Sequence[str], operator.add]
    current_step: str
    research_results: str
    final_answer: str

# Define node functions
def research_node(state: AgentState) -> AgentState:
    """Gather information based on the query."""
    query = state["messages"][-1]
    # Simulate research
    research = f"Research findings for: {query}"
    return {
        "research_results": research,
        "current_step": "analyze"
    }

def analyze_node(state: AgentState) -> AgentState:
    """Analyze the research results."""
    research = state["research_results"]
    # Simulate analysis
    analysis = f"Analysis of: {research}"
    return {
        "current_step": "respond",
        "messages": [f"Analysis complete: {analysis}"]
    }

def respond_node(state: AgentState) -> AgentState:
    """Generate final response."""
    return {
        "final_answer": "Based on my research and analysis...",
        "current_step": "done"
    }

def should_continue(state: AgentState) -> str:
    """Determine next step based on current state."""
    step = state.get("current_step", "research")
    if step == "analyze":
        return "analyze"
    elif step == "respond":
        return "respond"
    elif step == "done":
        return END
    return "research"

# Build graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("research", research_node)
workflow.add_node("analyze", analyze_node)
workflow.add_node("respond", respond_node)

# Add edges
workflow.set_entry_point("research")
workflow.add_conditional_edges(
    "research",
    should_continue,
    {
        "analyze": "analyze",
        END: END
    }
)
workflow.add_conditional_edges(
    "analyze", 
    should_continue,
    {
        "respond": "respond",
        END: END
    }
)
workflow.add_edge("respond", END)

# Compile
app = workflow.compile()

# Run
result = app.invoke({
    "messages": ["What is the capital of France?"],
    "current_step": "research",
    "research_results": "",
    "final_answer": ""
})
```

### Multi-Agent System with CrewAI

```python
"""
MULTI-AGENT SYSTEMS
===================
Multiple specialized agents working together.
"""

from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4")

# Define specialized agents
researcher = Agent(
    role="Research Analyst",
    goal="Conduct thorough research on given topics",
    backstory="You are an expert researcher with years of experience in data gathering and analysis.",
    llm=llm,
    verbose=True
)

writer = Agent(
    role="Content Writer",
    goal="Create engaging and informative content",
    backstory="You are a skilled writer who transforms research into compelling narratives.",
    llm=llm,
    verbose=True
)

editor = Agent(
    role="Editor",
    goal="Ensure content quality and accuracy",
    backstory="You are a meticulous editor who catches errors and improves clarity.",
    llm=llm,
    verbose=True
)

# Define tasks
research_task = Task(
    description="Research the topic: {topic}. Find key facts, statistics, and insights.",
    agent=researcher,
    expected_output="A comprehensive research summary with key findings"
)

writing_task = Task(
    description="Write an article based on the research findings.",
    agent=writer,
    expected_output="A well-structured article draft"
)

editing_task = Task(
    description="Edit and polish the article for publication.",
    agent=editor,
    expected_output="A final, publication-ready article"
)

# Create crew
crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    process=Process.sequential,  # Tasks run in order
    verbose=True
)

# Execute
result = crew.kickoff(inputs={"topic": "The future of AI in healthcare"})
print(result)
```

---

## 🧠 Agent Memory

```python
"""
AGENT MEMORY SYSTEMS
====================
Give agents the ability to remember past interactions.
"""

from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    VectorStoreRetrieverMemory
)
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings

# Short-term memory (conversation buffer)
short_term_memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Long-term memory (vector store)
embeddings = OpenAIEmbeddings()
vectorstore = Chroma(embedding_function=embeddings)

long_term_memory = VectorStoreRetrieverMemory(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5})
)

# Save to long-term memory
long_term_memory.save_context(
    {"input": "My favorite color is blue"},
    {"output": "I'll remember that your favorite color is blue!"}
)

# Retrieve from long-term memory
relevant_memories = long_term_memory.load_memory_variables(
    {"prompt": "What is my favorite color?"}
)
```

---

## 🔒 Agent Safety & Reliability

```python
"""
AGENT SAFETY
============
Implement guardrails and safety measures.
"""

# 1. Input validation
def validate_tool_input(tool_name: str, input_data: dict) -> bool:
    """Validate inputs before tool execution."""
    # Check for injection attempts
    dangerous_patterns = ["rm -rf", "DROP TABLE", "exec(", "eval("]
    input_str = str(input_data)
    
    for pattern in dangerous_patterns:
        if pattern in input_str:
            return False
    return True

# 2. Output filtering
def filter_sensitive_output(output: str) -> str:
    """Remove sensitive information from outputs."""
    import re
    # Remove potential PII
    output = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[SSN REDACTED]', output)
    output = re.sub(r'\b[\w.-]+@[\w.-]+\.\w+\b', '[EMAIL REDACTED]', output)
    return output

# 3. Rate limiting
from functools import wraps
import time

def rate_limit(max_calls: int, period: int):
    """Rate limit agent actions."""
    calls = []
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            now = time.time()
            calls[:] = [c for c in calls if now - c < period]
            
            if len(calls) >= max_calls:
                raise Exception(f"Rate limit exceeded: {max_calls} calls per {period}s")
            
            calls.append(now)
            return func(*args, **kwargs)
        return wrapper
    return decorator

# 4. Timeout wrapper
import asyncio

async def run_with_timeout(coro, timeout: int = 30):
    """Run agent action with timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        return "Action timed out"
```

---

## ✅ Checklist

Before moving on:

- [ ] Understand agent architectures (ReAct, Plan-and-Execute)
- [ ] Build agents with LangChain
- [ ] Create custom tools
- [ ] Use LangGraph for complex workflows
- [ ] Build multi-agent systems with CrewAI
- [ ] Implement memory systems
- [ ] Apply safety guardrails

---

## ➡️ Next Steps

Proceed to:
- [07-diffusion-models](../07-diffusion-models/) - Image generation with AI
