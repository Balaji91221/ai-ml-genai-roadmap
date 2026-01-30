<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🤖 RAG-Powered Chatbot

<div align="center">

![Project](https://img.shields.io/badge/Difficulty-Advanced-red)
![Duration](https://img.shields.io/badge/Duration-1--2%20Weeks-blue)
![Skills](https://img.shields.io/badge/Skills-LangChain%2C%20Vector%20DBs%2C%20LLMs-orange)

</div>

---

## 📋 Problem Statement

Build a **production-ready chatbot** that can answer questions about a custom knowledge base using Retrieval-Augmented Generation (RAG). The chatbot should:

- Ingest and process documents (PDF, text, web pages)
- Store embeddings in a vector database
- Retrieve relevant context for user queries
- Generate accurate, grounded responses
- Cite sources for transparency

---

## 🎯 Learning Objectives

By completing this project, you will:

- ✅ Build a complete RAG pipeline from scratch
- ✅ Work with vector databases (Chroma/Pinecone)
- ✅ Implement effective chunking strategies
- ✅ Create a conversational interface
- ✅ Handle multi-turn conversations with memory
- ✅ Deploy as a web application

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG CHATBOT                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  📄 Documents ──► 📦 Chunking ──► 🔢 Embeddings ──► 💾 VectorDB │
│                                                                 │
│  👤 User Query ──► 🔍 Retrieval ──► 📝 Context + Query          │
│                                            │                    │
│                                            ▼                    │
│                         🤖 LLM ──► 💬 Response + Sources        │
│                                                                 │
│  🧠 Conversation Memory (maintains context)                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset/Knowledge Base

You can use any of these options:

1. **Your own documents** (PDFs, text files, markdown)
2. **Wikipedia articles** on a specific topic
3. **Technical documentation** (e.g., Python docs, library docs)
4. **Company knowledge base** (simulated)

For this project, we'll use: **Python Documentation** as our knowledge base.

---

## 🔧 Setup

```bash
pip install langchain langchain-openai chromadb tiktoken
pip install pypdf sentence-transformers streamlit
pip install python-dotenv
```

Create a `.env` file:
```
OPENAI_API_KEY=your_key_here
```

---

## 📝 Tasks

### Phase 1: Document Ingestion (Day 1)

**Task 1.1: Document Loading**
- Load documents from multiple sources
- Handle PDF, TXT, and markdown files
- Implement web scraping for online docs

**Task 1.2: Document Processing**
- Implement chunking with overlap
- Preserve document metadata
- Handle special characters and formatting

```python
# Starter code
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_and_chunk_documents(file_paths, chunk_size=1000, overlap=200):
    """Load documents and split into chunks."""
    # Your implementation here
    pass
```

### Phase 2: Vector Store Setup (Day 2)

**Task 2.1: Embedding Generation**
- Choose embedding model (OpenAI or open-source)
- Generate embeddings for all chunks
- Handle batching for large documents

**Task 2.2: Vector Database**
- Set up ChromaDB (local) or Pinecone (cloud)
- Store embeddings with metadata
- Implement similarity search

```python
# Starter code
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings

def create_vector_store(chunks, persist_directory="./chroma_db"):
    """Create and persist vector store."""
    # Your implementation here
    pass
```

### Phase 3: Retrieval System (Day 3-4)

**Task 3.1: Basic Retrieval**
- Implement similarity search
- Add MMR for diversity
- Configure k (number of results)

**Task 3.2: Advanced Retrieval**
- Implement hybrid search (semantic + keyword)
- Add query expansion
- Implement reranking

```python
# Starter code
def retrieve_relevant_docs(query, vector_store, k=5, search_type="mmr"):
    """Retrieve relevant documents for a query."""
    # Your implementation here
    pass
```

### Phase 4: Generation Pipeline (Day 5-6)

**Task 4.1: Prompt Engineering**
- Design effective system prompt
- Create RAG prompt template
- Handle context window limits

**Task 4.2: Response Generation**
- Set up LLM (GPT-4 or Claude)
- Implement chain with context
- Add source citations

```python
# Starter code
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

RAG_PROMPT = """Use the following context to answer the question.
If you cannot answer based on the context, say so.

Context: {context}

Question: {question}

Answer (with citations):"""

def create_rag_chain(vector_store, llm):
    """Create the RAG chain."""
    # Your implementation here
    pass
```

### Phase 5: Conversation Memory (Day 7)

**Task 5.1: Chat History**
- Implement conversation buffer
- Maintain context across turns
- Handle context window overflow

**Task 5.2: Memory-Augmented RAG**
- Combine RAG with conversation history
- Implement follow-up question handling

```python
# Starter code
from langchain.memory import ConversationBufferMemory

class ConversationalRAG:
    def __init__(self, vector_store, llm):
        self.vector_store = vector_store
        self.llm = llm
        self.memory = ConversationBufferMemory()
    
    def chat(self, user_message):
        """Handle a chat message with memory."""
        # Your implementation here
        pass
```

### Phase 6: User Interface (Day 8-9)

**Task 6.1: Streamlit App**
- Create chat interface
- Display sources
- Add document upload

**Task 6.2: Evaluation Dashboard**
- Show retrieval results
- Display confidence scores
- Enable feedback collection

```python
# app.py starter code
import streamlit as st

st.title("📚 RAG Chatbot")

# File upload
uploaded_files = st.file_uploader("Upload documents", accept_multiple_files=True)

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about your documents"):
    # Your implementation here
    pass
```

### Phase 7: Evaluation & Optimization (Day 10-14)

**Task 7.1: RAG Evaluation**
- Implement evaluation metrics
- Test on sample questions
- Analyze failure cases

**Task 7.2: Optimization**
- Tune chunk size
- Experiment with different embeddings
- Optimize retrieval parameters

---

## 💡 Hints

<details>
<summary>Hint 1: Effective Chunking</summary>

For documentation, preserve structure:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n## ", "\n### ", "\n\n", "\n", " "]
)
```
</details>

<details>
<summary>Hint 2: Better Retrieval</summary>

Use MMR (Maximal Marginal Relevance) for diverse results:

```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 10, "lambda_mult": 0.7}
)
```
</details>

<details>
<summary>Hint 3: Source Citations</summary>

Include source info in metadata and prompt:

```python
prompt = """Based on the following sources, answer the question.

Sources:
{sources}

Question: {question}

Answer (cite sources by number [1], [2], etc.):"""
```
</details>

---

## ✅ Expected Results

A successful implementation should:
- Answer questions accurately based on the knowledge base
- Provide relevant source citations
- Handle follow-up questions naturally
- Gracefully handle out-of-scope questions
- Run in a user-friendly web interface

---

## 📁 Deliverables

```
rag-chatbot/
├── app.py                  # Streamlit application
├── src/
│   ├── document_processor.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── rag_chain.py
│   └── memory.py
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_retrieval_testing.ipynb
│   └── 03_evaluation.ipynb
├── data/
│   └── documents/
├── requirements.txt
└── README.md
```

---

## 🎓 Extension Challenges

1. **Multi-modal RAG**: Add support for images and tables
2. **Streaming responses**: Implement token streaming
3. **Admin interface**: Add document management
4. **Analytics**: Track usage and popular questions
5. **Multi-language**: Support queries in multiple languages

---

## 📚 Resources

- [LangChain RAG Tutorial](https://python.langchain.com/docs/use_cases/question_answering/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [RAG Evaluation with RAGAS](https://docs.ragas.io/)

---

## ➡️ Solution

See [notebooks/](./notebooks/) for step-by-step implementation.

**Remember**: Building RAG systems is iterative - start simple and improve! 🚀
