# 🤖 Agentic Research Assistant

### An AI-Powered Research Assistant Using Multi-Agent Orchestration and Hybrid Retrieval-Augmented Generation

An end-to-end research assistant that combines document retrieval, specialized AI agents, analytical tools, and iterative response evaluation to answer research-oriented questions.

The project explores how multiple AI components can work together to retrieve relevant information, analyse queries, evaluate intermediate responses, and generate context-aware answers.

---

## 🎯 Project Overview

The Agentic Research Assistant is designed to answer questions using information from an ingested document collection.

Instead of relying on a single LLM response, the system combines a retrieval pipeline with an agent-based workflow.

The application brings together:

- **Multi-Agent Orchestration:** Coordinates specialized agents for routing, research, analysis, critique, and response generation.
- **Hybrid RAG:** Combines keyword-based and dense vector retrieval to find relevant document chunks.
- **Document Processing:** Extracts text, divides documents into chunks, and prepares them for retrieval.
- **Reranking:** Improves retrieval relevance by reordering candidate results.
- **Tool-Assisted Analysis:** Supports analytical tasks through tools such as a calculator and Python execution environment.
- **Iterative Evaluation:** Uses a critic stage to assess intermediate responses and support refinement.
- **Interactive Dashboard:** Provides a browser-based interface for interacting with the application.

---

## 🏗️ System Architecture

The application is organised into four major layers:

### 1. API Layer
The FastAPI application provides the entry point for user requests and coordinates interactions with the underlying processing components.

### 2. Agent Layer
The agent orchestration module coordinates the different stages of query processing, including routing, research, analysis, drafting, critique, retries, and finalisation.

### 3. RAG Layer
The retrieval pipeline processes documents, creates chunks and embeddings, and retrieves relevant information using hybrid retrieval and reranking.

### 4. Presentation Layer
The frontend dashboard provides a user-facing interface for interacting with the research assistant.

### High-Level Workflow

```text
                 User Query
                     |
                     v
              FastAPI Application
                     |
                     v
              Agent Orchestrator
                     |
                     v
                Query Routing
                     |
          +----------+----------+
          |                     |
          v                     v
    Research Stage        Analysis Stage
          |                     |
          v                     v
     Hybrid RAG             Agent Tools
          |                     |
          v                     |
      Reranking                 |
          |                     |
          +----------+----------+
                     |
                     v
               Response Drafting
                     |
                     v
                Critic Stage
                     |
              Quality Review
                     |
              Retry if needed
                     |
                     v
               Final Response
```

*The diagram represents the high-level processing workflow. The actual execution path depends on query routing and the orchestrator's implementation.*

---

## ✨ Key Features

| Feature | Description |
|---|---|
| Multi-Agent Workflow | Coordinates specialized agents through a central orchestrator. |
| Hybrid Retrieval | Combines BM25 keyword retrieval with dense vector retrieval. |
| Document Ingestion | Extracts, processes, and chunks documents for retrieval. |
| Embedding Generation | Supports embedding generation through configurable providers. |
| Reranking | Reorders retrieved candidates to improve relevance. |
| Tool-Assisted Analysis | Provides analytical capabilities through tools such as calculator and Python execution. |
| Response Critique | Evaluates intermediate responses and supports refinement. |
| Browser Dashboard | Provides an interface for interacting with the research assistant. |
| Evaluation | Includes tests and evaluation-related components for assessing system behaviour. |

---

## 📁 Project Structure

```text
agentic-research-assistant/
│
├── agents/
│   └── orchestrator.py       # Coordinates the multi-agent workflow
│
├── api/
│   ├── main.py               # FastAPI application and API endpoints
│   └── schemas.py            # Request and response schemas
│
├── data/                     # Document and application data
│
├── docker/                   # Docker-related configuration
│
├── frontend/
│   └── dashboard.html        # Browser-based application dashboard
│
├── models/
│   └── llm.py                # Language model integration
│
├── notebooks/                # Experimentation and analysis notebooks
│
├── rag/
│   ├── pipeline.py           # Document ingestion and RAG pipeline
│   ├── chunker.py            # Document chunking strategies
│   ├── embeddings.py         # Embedding generation
│   ├── retriever.py          # Hybrid retrieval
│   └── reranker.py           # Retrieval reranking
│
├── scripts/                  # Utility and execution scripts
│
├── tests/
│   └── test_all.py           # Consolidated application test suite
│
├── utils/                    # Supporting utilities
│
├── .gitignore
├── pyproject.toml             # Python project configuration
├── requirements.txt           # Project dependencies
└── README.md
```

---

## 🔄 Document Ingestion Workflow

The document-ingestion pipeline transforms uploaded documents into searchable information.

```text
             Document Upload
                    |
                    v
              API Layer
              api/main.py
                    |
                    v
             RAG Pipeline
             rag/pipeline.py
                    |
                    v
             Text Extraction
                    |
                    v
             Document Chunker
             rag/chunker.py
                    |
                    v
            Embedding Generation
            rag/embeddings.py
                    |
                    v
             Hybrid Retriever
             rag/retriever.py
                    |
                    v
              Searchable
             Document Chunks
```

The pipeline separates document processing, chunking, embedding generation, and retrieval into dedicated modules.

---

## 🧠 Multi-Agent Workflow

The agent orchestration layer coordinates the processing of a research query.

The workflow includes the following stages:

1. **Query Routing:** Determines the appropriate processing path for the incoming query.
2. **Research:** Retrieves relevant information through the RAG pipeline.
3. **Analysis:** Uses available analytical tools when additional computation or reasoning is required.
4. **Drafting:** Combines the retrieved information and analysis into a response.
5. **Critique:** Evaluates the intermediate response for quality and relevance.
6. **Retry and Refinement:** Allows the orchestrator to revisit earlier stages when the response requires improvement.
7. **Finalisation:** Produces the final response.

This approach separates responsibilities across different stages instead of placing the entire task within a single model interaction.

---

## 🔎 Retrieval Architecture

The retrieval system uses a hybrid approach to improve the relevance of information returned from the document collection.

### Retrieval Components

| Component | Responsibility |
|---|---|
| BM25 | Retrieves documents based on keyword relevance. |
| Dense Retrieval | Finds semantically similar document chunks using embeddings. |
| Reciprocal Rank Fusion (RRF) | Combines rankings from multiple retrieval methods. |
| Cross-Encoder Reranking | Re-evaluates retrieved candidates to improve their ordering. |

### Retrieval Workflow

```text
             User Query
                  |
          +-------+-------+
          |               |
          v               v
     BM25 Search      Dense Search
          |               |
          +-------+-------+
                  |
                  v
         Reciprocal Rank Fusion
                  |
                  v
             Reranking
                  |
                  v
          Relevant Context
                  |
                  v
          Agent Response
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| AI/LLM Integration | Configurable language model integration |
| Retrieval | BM25, Dense Retrieval, RRF |
| Embeddings | OpenAI and Sentence Transformers |
| Reranking | Cross-Encoder |
| Data Processing | Python-based document processing |
| Testing | Pytest |
| Development Tools | Git, GitHub, VS Code |
| Deployment Support | Docker-related configuration |

---

## 📊 Evaluation Results

The project includes evaluation results for retrieval and answer quality.

| Metric | Score |
|---|---:|
| Faithfulness | 0.91 |
| Answer Relevancy | 0.88 |
| Context Recall | 0.85 |
| Context Precision | 0.87 |
| Average Latency | 2.3 seconds |

*These are the reported evaluation results for the project. Results may vary depending on the dataset, model configuration, retrieval settings, and execution environment.*

---

## 🧪 Testing

The project includes a consolidated test suite covering different application components.

Areas covered include:

- Document chunking
- Hybrid retrieval
- RAG pipeline behaviour
- Calculator and Python execution tools
- Critic agent behaviour
- API health checks
- Reasoning trace functionality

The test suite can be used to validate individual components
