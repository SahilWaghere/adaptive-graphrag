# adaptive-graphrag

An agentic RAG system that combines GraphRAG and hybrid vector retrieval with a self-evaluating critic loop. Built to explore the limits of retrieval-augmented generation beyond naive vector search.

## What it does

Most RAG systems treat every query the same way — embed the question, find similar chunks, hand them to an LLM. This system does something different:

- A **planner agent** analyzes each query and decides whether it needs vector search, graph traversal, or both
- A **knowledge graph** (Neo4j) stores extracted entities and relationships from documents, enabling multi-hop reasoning across concepts
- A **hybrid retriever** combines BM25 keyword search with dense embeddings, merged via Reciprocal Rank Fusion and reranked with Cohere
- A **critic agent** scores the retrieved context (1–5) and rewrites the query and retries if the score is too low
- A **RAGAS evaluation layer** automatically measures faithfulness, answer relevancy, context precision, and context recall

## Architecture

```
User query
    ↓
Planner agent       decides: vector / graph / both
    ↓
Retriever node      BM25 + dense embeddings + Cohere reranker
                    Neo4j knowledge graph traversal (2-hop)
    ↓
Critic agent        scores retrieved context quality (1–5)
    ↓
  Score ≥ 3?  →  Yes  →  LLM generates answer
       ↓
       No  →  Query rewriter  →  back to retriever (max 2 retries)
    ↓
RAGAS evaluation    faithfulness · answer relevancy · context precision · context recall
```

## Evaluation results

Evaluated on 5 domain questions using RAGAS:

| Metric | Score |
|---|---|
| Faithfulness | 0.9250 |
| Answer Relevancy | 0.9169 |
| Context Precision | 0.9667 |
| Context Recall | 0.8000 |

## Tech stack

| Component | Tool |
|---|---|
| Agent orchestration | LangGraph |
| LLM | GPT-4o-mini |
| Embeddings | OpenAI text-embedding-3-small |
| Vector store | ChromaDB |
| Sparse retrieval | BM25 (rank-bm25) |
| Reranker | Cohere Rerank v3 |
| Knowledge graph | Neo4j |
| Evaluation | RAGAS |

## Project structure

```
adaptive-graphrag/
├── data/                   # Document corpus (.txt files)
├── src/
│   ├── ingest.py           # Document loading, chunking, embedding
│   ├── retriever.py        # Hybrid BM25 + dense retrieval + reranking
│   ├── graph_builder.py    # LLM-based entity extraction → Neo4j
│   ├── graph_retriever.py  # 2-hop graph traversal queries
│   ├── rag.py              # LLM answer generation
│   ├── agent.py            # LangGraph planner / critic / rewriter nodes
│   ├── evaluate.py         # RAGAS evaluation wrapper
│   └── run_eval.py         # Evaluation runner with test cases
├── main.py                 # Interactive Q&A interface
├── .env                    # API keys (not committed)
└── requirements.txt
```

## Setup

**Prerequisites:** Python 3.10+, Neo4j Desktop running locally

```bash
git clone https://github.com/yourusername/adaptive-graphrag
cd adaptive-graphrag
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file:

```
OPENAI_API_KEY=your-key
COHERE_API_KEY=your-key
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your-password
```

Add `.txt` documents to the `data/` folder, then run:

```bash
python src/main.py
```

To run the RAGAS evaluation:

```bash
python src/run_eval.py
```

## How the agentic loop works

**Planner** — classifies the query into one of three strategies:
- `vector` for factual lookups and definitions
- `graph` for relationship and connection questions
- `both` for complex multi-part questions

**Critic** — after retrieval, scores the context quality from 1–5. If below threshold (3), the rewriter node rephrases the query and retrieval runs again, up to 2 retries.

**Graph retrieval** — entities are extracted from documents using GPT-4o-mini and stored in Neo4j. At query time, the system identifies key entities in the question and traverses a 2-hop neighborhood to surface relationships that pure vector search would miss.

## Requirements

```
langchain
langchain-openai
langchain-cohere
langchain-chroma
langchain-text-splitters
langchain-core
langchain-community
langchain-google-vertexai
langgraph
chromadb
neo4j
rank-bm25
cohere
ragas==0.2.15
datasets
openai
python-dotenv
tiktoken
```