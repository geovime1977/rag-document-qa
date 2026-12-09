# RAG Document QA — Intelligent Document Search with LLM

Retrieval-Augmented Generation (RAG) pipeline that answers natural language questions over internal company documents using local embeddings (sentence-transformers), ChromaDB vector store, and Claude as the generation model.

## Problem

Support agents and analysts waste time manually searching internal documents (policies, SLAs, API guides, pricing). A RAG system answers questions in natural language, grounded in the official documentation — no hallucinations, no outdated training data.

## Architecture

```
Documents → Chunking (300 words, 50 overlap)
         → Embeddings (paraphrase-multilingual-MiniLM-L12-v2)
         → ChromaDB (HNSW cosine similarity index)
         → Query → top-3 chunks retrieved
         → Claude Haiku (grounded generation)
         → Answer with source attribution
```

## Document Corpus

5 internal documents:
- Cancellation Policy (process, refunds, data retention)
- Support SLA (response times by plan: Basic/Professional/Enterprise)
- API Integration Guide (endpoints, auth, rate limits, webhooks)
- Plans & Pricing (features, limits, trial)
- Security & LGPD Compliance (certifications, encryption, data rights)

## Key Design Decisions

| Decision | Why |
|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | Superior Portuguese retrieval vs English-only models |
| 300-word chunks with 50-word overlap | Balances context completeness vs retrieval precision |
| HNSW cosine similarity | O(log N) search vs O(N) brute-force; direction > magnitude for text |
| Claude Haiku | 5× cheaper than Sonnet for read+rephrase tasks; ~2× lower latency |
| "Answer ONLY from context" system prompt | Prevents mixing training knowledge with company-specific policies |

## Stack

- `sentence-transformers` — local embeddings, no API key needed for retrieval
- `chromadb` — local vector store with HNSW index
- `anthropic` — Claude Haiku for generation
- Python standard library only

## How to Run

```bash
git clone https://github.com/geovime1977/rag-document-qa
cd rag-document-qa
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key-here"
python rag_llm_documents.py
```

## Production Extensions

- **Re-ranking** — cross-encoder over top-10 retrieved chunks before passing to LLM
- **Hybrid search** — vector + BM25 via Reciprocal Rank Fusion for better recall
- **RAGAs evaluation** — automated faithfulness, relevance, and completeness metrics
- **Databricks Vector Search** — replace ChromaDB with Databricks-native vector store
- **Auto-ingestion pipeline** — S3 watcher that re-chunks and re-indexes new PDFs automatically

## Exemplos de Uso

### Instalação
```bash
uv venv && uv pip install -r requirements.txt
```

### Executar
```bash
# veja o README ou os arquivos principais do projeto
```

### Benchmark
<!-- TODO: adicionar métricas de desempenho -->

### Caso Real
<!-- TODO: adicionar caso real de aplicação -->
