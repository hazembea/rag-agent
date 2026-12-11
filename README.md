# RAG Agent — Document Question Answering with Citations

A RAG (Retrieval-Augmented Generation) agent that answers questions from your uploaded PDF, MD, TXT, DOCX, and PPTX documents, with source citations and retrieval evaluation.

Built with **LlamaIndex**, **ChromaDB**, **Chainlit**, and **NVIDIA NIM** (Nemotron 3 Ultra). Deploy locally with Docker.

> ⚠️ **Status:** This is a demo / portfolio project. It is **not** production-ready. It lacks authentication, rate limiting, observability, prompt-injection guardrails, PII redaction, CI/CD, and load testing. Use it for learning or as a starting point—not for production workloads.

## 📋 Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| RAG Framework | LlamaIndex 0.11 |
| LLM | NVIDIA NIM — nemotron-3-ultra-550b-a55b |
| Embedding | sentence-transformers/all-MiniLM-L6-v2 |
| Vector DB | ChromaDB |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| GUI | Chainlit |
| Evaluation | Custom harness (recall@5) |

## 🚀 Quick Start

### Option 1: Run with Docker (Recommended)

```bash
git clone https://github.com/hazembea/rag-agent.git
cd rag-agent
cp .env.example .env
# Edit .env and add your NVIDIA API key
docker-compose up --build
# Open http://localhost:8000
```

### Option 2: Run Locally

```bash
pip install -r requirements.txt
chainlit run main.py --host 0.0.0.0 --port 8000
# Open http://localhost:8000
```

### 3. Add your NVIDIA API Key

Edit `.env` and add your NVIDIA API key:

```ini
OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_API_KEY=your-nvidia-api-key-here
MODEL=nvidia/nemotron-3-ultra-550b-a55b

CHAINLIT_HOST=0.0.0.0
CHAINLIT_PORT=8000
CHROMA_PERSIST_DIR=./chroma_db
```

## 📖 Usage

1. Open `http://localhost:8000` in your browser
2. Upload PDF, MD, TXT, DOCX, or PPTX files using the upload button
3. Ask questions about your documents
4. The agent will answer with **citations** showing source file name and page number

### Example Questions

- What is the return window for unused items?
- How many days of paid annual leave?
- What is maternity leave policy?
- What are SmartHome Hub automation features?
- How to report security incidents?
- What is the warranty period for SmartHome Hub?
- What is the termination notice period?
- How to contact HR department?

## 🧪 Evaluation

Run the retrieval evaluation harness:

```bash
python -m src.eval.harness
```

> ⚠️ **Note:** These are **target** metrics, not verified results. You must run the harness yourself against your own documents to confirm actual performance.

| Metric | Target |
|--------|--------|
| Recall@5 | > 85% |
| Answer Relevance | > 90% |
| Context Precision | > 80% |
| Faithfulness | > 90% |

## 📁 Project Structure

```
rag-agent/
├── .env.example          # Environment variables template
├── .gitignore            # Git ignore rules
├── README.md             # This file
├── requirements.txt      # Python dependencies
├── Dockerfile            # Docker image definition
├── docker-compose.yml    # Docker Compose orchestration
├── main.py               # Entry point
├── src/
│   ├── agent/graph.py         # RAG agent core logic
│   ├── documents/loader.py   # Document loading (PDF/MD/TXT/DOCX/PPTX)
│   ├── documents/chunking.py # Smart text chunking
│   ├── embeddings/provider.py # Embedding provider
│   ├── vectorstore/store.py   # ChromaDB wrapper
│   ├── retrieval/hybrid.py   # Hybrid search (vector + keyword)
│   ├── retrieval/reranker.py # Cross-encoder reranking
│   ├── llms/nvidia_nim.py   # NVIDIA Nemotron LLM wrapper
│   ├── eval/harness.py     # Evaluation harness (recall@5)
│   └── eval/test_cases.json # Test cases
│   └── gui/app.py           # Chainlit GUI interface
├── data/sample_docs/       # Sample documents for testing
└── tests/
    └── test_retrieval.py   # Unit tests
```

## 📄 License

MIT

---

Built with ❤️ using LlamaIndex, Chainlit, ChromaDB, and NVIDIA Nemotron 3 Ultra.
