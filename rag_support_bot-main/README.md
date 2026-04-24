# RAG Customer Support Assistant
### LangGraph · ChromaDB · OpenAI · HITL

A production-grade Retrieval-Augmented Generation (RAG) system for customer support, built with LangGraph for graph-based workflow orchestration and Human-in-the-Loop (HITL) escalation.

---

## Architecture Overview

```
User Query
    │
    ▼
[LangGraph Workflow]
    │
    ├──► classify_intent
    │         │
    │         ├── greeting  ──► respond_greeting ──► Response
    │         ├── escalate  ──► escalate_to_human ──► Ticket
    │         └── faq/product/policy/general
    │                   │
    │                   ▼
    │          retrieve_context (ChromaDB)
    │                   │
    │                   ▼
    │          generate_answer (OpenAI LLM)
    │                   │
    │         ┌─────────┴──────────┐
    │         │                    │
    │    high confidence      low confidence / sensitive
    │         │                    │
    │    format_response    escalate_to_human
    │         │                    │
    │         ▼                    ▼
    │      Answer             HITL Ticket
    │
    └────────────────────────────────────────────────

PDF Knowledge Base Pipeline:
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → HuggingFace Embeddings → ChromaDB
```

---

## Project Structure

```
rag_support_bot/
├── config.py          # Centralized configuration
├── ingestion.py       # PDF → Chunks → ChromaDB pipeline
├── retrieval.py       # Semantic search + confidence scoring
├── hitl.py            # Human-in-the-Loop escalation logic
├── graph.py           # LangGraph workflow (core)
├── server.py          # FastAPI REST API
├── cli.py             # Rich terminal CLI
├── test_bot.py        # Test suite
├── ui/
│   └── index.html     # Single-page web UI
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Clone / navigate to project directory
```bash
cd rag_support_bot
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

---

## Usage

### Step 1: Ingest your PDF knowledge base

**Via CLI:**
```bash
python cli.py --ingest path/to/your_document.pdf
```

**Via API (after starting server):**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@your_document.pdf"
```

---

### Step 2: Start the API server

```bash
python server.py
```

The server starts at `http://localhost:8000`

API docs: `http://localhost:8000/docs`

---

### Step 3: Chat

**Option A – Web UI:**
Open `ui/index.html` in your browser (with server running).

**Option B – CLI Chat:**
```bash
python cli.py
```

**Option C – Direct API call:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is your return policy?"}'
```

---

## API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| POST   | `/ingest`             | Upload and ingest a PDF            |
| POST   | `/query`              | Ask a question                     |
| GET    | `/tickets`            | List all HITL tickets              |
| GET    | `/tickets?status=pending` | List pending tickets only      |
| GET    | `/tickets/{id}`       | Get a specific ticket              |
| POST   | `/tickets/resolve`    | Human agent resolves a ticket      |
| GET    | `/stats`              | Knowledge base statistics          |
| DELETE | `/knowledge-base`     | Clear entire knowledge base        |
| GET    | `/health`             | Health check                       |

### Example Query Response
```json
{
  "answer": "Our return policy allows returns within 30 days...",
  "intent": "policy",
  "confidence": 0.82,
  "escalated": false,
  "ticket_id": null,
  "escalation_reason": null,
  "session_id": "a3f1b2c4"
}
```

---

## HITL Escalation

A query is escalated when:
1. **Low confidence** – retrieval score < 0.5 (configurable)
2. **Sensitive keywords** – "lawsuit", "fraud", "urgent", "emergency", etc.
3. **Explicit request** – user asks for a human agent
4. **Complex technical** – 2+ complex keywords like "API", "enterprise", "SDK"
5. **No real answer** – LLM returns "I don't know" variants

### Resolving a Ticket

**Via CLI:**
```bash
python cli.py --resolve TICKET_ID
```

**Via API:**
```bash
curl -X POST http://localhost:8000/tickets/resolve \
  -H "Content-Type: application/json" \
  -d '{"ticket_id": "A1B2C3D4", "human_response": "Your answer here."}'
```

---

## Configuration Reference

| Variable                | Default                              | Description                    |
|-------------------------|--------------------------------------|--------------------------------|
| `OPENAI_API_KEY`        | —                                    | OpenAI API key                 |
| `GROQ_API_KEY`          | —                                    | Groq API key                   |
| `LLM_PROVIDER`          | `openai`                             | `openai` or `groq`             |
| `LLM_MODEL`             | `gpt-4o-mini`                        | Model name for chosen provider |
| `LLM_TEMPERATURE`       | `0.2`                                | Lower = more factual           |
| `EMBEDDING_MODEL`       | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model      |
| `CHROMA_PERSIST_DIR`    | `./chroma_db`                        | ChromaDB storage path          |
| `CHUNK_SIZE`            | `800`                                | Characters per chunk           |
| `CHUNK_OVERLAP`         | `150`                                | Overlap between chunks         |
| `TOP_K_RESULTS`         | `4`                                  | Chunks retrieved per query     |
| `SIMILARITY_THRESHOLD`  | `0.35`                               | Minimum relevance score        |
| `CONFIDENCE_THRESHOLD`  | `0.5`                                | Below this → escalate          |

---

## Running Tests

```bash
python test_bot.py
```

---

## CLI Commands

```bash
python cli.py                    # Start interactive chat
python cli.py --ingest file.pdf  # Ingest a PDF
python cli.py --stats            # Show KB statistics
python cli.py --tickets          # List all tickets
python cli.py --pending          # List pending tickets
python cli.py --resolve ID       # Resolve a ticket
python cli.py --clear            # Clear knowledge base
```

---

## Design Decisions

### Chunking Strategy
- **800 chars / 150 overlap** balances context richness vs retrieval precision
- `RecursiveCharacterTextSplitter` respects paragraph/sentence boundaries

### Embedding Model
- `all-MiniLM-L6-v2` runs locally (no API cost), fast, good accuracy for English
- Normalized embeddings for consistent cosine similarity scoring

### Why ChromaDB
- Fully local persistence, no external service required
- Native Python integration with LangChain
- Efficient for document scales up to ~100K chunks

### Why LangGraph
- Stateful, typed graph execution
- Clean conditional routing (not if/else spaghetti)
- Easy to extend with new nodes/edges
- Built-in state management between nodes

### Confidence Scoring
- Weighted average of top-k scores (position-decay weighting)
- First result weighted highest (most relevant)

---

## Extending the System

### Add a new intent
In `graph.py`, update `INTENT_SYSTEM_PROMPT` and add a new node + edge.

### Add a new escalation rule
In `hitl.py`, add a new condition to `should_escalate()`.

### Use a different LLM
Change `LLM_MODEL` in `.env`. Any OpenAI-compatible model works.
For Anthropic/Groq, swap `ChatOpenAI` for the appropriate LangChain provider.

### Multi-document support
`ingest_multiple_pdfs()` in `ingestion.py` already supports this.
Source metadata is preserved per-chunk for attribution.
