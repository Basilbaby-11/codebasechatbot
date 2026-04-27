# 🧠 CodeRAG — Codebase Chatbot

> **Ask questions about any codebase using local LLMs. No paid APIs. 100% private.**

Built with FastAPI · LangChain · FAISS · sentence-transformers · Ollama (Mistral/Llama3)

![Architecture](https://img.shields.io/badge/LLM-Ollama%20%7C%20Mistral-cyan)
![Embeddings](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-green)
![VectorDB](https://img.shields.io/badge/Vector%20DB-FAISS-orange)
![Backend](https://img.shields.io/badge/Backend-FastAPI-blue)

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CodeRAG Pipeline                         │
│                                                                 │
│  ZIP/GitHub ──► CodebaseLoader ──► CodeSplitter                 │
│                                         │                       │
│                                         ▼                       │
│                              HuggingFaceEmbeddings              │
│                           (all-MiniLM-L6-v2, local)            │
│                                         │                       │
│                                         ▼                       │
│                              FAISS Vector Store                 │
│                             (persisted to disk)                 │
│                                         │                       │
│  User Question ──► Retriever ───────────┘                       │
│                         │                                       │
│                         ▼                                       │
│                  RetrievalQA Chain                              │
│                         │                                       │
│                         ▼                                       │
│               Ollama (Mistral/Llama3)                          │
│                 (running locally)                               │
│                         │                                       │
│                         ▼                                       │
│              Answer + Source References                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Folder Structure

```
codebase-chatbot/
├── backend/
│   ├── main.py                # FastAPI app, endpoints
│   ├── requirements.txt       # Python dependencies
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── loader.py          # File loading + filtering
│   │   ├── splitter.py        # Language-aware chunking
│   │   ├── embeddings.py      # HuggingFace embeddings (singleton)
│   │   ├── vector_store.py    # FAISS build/save/load/search
│   │   └── qa_chain.py        # RetrievalQA + Ollama LLM
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── github.py          # Git clone helper
│   │   └── helpers.py         # Utilities
│   └── uploads/               # Uploaded codebases (auto-created)
├── frontend/
│   ├── index.html             # Chat UI
│   ├── style.css              # Terminal-inspired styling
│   └── script.js              # Chat logic, upload handling
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## ⚙️ Quick Start

### Option A: Docker (Recommended)

**Prerequisites:** Docker + Docker Compose installed

```bash
# 1. Clone this repo
git clone https://github.com/your-username/coderag.git
cd coderag

# 2. Start all services (Ollama + API + Frontend)
docker-compose up --build

# 3. The model will be pulled automatically (~4GB for mistral)
#    Wait for: "Model ready!" in logs

# 4. Open in browser
open http://localhost:8000
```

**To pull a different model:**
```bash
docker exec -it coderag-ollama ollama pull llama3
# Then update OLLAMA_MODEL env var or edit qa_chain.py
```

---

### Option B: Local Development

#### Step 1 — Install Ollama

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: Download installer from https://ollama.com/download
```

#### Step 2 — Start Ollama + Pull Model

```bash
# Start Ollama server
ollama serve

# In another terminal, pull your preferred model
ollama pull mistral        # ~4GB — recommended
# OR
ollama pull llama3         # ~4.7GB — newer, very capable
# OR
ollama pull codellama      # ~3.8GB — code-specialized
```

#### Step 3 — Python Environment

```bash
cd codebase-chatbot/backend

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/macOS
# OR: venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

> **Note:** First run downloads the sentence-transformer model (~90MB). Subsequent runs use cache.

#### Step 4 — Run the API

```bash
# From backend/ directory
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### Step 5 — Open Frontend

Open `frontend/index.html` in your browser, **or** visit `http://localhost:8000` (the API serves the frontend).

---

## 🔌 API Reference

### `GET /health`
Check system status.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "ollama_available": true,
  "loaded_sessions": 0,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "llm_model": "mistral (via Ollama)"
}
```

---

### `POST /upload`
Upload a ZIP file of your codebase.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@my-project.zip"
```

```json
{
  "session_id": "a3f2c1b0",
  "files_indexed": 47,
  "chunks_created": 312,
  "message": "Codebase indexed successfully. You can now ask questions!"
}
```

---

### `POST /upload-github`
Clone and index a GitHub repository.

```bash
curl -X POST http://localhost:8000/upload-github \
  -H "Content-Type: application/json" \
  -d '{"github_url": "https://github.com/fastapi/fastapi"}'
```

---

### `POST /ask`
Ask a question about the indexed codebase.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main entry point and how is routing configured?",
    "session_id": "a3f2c1b0"
  }'
```

```json
{
  "answer": "The main entry point is `main.py`. The FastAPI app is initialized on line 45...",
  "sources": [
    {
      "file": "backend/main.py",
      "file_name": "main.py",
      "language": "Python",
      "start_line": 1,
      "end_line": 85,
      "snippet": "from fastapi import FastAPI..."
    }
  ],
  "session_id": "a3f2c1b0"
}
```

---

### `POST /ask/stream`
Streaming version — returns Server-Sent Events.

```bash
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the database schema", "session_id": "a3f2c1b0"}'
```

---

### `GET /sessions`
List all active sessions.

```bash
curl http://localhost:8000/sessions
```

---

### `DELETE /sessions/{session_id}`
Delete a session and clean up data.

```bash
curl -X DELETE http://localhost:8000/sessions/a3f2c1b0
```

---

## 🧪 Postman Collection

Import this JSON into Postman:

```json
{
  "info": { "name": "CodeRAG API" },
  "item": [
    {
      "name": "Health Check",
      "request": { "method": "GET", "url": "http://localhost:8000/health" }
    },
    {
      "name": "Upload ZIP",
      "request": {
        "method": "POST",
        "url": "http://localhost:8000/upload",
        "body": { "mode": "formdata", "formdata": [{"key": "file", "type": "file"}] }
      }
    },
    {
      "name": "Ask Question",
      "request": {
        "method": "POST",
        "url": "http://localhost:8000/ask",
        "header": [{"key": "Content-Type", "value": "application/json"}],
        "body": {
          "mode": "raw",
          "raw": "{\"question\": \"What does this codebase do?\", \"session_id\": \"YOUR_SESSION_ID\"}"
        }
      }
    }
  ]
}
```

---

## 🎯 Supported File Types

| Language | Extensions |
|----------|-----------|
| Python | `.py` |
| JavaScript | `.js`, `.jsx` |
| TypeScript | `.ts`, `.tsx` |
| HTML/CSS | `.html`, `.css` |
| Config | `.json`, `.yaml`, `.yml` |
| Docs | `.md`, `.txt` |
| Shell | `.sh` |
| Go | `.go` |
| Rust | `.rs` |
| Java | `.java` |
| C/C++ | `.c`, `.cpp`, `.h` |
| Ruby | `.rb` |
| PHP | `.php` |
| SQL | `.sql` |
| GraphQL | `.graphql`, `.proto` |

**Automatically ignored:** `node_modules/`, `venv/`, `.git/`, `__pycache__/`, `dist/`, `build/`, minified files, files > 500KB

---

## ⚡ Performance Tips

- **GPU acceleration:** Set `device: "cuda"` in `embeddings.py` and use CUDA-enabled torch
- **Larger context:** Increase `num_ctx` in `qa_chain.py` for longer answers (needs more RAM)
- **Better accuracy:** Switch to `all-mpnet-base-v2` embeddings (slower but more accurate)
- **Faster model:** Use `mistral:7b-instruct-q4_0` (quantized, uses ~4GB RAM)
- **Code-specific:** Use `codellama` for pure code analysis tasks

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| "Ollama not available" | Run `ollama serve` and `ollama pull mistral` |
| "No files found" | Check ZIP contains supported files; ensure not all in ignored dirs |
| Slow embeddings | Normal on first run (model download). Subsequent runs use cache. |
| Out of memory | Reduce `chunk_size` in `splitter.py` or use a smaller model |
| Port conflict | Change `--port` in uvicorn command or `ports` in docker-compose.yml |

---

## 📜 License

MIT — Use freely, commercially or otherwise.
