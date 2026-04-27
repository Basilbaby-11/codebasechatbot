"""
Codebase Chatbot - FastAPI Backend
Production-ready RAG application for querying codebases with local LLMs.
"""

import os
import shutil
import logging
import zipfile
import tempfile
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, HttpUrl

from rag.loader import CodebaseLoader
from rag.splitter import CodeSplitter
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStoreManager
from rag.qa_chain import QAChainManager
from utils.github import clone_github_repo
from utils.helpers import sanitize_path, get_session_id

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ─── Global State ────────────────────────────────────────────────────────────
# In production, use Redis or a proper session store
sessions: dict = {}

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

VECTOR_STORE_DIR = Path("vector_stores")
VECTOR_STORE_DIR.mkdir(exist_ok=True)


# ─── Lifespan ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Codebase Chatbot starting up...")
    # Pre-load embedding model on startup to avoid cold start
    try:
        EmbeddingManager.get_instance()
        logger.info("✅ Embedding model loaded successfully")
    except Exception as e:
        logger.warning(f"⚠️  Could not pre-load embeddings: {e}")
    yield
    logger.info("🛑 Shutting down Codebase Chatbot...")


# ─── App Init ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Codebase Chatbot API",
    description="RAG-powered chatbot for querying codebases using local LLMs",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


# ─── Pydantic Models ─────────────────────────────────────────────────────────
class UploadURLRequest(BaseModel):
    github_url: str
    session_id: Optional[str] = None


class AskRequest(BaseModel):
    question: str
    session_id: str
    stream: bool = False


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    session_id: str


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    loaded_sessions: int
    embedding_model: str
    llm_model: str


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend application."""
    frontend_index = frontend_path / "index.html"
    if frontend_index.exists():
        return FileResponse(str(frontend_index))
    return {"message": "Codebase Chatbot API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and service availability."""
    from rag.qa_chain import check_ollama_available
    ollama_ok = check_ollama_available()
    return HealthResponse(
        status="healthy",
        ollama_available=ollama_ok,
        loaded_sessions=len(sessions),
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        llm_model="mistral (via Ollama)",
    )


@app.post("/upload")
async def upload_codebase(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    session_id: Optional[str] = Form(None),
):
    """
    Upload a ZIP file containing a codebase.
    Returns a session_id to use for subsequent /ask queries.
    """
    if not file:
        raise HTTPException(status_code=400, detail="No file provided")

    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only ZIP files are supported")

    session_id = session_id or get_session_id()
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    zip_path = session_dir / "codebase.zip"

    try:
        # Save uploaded zip
        with open(zip_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info(f"[{session_id}] ZIP saved: {zip_path} ({len(content)} bytes)")

        # Extract zip
        extract_dir = session_dir / "source"
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        logger.info(f"[{session_id}] ZIP extracted to {extract_dir}")

        # Process codebase
        result = await _process_codebase(session_id, str(extract_dir))
        return result

    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except Exception as e:
        logger.error(f"[{session_id}] Upload error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/upload-github")
async def upload_github(request: UploadURLRequest):
    """
    Clone a GitHub repository and index it for RAG queries.
    """
    session_id = request.session_id or get_session_id()
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    clone_dir = session_dir / "source"

    try:
        logger.info(f"[{session_id}] Cloning: {request.github_url}")
        clone_github_repo(request.github_url, str(clone_dir))
        result = await _process_codebase(session_id, str(clone_dir))
        return result
    except Exception as e:
        logger.error(f"[{session_id}] GitHub clone error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"GitHub clone failed: {str(e)}")


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """
    Ask a question about the indexed codebase.
    Returns an answer with source references.
    """
    if request.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{request.session_id}' not found. Please upload a codebase first."
        )

    qa_chain: QAChainManager = sessions[request.session_id]["qa_chain"]

    try:
        logger.info(f"[{request.session_id}] Question: {request.question[:100]}...")
        result = qa_chain.ask(request.question)

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"],
            session_id=request.session_id,
        )
    except Exception as e:
        logger.error(f"[{request.session_id}] QA error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.post("/ask/stream")
async def ask_stream(request: AskRequest):
    """
    Streaming version of /ask — returns tokens as SSE (Server-Sent Events).
    """
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    qa_chain: QAChainManager = sessions[request.session_id]["qa_chain"]

    async def generate():
        try:
            async for token in qa_chain.ask_stream(request.question):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/sessions")
async def list_sessions():
    """List all active sessions."""
    return {
        "sessions": [
            {
                "session_id": sid,
                "files_indexed": data.get("files_indexed", 0),
                "chunks": data.get("chunks", 0),
            }
            for sid, data in sessions.items()
        ]
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and clean up its data."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    sessions.pop(session_id, None)
    session_dir = UPLOAD_DIR / session_id
    if session_dir.exists():
        shutil.rmtree(session_dir)

    vs_dir = VECTOR_STORE_DIR / session_id
    if vs_dir.exists():
        shutil.rmtree(vs_dir)

    return {"message": f"Session {session_id} deleted successfully"}


# ─── Internal Helpers ─────────────────────────────────────────────────────────

async def _process_codebase(session_id: str, source_dir: str) -> dict:
    """
    Core pipeline: load → split → embed → store → build QA chain.
    """
    logger.info(f"[{session_id}] Starting RAG pipeline...")

    # 1. Load source files
    loader = CodebaseLoader(source_dir)
    documents = loader.load()
    if not documents:
        raise HTTPException(status_code=400, detail="No supported code files found in the codebase")
    logger.info(f"[{session_id}] Loaded {len(documents)} files")

    # 2. Split into chunks
    splitter = CodeSplitter()
    chunks = splitter.split(documents)
    logger.info(f"[{session_id}] Split into {len(chunks)} chunks")

    # 3. Create embeddings and vector store
    embedding_manager = EmbeddingManager.get_instance()
    vs_path = str(VECTOR_STORE_DIR / session_id)
    vector_store = VectorStoreManager(embedding_manager.embeddings)
    vector_store.build(chunks, persist_path=vs_path)
    logger.info(f"[{session_id}] Vector store built and saved to {vs_path}")

    # 4. Build QA chain
    qa_chain = QAChainManager(vector_store.store)

    # 5. Store session
    sessions[session_id] = {
        "qa_chain": qa_chain,
        "files_indexed": len(documents),
        "chunks": len(chunks),
        "source_dir": source_dir,
    }

    return {
        "session_id": session_id,
        "files_indexed": len(documents),
        "chunks_created": len(chunks),
        "message": "Codebase indexed successfully. You can now ask questions!",
    }
