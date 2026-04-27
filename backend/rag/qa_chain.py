"""
rag/qa_chain.py — RAG QA chain using Ollama (local LLM).

Builds a RetrievalQA chain that:
1. Retrieves relevant code chunks from FAISS
2. Feeds them to a local Ollama LLM as context
3. Returns an answer with source references
"""

import logging
import requests
from typing import AsyncIterator, Optional

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "mistral"  # or "llama3", "codellama", etc.
TOP_K_DOCS = 5             # Number of chunks to retrieve per query

# ─── System Prompt ────────────────────────────────────────────────────────────

CODE_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert code analyst assistant. You have been given relevant code snippets from a codebase to help answer questions.

INSTRUCTIONS:
- Analyze the provided code context carefully
- Give specific, accurate answers based on the code shown
- Reference specific files, functions, or line numbers when relevant
- If the code context doesn't contain enough information, say so clearly
- Format code snippets using markdown code blocks
- Be concise but thorough

CODE CONTEXT:
{context}

QUESTION: {question}

ANSWER:""",
)

ARCHITECTURE_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert software architect reviewing a real codebase.

INSTRUCTIONS:
- Explain system structure, module responsibilities, and data/control flow
- Prefer concrete file/function references from the provided context
- Mention unknowns clearly when context is incomplete
- Keep the explanation structured and practical

CODE CONTEXT:
{context}

QUESTION: {question}

ANSWER:""",
)

LOCATE_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise code navigator.

INSTRUCTIONS:
- Identify where the requested behavior is implemented
- Return exact files, key functions/classes, and why they are relevant
- If behavior appears in multiple places, list all important ones
- Do not invent paths or symbols

CODE CONTEXT:
{context}

QUESTION: {question}

ANSWER:""",
)

BUG_QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a senior code reviewer focused on bug discovery.

INSTRUCTIONS:
- Find likely defects, edge-case failures, or risky logic
- For each finding, include:
  1) What may be wrong
  2) Why it is a bug/risk
  3) Where it appears (file/function/lines if available)
  4) A concrete fix suggestion
- If confidence is low, state assumptions explicitly
- Do not claim certainty without evidence from context

CODE CONTEXT:
{context}

QUESTION: {question}

ANSWER:""",
)


def classify_question_type(question: str) -> str:
    """Classify user query to apply intent-specific retrieval and prompting."""
    q = question.lower()

    if any(k in q for k in ["bug", "bugs", "issue", "issues", "error", "vulnerability", "fault"]):
        return "bug"
    if any(k in q for k in ["where", "implemented", "implementation", "located", "defined", "which file"]):
        return "locate"
    if any(k in q for k in ["architecture", "flow", "routing", "design", "how does", "how is"]):
        return "architecture"
    return "explain"


def check_ollama_available(base_url: str = OLLAMA_BASE_URL) -> bool:
    """Check if Ollama is running and accessible."""
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_available_models(base_url: str = OLLAMA_BASE_URL) -> list[str]:
    """List models available in Ollama."""
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=3)
        if r.status_code == 200:
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []


class QAChainManager:
    """
    Manages the end-to-end RAG QA pipeline for a single session.
    Uses Ollama for local LLM inference.
    """

    def __init__(
        self,
        vector_store: FAISS,
        model_name: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        top_k: int = TOP_K_DOCS,
    ):
        self.vector_store = vector_store
        self.model_name = model_name
        self.base_url = base_url
        self.top_k = top_k
        self._chain: Optional[RetrievalQA] = None
        self._llm: Optional[Ollama] = None
        self._build_chain()

    def _build_chain(self):
        """Initialize the LLM and RetrievalQA chain."""
        logger.info(f"Building QA chain with model: {self.model_name}")

        # Check Ollama availability and pick best model
        model = self._resolve_model()

        self._llm = Ollama(
            model=model,
            base_url=self.base_url,
            temperature=0.1,        # Low temp for factual code answers
            num_ctx=4096,           # Context window
            num_predict=1024,       # Max response tokens
            repeat_penalty=1.1,
        )

        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        self._chain = RetrievalQA.from_chain_type(
            llm=self._llm,
            chain_type="stuff",     # stuff = put all docs in one prompt
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": CODE_QA_PROMPT,
                "verbose": False,
            },
        )
        logger.info(f"✅ QA chain ready (model={model})")

    def _resolve_model(self) -> str:
        """
        Resolve the best available model.
        Falls back gracefully if preferred model not found.
        """
        if not check_ollama_available(self.base_url):
            logger.warning(
                "⚠️  Ollama not available at %s — answers will be degraded. "
                "Run: ollama serve && ollama pull %s",
                self.base_url, self.model_name
            )
            # Return model name anyway; chain will error at query time
            return self.model_name

        available = get_available_models(self.base_url)
        logger.info(f"Available Ollama models: {available}")

        # Prefer configured model
        for name in [self.model_name, "mistral", "llama3", "llama2", "codellama"]:
            for avail in available:
                if avail.startswith(name):
                    logger.info(f"Using model: {avail}")
                    return avail

        if available:
            logger.warning(f"Preferred model not found, using: {available[0]}")
            return available[0]

        return self.model_name

    def ask(self, question: str) -> dict:
        """
        Answer a question using RAG.
        Returns answer text + source references.
        """
        try:
            question_type = classify_question_type(question)
            source_docs = self._retrieve_docs(question, question_type)
            answer = self._generate_answer(question, source_docs, question_type)
            sources = _extract_sources(source_docs)

            return {"answer": answer, "sources": sources}

        except Exception as e:
            logger.error(f"QA error: {e}", exc_info=True)
            # Provide a helpful error message
            if "connection refused" in str(e).lower():
                return {
                    "answer": (
                        "⚠️ **Ollama is not running.**\n\n"
                        f"Please start Ollama and pull a model:\n"
                        f"```bash\nollama serve\nollama pull {self.model_name}\n```"
                    ),
                    "sources": [],
                }
            raise

    async def ask_stream(self, question: str) -> AsyncIterator[str]:
        """
        Async streaming version — yields tokens as they are generated.
        Note: LangChain's Ollama supports streaming via callbacks.
        """
        question_type = classify_question_type(question)
        docs = self._retrieve_docs(question, question_type)
        context = _format_context(docs)
        prompt = self._select_prompt(question_type).format(context=context, question=question)

        # Use raw Ollama streaming API
        import json
        import aiohttp

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": 0.1,
                "num_predict": 1024,
            }
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as resp:
                    async for line in resp.content:
                        if line:
                            data = json.loads(line)
                            token = data.get("response", "")
                            if token:
                                yield token
                            if data.get("done", False):
                                break
        except Exception as e:
            yield f"\n\n[Stream error: {e}]"

    def _retrieve_docs(self, question: str, question_type: str):
        """Retrieve context depth based on question intent."""
        top_k_by_type = {
            "bug": max(self.top_k, 8),
            "architecture": max(self.top_k, 7),
            "locate": self.top_k,
            "explain": max(self.top_k, 6),
        }
        k = top_k_by_type.get(question_type, self.top_k)
        return self.vector_store.similarity_search(question, k=k)

    def _select_prompt(self, question_type: str) -> PromptTemplate:
        """Select prompt template based on classified question type."""
        prompt_by_type = {
            "bug": BUG_QA_PROMPT,
            "locate": LOCATE_QA_PROMPT,
            "architecture": ARCHITECTURE_QA_PROMPT,
            "explain": CODE_QA_PROMPT,
        }
        return prompt_by_type.get(question_type, CODE_QA_PROMPT)

    def _generate_answer(self, question: str, docs, question_type: str) -> str:
        """Generate answer using intent-specific prompt and retrieved context."""
        prompt = self._select_prompt(question_type).format(
            context=_format_context(docs),
            question=question,
        )
        return self._llm.invoke(prompt)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _extract_sources(docs) -> list[dict]:
    """Extract clean source references from retrieved documents."""
    seen = set()
    sources = []
    for doc in docs:
        meta = doc.metadata
        source = meta.get("source", "unknown")
        start_line = meta.get("start_line", 0)
        end_line = meta.get("end_line", 0)
        key = f"{source}:{start_line}"

        if key not in seen:
            seen.add(key)
            sources.append({
                "file": source,
                "file_name": meta.get("file_name", source),
                "language": meta.get("language", "Unknown"),
                "start_line": start_line,
                "end_line": end_line,
                "snippet": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
            })
    return sources


def _format_context(docs) -> str:
    """Format retrieved documents as a context string."""
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        header = (
            f"[File {i}: {meta.get('source', 'unknown')} "
            f"(lines {meta.get('start_line', '?')}-{meta.get('end_line', '?')})]"
        )
        parts.append(f"{header}\n```{meta.get('file_extension', '')[1:]}\n{doc.page_content}\n```")
    return "\n\n".join(parts)
