"""
rag/splitter.py — Smart code chunking with language-aware splitting.

Uses RecursiveCharacterTextSplitter with language-specific separators
to split code at logical boundaries (functions, classes, etc.).
"""

import logging
from langchain.schema import Document
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    Language,
)

logger = logging.getLogger(__name__)

# ─── Language → LangChain Language Enum ──────────────────────────────────────
LANGUAGE_MAP = {
    "Python": Language.PYTHON,
    "JavaScript": Language.JS,
    "TypeScript": Language.JS,  # Use JS splitter for TS
    "React JSX": Language.JS,
    "React TSX": Language.JS,
    "HTML": Language.HTML,
    "Markdown": Language.MARKDOWN,
    "Go": Language.GO,
    "Rust": Language.RUST,
    "C++": Language.CPP,
    "C": Language.C,
    "Ruby": Language.RUBY,
}

# ─── Chunk Settings ───────────────────────────────────────────────────────────
DEFAULT_CHUNK_SIZE = 1500     # characters per chunk
DEFAULT_CHUNK_OVERLAP = 200   # overlap between chunks for context continuity
SMALL_FILE_THRESHOLD = 2000   # files under this are kept as single chunks


class CodeSplitter:
    """
    Splits code documents into overlapping chunks using language-aware
    separators, preserving logical code boundaries.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Default fallback splitter for unsupported languages
        self._default_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
        )

        # Cache per-language splitters
        self._lang_splitters: dict = {}

    def split(self, documents: list[Document]) -> list[Document]:
        """
        Split a list of Documents into chunks with enriched metadata.
        """
        all_chunks = []
        total_docs = len(documents)

        for i, doc in enumerate(documents):
            if i % 50 == 0:
                logger.info(f"Splitting: {i}/{total_docs} documents processed...")

            chunks = self._split_document(doc)
            all_chunks.extend(chunks)

        logger.info(
            f"Splitter: {total_docs} documents → {len(all_chunks)} chunks "
            f"(avg {len(all_chunks) / max(total_docs, 1):.1f} chunks/doc)"
        )
        return all_chunks

    def _split_document(self, doc: Document) -> list[Document]:
        """Split a single document into chunks."""
        content = doc.page_content
        language = doc.metadata.get("language", "Unknown")

        # Short files: keep as a single chunk
        if len(content) <= SMALL_FILE_THRESHOLD:
            chunk = Document(
                page_content=content,
                metadata={
                    **doc.metadata,
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "start_line": 1,
                }
            )
            return [chunk]

        # Get appropriate splitter for this language
        splitter = self._get_splitter(language)
        raw_chunks = splitter.split_text(content)

        # Re-wrap as Documents with enriched metadata
        chunks = []
        lines_so_far = 0

        for idx, chunk_text in enumerate(raw_chunks):
            # Estimate start line number
            start_line = content[:content.find(chunk_text, lines_so_far)].count("\n") + 1 if chunk_text in content else 0
            lines_so_far = start_line + chunk_text.count("\n")

            chunk = Document(
                page_content=chunk_text,
                metadata={
                    **doc.metadata,
                    "chunk_index": idx,
                    "total_chunks": len(raw_chunks),
                    "start_line": start_line,
                    "end_line": start_line + chunk_text.count("\n"),
                }
            )
            chunks.append(chunk)

        return chunks

    def _get_splitter(self, language: str) -> RecursiveCharacterTextSplitter:
        """Get or create a language-specific splitter."""
        if language in self._lang_splitters:
            return self._lang_splitters[language]

        lang_enum = LANGUAGE_MAP.get(language)

        if lang_enum:
            try:
                splitter = RecursiveCharacterTextSplitter.from_language(
                    language=lang_enum,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                self._lang_splitters[language] = splitter
                return splitter
            except Exception as e:
                logger.debug(f"Language splitter failed for {language}: {e}, using default")

        # Fallback to default splitter
        self._lang_splitters[language] = self._default_splitter
        return self._default_splitter
