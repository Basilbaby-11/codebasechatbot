"""
rag/loader.py — Codebase file loader with smart filtering.

Loads supported code files while ignoring build artifacts, dependencies,
and other non-essential directories.
"""

import os
import logging
from pathlib import Path
from typing import Optional
from langchain.schema import Document

logger = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".html", ".css", ".json", ".yaml", ".yml",
    ".md", ".txt", ".sh", ".env.example",
    ".java", ".go", ".rs", ".cpp", ".c", ".h",
    ".rb", ".php", ".swift", ".kt",
    ".sql", ".graphql", ".proto",
}

IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", ".env",
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
    "dist", "build", ".next", ".nuxt", "out",
    "coverage", ".coverage", "htmlcoverage",
    ".idea", ".vscode", ".DS_Store",
    "target", "bin", "obj",  # Java/Rust/C# build dirs
    "vendor",  # Go / PHP
    "eggs", ".eggs", "*.egg-info",
}

IGNORED_FILES = {
    ".DS_Store", "Thumbs.db", "*.pyc", "*.pyo",
    "package-lock.json", "yarn.lock", "poetry.lock",
    "Pipfile.lock", "*.min.js", "*.min.css",
    "*.map", "*.log",
}

MAX_FILE_SIZE_BYTES = 500 * 1024  # 500KB per file


class CodebaseLoader:
    """
    Recursively walks a directory and loads supported source files as
    LangChain Documents with rich metadata.
    """

    def __init__(self, root_dir: str, max_file_size: int = MAX_FILE_SIZE_BYTES):
        self.root_dir = Path(root_dir).resolve()
        self.max_file_size = max_file_size

    def load(self) -> list[Document]:
        """
        Walk root_dir and return a list of Documents.
        Each Document contains file content + metadata.
        """
        documents = []
        skipped = 0
        processed = 0

        for file_path in self._iter_files():
            doc = self._load_file(file_path)
            if doc:
                documents.append(doc)
                processed += 1
            else:
                skipped += 1

        logger.info(
            f"Loader: processed={processed}, skipped={skipped}, "
            f"root={self.root_dir}"
        )
        return documents

    def _iter_files(self):
        """Yield file paths, respecting ignore rules."""
        for root, dirs, files in os.walk(self.root_dir):
            # Prune ignored directories in-place
            dirs[:] = [
                d for d in dirs
                if d not in IGNORED_DIRS and not d.startswith(".")
            ]

            for filename in files:
                file_path = Path(root) / filename
                if self._should_load(file_path):
                    yield file_path

    def _should_load(self, file_path: Path) -> bool:
        """Check if a file should be loaded."""
        # Extension check
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False

        # Size check
        try:
            if file_path.stat().st_size > self.max_file_size:
                logger.debug(f"Skipping large file: {file_path}")
                return False
            if file_path.stat().st_size == 0:
                return False
        except OSError:
            return False

        # Ignored file patterns
        name = file_path.name
        if name in IGNORED_FILES:
            return False

        # Skip minified files
        if ".min." in name:
            return False

        return True

    def _load_file(self, file_path: Path) -> Optional[Document]:
        """Load a single file as a Document with metadata."""
        try:
            # Try UTF-8 first, fallback to latin-1
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = file_path.read_text(encoding="latin-1")

            if not content.strip():
                return None

            # Relative path from root for cleaner display
            rel_path = file_path.relative_to(self.root_dir)

            metadata = {
                "source": str(rel_path),
                "file_path": str(file_path),
                "file_name": file_path.name,
                "file_extension": file_path.suffix.lower(),
                "language": _detect_language(file_path.suffix.lower()),
                "file_size": file_path.stat().st_size,
                "line_count": content.count("\n") + 1,
            }

            return Document(page_content=content, metadata=metadata)

        except Exception as e:
            logger.warning(f"Could not load {file_path}: {e}")
            return None


def _detect_language(ext: str) -> str:
    """Map file extension to language name."""
    mapping = {
        ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
        ".jsx": "React JSX", ".tsx": "React TSX",
        ".html": "HTML", ".css": "CSS", ".json": "JSON",
        ".yaml": "YAML", ".yml": "YAML", ".md": "Markdown",
        ".sh": "Shell", ".java": "Java", ".go": "Go",
        ".rs": "Rust", ".cpp": "C++", ".c": "C", ".h": "C Header",
        ".rb": "Ruby", ".php": "PHP", ".swift": "Swift",
        ".kt": "Kotlin", ".sql": "SQL", ".graphql": "GraphQL",
        ".proto": "Protobuf",
    }
    return mapping.get(ext, "Unknown")
