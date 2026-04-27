"""
utils/helpers.py — General utility functions.
"""

import uuid
import re
from pathlib import Path


def get_session_id() -> str:
    """Generate a unique session ID."""
    return str(uuid.uuid4())[:8]


def sanitize_path(path: str) -> str:
    """
    Sanitize a file path to prevent path traversal attacks.
    Removes any ../ sequences and non-alphanumeric characters except safe ones.
    """
    # Remove path traversal attempts
    path = re.sub(r"\.\./", "", path)
    path = re.sub(r"\.\.\\", "", path)

    # Keep only safe characters
    safe = re.sub(r"[^a-zA-Z0-9_\-./\\]", "_", path)
    return safe


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable form."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def truncate(text: str, max_len: int = 200) -> str:
    """Truncate text to max_len characters with ellipsis."""
    return text if len(text) <= max_len else text[:max_len] + "..."
