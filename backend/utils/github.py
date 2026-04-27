"""
utils/github.py — GitHub repository cloning utility.
"""

import logging
import subprocess
import shutil
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def clone_github_repo(url: str, dest: str, depth: int = 1) -> str:
    """
    Clone a GitHub repository to a local directory.
    
    Args:
        url: GitHub repository URL (HTTPS or SSH)
        dest: Destination directory path
        depth: Git clone depth (1 = shallow clone for speed)
    
    Returns:
        Path to the cloned repository
    """
    # Validate URL
    _validate_github_url(url)

    dest_path = Path(dest)

    # Clean up existing destination
    if dest_path.exists():
        shutil.rmtree(dest_path)

    dest_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        "git", "clone",
        "--depth", str(depth),       # Shallow clone for speed
        "--single-branch",           # Only default branch
        "--no-tags",                 # Skip tags
        url,
        str(dest_path),
    ]

    logger.info(f"Cloning {url} → {dest_path}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,  # 2 min timeout
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip()
            logger.error(f"Git clone failed: {error_msg}")
            raise RuntimeError(f"Git clone failed: {error_msg}")

        logger.info(f"✅ Cloned successfully to {dest_path}")
        return str(dest_path)

    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Git clone timed out for {url}")
    except FileNotFoundError:
        raise RuntimeError("git is not installed. Please install git to use GitHub cloning.")


def _validate_github_url(url: str):
    """Validate that the URL looks like a GitHub repository URL."""
    parsed = urlparse(url)

    # Allow HTTPS GitHub URLs
    if parsed.scheme in ("https", "http") and "github.com" in parsed.netloc:
        return

    # Allow git:// and SSH
    if parsed.scheme == "git":
        return

    # Allow SSH format: git@github.com:user/repo.git
    if url.startswith("git@"):
        return

    raise ValueError(
        f"Invalid GitHub URL: {url}\n"
        "Expected format: https://github.com/user/repo.git"
    )
