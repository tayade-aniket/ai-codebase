"""Low-level file validation helpers (binary detection, hashing, line counts)."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

HASH_CHUNK_SIZE = 64 * 1024
BINARY_SAMPLE_BYTES = 8192


def is_valid_zip_file(file_path: Path) -> bool:
    """Return True if ``file_path`` exists and is a readable ZIP archive."""
    if not file_path.is_file():
        return False
    return zipfile.is_zipfile(file_path)


def is_binary_file(file_path: Path, sample_size: int = BINARY_SAMPLE_BYTES) -> bool:
    """Heuristically detect binary files via null bytes and strict UTF-8 decoding.

    Reading only the first ``sample_size`` bytes keeps scanning fast even on
    larger files. Trailing truncated multi-byte UTF-8 sequences are ignored so
    valid UTF-8 files ending mid-character at the sample boundary are not
    misclassified as binary.
    """
    with open(file_path, mode="rb") as handle:
        sample = handle.read(sample_size)

    if not sample:
        return False

    if b"\x00" in sample:
        return True

    # Trim up to 3 trailing continuation bytes if the sample splits a UTF-8 char.
    for trim in range(min(4, len(sample))):
        candidate = sample[: len(sample) - trim] if trim else sample
        try:
            candidate.decode("utf-8", errors="strict")
            return False
        except UnicodeDecodeError as exc:
            # Only retry trimming when the failure happens right at the sample end.
            if exc.start < len(candidate) - 3:
                return True

    return True


def compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with open(file_path, mode="rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_text_safely(file_path: Path) -> str | None:
    """Read a text file as UTF-8, returning None on decode or OS errors."""
    try:
        return file_path.read_text(encoding="utf-8", errors="strict")
    except (UnicodeDecodeError, OSError):
        return None


def count_text_lines(text: str) -> int:
    """Count lines in a text string (0 for empty/whitespace-only text)."""
    if not text:
        return 0
    return len(text.splitlines())
