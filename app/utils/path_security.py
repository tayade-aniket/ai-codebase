"""Security helpers for safe ZIP extraction and repository identifier handling."""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

EXTRACTION_CHUNK_SIZE = 64 * 1024  # 64 KiB streaming read chunk


class PathSecurityError(ValueError):
    """Raised when an archive member path or entry fails safety validation."""


def sanitize_repo_id(name: str, unique_hint: str = "") -> str:
    """Create a filesystem-safe repository ID with a short deterministic hash suffix."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not cleaned:
        cleaned = "repository"
    cleaned = cleaned[:40]
    digest_source = unique_hint or name
    short_hash = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:8]
    return f"{cleaned}-{short_hash}"


def is_zip_symlink(zip_info: zipfile.ZipInfo) -> bool:
    """Return True if a ZIP entry represents a Unix symbolic link."""
    unix_mode = zip_info.external_attr >> 16
    return stat.S_ISLNK(unix_mode)


def is_zip_encrypted(zip_info: zipfile.ZipInfo) -> bool:
    """Return True if a ZIP entry is password-protected / encrypted."""
    return bool(zip_info.flag_bits & 0x1)


def validate_archive_member_path(member_name: str, target_dir: Path) -> Path:
    """Validate a ZIP member path against Zip Slip and path traversal attacks.

    Rejects null bytes, absolute paths (POSIX and Windows), UNC paths, drive
    prefixes, and ``..`` segments, then confirms the resolved destination stays
    inside ``target_dir``.
    """
    if not member_name or "\x00" in member_name:
        raise PathSecurityError(f"Suspicious empty or null-byte archive path: {member_name!r}")

    normalized = member_name.replace("\\", "/")

    # Reject POSIX absolute paths, Windows absolute/UNC paths, and drive letters.
    posix_path = PurePosixPath(normalized)
    win_path = PureWindowsPath(member_name)
    if (
        normalized.startswith("/")
        or posix_path.is_absolute()
        or win_path.is_absolute()
        or bool(win_path.drive)
    ):
        raise PathSecurityError(f"Absolute path not allowed in archive: {member_name!r}")

    # Reject explicit parent-directory traversal segments.
    if ".." in posix_path.parts:
        raise PathSecurityError(f"Path traversal detected in archive member: {member_name!r}")

    # Ignore harmless '.'-only directory entries by returning target_dir.
    clean_parts = [part for part in posix_path.parts if part and part != "."]
    if not clean_parts:
        return target_dir.resolve()

    resolved_root = target_dir.resolve()
    destination = (resolved_root / Path(*clean_parts)).resolve()

    if not destination.is_relative_to(resolved_root):
        raise PathSecurityError(
            f"Archive member escapes extraction directory: {member_name!r}"
        )

    return destination


def safe_extract_zip(
    zip_path: Path,
    target_dir: Path,
    max_file_count: int,
    max_extracted_size_bytes: int,
) -> tuple[int, int]:
    """Safely extract a ZIP archive into ``target_dir``.

    Streams each entry in fixed chunks so spoofed header sizes cannot bypass
    ``max_extracted_size_bytes``. On any failure, ``target_dir`` is cleaned up.

    Returns:
        Tuple of ``(extracted_file_count, extracted_size_bytes)``.
    """
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    extracted_bytes = 0
    seen_files: set[Path] = set()

    try:
        with zipfile.ZipFile(zip_path, mode="r") as archive:
            for member in archive.infolist():
                if is_zip_symlink(member):
                    raise PathSecurityError(
                        f"Symbolic link entry not allowed in archive: {member.filename!r}"
                    )

                if is_zip_encrypted(member):
                    raise PathSecurityError(
                        f"Encrypted entry not allowed in archive: {member.filename!r}"
                    )

                destination = validate_archive_member_path(member.filename, target_dir)

                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue

                if destination in seen_files:
                    raise PathSecurityError(
                        f"Duplicate file path in archive: {member.filename!r}"
                    )
                seen_files.add(destination)

                extracted_files += 1
                if extracted_files > max_file_count:
                    raise PathSecurityError(
                        f"Archive exceeds maximum allowed file count ({max_file_count})."
                    )

                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, mode="r") as src, open(destination, mode="wb") as dst:
                    while True:
                        chunk = src.read(EXTRACTION_CHUNK_SIZE)
                        if not chunk:
                            break
                        extracted_bytes += len(chunk)
                        if extracted_bytes > max_extracted_size_bytes:
                            raise PathSecurityError(
                                "Archive exceeds maximum allowed extracted size "
                                f"({max_extracted_size_bytes // (1024 * 1024)} MB)."
                            )
                        dst.write(chunk)
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    return extracted_files, extracted_bytes


def find_repository_root(extracted_dir: Path) -> Path:
    """Unwrap a single top-level wrapper folder (common in GitHub zipballs)."""
    entries = list(extracted_dir.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extracted_dir
