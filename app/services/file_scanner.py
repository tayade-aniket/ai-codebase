"""Repository file discovery, filtering, duplicate detection, and summary generation."""

from __future__ import annotations

import fnmatch
import json
import os
from collections import Counter
from pathlib import Path

from app.config import (
    DEFAULT_EXCLUDED_DIRS,
    DEFAULT_EXCLUDED_FILENAMES,
    DEFAULT_EXCLUDED_SUFFIXES,
    DEFAULT_SUPPORTED_EXTENSIONS,
    SUPPORTED_DEPENDENCY_FILES,
    Settings,
    get_settings,
)
from app.schemas.repository import (
    FileStatus,
    RepositorySourceType,
    RepositorySummary,
    ScannedFile,
)
from app.utils.file_validation import (
    compute_file_sha256,
    count_text_lines,
    is_binary_file,
    read_text_safely,
)
from app.utils.path_security import sanitize_repo_id


class GitIgnoreMatcher:
    """Lightweight matcher for common root ``.gitignore`` patterns.

    Supports comments, blank lines, trailing ``/`` directory rules, anchored
    ``/path`` rules, ``**/`` prefixes, and glob wildcards via ``fnmatch``.
    This is a practical subset rather than a full Git gitignore implementation
    (for example, negation ``!pattern`` rules are not evaluated).
    """

    def __init__(self, patterns: list[str] | None = None) -> None:
        self.rules: list[tuple[str, bool, bool]] = []
        for raw_line in patterns or []:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue

            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")

            anchored = line.startswith("/")
            if anchored:
                line = line.lstrip("/")

            if line.startswith("**/"):
                line = line[3:]

            if line:
                self.rules.append((line, anchored, dir_only))

    @classmethod
    def from_repo_root(cls, repo_root: Path) -> GitIgnoreMatcher:
        """Load patterns from ``<repo_root>/.gitignore`` if present."""
        gitignore_path = repo_root / ".gitignore"
        if not gitignore_path.is_file():
            return cls([])
        text = read_text_safely(gitignore_path)
        if not text:
            return cls([])
        return cls(text.splitlines())

    def is_ignored(self, rel_posix_path: str, is_dir: bool = False) -> bool:
        """Return True if ``rel_posix_path`` matches any loaded ignore rule."""
        clean_path = rel_posix_path.strip("/")
        if not clean_path:
            return False

        parts = clean_path.split("/")
        basename = parts[-1]

        for pattern, anchored, dir_only in self.rules:
            if dir_only and not is_dir:
                # Ignore files inside an ignored directory as well.
                if any(fnmatch.fnmatch(part, pattern) for part in parts[:-1]):
                    return True
                continue

            if anchored or "/" in pattern:
                if fnmatch.fnmatch(clean_path, pattern):
                    return True
                if dir_only and clean_path.startswith(f"{pattern}/"):
                    return True
            else:
                if fnmatch.fnmatch(basename, pattern):
                    return True
                if any(fnmatch.fnmatch(part, pattern) for part in parts[:-1]):
                    return True

        return False


def _has_excluded_suffix(filename: str) -> bool:
    """Return True if a filename ends with a known generated/binary/minified suffix."""
    lower = filename.lower()
    return any(lower.endswith(suffix) for suffix in DEFAULT_EXCLUDED_SUFFIXES)


def scan_repository(
    repo_path: Path,
    repo_id: str | None = None,
    repo_name: str | None = None,
    source_type: RepositorySourceType = RepositorySourceType.LOCAL_PATH,
    source_reference: str = "",
    settings: Settings | None = None,
) -> RepositorySummary:
    """Scan a repository directory and classify files for downstream indexing.

    Walks deterministically in sorted order, prunes excluded/ignored directories
    without descending into them, detects binary and duplicate files, records
    declared dependency manifests, and builds a structured ``RepositorySummary``.
    """
    cfg = settings or get_settings()
    resolved_root = repo_path.resolve()
    if not resolved_root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_path}")

    resolved_name = repo_name or resolved_root.name
    resolved_id = repo_id or sanitize_repo_id(resolved_name, unique_hint=str(resolved_root))
    gitignore = GitIgnoreMatcher.from_repo_root(resolved_root)

    supported_files: list[ScannedFile] = []
    excluded_files: list[ScannedFile] = []
    dependency_files: list[str] = []
    language_counts: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()
    important_dirs: Counter[str] = Counter()
    seen_hashes: dict[str, str] = {}

    total_source_lines = 0
    duplicate_count = 0

    for current_root, dirnames, filenames in os.walk(resolved_root, topdown=True):
        current_path = Path(current_root)

        # Prune excluded and gitignored directories in place so os.walk skips them.
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            dir_rel = (current_path / dirname).relative_to(resolved_root).as_posix()
            if dirname in DEFAULT_EXCLUDED_DIRS:
                excluded_files.append(
                    ScannedFile(
                        file_path=f"{dir_rel}/",
                        status=FileStatus.EXCLUDED_DIR,
                        reason=f"Excluded directory '{dirname}'",
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_DIR.value] += 1
                continue

            if gitignore.is_ignored(dir_rel, is_dir=True):
                excluded_files.append(
                    ScannedFile(
                        file_path=f"{dir_rel}/",
                        status=FileStatus.EXCLUDED_GITIGNORE,
                        reason="Matched .gitignore rule",
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_GITIGNORE.value] += 1
                continue

            kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            full_path = current_path / filename
            rel_path = full_path.relative_to(resolved_root).as_posix()
            is_dep = filename in SUPPORTED_DEPENDENCY_FILES
            if is_dep:
                dependency_files.append(rel_path)

            try:
                size_bytes = full_path.stat().st_size
            except OSError:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        status=FileStatus.EXCLUDED_READ_ERROR,
                        reason="Could not stat file",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_READ_ERROR.value] += 1
                continue

            # 1. .gitignore rules
            if gitignore.is_ignored(rel_path, is_dir=False):
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_GITIGNORE,
                        reason="Matched .gitignore rule",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_GITIGNORE.value] += 1
                continue

            # 2. Large lockfiles / known excluded filenames
            if filename in DEFAULT_EXCLUDED_FILENAMES:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_FILENAME,
                        reason=f"Excluded filename '{filename}'",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_FILENAME.value] += 1
                continue

            # 3. Minified / compiled / generated suffixes
            if _has_excluded_suffix(filename):
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_SUFFIX,
                        reason="Excluded generated, minified, or compiled file suffix",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_SUFFIX.value] += 1
                continue

            # 4. Supported source extension check
            language = DEFAULT_SUPPORTED_EXTENSIONS.get(full_path.suffix.lower())
            if language is None:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_UNSUPPORTED_EXT,
                        reason=f"Unsupported extension '{full_path.suffix or '(none)'}'",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_UNSUPPORTED_EXT.value] += 1
                continue

            # 5. Individual file size limit
            if size_bytes > cfg.max_file_size_bytes:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_SIZE,
                        reason=f"Exceeds max file size ({cfg.max_file_size_kb} KB)",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_SIZE.value] += 1
                continue

            # 6. Binary content detection
            try:
                binary = is_binary_file(full_path)
            except OSError:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_READ_ERROR,
                        reason="Could not read file for binary detection",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_READ_ERROR.value] += 1
                continue

            if binary:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_BINARY,
                        reason="Detected binary or non-UTF-8 content",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_BINARY.value] += 1
                continue

            # 7. Read UTF-8 text and skip empty files
            text = read_text_safely(full_path)
            if text is None:
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_READ_ERROR,
                        reason="Failed to decode file as UTF-8",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_READ_ERROR.value] += 1
                continue

            if not text.strip():
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        status=FileStatus.EXCLUDED_EMPTY,
                        reason="File is empty or whitespace-only",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_EMPTY.value] += 1
                continue

            # 8. Duplicate content detection (SHA-256)
            file_hash = compute_file_sha256(full_path)
            if file_hash in seen_hashes:
                duplicate_count += 1
                excluded_files.append(
                    ScannedFile(
                        file_path=rel_path,
                        language=language,
                        size_bytes=size_bytes,
                        sha256=file_hash,
                        status=FileStatus.EXCLUDED_DUPLICATE,
                        reason=f"Duplicate content of '{seen_hashes[file_hash]}'",
                        is_dependency_file=is_dep,
                    )
                )
                excluded_reasons[FileStatus.EXCLUDED_DUPLICATE.value] += 1
                continue
            seen_hashes[file_hash] = rel_path

            line_count = count_text_lines(text)
            total_source_lines += line_count
            language_counts[language] += 1

            parent_dir = Path(rel_path).parent.as_posix()
            if parent_dir != ".":
                top_dir = parent_dir.split("/")[0]
                important_dirs[top_dir] += 1

            supported_files.append(
                ScannedFile(
                    file_path=rel_path,
                    language=language,
                    size_bytes=size_bytes,
                    line_count=line_count,
                    sha256=file_hash,
                    status=FileStatus.SUPPORTED,
                    reason="Ready for parsing and chunking",
                    is_dependency_file=is_dep,
                )
            )

    return RepositorySummary(
        repo_id=resolved_id,
        repo_name=resolved_name,
        source_type=source_type,
        source_reference=source_reference or str(resolved_root),
        total_files_discovered=len(supported_files) + len(excluded_files),
        supported_file_count=len(supported_files),
        excluded_file_count=len(excluded_files),
        duplicate_file_count=duplicate_count,
        total_source_lines=total_source_lines,
        languages=dict(language_counts.most_common()),
        important_directories=[name for name, _ in important_dirs.most_common(10)],
        dependency_files=sorted(dependency_files),
        excluded_reasons=dict(excluded_reasons.most_common()),
        supported_files=supported_files,
        excluded_files=excluded_files,
    )


def save_repository_summary(summary: RepositorySummary, settings: Settings | None = None) -> Path:
    """Persist a ``RepositorySummary`` as JSON under ``storage/metadata/``."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    output_path = cfg.metadata_dir / f"{summary.repo_id}_summary.json"
    output_path.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return output_path
