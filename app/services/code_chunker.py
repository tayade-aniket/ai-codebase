"""AST-aware code chunking with controlled overlapping line-based fallback.

Chunking strategies:
- ``AST``: Complete Python functions, async functions, classes (header or full
  methodless class), class methods (with ``parent_symbol``), imports, and
  module-level blocks extracted via ``code_parser``.
- ``AST_SPLIT_FALLBACK``: When a single Python AST symbol exceeds
  ``max_chunk_lines``, it is split into overlapping line windows while keeping
  its symbol metadata and exact source line numbers.
- ``LINE_BASED``: Used for non-Python supported languages and Python files with
  syntax errors. This fallback does not claim AST-level structural awareness.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from app.config import Settings, get_settings
from app.schemas.code_chunk import (
    ChunkingStats,
    ChunkStrategy,
    CodeChunk,
    ParsedFile,
    ParsedSymbol,
    SymbolType,
)
from app.schemas.repository import RepositorySummary
from app.services.code_parser import parse_source_file
from app.utils.file_validation import read_text_safely


def _compute_content_hash(content: str) -> str:
    """Compute a normalized SHA-256 hash for chunk deduplication."""
    return hashlib.sha256(content.strip().encode("utf-8")).hexdigest()


def _make_chunk_id(
    file_path: str,
    start_line: int,
    end_line: int,
    symbol_name: str,
    content_hash: str,
) -> str:
    """Generate a deterministic short ID for a code chunk."""
    raw = f"{file_path}:{start_line}:{end_line}:{symbol_name}:{content_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _split_lines_with_overlap(
    lines: list[str],
    base_start_line: int,
    max_chunk_lines: int,
    overlap_lines: int,
) -> list[tuple[int, int, str]]:
    """Split ``lines`` into overlapping windows returning ``(start_line, end_line, text)``."""
    total = len(lines)
    if total == 0:
        return []

    step = max(1, max_chunk_lines - overlap_lines)
    windows: list[tuple[int, int, str]] = []
    index = 0

    while index < total:
        end_index = min(total, index + max_chunk_lines)
        window_text = "\n".join(lines[index:end_index])
        start_line = base_start_line + index
        end_line = base_start_line + end_index - 1
        windows.append((start_line, end_line, window_text))
        if end_index >= total:
            break
        index += step

    return windows


def _register_chunk(
    chunks: list[CodeChunk],
    seen_hashes: set[str],
    stats: ChunkingStats,
    *,
    file_path: str,
    symbol_name: str,
    symbol_type: SymbolType,
    start_line: int,
    end_line: int,
    content: str,
    language: str,
    parent_symbol: str | None,
    chunk_strategy: ChunkStrategy,
    decorators: list[str] | None,
    nested_symbols: list[str] | None,
    min_chunk_chars: int,
) -> None:
    """Validate, deduplicate, and append a chunk while updating ``stats``."""
    stripped = content.strip()
    if not stripped or len(stripped) < min_chunk_chars:
        stats.empty_or_tiny_chunks_skipped += 1
        return

    content_hash = _compute_content_hash(content)
    if content_hash in seen_hashes:
        stats.duplicate_chunks_skipped += 1
        return

    seen_hashes.add(content_hash)
    chunk = CodeChunk(
        chunk_id=_make_chunk_id(file_path, start_line, end_line, symbol_name, content_hash),
        file_path=file_path,
        symbol_name=symbol_name,
        symbol_type=symbol_type,
        start_line=start_line,
        end_line=end_line,
        content=content,
        language=language,
        parent_symbol=parent_symbol,
        chunk_strategy=chunk_strategy,
        decorators=decorators or [],
        nested_symbols=nested_symbols or [],
        content_hash=content_hash,
    )
    chunks.append(chunk)
    stats.total_chunks += 1

    if chunk_strategy == ChunkStrategy.AST:
        stats.ast_chunks += 1
    elif chunk_strategy == ChunkStrategy.AST_SPLIT_FALLBACK:
        stats.ast_split_fallback_chunks += 1
    else:
        stats.line_based_chunks += 1


def _chunk_symbol(
    symbol: ParsedSymbol,
    file_path: str,
    language: str,
    chunks: list[CodeChunk],
    seen_hashes: set[str],
    stats: ChunkingStats,
    *,
    max_chunk_lines: int,
    overlap_lines: int,
    min_chunk_chars: int,
    override_content: str | None = None,
    override_end_line: int | None = None,
) -> None:
    """Emit one AST chunk or fall back to overlapping line windows if oversized."""
    content = override_content if override_content is not None else symbol.source_code
    end_line = override_end_line if override_end_line is not None else symbol.end_line
    lines = content.splitlines()

    if len(lines) <= max_chunk_lines:
        _register_chunk(
            chunks,
            seen_hashes,
            stats,
            file_path=file_path,
            symbol_name=symbol.symbol_name,
            symbol_type=symbol.symbol_type,
            start_line=symbol.start_line,
            end_line=end_line,
            content=content,
            language=language,
            parent_symbol=symbol.parent_symbol,
            chunk_strategy=ChunkStrategy.AST,
            decorators=symbol.decorators,
            nested_symbols=symbol.nested_symbols,
            min_chunk_chars=min_chunk_chars,
        )
        return

    windows = _split_lines_with_overlap(
        lines,
        base_start_line=symbol.start_line,
        max_chunk_lines=max_chunk_lines,
        overlap_lines=overlap_lines,
    )
    for part_idx, (win_start, win_end, win_text) in enumerate(windows, start=1):
        _register_chunk(
            chunks,
            seen_hashes,
            stats,
            file_path=file_path,
            symbol_name=f"{symbol.symbol_name} (part {part_idx})",
            symbol_type=symbol.symbol_type,
            start_line=win_start,
            end_line=win_end,
            content=win_text,
            language=language,
            parent_symbol=symbol.parent_symbol,
            chunk_strategy=ChunkStrategy.AST_SPLIT_FALLBACK,
            decorators=symbol.decorators if part_idx == 1 else [],
            nested_symbols=symbol.nested_symbols if part_idx == 1 else [],
            min_chunk_chars=min_chunk_chars,
        )


def _chunk_line_based(
    source_code: str,
    file_path: str,
    language: str,
    chunks: list[CodeChunk],
    seen_hashes: set[str],
    stats: ChunkingStats,
    *,
    max_chunk_lines: int,
    overlap_lines: int,
    min_chunk_chars: int,
) -> None:
    """Chunk an entire file using overlapping line windows."""
    lines = source_code.splitlines()
    windows = _split_lines_with_overlap(
        lines,
        base_start_line=1,
        max_chunk_lines=max_chunk_lines,
        overlap_lines=overlap_lines,
    )
    file_label = Path(file_path).name
    for win_start, win_end, win_text in windows:
        _register_chunk(
            chunks,
            seen_hashes,
            stats,
            file_path=file_path,
            symbol_name=f"{file_label}:L{win_start}-L{win_end}",
            symbol_type=SymbolType.TEXT_BLOCK,
            start_line=win_start,
            end_line=win_end,
            content=win_text,
            language=language,
            parent_symbol=None,
            chunk_strategy=ChunkStrategy.LINE_BASED,
            decorators=[],
            nested_symbols=[],
            min_chunk_chars=min_chunk_chars,
        )


def chunk_source_file(
    source_code: str,
    file_path: str,
    language: str,
    *,
    settings: Settings | None = None,
    seen_hashes: set[str] | None = None,
    stats: ChunkingStats | None = None,
) -> tuple[list[CodeChunk], ParsedFile, ChunkingStats]:
    """Parse and chunk a single source file into ``CodeChunk`` records."""
    cfg = settings or get_settings()
    active_seen = seen_hashes if seen_hashes is not None else set()
    active_stats = stats if stats is not None else ChunkingStats()

    if not source_code.strip():
        parsed = ParsedFile(
            file_path=file_path,
            language=language,
            parse_status="ok",
            total_lines=0,
            symbols=[],
        )
        return [], parsed, active_stats

    parsed = parse_source_file(source_code, file_path, language)
    active_stats.files_processed += 1
    chunks: list[CodeChunk] = []

    if parsed.parse_status == "syntax_error":
        active_stats.syntax_error_files.append(file_path)
        _chunk_line_based(
            source_code,
            file_path,
            language,
            chunks,
            active_seen,
            active_stats,
            max_chunk_lines=cfg.max_chunk_lines,
            overlap_lines=cfg.chunk_overlap_lines,
            min_chunk_chars=cfg.min_chunk_chars,
        )
        return chunks, parsed, active_stats

    if parsed.parse_status != "ok":
        _chunk_line_based(
            source_code,
            file_path,
            language,
            chunks,
            active_seen,
            active_stats,
            max_chunk_lines=cfg.max_chunk_lines,
            overlap_lines=cfg.chunk_overlap_lines,
            min_chunk_chars=cfg.min_chunk_chars,
        )
        return chunks, parsed, active_stats

    # Map each class to the start line of its first method so class headers are
    # emitted without duplicating every method body in the vector index.
    first_method_line_by_class: dict[str, int] = {}
    for sym in parsed.symbols:
        if sym.symbol_type in {SymbolType.METHOD, SymbolType.ASYNC_METHOD} and sym.parent_symbol:
            existing = first_method_line_by_class.get(sym.parent_symbol)
            if existing is None or sym.start_line < existing:
                first_method_line_by_class[sym.parent_symbol] = sym.start_line

    file_lines = source_code.splitlines()
    for sym in parsed.symbols:
        # Nested functions stay inside their enclosing function chunk to avoid
        # duplicating code in the retrieval index (their names stay in metadata).
        if sym.is_nested:
            continue

        if sym.symbol_type == SymbolType.CLASS and sym.has_methods:
            first_method_line = first_method_line_by_class.get(sym.symbol_name)
            if first_method_line and first_method_line > sym.start_line:
                header_end = first_method_line - 1
                header_content = "\n".join(file_lines[sym.start_line - 1 : header_end])
                _chunk_symbol(
                    sym,
                    file_path,
                    language,
                    chunks,
                    active_seen,
                    active_stats,
                    max_chunk_lines=cfg.max_chunk_lines,
                    overlap_lines=cfg.chunk_overlap_lines,
                    min_chunk_chars=cfg.min_chunk_chars,
                    override_content=header_content,
                    override_end_line=header_end,
                )
            continue

        _chunk_symbol(
            sym,
            file_path,
            language,
            chunks,
            active_seen,
            active_stats,
            max_chunk_lines=cfg.max_chunk_lines,
            overlap_lines=cfg.chunk_overlap_lines,
            min_chunk_chars=cfg.min_chunk_chars,
        )

    return chunks, parsed, active_stats


def chunk_repository(
    repo_path: Path,
    summary: RepositorySummary,
    settings: Settings | None = None,
) -> tuple[list[CodeChunk], list[ParsedFile], ChunkingStats]:
    """Chunk all supported files listed in a ``RepositorySummary``."""
    cfg = settings or get_settings()
    all_chunks: list[CodeChunk] = []
    parsed_files: list[ParsedFile] = []
    seen_hashes: set[str] = set()
    stats = ChunkingStats()

    for scanned in summary.supported_files:
        if not scanned.language:
            continue
        full_path = repo_path / scanned.file_path
        text = read_text_safely(full_path)
        if text is None:
            continue

        file_chunks, parsed, stats = chunk_source_file(
            text,
            scanned.file_path,
            scanned.language,
            settings=cfg,
            seen_hashes=seen_hashes,
            stats=stats,
        )
        all_chunks.extend(file_chunks)
        parsed_files.append(parsed)

    return all_chunks, parsed_files, stats
