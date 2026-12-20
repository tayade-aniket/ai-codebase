"""Tests for AST-aware chunking, fallback splitting, deduplication, and line offsets."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.schemas.code_chunk import ChunkStrategy, SymbolType
from app.services.code_chunker import chunk_repository, chunk_source_file
from app.services.file_scanner import scan_repository


def _make_settings(**overrides) -> Settings:
    return Settings(**overrides)


def test_ast_chunking_keeps_methods_with_parent_and_avoids_duplicating_bodies() -> None:
    source = """class PaymentService:
    \"\"\"Handles checkout payments.\"\"\"

    currency: str = "USD"

    def charge(self, amount: int) -> dict:
        if amount <= 0:
            raise ValueError("amount must be positive")
        return {"amount": amount, "currency": self.currency}

    async def refund(self, payment_id: str) -> bool:
        return bool(payment_id)
"""
    chunks, parsed, stats = chunk_source_file(
        source,
        "app/payment.py",
        "python",
        settings=_make_settings(min_chunk_chars=10),
    )
    assert parsed.parse_status == "ok"
    assert stats.ast_chunks == 3
    assert stats.line_based_chunks == 0

    by_name = {c.symbol_name: c for c in chunks}
    assert set(by_name.keys()) == {"PaymentService", "charge", "refund"}

    # Class header chunk should NOT duplicate method bodies.
    assert "def charge" not in by_name["PaymentService"].content
    assert by_name["charge"].parent_symbol == "PaymentService"
    assert by_name["charge"].symbol_type == SymbolType.METHOD
    assert by_name["refund"].parent_symbol == "PaymentService"
    assert by_name["refund"].symbol_type == SymbolType.ASYNC_METHOD

    embedding_text = by_name["charge"].to_embedding_text()
    assert "File: app/payment.py" in embedding_text
    assert "Parent: PaymentService" in embedding_text
    assert "Symbol: charge (method)" in embedding_text


def test_large_function_uses_overlapping_ast_split_fallback() -> None:
    body_lines = [f"    total += {i}  # step {i}" for i in range(45)]
    source = "def compute_big_total() -> int:\n    total = 0\n" + "\n".join(body_lines) + "\n    return total\n"

    chunks, _, stats = chunk_source_file(
        source,
        "big.py",
        "python",
        settings=_make_settings(max_chunk_lines=20, chunk_overlap_lines=5, min_chunk_chars=10),
    )
    assert len(chunks) >= 3
    assert stats.ast_split_fallback_chunks == len(chunks)
    assert all(c.chunk_strategy == ChunkStrategy.AST_SPLIT_FALLBACK for c in chunks)
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 20
    # Overlap means part 2 starts 5 lines before part 1 ended (20 - 5 + 1 = 16).
    assert chunks[1].start_line == 16
    assert chunks[-1].end_line == len(source.splitlines())


def test_syntax_error_python_falls_back_to_line_based_chunking() -> None:
    source = "def broken(:\n    x = 1\n    y = 2\n    return x + y\n"
    chunks, parsed, stats = chunk_source_file(
        source,
        "broken.py",
        "python",
        settings=_make_settings(min_chunk_chars=10),
    )
    assert parsed.parse_status == "syntax_error"
    assert stats.syntax_error_files == ["broken.py"]
    assert len(chunks) == 1
    assert chunks[0].chunk_strategy == ChunkStrategy.LINE_BASED
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 4


def test_non_python_file_uses_line_based_chunking() -> None:
    source = "\n".join(f"export const value_{i} = {i};" for i in range(30))
    chunks, parsed, stats = chunk_source_file(
        source,
        "web/constants.ts",
        "typescript",
        settings=_make_settings(max_chunk_lines=20, chunk_overlap_lines=5, min_chunk_chars=10),
    )
    assert parsed.parse_status == "unsupported_language"
    assert len(chunks) == 2
    assert all(c.chunk_strategy == ChunkStrategy.LINE_BASED for c in chunks)
    assert stats.line_based_chunks == 2
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 20)
    assert (chunks[1].start_line, chunks[1].end_line) == (16, 30)


def test_duplicate_and_nested_chunks_are_not_duplicated() -> None:
    source = """def outer(x: int) -> int:
    def inner(y: int) -> int:
        return y * 2
    return inner(x) + 1
"""
    seen: set[str] = set()
    first, _, stats = chunk_source_file(
        source,
        "a.py",
        "python",
        settings=_make_settings(min_chunk_chars=10),
        seen_hashes=seen,
    )
    # Only outer is indexed (nested inner stays inside outer's chunk).
    assert len(first) == 1
    assert first[0].symbol_name == "outer"
    assert first[0].nested_symbols == ["inner"]

    # Chunking identical code from another file is skipped as duplicate.
    second, _, stats = chunk_source_file(
        source,
        "b.py",
        "python",
        settings=_make_settings(min_chunk_chars=10),
        seen_hashes=seen,
        stats=stats,
    )
    assert second == []
    assert stats.duplicate_chunks_skipped == 1


def test_chunk_empty_and_tiny_content_skipped() -> None:
    chunks, _, stats = chunk_source_file(
        "x = 1\n",
        "tiny.py",
        "python",
        settings=_make_settings(min_chunk_chars=20),
    )
    assert chunks == []
    assert stats.empty_or_tiny_chunks_skipped == 1


def test_chunk_repository_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "mini_repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def start_app():\n    return 'running successfully'\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Mini Repo\nThis repository demonstrates AST and line-based chunking.\n",
        encoding="utf-8",
    )

    settings = _make_settings(
        storage_dir=tmp_path / "storage",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        min_chunk_chars=10,
    )
    summary = scan_repository(repo, settings=settings)
    chunks, parsed_files, stats = chunk_repository(repo, summary, settings=settings)

    assert len(parsed_files) == 2
    assert stats.files_processed == 2
    assert stats.ast_chunks >= 1
    assert stats.line_based_chunks >= 1
    assert len(chunks) == stats.total_chunks
