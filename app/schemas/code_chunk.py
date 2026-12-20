"""Pydantic schemas for parsed source symbols and indexed code chunks."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SymbolType(str, Enum):
    """Kind of structural code unit represented by a symbol or chunk."""

    FUNCTION = "function"
    ASYNC_FUNCTION = "async_function"
    CLASS = "class"
    METHOD = "method"
    ASYNC_METHOD = "async_method"
    IMPORTS = "imports"
    MODULE = "module"
    TEXT_BLOCK = "text_block"


class ChunkStrategy(str, Enum):
    """Strategy used to produce a chunk."""

    AST = "ast"
    AST_SPLIT_FALLBACK = "ast_split_fallback"
    LINE_BASED = "line_based"


class ParsedSymbol(BaseModel):
    """Structural unit extracted from a Python file using the built-in ``ast`` module."""

    symbol_name: str
    symbol_type: SymbolType
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    source_code: str
    parent_symbol: str | None = None
    decorators: list[str] = Field(default_factory=list)
    nested_symbols: list[str] = Field(default_factory=list)
    is_nested: bool = False
    has_methods: bool = False


class ParsedFile(BaseModel):
    """Result of parsing a single repository source file."""

    file_path: str
    language: str
    parse_status: str  # "ok", "syntax_error", or "unsupported_language"
    error_message: str | None = None
    total_lines: int = 0
    symbols: list[ParsedSymbol] = Field(default_factory=list)


class CodeChunk(BaseModel):
    """Final chunk ready for embedding generation and FAISS indexing."""

    chunk_id: str
    file_path: str
    symbol_name: str
    symbol_type: SymbolType
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    content: str
    language: str
    parent_symbol: str | None = None
    chunk_strategy: ChunkStrategy
    decorators: list[str] = Field(default_factory=list)
    nested_symbols: list[str] = Field(default_factory=list)
    content_hash: str

    def to_embedding_text(self) -> str:
        """Format chunk metadata + source code into text suited for embedding."""
        header_parts = [f"File: {self.file_path}", f"Language: {self.language}"]
        if self.parent_symbol:
            header_parts.append(f"Parent: {self.parent_symbol}")
        header_parts.append(f"Symbol: {self.symbol_name} ({self.symbol_type.value})")
        header = " | ".join(header_parts)
        return f"{header}\n{self.content}"


class ChunkingStats(BaseModel):
    """Summary counts produced while chunking a repository."""

    files_processed: int = 0
    total_chunks: int = 0
    ast_chunks: int = 0
    ast_split_fallback_chunks: int = 0
    line_based_chunks: int = 0
    syntax_error_files: list[str] = Field(default_factory=list)
    duplicate_chunks_skipped: int = 0
    empty_or_tiny_chunks_skipped: int = 0
