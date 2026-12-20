"""Tests for Python AST symbol extraction and line number accuracy."""

from __future__ import annotations

from app.schemas.code_chunk import SymbolType
from app.services.code_parser import parse_python_source, parse_source_file


def test_parse_functions_async_decorators_and_line_numbers() -> None:
    source = """import os
from pathlib import Path

DEBUG = True

def add(a: int, b: int) -> int:
    return a + b

@staticmethod
def greet(name: str) -> str:
    return f"hello {name}"

@my_decorator("tag")
async def fetch_data(url: str) -> str:
    return url
"""
    parsed = parse_python_source(source, "sample.py")
    assert parsed.parse_status == "ok"

    by_name = {s.symbol_name: s for s in parsed.symbols}
    assert by_name["imports"].symbol_type == SymbolType.IMPORTS
    assert (by_name["imports"].start_line, by_name["imports"].end_line) == (1, 2)

    assert by_name["module_block_1"].symbol_type == SymbolType.MODULE
    assert by_name["module_block_1"].start_line == 4

    assert by_name["add"].symbol_type == SymbolType.FUNCTION
    assert (by_name["add"].start_line, by_name["add"].end_line) == (6, 7)

    # Decorator line must be included as start_line.
    assert by_name["greet"].decorators == ["@staticmethod"]
    assert (by_name["greet"].start_line, by_name["greet"].end_line) == (9, 11)
    assert by_name["greet"].source_code.startswith("@staticmethod")

    assert by_name["fetch_data"].symbol_type == SymbolType.ASYNC_FUNCTION
    assert by_name["fetch_data"].decorators == ["@my_decorator('tag')"]
    assert (by_name["fetch_data"].start_line, by_name["fetch_data"].end_line) == (13, 15)


def test_parse_class_methods_and_nested_functions() -> None:
    source = """class UserService:
    \"\"\"Manages user operations.\"\"\"

    def create_user(self, name: str) -> dict:
        def normalize(value: str) -> str:
            return value.strip().lower()
        return {"name": normalize(name)}

    async def delete_user(self, user_id: int) -> bool:
        return True
"""
    parsed = parse_python_source(source, "services/user_service.py")
    assert parsed.parse_status == "ok"

    by_name = {s.symbol_name: s for s in parsed.symbols}
    assert by_name["UserService"].symbol_type == SymbolType.CLASS
    assert by_name["UserService"].has_methods is True
    assert by_name["UserService"].nested_symbols == ["create_user", "delete_user"]

    create_sym = by_name["create_user"]
    assert create_sym.symbol_type == SymbolType.METHOD
    assert create_sym.parent_symbol == "UserService"
    assert create_sym.nested_symbols == ["normalize"]

    delete_sym = by_name["delete_user"]
    assert delete_sym.symbol_type == SymbolType.ASYNC_METHOD
    assert delete_sym.parent_symbol == "UserService"

    nested_sym = by_name["normalize"]
    assert nested_sym.is_nested is True
    assert nested_sym.parent_symbol == "UserService.create_user"


def test_parse_syntax_error_is_handled_gracefully() -> None:
    bad_source = "def broken(:\n    return 1\n"
    parsed = parse_python_source(bad_source, "broken.py")

    assert parsed.parse_status == "syntax_error"
    assert parsed.error_message is not None
    assert parsed.symbols == []


def test_parse_empty_python_file() -> None:
    parsed = parse_python_source("   \n\n", "empty.py")
    assert parsed.parse_status == "ok"
    assert parsed.symbols == []


def test_parse_non_python_returns_unsupported_language() -> None:
    parsed = parse_source_file("export const x = 1;\n", "index.ts", "typescript")
    assert parsed.parse_status == "unsupported_language"
    assert parsed.symbols == []
