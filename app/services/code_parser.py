"""Python AST parser for extracting structural code symbols with accurate line ranges.

Note:
    Only Python (``.py``) currently has AST-aware parsing via the built-in
    ``ast`` module. Other supported languages are returned with
    ``parse_status="unsupported_language"`` so the chunker can apply a
    documented line-based fallback with overlap. Source code is never executed
    or imported.
"""

from __future__ import annotations

import ast

from app.schemas.code_chunk import ParsedFile, ParsedSymbol, SymbolType


def _node_start_line(node: ast.stmt) -> int:
    """Return the first 1-indexed line of a statement, including any decorators."""
    decorators = getattr(node, "decorator_list", None)
    if decorators:
        return min(node.lineno, *(dec.lineno for dec in decorators))
    return node.lineno


def _node_end_line(node: ast.stmt) -> int:
    """Return the last 1-indexed line of a statement (inclusive)."""
    return getattr(node, "end_lineno", None) or node.lineno


def _extract_source_slice(lines: list[str], start_line: int, end_line: int) -> str:
    """Slice 1-indexed inclusive line range from pre-split source lines."""
    if not lines:
        return ""
    clamped_start = max(1, start_line)
    clamped_end = min(len(lines), end_line)
    if clamped_start > clamped_end:
        return ""
    return "\n".join(lines[clamped_start - 1 : clamped_end])


def _format_decorators(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> list[str]:
    """Return readable decorator strings (e.g., ``@app.get('/health')``)."""
    formatted: list[str] = []
    for decorator in node.decorator_list:
        try:
            formatted.append(f"@{ast.unparse(decorator)}")
        except Exception:
            formatted.append("@<decorator>")
    return formatted


def _find_direct_nested_functions(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Find functions nested directly inside ``node`` (in source order)."""
    nested: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for child in node.body:
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested.append(child)
        elif isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
            # Walk simple compound statements without descending into deeper defs.
            for sub in ast.walk(child):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    nested.append(sub)
    # Deduplicate by (lineno, name) while keeping source order.
    seen: set[tuple[int, str]] = set()
    unique: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for item in sorted(nested, key=_node_start_line):
        key = (item.lineno, item.name)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _build_function_symbol(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    lines: list[str],
    parent_symbol: str | None,
    is_method: bool,
    is_nested: bool,
) -> ParsedSymbol:
    """Create a ``ParsedSymbol`` for a function, async function, or method."""
    if is_method:
        symbol_type = (
            SymbolType.ASYNC_METHOD
            if isinstance(node, ast.AsyncFunctionDef)
            else SymbolType.METHOD
        )
    else:
        symbol_type = (
            SymbolType.ASYNC_FUNCTION
            if isinstance(node, ast.AsyncFunctionDef)
            else SymbolType.FUNCTION
        )

    start_line = _node_start_line(node)
    end_line = _node_end_line(node)
    nested_nodes = _find_direct_nested_functions(node)

    return ParsedSymbol(
        symbol_name=node.name,
        symbol_type=symbol_type,
        start_line=start_line,
        end_line=end_line,
        source_code=_extract_source_slice(lines, start_line, end_line),
        parent_symbol=parent_symbol,
        decorators=_format_decorators(node),
        nested_symbols=[child.name for child in nested_nodes],
        is_nested=is_nested,
    )


def _flush_grouped_statements(
    group: list[ast.stmt],
    lines: list[str],
    symbol_type: SymbolType,
    name: str,
    symbols: list[ParsedSymbol],
) -> None:
    """Emit a contiguous group of import or module-level statements as one symbol."""
    if not group:
        return
    start_line = _node_start_line(group[0])
    end_line = _node_end_line(group[-1])
    source = _extract_source_slice(lines, start_line, end_line)
    if not source.strip():
        return
    symbols.append(
        ParsedSymbol(
            symbol_name=name,
            symbol_type=symbol_type,
            start_line=start_line,
            end_line=end_line,
            source_code=source,
            parent_symbol=None,
        )
    )


def parse_python_source(source_code: str, file_path: str) -> ParsedFile:
    """Parse Python source code with ``ast.parse`` and extract structural symbols.

    Syntax errors are caught and reported via ``parse_status="syntax_error"`` so
    callers can safely fall back to line-based chunking.
    """
    lines = source_code.splitlines()
    if not source_code.strip():
        return ParsedFile(
            file_path=file_path,
            language="python",
            parse_status="ok",
            total_lines=len(lines),
            symbols=[],
        )

    try:
        tree = ast.parse(source_code, filename=file_path)
    except SyntaxError as exc:
        return ParsedFile(
            file_path=file_path,
            language="python",
            parse_status="syntax_error",
            error_message=f"Line {exc.lineno}: {exc.msg}",
            total_lines=len(lines),
            symbols=[],
        )

    symbols: list[ParsedSymbol] = []
    import_group: list[ast.stmt] = []
    module_group: list[ast.stmt] = []
    import_block_index = 1
    module_block_index = 1

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if module_group:
                _flush_grouped_statements(
                    module_group,
                    lines,
                    SymbolType.MODULE,
                    f"module_block_{module_block_index}",
                    symbols,
                )
                module_block_index += 1
                module_group = []
            import_group.append(stmt)
            continue

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if import_group:
                _flush_grouped_statements(
                    import_group,
                    lines,
                    SymbolType.IMPORTS,
                    "imports" if import_block_index == 1 else f"imports_{import_block_index}",
                    symbols,
                )
                import_block_index += 1
                import_group = []
            if module_group:
                _flush_grouped_statements(
                    module_group,
                    lines,
                    SymbolType.MODULE,
                    f"module_block_{module_block_index}",
                    symbols,
                )
                module_block_index += 1
                module_group = []

            func_symbol = _build_function_symbol(
                stmt,
                lines,
                parent_symbol=None,
                is_method=False,
                is_nested=False,
            )
            symbols.append(func_symbol)

            # Record nested functions explicitly for AST inspection & explorer views.
            for nested_node in _find_direct_nested_functions(stmt):
                symbols.append(
                    _build_function_symbol(
                        nested_node,
                        lines,
                        parent_symbol=stmt.name,
                        is_method=False,
                        is_nested=True,
                    )
                )
            continue

        if isinstance(stmt, ast.ClassDef):
            if import_group:
                _flush_grouped_statements(
                    import_group,
                    lines,
                    SymbolType.IMPORTS,
                    "imports" if import_block_index == 1 else f"imports_{import_block_index}",
                    symbols,
                )
                import_block_index += 1
                import_group = []
            if module_group:
                _flush_grouped_statements(
                    module_group,
                    lines,
                    SymbolType.MODULE,
                    f"module_block_{module_block_index}",
                    symbols,
                )
                module_block_index += 1
                module_group = []

            class_start = _node_start_line(stmt)
            class_end = _node_end_line(stmt)
            method_nodes = [
                child
                for child in stmt.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            symbols.append(
                ParsedSymbol(
                    symbol_name=stmt.name,
                    symbol_type=SymbolType.CLASS,
                    start_line=class_start,
                    end_line=class_end,
                    source_code=_extract_source_slice(lines, class_start, class_end),
                    parent_symbol=None,
                    decorators=_format_decorators(stmt),
                    nested_symbols=[m.name for m in method_nodes],
                    has_methods=bool(method_nodes),
                )
            )

            for method in method_nodes:
                method_symbol = _build_function_symbol(
                    method,
                    lines,
                    parent_symbol=stmt.name,
                    is_method=True,
                    is_nested=False,
                )
                symbols.append(method_symbol)

                for nested_node in _find_direct_nested_functions(method):
                    symbols.append(
                        _build_function_symbol(
                            nested_node,
                            lines,
                            parent_symbol=f"{stmt.name}.{method.name}",
                            is_method=False,
                            is_nested=True,
                        )
                    )
            continue

        # Any other top-level statement (constants, app setup, __main__ guard, etc.)
        if import_group:
            _flush_grouped_statements(
                import_group,
                lines,
                SymbolType.IMPORTS,
                "imports" if import_block_index == 1 else f"imports_{import_block_index}",
                symbols,
            )
            import_block_index += 1
            import_group = []
        module_group.append(stmt)

    if import_group:
        _flush_grouped_statements(
            import_group,
            lines,
            SymbolType.IMPORTS,
            "imports" if import_block_index == 1 else f"imports_{import_block_index}",
            symbols,
        )
    if module_group:
        _flush_grouped_statements(
            module_group,
            lines,
            SymbolType.MODULE,
            f"module_block_{module_block_index}",
            symbols,
        )

    return ParsedFile(
        file_path=file_path,
        language="python",
        parse_status="ok",
        total_lines=len(lines),
        symbols=symbols,
    )


def parse_source_file(source_code: str, file_path: str, language: str) -> ParsedFile:
    """Dispatch parsing based on programming language.

    Currently only Python uses AST parsing; other languages are marked
    ``unsupported_language`` so the chunker uses line-based fallback chunking.
    """
    if language == "python":
        return parse_python_source(source_code, file_path)

    return ParsedFile(
        file_path=file_path,
        language=language,
        parse_status="unsupported_language",
        total_lines=len(source_code.splitlines()) if source_code else 0,
        symbols=[],
    )
