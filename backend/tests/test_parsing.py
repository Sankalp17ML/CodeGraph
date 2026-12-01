"""Tests for parsing module."""
from pathlib import Path

from app.parsing import (
    ParseResult,
    PythonParser,
    parse_python_repository,
)


class TestPythonParser:
    """Test Python AST parser."""

    def test_parse_simple_function(self) -> None:
        parser = PythonParser()
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "utils" / "helpers.py"
        module = parser.parse_file(file_path, repo)

        assert module is not None
        assert module.module_name == "utils.helpers"
        assert len(module.symbols) == 2  # retry, validate_email

        # Check retry function
        retry_sym = next(s for s in module.symbols if s.name == "retry")
        assert retry_sym.symbol_type == "function"
        assert retry_sym.line_start > 0
        assert retry_sym.line_end > retry_sym.line_start
        assert retry_sym.docstring is not None
        assert "exponential backoff" in retry_sym.docstring
        assert len(retry_sym.parameters) == 4  # func, max_attempts, delay, backoff
        assert retry_sym.parameters[0].name == "func"
        assert retry_sym.return_type is not None

    def test_parse_class_with_methods(self) -> None:
        parser = PythonParser()
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "auth" / "models.py"
        module = parser.parse_file(file_path, repo)

        assert module is not None

        # Check User class
        user_class = next(s for s in module.symbols if s.name == "User")
        assert user_class.symbol_type == "class"
        assert user_class.docstring is not None
        assert "User account" in user_class.docstring

        # Check Token class
        token_class = next(s for s in module.symbols if s.name == "Token")
        assert token_class.symbol_type == "class"

    def test_parse_imports(self) -> None:
        parser = PythonParser()
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "auth" / "handlers.py"
        module = parser.parse_file(file_path, repo)

        assert module is not None
        assert len(module.imports) >= 3  # hashlib, secrets, datetime, typing, .models

        # Check relative import - parser resolves .models to 'models'
        # Note: each imported name becomes a separate ImportInfo
        models_imports = [
            imp for imp in module.imports
            if imp.is_from_import and imp.module == "models"
        ]
        assert len(models_imports) == 3
        imported_names = {name for imp in models_imports for name in imp.names}
        assert imported_names == {"User", "Token", "Settings"}

    def test_parse_async_function(self) -> None:
        """Test async function detection."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            test_file = tmp_path / "async_test.py"
            test_file.write_text("""
async def fetch_data(url: str) -> dict:
    \"\"\"Fetch data from URL.\"\"\"
    return {}

async def process(items: list[str]) -> None:
    for item in items:
        pass
""")
            repo_root = tmp_path
            module = PythonParser().parse_file(test_file, repo_root)

            assert module is not None
            async_funcs = [s for s in module.symbols if s.symbol_type.startswith("async_")]
            assert len(async_funcs) == 2
            assert async_funcs[0].name == "fetch_data"
            assert async_funcs[0].symbol_type == "async_function"
            assert async_funcs[1].name == "process"

    def test_parse_functions_in_handlers(self) -> None:
        """Test functions in handlers.py (module-level, not class methods)."""
        parser = PythonParser()
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "auth" / "handlers.py"
        module = parser.parse_file(file_path, repo)

        assert module is not None

        # All functions at module level
        functions = [s for s in module.symbols if s.symbol_type == "function"]
        function_names = [f.name for f in functions]
        assert "hash_password" in function_names
        assert "create_user" in function_names
        assert "authenticate" in function_names
        assert "create_token" in function_names
        assert "login" in function_names
        assert "logout" in function_names
        assert "get_user_by_id" in function_names

    def test_parameters_with_annotations(self) -> None:
        """Test parameter extraction with type annotations."""
        parser = PythonParser()
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        file_path = repo / "utils" / "helpers.py"
        module = parser.parse_file(file_path, repo)

        assert module is not None
        validate_email = next(s for s in module.symbols if s.name == "validate_email")

        # Check parameters
        assert len(validate_email.parameters) == 1
        param = validate_email.parameters[0]
        assert param.name == "email"
        assert param.type_annotation == "str"
        assert validate_email.return_type == "bool"


class TestParseRepository:
    """Test full repository parsing."""

    def test_parse_fixture_repo(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        result = parse_python_repository(repo)

        assert isinstance(result, ParseResult)
        assert result.total_files > 0
        assert result.total_symbols > 0
        assert len(result.modules) == result.total_files
        assert len(result.errors) == 0  # No syntax errors in fixture

        # Check all expected modules
        module_names = [m.module_name for m in result.modules]
        assert "auth.models" in module_names
        assert "auth.handlers" in module_names
        assert "utils.helpers" in module_names
        assert "utils.config" in module_names
        assert "tests.test_auth" in module_names

    def test_parse_result_aggregation(self) -> None:
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        result = parse_python_repository(repo)

        # Total symbols should equal sum of all module symbols
        total = sum(len(m.symbols) for m in result.modules)
        assert result.total_symbols == total

    def test_source_snippets_included(self) -> None:
        """Test that source snippets are captured."""
        repo = Path(__file__).parent.parent / "data" / "fixtures" / "sample_repo"
        result = parse_python_repository(repo)

        for module in result.modules:
            for symbol in module.symbols:
                if symbol.symbol_type in ("function", "method", "class"):
                    assert symbol.source_snippet is not None
                    assert len(symbol.source_snippet) > 0
                    assert symbol.name in symbol.source_snippet
