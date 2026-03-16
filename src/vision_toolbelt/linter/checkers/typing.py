"""Type hints checker - DST040-049."""

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class TypingChecker(BaseChecker):
    """Check for type hints on public functions.
    
    Codes:
        DST040: Public function missing parameter type hints
        DST041: Public function missing return type hint
    """
    
    # Methods that don't need return type hints
    EXEMPT_METHODS = {
        "__init__",
        "__str__",
        "__repr__",
        "__enter__",
        "__exit__",
        "setUp",
        "tearDown",
    }
    
    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        # Skip test files
        if "/tests/" in self.filename or "conftest" in self.filename:
            return
        
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Skip private functions
                if node.name.startswith("_") and not node.name.startswith("__"):
                    continue
                
                yield from self._check_function(node)
    
    def _check_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> Generator[tuple[int, int, str, type], None, None]:
        """Check a function for type hints."""
        # Check parameter types
        missing_params = []
        for arg in node.args.args:
            # Skip 'self' and 'cls'
            if arg.arg in ("self", "cls"):
                continue
            if arg.annotation is None:
                missing_params.append(arg.arg)
        
        if missing_params:
            yield self._error(
                node,
                "DST040",
                f"Function '{node.name}' missing type hints for: {', '.join(missing_params)}",
            )
        
        # Check return type
        if node.name not in self.EXEMPT_METHODS:
            if node.returns is None:
                yield self._error(
                    node,
                    "DST041",
                    f"Function '{node.name}' missing return type hint",
                )

