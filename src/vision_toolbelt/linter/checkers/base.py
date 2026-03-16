"""Base checker class."""

import ast
from abc import ABC, abstractmethod
from typing import Generator


class BaseChecker(ABC):
    """Base class for all checkers."""
    
    def __init__(self, tree: ast.AST, filename: str) -> None:
        self.tree = tree
        self.filename = filename
    
    @abstractmethod
    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        """Run checks and yield errors.
        
        Yields:
            Tuple of (line, col, message, type)
        """
        pass
    
    def _error(
        self,
        node: ast.AST,
        code: str,
        message: str,
    ) -> tuple[int, int, str, type]:
        """Create an error tuple."""
        return (
            node.lineno,
            node.col_offset,
            f"{code} {message}",
            type(self),
        )

