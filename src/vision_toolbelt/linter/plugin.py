"""Main flake8 plugin entry point."""

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.registry import RegistryChecker
from vision_toolbelt.linter.checkers.inheritance import InheritanceChecker
from vision_toolbelt.linter.checkers.imports import ImportsChecker
from vision_toolbelt.linter.checkers.config import ConfigChecker
from vision_toolbelt.linter.checkers.typing import TypingChecker
from vision_toolbelt.linter.checkers.mlflow import MLflowChecker


class DSTChecker:
    """vision_toolbelt Flake8 checker - enforces project conventions.
    
    Error codes:
        DST001-009: Registry pattern
        DST010-019: Base class inheritance
        DST020-029: Import conventions
        DST030-039: Config/path usage
        DST040-049: Type hints
        DST050-059: MLflow usage
    """
    
    name = "vision-toolbelt"
    version = "0.1.0"
    
    def __init__(self, tree: ast.AST, filename: str) -> None:
        self.tree = tree
        self.filename = filename
        
        # Initialize all checkers
        self.checkers = [
            RegistryChecker(tree, filename),
            InheritanceChecker(tree, filename),
            ImportsChecker(tree, filename),
            ConfigChecker(tree, filename),
            TypingChecker(tree, filename),
            MLflowChecker(tree, filename),
        ]
    
    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        """Run all checkers and yield errors."""
        for checker in self.checkers:
            yield from checker.run()

