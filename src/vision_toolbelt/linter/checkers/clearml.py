"""Deprecated ClearML checker.

This project uses MLflow for experiment tracking. The old `ClearMLChecker` is kept as
an import-compatibility shim but no longer performs ClearML-specific checks.
"""

from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class ClearMLChecker(BaseChecker):
    """Deprecated checker (no-op).

    This class exists only to avoid breaking external imports. Use `MLflowChecker`
    instead.
    """

    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        return

