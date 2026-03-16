"""MLflow usage checker - DST050-059."""

from __future__ import annotations

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class MLflowChecker(BaseChecker):
    """Check for proper MLflow usage.

    Codes:
        DST050: Avoid direct `clearml` imports (project uses MLflow).
        DST053: Prefer `MLflowModelCheckpoint` over plain `ModelCheckpoint`.
    """

    # Internal modules that may import MLflow wrappers directly.
    SKIP_FILES = {
        "/linter/",
        "/callbacks/checkpointing.py",
    }

    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        if any(pattern in self.filename for pattern in self.SKIP_FILES):
            return

        type_checking_imports = self._get_type_checking_import_lines()

        for node in ast.walk(self.tree):
            # Disallow direct clearml usage in project code
            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("clearml") and node.lineno not in type_checking_imports:
                    yield self._error(
                        node,
                        "DST050",
                        "ClearML is not used in this project. Use MLflow instead.",
                    )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("clearml") and node.lineno not in type_checking_imports:
                        yield self._error(
                            node,
                            "DST050",
                            "ClearML is not used in this project. Use MLflow instead.",
                        )

            # Encourage wrapper checkpoint callback
            if isinstance(node, ast.Call):
                func_name = self._get_call_name(node)
                if func_name == "ModelCheckpoint" and "/callbacks/" not in self.filename:
                    yield self._error(
                        node,
                        "DST053",
                        "Prefer MLflowModelCheckpoint from vision_toolbelt.callbacks for artifact logging.",
                    )

    def _get_call_name(self, node: ast.Call) -> str:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return ""

    def _get_type_checking_import_lines(self) -> set[int]:
        lines: set[int] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.If):
                if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                    for child in ast.walk(node):
                        if isinstance(child, (ast.Import, ast.ImportFrom)):
                            lines.add(child.lineno)
        return lines

