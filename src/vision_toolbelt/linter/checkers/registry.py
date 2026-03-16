"""Registry pattern checker - DST001-009."""

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class RegistryChecker(BaseChecker):
    """Check that components are registered in the appropriate registry.
    
    Codes:
        DST001: Backbone function not registered with @BACKBONES.register
        DST002: Loss class not registered with @LOSSES.register
        DST003: Miner not using MINERS registry
    """

    # Helper functions that should NOT be registered (they delegate to registry)
    BACKBONE_HELPER_FUNCTIONS = {
        "build_resnet",
        "build_efficientnet",
        "build_timm_backbone",
    }

    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        # Only check files in specific directories
        if "/backbones/" not in self.filename and "/losses/" not in self.filename:
            return
        
        for node in ast.walk(self.tree):
            # Check backbone functions
            if "/backbones/" in self.filename:
                if isinstance(node, ast.FunctionDef):
                    if node.name.startswith("build_"):
                        # Skip known helper functions that delegate to registry
                        if node.name in self.BACKBONE_HELPER_FUNCTIONS:
                            continue
                        if not self._has_register_decorator(node, "BACKBONES"):
                            yield self._error(
                                node,
                                "DST001",
                                f"Backbone function '{node.name}' should be registered "
                                f"with @BACKBONES.register()",
                            )
            
            # Check loss classes
            if "/losses/" in self.filename:
                if isinstance(node, ast.ClassDef):
                    if node.name.endswith("Loss"):
                        if not self._has_register_decorator(node, "LOSSES"):
                            yield self._error(
                                node,
                                "DST002",
                                f"Loss class '{node.name}' should be registered "
                                f"with @LOSSES.register()",
                            )
    
    def _has_register_decorator(self, node: ast.FunctionDef | ast.ClassDef, registry: str) -> bool:
        """Check if node has a registry decorator."""
        for decorator in node.decorator_list:
            # Check for @REGISTRY.register("name")
            if isinstance(decorator, ast.Call):
                if isinstance(decorator.func, ast.Attribute):
                    if decorator.func.attr == "register":
                        if isinstance(decorator.func.value, ast.Name):
                            if decorator.func.value.id == registry:
                                return True
        return False

