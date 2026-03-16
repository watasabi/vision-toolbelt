"""Base class inheritance checker - DST010-019."""

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class InheritanceChecker(BaseChecker):
    """Check that classes extend the appropriate base classes.
    
    Codes:
        DST010: LightningModule should extend BaseLitModule
        DST011: DataModule should extend BaseDataModule
        DST012: Model should extend BaseModel
    """
    
    # Map of parent classes to required base classes
    REQUIRED_BASES = {
        "LightningModule": ("BaseLitModule", "DST010"),
        "pl.LightningModule": ("BaseLitModule", "DST010"),
        "LightningDataModule": ("BaseDataModule", "DST011"),
        "pl.LightningDataModule": ("BaseDataModule", "DST011"),
    }
    
    # Allowed exceptions (base classes themselves)
    EXCEPTIONS = {"BaseLitModule", "BaseDataModule", "BaseModel"}
    
    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        # Skip base module files
        if "/base.py" in self.filename:
            return
        
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef):
                # Skip exception classes
                if node.name in self.EXCEPTIONS:
                    continue
                
                yield from self._check_class(node)
    
    def _check_class(self, node: ast.ClassDef) -> Generator[tuple[int, int, str, type], None, None]:
        """Check a class definition for proper inheritance."""
        base_names = self._get_base_names(node)
        
        for parent, (required, code) in self.REQUIRED_BASES.items():
            if parent in base_names and required not in base_names:
                yield self._error(
                    node,
                    code,
                    f"Class '{node.name}' extends {parent} but should extend "
                    f"{required} instead for consistency",
                )
        
        # Check for Model classes that don't extend BaseModel
        if "/modules/" in self.filename:
            # Module files should extend BaseLitModule
            pass
        elif "/architectures/" in self.filename and node.name.endswith("Model"):
            if "BaseModel" not in base_names and node.name != "BaseModel":
                yield self._error(
                    node,
                    "DST012",
                    f"Model class '{node.name}' should extend BaseModel",
                )
    
    def _get_base_names(self, node: ast.ClassDef) -> set[str]:
        """Get set of base class names."""
        names = set()
        for base in node.bases:
            if isinstance(base, ast.Name):
                names.add(base.id)
            elif isinstance(base, ast.Attribute):
                # Handle pl.LightningModule style
                if isinstance(base.value, ast.Name):
                    names.add(f"{base.value.id}.{base.attr}")
                names.add(base.attr)
        return names

