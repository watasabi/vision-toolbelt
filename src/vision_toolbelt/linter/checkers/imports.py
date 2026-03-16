"""Import conventions checker - DST020-029."""

import ast
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class ImportsChecker(BaseChecker):
    """Check import conventions.
    
    Codes:
        DST020: Prefer vision_toolbelt imports over direct framework imports
        DST021: Avoid wildcard imports
        DST022: Prefer vision_toolbelt wrappers where available
    """
    
    # Modules that should be imported from vision_toolbelt instead
    PREFER_VISION_TOOLBELT = {
        # Suggest using vision_toolbelt wrappers
        "pytorch_lightning.callbacks.ModelCheckpoint": "vision_toolbelt.callbacks.MLflowModelCheckpoint",
    }
    
    # Files that are allowed to import from frameworks directly (internal wrappers)
    SKIP_FILES = {
        "/linter/",
        "/callbacks/",  # MLflowModelCheckpoint wraps ModelCheckpoint
    }

    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        # Skip linter and internal wrapper files
        if any(pattern in self.filename for pattern in self.SKIP_FILES):
            return
        
        for node in ast.walk(self.tree):
            # Check wildcard imports
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        yield self._error(
                            node,
                            "DST021",
                            f"Avoid wildcard import from '{node.module}'",
                        )
                
                # Check for imports that should use vision_toolbelt wrappers
                if node.module:
                    full_import = f"{node.module}"
                    for alias in node.names:
                        full_name = f"{full_import}.{alias.name}"
                        if full_name in self.PREFER_VISION_TOOLBELT:
                            yield self._error(
                                node,
                                "DST020",
                                f"Prefer '{self.PREFER_VISION_TOOLBELT[full_name]}' "
                                f"over '{full_name}'",
                            )
            
            # Check direct imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in self.PREFER_VISION_TOOLBELT:
                        yield self._error(
                            node,
                            "DST020",
                            f"Prefer vision_toolbelt import over direct '{alias.name}' import",
                        )

