"""Config and path checker - DST030-039."""

import ast
import re
from typing import Generator

from vision_toolbelt.linter.checkers.base import BaseChecker


class ConfigChecker(BaseChecker):
    """Check for hardcoded paths and config issues.
    
    Codes:
        DST030: Hardcoded absolute path detected, use Hydra ${paths.*}
        DST031: Hardcoded GCS URI detected, use config
        DST032: Hardcoded S3 URI detected, use config
    """
    
    # Patterns for hardcoded paths
    ABSOLUTE_PATH_PATTERN = re.compile(r'^/(?:home|Users|data|mnt|opt|var|tmp)/')
    GCS_URI_PATTERN = re.compile(r'^gs://[a-z0-9]')
    S3_URI_PATTERN = re.compile(r'^s3://[a-z0-9]')
    
    def run(self) -> Generator[tuple[int, int, str, type], None, None]:
        # Skip config files and templates
        if "/configs/" in self.filename or ".template" in self.filename:
            return
        
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                
                # Check for absolute paths
                if self.ABSOLUTE_PATH_PATTERN.match(value):
                    yield self._error(
                        node,
                        "DST030",
                        f"Hardcoded path '{value[:50]}...' detected. "
                        f"Use Hydra config with ${{paths.*}} interpolation",
                    )
                
                # Check for GCS URIs
                if self.GCS_URI_PATTERN.match(value):
                    yield self._error(
                        node,
                        "DST031",
                        f"Hardcoded GCS URI '{value[:50]}...' detected. "
                        "Use config (e.g., Hydra paths / tracking artifact store config)",
                    )
                
                # Check for S3 URIs
                if self.S3_URI_PATTERN.match(value):
                    yield self._error(
                        node,
                        "DST032",
                        f"Hardcoded S3 URI '{value[:50]}...' detected. "
                        f"Use config",
                    )

