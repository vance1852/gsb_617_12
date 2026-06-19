"""Mercury numerical computing service package.

Pure-Python numerical core (only stdlib `math`) plus a thin Flask API layer.
"""

__all__ = ["create_app"]

from .app import create_app
