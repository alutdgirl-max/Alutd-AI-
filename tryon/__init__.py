"""
tryon/__init__.py
-----------------
Public API for the virtual try-on package.

External callers should import only from here:
  from tryon import run_virtual_tryon, fetch_tryon_history

Module map:
  config.py   — GCP project/model settings + access-token provider
  vertex.py   — Vertex AI virtual-try-on-001 prediction call
  storage.py  — Persist the result image (local static dir + optional S3)
  history.py  — chatbot_tryon_history insert / fetch
  service.py  — run_virtual_tryon (main entry point)
"""

from .history import fetch_tryon_history
from .service import TryOnResult, run_virtual_tryon

__all__ = ["run_virtual_tryon", "fetch_tryon_history", "TryOnResult"]
