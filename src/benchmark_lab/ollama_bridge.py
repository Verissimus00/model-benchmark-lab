"""Documented, reproducible bridge to the sibling ollama-local-ai client.

Instead of duplicating OllamaClient, GenerationMetrics, GenerationResult, and
OllamaError, this module loads them from:
  1. OLLAMA_CLIENT_PATH environment variable (if set), or
  2. <workspace_root>/ollama-local-ai/ollama_client.py

If the target file is missing, it raises FileNotFoundError with remediation steps.
"""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

_DEFAULT_CLIENT_PATH = (
    Path(__file__).resolve().parents[3] / "ollama-local-ai" / "ollama_client.py"
)


def _resolve_client_path() -> Path:
    env_path = os.environ.get("OLLAMA_CLIENT_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return _DEFAULT_CLIENT_PATH


def _load_ollama_module():
    client_path = _resolve_client_path()
    if not client_path.is_file():
        raise FileNotFoundError(
            f"Required sibling client not found at '{client_path}'. "
            "Ensure 'ollama-local-ai/ollama_client.py' exists alongside this repository "
            "or set OLLAMA_CLIENT_PATH to its location."
        )
    module_name = "_project11_ollama_client"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, client_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from '{client_path}'.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_ollama = _load_ollama_module()

OllamaClient = _ollama.OllamaClient
GenerationMetrics = _ollama.GenerationMetrics
GenerationResult = _ollama.GenerationResult
OllamaError = _ollama.OllamaError


def client_source_sha256() -> str:
    """Return the SHA-256 hex digest of the loaded ollama_client.py source."""
    return hashlib.sha256(_resolve_client_path().read_bytes()).hexdigest()


__all__ = [
    "OllamaClient",
    "GenerationMetrics",
    "GenerationResult",
    "OllamaError",
    "client_source_sha256",
]
