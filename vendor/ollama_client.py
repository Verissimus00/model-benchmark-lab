"""Small, synchronous client for the local Ollama generation API."""

import http.client
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional


class OllamaError(Exception):
    """Client failure with a stable code and an optional HTTP status."""

    def __init__(self, code, message, *, status=None):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class GenerationMetrics:
    """Optional Ollama counts and durations. Durations are in nanoseconds."""

    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_cached_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None

    @property
    def tokens_per_second(self) -> Optional[float]:
        if self.eval_count is None or not self.eval_duration:
            return None
        return self.eval_count / (self.eval_duration / 1_000_000_000)


@dataclass(frozen=True)
class GenerationResult:
    model: str
    text: str
    metrics: GenerationMetrics
    done_reason: Optional[str] = None
    thinking: Optional[str] = None


class OllamaClient:
    """Generate text through the Ollama server on localhost port 11434."""

    def __init__(self, model: str = "llama3.2:3b", *, timeout: float = 120.0):
        if not isinstance(model, str) or not model.strip():
            raise OllamaError("invalid_request", "Model must be a non-empty string.")
        if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
            raise OllamaError("invalid_request", "Timeout must be positive and finite.")
        self._model = model
        self._timeout = timeout

    def generate(
        self, prompt: str, *, options: Optional[Mapping] = None,
        think: Optional[bool] = None, system: Optional[str] = None,
    ) -> GenerationResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise OllamaError("invalid_request", "Prompt must be a non-empty string.")
        request = {"model": self._model, "prompt": prompt, "stream": False}
        if system is not None:
            if not isinstance(system, str):
                raise OllamaError("invalid_request", "System instructions must be a string.")
            request["system"] = system
        if options is not None:
            if not isinstance(options, Mapping) or any(not isinstance(key, str) for key in options):
                raise OllamaError("invalid_request", "Options must be a mapping with string keys.")
            request["options"] = dict(options)
        if think is not None:
            if type(think) is not bool:
                raise OllamaError("invalid_request", "Think must be a boolean.")
            request["think"] = think
        try:
            encoded = json.dumps(request, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:
            raise OllamaError("invalid_request", "Options must be JSON serializable.") from exc

        return _decode_response(self._request("POST", "/api/generate", encoded))

    def model_digest(self) -> str:
        """Look up the installed artifact for this exact model tag."""
        payload = self._request("GET", "/api/tags")
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            raise OllamaError("invalid_response", "Ollama did not return a model inventory.")
        for model in models:
            if isinstance(model, dict) and model.get("name") == self._model:
                digest = model.get("digest")
                if not isinstance(digest, str) or not digest.strip():
                    raise OllamaError("invalid_response", "Installed model has no artifact digest.")
                return digest
        raise OllamaError("model_not_installed", "Requested model is not in the local inventory.")

    def _request(self, method, path, encoded=None):
        connection = http.client.HTTPConnection("localhost", 11434, timeout=self._timeout)
        try:
            connection.request(
                method, path, body=encoded,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise OllamaError(
                    "http_error", "Ollama returned HTTP {}.".format(response.status),
                    status=response.status,
                )
            body = response.read()
        except OverflowError as exc:
            raise OllamaError("invalid_request", "Timeout exceeds the socket limit.") from exc
        except TimeoutError as exc:
            raise OllamaError("timeout", "The local Ollama request timed out.") from exc
        except http.client.HTTPException as exc:
            raise OllamaError("invalid_response", "Ollama returned an incomplete or invalid HTTP response.") from exc
        except OSError as exc:
            raise OllamaError("unavailable", "Could not communicate with the local Ollama server.") from exc
        finally:
            connection.close()

        try:
            payload = json.loads(body.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise OllamaError("invalid_response", "Ollama returned invalid JSON.") from exc
        if isinstance(payload, dict) and "error" in payload:
            raise OllamaError("server_error", "Ollama reported a request error.")
        return payload


def _decode_response(payload) -> GenerationResult:
    if (
        not isinstance(payload, dict)
        or payload.get("done") is not True
        or not isinstance(payload.get("response"), str)
        or not isinstance(payload.get("model"), str)
        or not payload["model"].strip()
    ):
        raise OllamaError("invalid_response", "Ollama did not return a complete generation result.")

    optional_text = {}
    for field in ("done_reason", "thinking"):
        value = payload.get(field)
        if value is not None and not isinstance(value, str):
            raise OllamaError("invalid_response", "Invalid Ollama response field: {}.".format(field))
        optional_text[field] = value

    metrics = {}
    for field in (
        "total_duration", "load_duration", "prompt_eval_count",
        "prompt_eval_cached_count", "prompt_eval_duration", "eval_count", "eval_duration",
    ):
        value = payload.get(field)
        if value is not None and (type(value) is not int or value < 0):
            raise OllamaError("invalid_response", "Invalid Ollama metric: {}.".format(field))
        metrics[field] = value

    return GenerationResult(
        model=payload["model"], text=payload["response"],
        metrics=GenerationMetrics(**metrics), **optional_text
    )
