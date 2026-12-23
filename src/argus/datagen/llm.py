"""Client for a local OpenAI-compatible server (llama.cpp ``llama-server``) with a disk cache.

Every reply is stored under the hash of its request, so a dataset can be rebuilt without the
model.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from argus.cache import atomic_write_text

__all__ = [
    "LLMClient",
    "LLMError",
    "Reply",
    "RequestRejectedError",
    "SamplingParams",
    "request_key",
]

Message = Mapping[str, str]


class LLMError(RuntimeError):
    """The server could not be reached or answered with an error."""


class RequestRejectedError(LLMError):
    """The server works but refuses this request, for example because it is too long."""


@dataclass(frozen=True)
class SamplingParams:
    """Sampling options; part of the cache key."""

    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 900


@dataclass(frozen=True)
class Reply:
    """A model reply.

    Attributes:
        key: cache key of the request.
        text: the reply.
        cached: whether it came from the cache.
        prompt_tokens: prompt length.
        completion_tokens: reply length.
        seconds: wall-clock time of the original request.
    """

    key: str
    text: str
    cached: bool
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def request_key(model: str, messages: Sequence[Message], params: SamplingParams, seed: int) -> str:
    """SHA-256 over the model name, the messages, the sampling options and the seed."""
    document = {
        "model": model,
        "messages": [dict(m) for m in messages],
        "params": asdict(params),
        "seed": seed,
    }
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode("utf-8")).hexdigest()


class LLMClient:
    """Chat completions with a cache. Safe to use from several threads."""

    def __init__(
        self,
        model: str,
        cache_dir: str | Path,
        server: str | None = None,
        *,
        timeout: float = 300.0,
        retries: int = 8,
    ) -> None:
        """Create a client.

        Args:
            model: generator name; recorded in the cache and in the samples.
            cache_dir: folder of the cached replies.
            server: base URL such as ``http://127.0.0.1:8080``; ``None`` answers from the
                cache only.
            timeout: seconds to wait for one reply.
            retries: attempts per request when the connection fails; a crashed server has
                about two minutes to come back.

        Raises:
            ValueError: the server URL is not HTTP(S).
        """
        if server is not None and urlparse(server).scheme not in ("http", "https"):
            raise ValueError(f"not an HTTP server URL: {server!r}")
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.server = server.rstrip("/") if server else None
        self.timeout = timeout
        self.retries = max(1, retries)

    def cached(self, key: str) -> Reply | None:
        """The stored reply of a request key."""
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return Reply(
            key,
            doc["text"],
            True,
            doc["usage"].get("prompt_tokens", 0),
            doc["usage"].get("completion_tokens", 0),
            doc["seconds"],
        )

    def chat(self, messages: Sequence[Message], params: SamplingParams, seed: int) -> Reply:
        """Answer from the cache or ask the server.

        Raises:
            RequestRejectedError: the server refuses the request (HTTP 400).
            LLMError: the reply is not cached and the server is missing or fails.
        """
        key = request_key(self.model, messages, params, seed)
        hit = self.cached(key)
        if hit is not None:
            return hit
        if self.server is None:
            raise LLMError(f"reply {key[:12]} is not cached and no server was given")
        body = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
            "seed": seed,
            "stop": ["[END]"],
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        start = time.perf_counter()
        answer = self._post("/v1/chat/completions", body)
        seconds = time.perf_counter() - start
        try:
            text = answer["choices"][0]["message"]["content"] or ""
            usage = answer.get("usage") or {}
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected reply from {self.server}: {str(answer)[:200]}") from exc
        document = {
            "model": self.model,
            "params": asdict(params),
            "seed": seed,
            "messages": [dict(m) for m in messages],
            "text": text,
            "finish_reason": answer["choices"][0].get("finish_reason"),
            "usage": usage,
            "timings": answer.get("timings"),
            "server_model": answer.get("model"),
            "seconds": round(seconds, 3),
        }
        atomic_write_text(self.cache_dir / f"{key}.json", json.dumps(document, indent=1) + "\n")
        return Reply(
            key,
            text,
            False,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            seconds,
        )

    def _post(self, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.server}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(1, self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                kind = RequestRejectedError if exc.code == 400 else LLMError
                raise kind(f"HTTP {exc.code} from {self.server}: {detail}") from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if attempt == self.retries:
                    raise LLMError(f"{self.server} is not usable: {exc}") from exc
                time.sleep(min(30.0, 2.0**attempt))  # about two minutes in all
        raise AssertionError("unreachable")
