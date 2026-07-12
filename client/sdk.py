"""Python client SDK for the deployed Document Analyst (Part 3).

`DocumentAnalystClient` is a small, dependency-light wrapper around the deployed
Model Serving endpoint. It handles authentication, retries with exponential
backoff (for 429 rate-limit and 503 scaling-from-zero responses), timeouts,
streaming, a health check, and typed error wrapping.

Usage
-----
    from client.sdk import DocumentAnalystClient
    client = DocumentAnalystClient("pa4-document-analyst")   # reads env for host/token
    assert client.health_check()
    print(client.ask("What was the net income in 2023?"))
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator

import httpx


class AnalystClientError(Exception):
    """Raised for non-retryable HTTP / protocol errors from the endpoint."""

    def __init__(self, message: str, status_code: int | None = None, request_id: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id

    def __str__(self) -> str:  # include the extra context in the message
        base = super().__str__()
        extra = []
        if self.status_code is not None:
            extra.append(f"status={self.status_code}")
        if self.request_id:
            extra.append(f"request_id={self.request_id}")
        return f"{base} ({', '.join(extra)})" if extra else base


# HTTP statuses worth retrying: 429 rate-limited, 503 endpoint scaling from zero,
# plus transient 500/502/504 gateway hiccups during a version rollout.
_RETRYABLE = {429, 500, 502, 503, 504}


class DocumentAnalystClient:
    def __init__(
        self,
        endpoint_name: str,
        host: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.endpoint_name = endpoint_name
        self.host = (host or os.environ.get("DATABRICKS_HOST", "")).rstrip("/")
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.host or not self.token:
            raise AnalystClientError(
                "Missing credentials: pass host/token or set DATABRICKS_HOST / "
                "DATABRICKS_TOKEN in the environment."
            )

    # ─── URLs / headers ──────────────────────────────────────────────────────
    @property
    def _invocations_url(self) -> str:
        return f"{self.host}/serving-endpoints/{self.endpoint_name}/invocations"

    def _headers(self, stream: bool = False) -> dict[str, str]:
        accept = "text/event-stream" if stream else "application/json"
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": accept,
        }

    @staticmethod
    def _payload(question: str, stream: bool = False) -> dict:
        body = {"messages": [{"role": "user", "content": question}]}
        if stream:
            body["stream"] = True
        return body

    # ─── Core request with retry / timeout ───────────────────────────────────
    def _post(self, payload: dict, *, stream: bool = False) -> httpx.Response:
        """POST with exponential backoff on retryable statuses and timeouts.

        Raises ``TimeoutError`` (with elapsed time) if every attempt times out,
        and ``AnalystClientError`` for non-retryable HTTP errors.
        """
        started = time.monotonic()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.post(
                    self._invocations_url,
                    headers=self._headers(stream=stream),
                    json=payload,
                    timeout=self.timeout,
                )
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    continue
                elapsed = time.monotonic() - started
                raise TimeoutError(
                    f"Request to '{self.endpoint_name}' timed out after "
                    f"{elapsed:.2f}s ({self.max_retries + 1} attempts, "
                    f"per-attempt timeout={self.timeout}s)."
                ) from exc

            if response.status_code in _RETRYABLE and attempt < self.max_retries:
                # Honour Retry-After when the server sends it, else backoff.
                self._sleep_backoff(attempt, response.headers.get("Retry-After"))
                continue

            if response.status_code >= 400:
                raise self._to_error(response)

            return response

        # Exhausted retries on a retryable status without ever succeeding.
        raise AnalystClientError(
            f"Exhausted {self.max_retries} retries contacting '{self.endpoint_name}'."
        ) from last_exc

    def _sleep_backoff(self, attempt: int, retry_after: str | None = None) -> None:
        if retry_after:
            try:
                time.sleep(min(float(retry_after), 30.0))
                return
            except (TypeError, ValueError):
                pass
        # Exponential backoff: 1s, 2s, 4s, ... capped at 16s.
        time.sleep(min(2.0**attempt, 16.0))

    @staticmethod
    def _to_error(response: httpx.Response) -> AnalystClientError:
        request_id = response.headers.get("x-request-id") or response.headers.get(
            "x-databricks-org-id"
        )
        try:
            detail = response.json()
            message = detail.get("message") or detail.get("error_code") or response.text
        except (json.JSONDecodeError, ValueError):
            message = response.text
        return AnalystClientError(
            f"Endpoint returned HTTP {response.status_code}: {message}",
            status_code=response.status_code,
            request_id=request_id,
        )

    # ─── Response parsing ────────────────────────────────────────────────────
    @staticmethod
    def _extract_answer(data) -> str:
        """Pull the assistant text out of whichever response shape comes back.

        Handles:
        * the LangGraph models-from-code shape — a top-level list ``[state]`` or a
          bare ``state`` dict, where the answer is ``messages[-1].content``
          (this is what our endpoint returns; see spec Task 1.6);
        * the OpenAI chat shape (``choices[].message.content``);
        * the MLflow ``predictions`` wrapper.
        """
        # models-from-code returns the graph state, often wrapped in a 1-element
        # list. Unwrap a single-element list before inspecting.
        if isinstance(data, list):
            if not data:
                return ""
            data = data[0]
        if not isinstance(data, dict):
            return str(data).strip()

        choices = data.get("choices")
        if choices:
            msg = choices[0].get("message", {})
            return (msg.get("content") or "").strip()
        messages = data.get("messages")
        if messages:
            last = messages[-1]
            content = last.get("content") if isinstance(last, dict) else getattr(last, "content", "")
            return (content or "").strip()
        if "predictions" in data:  # some MLflow flavors wrap output here
            preds = data["predictions"]
            return str(preds[0] if isinstance(preds, list) else preds).strip()
        return ""

    # ─── Public API ──────────────────────────────────────────────────────────
    def ask(self, question: str) -> str:
        """Ask a question and return the analyst's answer as a string."""
        response = self._post(self._payload(question))
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise AnalystClientError(f"Endpoint returned non-JSON body: {response.text[:200]}") from exc
        return self._extract_answer(data)

    def ask_streaming(self, question: str) -> Iterator[str]:
        """Yield answer text chunks as they arrive (SSE).

        A models-from-code LangChain endpoint may not emit token deltas — it can
        return a single completion. We parse SSE ``data:`` lines when present and
        otherwise fall back to yielding the full answer once, so a non-incremental
        endpoint is still a valid, working outcome (spec Task 3.1 caveat).
        """
        payload = self._payload(question, stream=True)
        try:
            with httpx.stream(
                "POST",
                self._invocations_url,
                headers=self._headers(stream=True),
                json=payload,
                timeout=self.timeout,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    # A models-from-code endpoint often rejects streaming outright
                    # ("This endpoint does not support streaming."). That is a valid
                    # outcome — fall back to a single non-streamed answer.
                    if self._is_no_streaming(response):
                        answer = self.ask(question)
                        if answer:
                            yield answer
                        return
                    raise self._to_error(response)

                content_type = response.headers.get("content-type", "")
                if "text/event-stream" not in content_type:
                    # Endpoint didn't stream — parse the full body and yield once.
                    response.read()
                    data = response.json()
                    answer = self._extract_answer(data)
                    if answer:
                        yield answer
                    return

                emitted = False
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    chunk = self._extract_stream_delta(event)
                    if chunk:
                        emitted = True
                        yield chunk

                if not emitted:
                    # Streamed nothing usable — nothing to yield.
                    return
        except httpx.TimeoutException as exc:
            raise TimeoutError(
                f"Streaming request to '{self.endpoint_name}' timed out "
                f"(timeout={self.timeout}s)."
            ) from exc

    @staticmethod
    def _is_no_streaming(response: httpx.Response) -> bool:
        """True if the endpoint rejected the request because it can't stream."""
        if response.status_code != 400:
            return False
        return "streaming" in response.text.lower()

    @staticmethod
    def _extract_stream_delta(event: dict) -> str:
        """Extract incremental text from one SSE event (delta or full message)."""
        choices = event.get("choices")
        if choices:
            choice = choices[0]
            delta = choice.get("delta") or {}
            if "content" in delta and delta["content"]:
                return delta["content"]
            msg = choice.get("message") or {}
            if msg.get("content"):
                return msg["content"]
        if event.get("messages"):
            last = event["messages"][-1]
            return (last.get("content") if isinstance(last, dict) else "") or ""
        return ""

    def health_check(self) -> bool:
        """Return True only when the serving endpoint is in the READY state."""
        url = f"{self.host}/api/2.0/serving-endpoints/{self.endpoint_name}"
        try:
            response = httpx.get(url, headers=self._headers(), timeout=30.0)
        except httpx.HTTPError:
            return False
        if response.status_code != 200:
            return False
        state = (response.json().get("state") or {}).get("ready", "")
        return str(state).upper() == "READY"
