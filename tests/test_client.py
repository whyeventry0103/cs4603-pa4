"""Offline unit tests for the Document Analyst client SDK (Part 3).

Mocks httpx so retry/backoff/timeout/error-handling are verified without a live
endpoint. Backoff sleeps are patched to keep the suite fast.
"""

from __future__ import annotations

import json

import httpx
import pytest

from client.sdk import AnalystClientError, DocumentAnalystClient

HOST = "https://example.databricks.com"
TOKEN = "dapi-test"


def _client(**kw) -> DocumentAnalystClient:
    return DocumentAnalystClient("ep", host=HOST, token=TOKEN, **kw)


def _resp(status=200, json_body=None, headers=None) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        json=json_body if json_body is not None else {},
        headers=headers or {},
        request=httpx.Request("POST", f"{HOST}/serving-endpoints/ep/invocations"),
    )


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("client.sdk.time.sleep", lambda *_: None)


def test_missing_credentials_raises(monkeypatch):
    # Ensure the env fallback can't supply credentials, so the missing-creds
    # path is exercised regardless of the ambient environment (.env, CI, etc.).
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    with pytest.raises(AnalystClientError):
        DocumentAnalystClient("ep", host="", token="")


def test_ask_openai_shape(monkeypatch):
    body = {"choices": [{"message": {"role": "assistant", "content": "Net income was ¥1.11T"}}]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _resp(200, body))
    assert _client().ask("q") == "Net income was ¥1.11T"


def test_ask_messages_shape(monkeypatch):
    body = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "A"}]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _resp(200, body))
    assert _client().ask("q") == "A"


def test_retry_on_503_then_success(monkeypatch):
    calls = {"n": 0}

    def fake_post(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            return _resp(503, {"message": "scaling"})
        return _resp(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert _client(max_retries=3).ask("q") == "ok"
    assert calls["n"] == 3  # two 503s, third succeeds


def test_non_retryable_400_raises(monkeypatch):
    monkeypatch.setattr(
        httpx, "post", lambda *a, **k: _resp(400, {"message": "bad request"}, {"x-request-id": "rid-1"})
    )
    with pytest.raises(AnalystClientError) as ei:
        _client().ask("q")
    assert ei.value.status_code == 400
    assert ei.value.request_id == "rid-1"


def test_timeout_raises_timeouterror(monkeypatch):
    def fake_post(*a, **k):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(httpx, "post", fake_post)
    with pytest.raises(TimeoutError) as ei:
        _client(timeout=0.001, max_retries=1).ask("q")
    assert "timed out after" in str(ei.value)


def test_exhausted_retries_raises(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _resp(429, {"message": "rate limited"}))
    with pytest.raises(AnalystClientError):
        _client(max_retries=2).ask("q")


def test_health_check_ready(monkeypatch):
    def fake_get(*a, **k):
        return httpx.Response(200, json={"state": {"ready": "READY"}}, request=httpx.Request("GET", "u"))

    monkeypatch.setattr(httpx, "get", fake_get)
    assert _client().health_check() is True


def test_health_check_not_ready(monkeypatch):
    def fake_get(*a, **k):
        return httpx.Response(200, json={"state": {"ready": "NOT_READY"}}, request=httpx.Request("GET", "u"))

    monkeypatch.setattr(httpx, "get", fake_get)
    assert _client().health_check() is False


def test_streaming_non_sse_fallback(monkeypatch):
    """A non-streaming endpoint should yield the full answer exactly once."""

    class FakeStream:
        def __init__(self):
            self.status_code = 200
            self.headers = {"content-type": "application/json"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

        def json(self):
            return {"choices": [{"message": {"content": "full answer"}}]}

    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeStream())
    chunks = list(_client().ask_streaming("q"))
    assert chunks == ["full answer"]


def test_streaming_sse_deltas(monkeypatch):
    events = [
        'data: {"choices":[{"delta":{"content":"Hello "}}]}',
        'data: {"choices":[{"delta":{"content":"world"}}]}',
        "data: [DONE]",
    ]

    class FakeSSE:
        def __init__(self):
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

        def iter_lines(self):
            yield from events

    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeSSE())
    assert list(_client().ask_streaming("q")) == ["Hello ", "world"]


def test_ask_langgraph_state_list_shape(monkeypatch):
    """The real endpoint returns the graph state wrapped in a 1-element list."""
    state = [
        {
            "messages": [
                {"type": "human", "content": "q"},
                {"type": "ai", "content": "Net income was ¥1,107 billion [p.4]"},
            ],
            "final_answer": "Net income was ¥1,107 billion [p.4]",
        }
    ]
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _resp(200, state))
    assert _client().ask("q") == "Net income was ¥1,107 billion [p.4]"


def test_streaming_falls_back_when_unsupported(monkeypatch):
    """A 400 'does not support streaming' must degrade to a single full answer."""

    class NoStream:
        status_code = 400
        headers = {"content-type": "application/json"}
        text = "Error 'This endpoint does not support streaming.'"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

    monkeypatch.setattr(httpx, "stream", lambda *a, **k: NoStream())
    # The fallback path calls ask() -> httpx.post.
    monkeypatch.setattr(
        httpx, "post", lambda *a, **k: _resp(200, {"choices": [{"message": {"content": "full"}}]})
    )
    assert list(_client().ask_streaming("q")) == ["full"]


def test_json_dumps_shape():
    payload = DocumentAnalystClient._payload("hello", stream=True)
    assert json.loads(json.dumps(payload)) == {
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    }
