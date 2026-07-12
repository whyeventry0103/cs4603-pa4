"""Small shared helpers for the Document Analyst nodes.

These keep message-parsing and LLM-output-parsing logic in one place so the
planner / supervisor / rag / mcp / synthesizer nodes stay focused on their own
job. Everything here is pure Python (no network) so it is trivially testable.
"""

from __future__ import annotations

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def run_coro_sync(coro):
    """Run an async coroutine to completion from synchronous code.

    MCP tools are async, but the LangGraph nodes and MLflow's serving path are
    synchronous. ``asyncio.run`` works when no loop is active but raises
    "cannot be called from a running event loop" otherwise. To be safe in every
    context (laptop, notebook, serving container) we run the coroutine on a
    fresh loop in a worker thread whenever a loop is already running.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)  # no loop running — the common case
    # A loop is already running (e.g. Jupyter): execute in a separate thread.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result()


def message_text(msg: Any) -> str:
    """Return the text content of a message, whether it is a LangChain message
    object (has ``.content``) or an OpenAI-style dict (``{"role", "content"}``)."""
    if msg is None:
        return ""
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content", "")
    if isinstance(content, list):
        # Some providers return content as a list of parts; join the text parts.
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return "".join(parts)
    return content or ""


def message_role(msg: Any) -> str:
    """Return a message's role ('user' / 'human', 'assistant' / 'ai', ...)."""
    role = getattr(msg, "type", None)  # LangChain messages expose .type
    if role is None and isinstance(msg, dict):
        role = msg.get("role", "")
    return (role or "").lower()


def last_user_text(messages: list) -> str:
    """Extract the most recent user/human message text from a message list.

    Falls back to the last message of any role, then to an empty string, so the
    planner never crashes on an unusual message shape.
    """
    for msg in reversed(messages or []):
        if message_role(msg) in {"user", "human"}:
            return message_text(msg).strip()
    if messages:
        return message_text(messages[-1]).strip()
    return ""


def parse_json_list(text: str) -> list[str] | None:
    """Best-effort parse of an LLM response into a list of step strings.

    Handles: a bare JSON array, an array embedded in prose, and ```json fences.
    Returns ``None`` when no usable list can be recovered (caller falls back).
    """
    if not text:
        return None
    # Strip common code fences.
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    # Try a direct parse first.
    for candidate in (cleaned, _extract_bracketed(cleaned)):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, list):
            steps = [str(s).strip() for s in parsed if str(s).strip()]
            if steps:
                return steps
    return None


def _extract_bracketed(text: str) -> str | None:
    """Return the substring from the first '[' to the last ']' (inclusive)."""
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None
