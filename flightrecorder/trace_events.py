"""Shared constructors for canonical trace events and native stream imports."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

TRACE_SCHEMA_VERSION = "hfr.trace.v1"


class AdapterError(ValueError):
    """Raised when a trace cannot be normalized."""


def _trace(
    session_id: str,
    source_format: str,
    model: str,
    events: list[dict[str, Any]],
    final_answer: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": TRACE_SCHEMA_VERSION,
        "session": {"id": session_id, "source_format": source_format, "model": model},
        "events": events,
        "final_answer": final_answer,
        "metadata": metadata,
    }


def _event(event_type: str, session_id: str, **kwargs: Any) -> dict[str, Any]:
    event = {
        "type": event_type,
        "session_id": session_id,
        "parent_session_id": kwargs.pop("parent_session_id", None),
        "tool_name": kwargs.pop("tool_name", None),
        "args": kwargs.pop("args", {}),
        "status": kwargs.pop("status", None),
        "text": kwargs.pop("text", ""),
        "timestamp": kwargs.pop("timestamp", None),
    }
    event.update(kwargs)
    return event


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def timestamp(value: Any) -> str | None:
    """Accept host timestamps as ISO strings, epoch seconds or milliseconds."""
    if isinstance(value, str):
        return value or None
    if type(value) in (float, int):
        try:
            seconds = value / 1000 if abs(value) >= 1e11 else value
            return datetime.fromtimestamp(seconds, timezone.utc).isoformat()
        except (ValueError, OSError, OverflowError):
            pass
    return None


def visible_text(content: Any) -> str:
    """Project textual message parts without reasoning, images or provider metadata."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if content.get("type") in (None, "text", "input_text", "output_text"):
            text = content.get("text")
            return text if isinstance(text, str) else ""
    if isinstance(content, list):
        return "\n".join(text for item in content if (text := visible_text(item)))
    return ""


def json_field(value: Any, field: str) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"Invalid JSON in {field}") from exc
    return value


def object_field(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise AdapterError(f"Expected an object for {label}")
    return value


class TraceBuilder:
    """Accumulate a single run without mixing sessions or synthesizing missing results."""

    def __init__(self, fmt: str, session_id: str):
        self.fmt = fmt
        self.session_id = session_id
        self.events: list[dict[str, Any]] = []
        self.model = "unknown"
        self.completed: bool | None = None
        self.final_answer = ""
        self.calls: dict[str, str] = {}

    def emit(self, kind: str, at: Any = None, **fields: Any) -> None:
        if fields.get("status") is not None and not isinstance(fields["status"], str):
            raise AdapterError(f"Invalid status in {self.fmt}")
        if fields.get("tool_call_id") is not None and type(fields["tool_call_id"]) not in (str, int):
            raise AdapterError(f"Invalid tool call ID in {self.fmt}")
        self.events.append(
            _event(kind, self.session_id, order=len(self.events), timestamp=timestamp(at), **fields)
        )

    def message(self, role: str, content: Any, at: Any, *, final: bool = True, **fields: Any) -> None:
        text = visible_text(content)
        if role == "assistant":
            text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.S | re.I).strip()
            if text and final:
                self.final_answer = text
        elif role == "user":
            self.final_answer = ""
            self.completed = None
        if text:
            self.emit(f"{role}_message", at, text=text, **fields)

    def call(self, call_id: Any, name: Any, args: Any, at: Any) -> None:
        name = str(name or "unknown")
        args = json_field(args, "tool arguments") if args is not None and args != "" else {}
        if not isinstance(args, dict):
            raise AdapterError(f"{self.fmt} tool arguments must be an object")
        if call_id is not None:
            self.calls[str(call_id)] = name
        self.emit("tool_call", at, tool_call_id=call_id, tool_name=name, args=args, status="requested")

    def result(
        self, call_id: Any, value: Any, at: Any, *, name: Any = None, status: str = "ok", **fields: Any
    ) -> None:
        name = name or self.calls.get(str(call_id)) or "unknown"
        self.emit(
            "tool_result",
            at,
            tool_call_id=call_id,
            tool_name=str(name),
            text=visible_text(value) or _stringify(value),
            result=value,
            status=status,
            **fields,
        )

    def finish(self) -> dict[str, Any]:
        if not self.events:
            raise AdapterError(f"No observable events in {self.fmt} trace")
        return _trace(
            self.session_id,
            self.fmt,
            self.model,
            self.events,
            self.final_answer,
            {"completed": self.completed},
        )
