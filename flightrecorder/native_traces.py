"""Import saved sessions and versioned agent event streams without running a host."""

from __future__ import annotations

from typing import Any

from .cli_traces import CLI_IMPORTERS
from .trace_events import AdapterError, TraceBuilder, json_field, object_field, visible_text


def detect_native_format(first: dict[str, Any]) -> str | None:
    kind = first.get("type")
    if first.get("traceSchema") == "openclaw-trajectory":
        return "openclaw_trajectory_jsonl"
    result = first.get("result") if isinstance(first.get("result"), dict) else first
    if isinstance(result.get("payloads"), list) and (
        ("ok" in first and "final" in first and "sessionId" in first)
        or (isinstance(result.get("meta"), dict) and "agentMeta" in result["meta"])
    ):
        return "openclaw_agent_json"
    if (kind == "session" and first.get("id") and "version" in first) or (
        isinstance(first.get("header"), dict)
        and first["header"].get("type") == "session"
        and "entries" in first
    ):
        return "openclaw_session"
    if isinstance(first.get("messages"), list) and (first.get("id") or first.get("session_id")):
        return "hermes_session_jsonl"
    if kind == "thread.started" and first.get("thread_id"):
        return "codex_jsonl"
    if kind == "init" and first.get("session_id") and "model" in first:
        return "gemini_cli_jsonl"
    if first.get("sessionID") and kind in (
        "step_start",
        "text",
        "reasoning",
        "tool_use",
        "step_finish",
        "error",
    ):
        return "opencode_jsonl"
    # Coven also uses system/user/assistant/result. Only claim distinct Claude frames.
    if (
        kind == "system"
        and first.get("subtype") == "init"
        and "agent_mode" not in first
        and any(key in first for key in ("claude_code_version", "permissionMode", "apiKeySource"))
    ) or (first.get("sessionId") and "uuid" in first and "parentUuid" in first):
        return "claude_code_jsonl"
    return None


def _message(
    trace: TraceBuilder, message: dict, at: Any, *, projected_calls: set[str] | None = None
) -> None:
    """Hermes stores OpenAI-style calls. OpenClaw embeds calls in content blocks."""
    role = message.get("role")
    content = message.get("content")
    at = at or message.get("timestamp")
    if role == "user":
        trace.message("user", content, at)
    elif role == "assistant":
        trace.model = str(message.get("model") or trace.model)
        stop = message.get("stopReason") or message.get("finish_reason")
        if stop in ("error", "aborted", "length"):
            trace.completed = False
        elif stop in ("stop", "end_turn"):
            trace.completed = True
        tool_calls = json_field(message.get("tool_calls") or [], "tool_calls")
        if not isinstance(tool_calls, list):
            raise AdapterError("Expected a list of assistant tool calls")
        blocks = (
            [
                b
                for b in content
                if isinstance(b, dict)
                and str(b.get("type")).lower() in ("toolcall", "tooluse", "functioncall")
            ]
            if isinstance(content, list)
            else []
        )
        usage = message.get("usage")
        trace.message(
            "assistant",
            content,
            at,
            final=not (blocks or tool_calls),
            **({"token_usage": usage} if isinstance(usage, dict) else {}),
        )
        for call in tool_calls + blocks:
            if not isinstance(call, dict):
                raise AdapterError("Expected a tool call object")
            if projected_calls and isinstance(call.get("id"), str) and call["id"] in projected_calls:
                continue
            fn = call.get("function") or call
            if not isinstance(fn, dict):
                raise AdapterError("Expected a tool function object")
            args = fn.get("arguments", fn.get("input", fn.get("parameters")))
            trace.call(call.get("id"), fn.get("name"), args, at)
    elif role in ("tool", "toolResult"):
        call_id = message.get("tool_call_id") or message.get("toolCallId")
        result = visible_text(content) if isinstance(content, list) else content
        failed = message.get("isError") or message.get("is_error")
        trace.result(
            call_id,
            result,
            at,
            name=message.get("tool_name") or message.get("toolName") or message.get("name"),
            status="error" if failed else str(message.get("status") or "ok"),
        )


def _hermes(trace: TraceBuilder, rows: list[dict]) -> None:
    if len(rows) != 1:
        raise AdapterError("Export one Hermes session per trace with --session-id")
    session = rows[0]
    messages = session.get("messages")
    if not isinstance(messages, list):
        raise AdapterError("Expected a Hermes session with messages")
    trace.model = str(session.get("model") or trace.model)
    for message in messages:
        if not isinstance(message, dict):
            raise AdapterError("Expected a Hermes message object")
        if message.get("active") in (False, 0) and not message.get("compacted"):
            continue
        _message(trace, message, message.get("timestamp"))
    if isinstance(session.get("completed"), bool):
        trace.completed = session["completed"]


def _openclaw_agent(trace: TraceBuilder, rows: list[dict]) -> None:
    """The agent CLI summary provides no proof of individual tool executions."""
    if len(rows) != 1 or detect_native_format(rows[0]) != "openclaw_agent_json":
        raise AdapterError("Expected one OpenClaw agent JSON response")
    row = rows[0]
    result = row.get("result") if isinstance(row.get("result"), dict) else row
    meta = object_field(result.get("meta") or {}, "OpenClaw metadata")
    agent = object_field(meta.get("agentMeta") or row, "OpenClaw agent metadata")
    trace.session_id = str(agent.get("sessionId") or row.get("runId") or trace.session_id)
    trace.model = str(agent.get("model") or trace.model)
    payloads = [part for part in result["payloads"] if isinstance(part, dict)]
    answer = row.get("final")
    if answer is None:
        answer = [
            part
            for part in payloads
            if not any(part.get(flag) for flag in ("isReasoning", "isCommentary", "isError"))
        ]
    trace.message("assistant", answer, None)
    status = row.get("status")
    if (
        row.get("ok") is False
        or meta.get("error")
        or meta.get("aborted")
        or any(p.get("isError") for p in payloads)
    ):
        trace.completed = False
    elif status in ("ok", "success", "error", "timeout", "aborted"):
        trace.completed = status in ("ok", "success")
    trace.emit(
        "session_end",
        status=status,
        token_usage=agent.get("usage"),
        cost_usd=agent.get("costUsd"),
        duration_ms=meta.get("durationMs"),
    )


def _openclaw_session(trace: TraceBuilder, rows: list[dict]) -> None:
    first = rows[0]
    entries = rows[1:]
    if "header" in first:
        entries = first.get("entries")
        if len(rows) != 1 or not isinstance(entries, list):
            raise AdapterError("Expected one OpenClaw session branch")
    if not entries or any(not isinstance(x, dict) or x.get("type") == "session" for x in entries):
        raise AdapterError("Expected entries from a single OpenClaw session")
    # Append-only legacy transcripts may contain superseded branches.
    if any("parentId" in e for e in entries):
        if any(not isinstance(e.get("id"), str) for e in entries):
            raise AdapterError("Missing or invalid OpenClaw entry ID")
        by_id = {e.get("id"): e for e in entries}
        if len(by_id) != len(entries):
            raise AdapterError("Missing or duplicate OpenClaw entry ID")
        leaf = first.get("leafId") or entries[-1].get("id")
        branch = []
        while leaf is not None:
            if not isinstance(leaf, str):
                raise AdapterError("Invalid OpenClaw parent reference")
            entry = by_id.pop(leaf, None)
            if entry is None:
                raise AdapterError("Incomplete or cyclic OpenClaw session branch")
            branch.append(entry)
            leaf = entry.get("parentId")
        entries = reversed(branch)
    for entry in entries:
        if entry.get("type") == "message" and isinstance(entry.get("message"), dict):
            _message(trace, entry["message"], entry.get("timestamp"))


def _openclaw_trajectory(trace: TraceBuilder, rows: list[dict]) -> None:
    # One invocation can appear in an assistant block, a runtime hook and
    # a transcript projection. Prefer the transcript when both rows exist.
    calls: set[str] = set()
    projected: set[tuple[str, str]] = set()
    types: set[str] = set()
    for row in rows:
        if row.get("traceSchema") != "openclaw-trajectory" or row.get("schemaVersion") != 1:
            raise AdapterError("Expected OpenClaw trajectory schema version 1")
        kind = row.get("type")
        data = row.get("data") or {}
        if not isinstance(data, dict) or not isinstance(kind, str) or not kind:
            raise AdapterError("Expected an OpenClaw trajectory event")
        types.add(kind)
        if kind in ("tool.call", "tool.result"):
            message = data.get("message") or data
            if not isinstance(message, dict):
                raise AdapterError("Expected an OpenClaw tool event")
            call_id = message.get("toolCallId")
            if isinstance(call_id, str):
                if kind == "tool.call":
                    calls.add(call_id)
                if row.get("source") == "transcript":
                    projected.add((kind, call_id))
    for row in rows:
        kind, at, data = row["type"], row.get("ts"), row.get("data") or {}
        if (
            row.get("source") == "runtime"
            and isinstance(data.get("toolCallId"), str)
            and (kind, data["toolCallId"]) in projected
        ):
            continue
        trace.model = str(row.get("modelId") or trace.model)
        if kind in ("user.message", "assistant.message", "tool.result"):
            if isinstance(data.get("message"), dict):
                _message(trace, data["message"], at, projected_calls=calls)
            elif kind == "tool.result":
                failed = data.get("isError") or data.get("success") is False
                trace.result(
                    data.get("toolCallId"),
                    data.get("result"),
                    at,
                    name=data.get("name"),
                    status="error" if failed else "ok",
                )
        elif kind == "tool.call":
            trace.call(
                data.get("toolCallId"), data.get("name"), data.get("arguments", data.get("args")), at
            )
        elif kind == "prompt.submitted" and "user.message" not in types:
            trace.message("user", data.get("prompt"), at)
        elif kind == "session.started":
            trace.emit("session_start", at)
        elif kind == "session.ended":
            status = data.get("status")
            if status:
                trace.completed = status in ("success", "completed", "done", "ok")
            trace.emit("session_end", at, status=status)
        elif kind == "model.completed":
            trace.emit(
                "api_call",
                at,
                status=data.get("stopReason") or data.get("status"),
                token_usage=data.get("usage"),
            )
            if "assistant.message" not in types:
                trace.message("assistant", data.get("assistantTexts"), at)


_IMPORTERS = {
    "hermes_session_jsonl": _hermes,
    "openclaw_agent_json": _openclaw_agent,
    "openclaw_session": _openclaw_session,
    "openclaw_trajectory_jsonl": _openclaw_trajectory,
    **CLI_IMPORTERS,
}
NATIVE_FORMATS = tuple(_IMPORTERS)


def normalize_native(rows: list[Any], fmt: str, fallback_id: str) -> dict[str, Any]:
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise AdapterError(f"Expected JSON objects in {fmt} trace")
    first = rows[0]
    if fmt == "openclaw_session":
        header = first.get("header", first)
        if not isinstance(header, dict) or header.get("type") != "session":
            raise AdapterError("Expected an OpenClaw session header")
        session_id = header.get("id")
    elif fmt == "hermes_session_jsonl":
        session_id = first.get("id") or first.get("session_id")
    else:
        ids = {
            str(value)
            for row in rows
            if (
                value := row.get("session_id")
                or row.get("sessionID")
                or row.get("sessionId")
                or row.get("thread_id")
            )
        }
        if len(ids) > 1:
            raise AdapterError("Multiple sessions in one trace. Export one session at a time.")
        session_id = next(iter(ids), None)
    trace = TraceBuilder(fmt, str(session_id or fallback_id))
    _IMPORTERS[fmt](trace, rows)
    return trace.finish()
