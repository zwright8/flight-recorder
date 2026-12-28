"""Observable events from non-interactive agent CLIs. No runtime imports or calls."""

from __future__ import annotations

from typing import Any

from .trace_events import TraceBuilder, object_field, visible_text


def _codex_tool(trace: TraceBuilder, item: dict, started: bool, at: Any) -> None:
    kind, key = item["type"], item.get("id")
    failed = item.get("status") == "failed" or bool(item.get("error"))
    if kind == "command_execution":
        name, args = "shell", {"command": item.get("command")}
        output = item.get("aggregated_output")
        failed = failed or item.get("exit_code") not in (None, 0)
    elif kind == "mcp_tool_call":
        name, args = item.get("tool"), item.get("arguments")
        result = object_field(item.get("result") or {}, "Codex MCP result")
        output = item.get("error") or result.get("structured_content")
        if output is None and "content" in result:
            output = visible_text(result["content"])
    elif kind == "file_change":
        name, args, output = "apply_patch", {"changes": item.get("changes", [])}, item.get("status")
    elif kind == "web_search":
        name, args, output = "web_search", {"query": item.get("query")}, item.get("results")
    elif kind == "collab_tool_call":
        name = item.get("tool")
        args = {"receiver_thread_ids": item.get("receiver_thread_ids", [])}
        output = item.get("agents_states")
    elif kind == "tool_call":
        name, args, output = item.get("tool"), {}, None
    else:
        return
    # A completed-only item (e.g. file_change) still represents a single call.
    if str(key) not in trace.calls:
        trace.call(key, name, args, at)
    if not started and (output is not None or failed):
        trace.result(key, output, at, status="error" if failed else "ok")


def _codex(trace: TraceBuilder, rows: list[dict]) -> None:
    for row in rows:
        kind, at = row.get("type"), row.get("timestamp")
        if kind == "thread.started":
            trace.emit("session_start", at)
        elif kind == "turn.started":
            trace.completed, trace.final_answer = None, ""
        elif kind in ("item.started", "item.completed"):
            item = object_field(row.get("item"), "Codex item")
            if item.get("type") == "agent_message" and kind == "item.completed":
                trace.message("assistant", item.get("text"), at, final=item.get("phase") != "commentary")
            elif item.get("type") == "error":
                trace.emit("error", at, text=str(item.get("message") or ""), status=item.get("severity"))
            elif item.get("type"):
                _codex_tool(trace, item, kind == "item.started", at)
        elif kind in ("turn.completed", "turn.failed"):
            trace.completed = kind == "turn.completed"
            error = object_field(row.get("error") or {}, "Codex error")
            trace.emit(
                "session_end",
                at,
                status="ok" if trace.completed else "error",
                text=str(error.get("message") or ""),
                token_usage=row.get("usage"),
            )
        elif kind == "error":
            trace.emit("error", at, text=str(row.get("message") or ""), status="error")


def _claude(trace: TraceBuilder, rows: list[dict]) -> None:
    for row in rows:
        kind, at = row.get("type"), row.get("timestamp")
        if kind == "system" and row.get("subtype") == "init":
            trace.model = str(row.get("model") or trace.model)
            trace.emit("session_start", at)
        elif kind in ("assistant", "user"):
            message = object_field(row.get("message"), "Claude message")
            content = message.get("content")
            trace.model = str(message.get("model") or trace.model)
            if not isinstance(content, list):
                content = [content]
            for part in content:
                block = part if isinstance(part, dict) else {}
                if block.get("type") in ("tool_use", "server_tool_use"):
                    trace.call(block.get("id"), block.get("name"), block.get("input"), at)
                elif block.get("type") == "tool_result":
                    trace.result(
                        block.get("tool_use_id"),
                        visible_text(block.get("content")),
                        at,
                        status="error" if block.get("is_error") else "ok",
                    )
            if visible_text(content):
                trace.message(
                    kind,
                    content,
                    at,
                    final=not row.get("parent_tool_use_id") and message.get("stop_reason") != "tool_use",
                )
        elif kind == "result":
            trace.completed = row.get("subtype") == "success" and not row.get("is_error")
            answer = row.get("result")
            if trace.completed and isinstance(answer, str) and answer and answer != trace.final_answer:
                trace.message("assistant", answer, at)
            trace.emit(
                "session_end",
                at,
                status="ok" if trace.completed else "error",
                duration_ms=row.get("duration_ms"),
                cost_usd=row.get("total_cost_usd"),
                token_usage=row.get("usage"),
            )


def _gemini(trace: TraceBuilder, rows: list[dict]) -> None:
    chunks: list[str] = []
    chunk_time = None
    for row in rows:
        kind, at = row.get("type"), row.get("timestamp")
        if kind == "message" and row.get("role") == "assistant" and row.get("delta"):
            if not chunks:
                chunk_time = at
            chunks.append(visible_text(row.get("content")))
            continue
        if chunks:
            trace.message("assistant", "".join(chunks), chunk_time)
            chunks.clear()
        if kind == "init":
            trace.model = str(row.get("model") or trace.model)
            trace.emit("session_start", at)
        elif kind == "message" and row.get("role") in ("assistant", "user"):
            trace.message(row["role"], row.get("content"), at)
        elif kind == "tool_use":
            trace.call(row.get("tool_id"), row.get("tool_name"), row.get("parameters"), at)
        elif kind == "tool_result":
            trace.result(
                row.get("tool_id"),
                row.get("output", row.get("error")),
                at,
                status="error" if row.get("status") == "error" else "ok",
            )
        elif kind == "error":
            trace.emit("error", at, text=str(row.get("message") or ""), status=row.get("severity"))
        elif kind == "result":
            trace.completed = row.get("status") == "success"
            stats = object_field(row.get("stats") or {}, "Gemini statistics")
            trace.emit(
                "session_end",
                at,
                status=row.get("status"),
                duration_ms=stats.get("duration_ms"),
                token_usage=stats,
            )
    if chunks:
        trace.message("assistant", "".join(chunks), chunk_time)


def _opencode(trace: TraceBuilder, rows: list[dict]) -> None:
    for row in rows:
        kind, at = row.get("type"), row.get("timestamp")
        if kind == "error":
            trace.completed = False
            error = object_field(row.get("error") or {}, "OpenCode error")
            trace.emit(
                "error", at, status="error", text=str(error.get("message") or error.get("name") or "")
            )
            continue
        if kind not in ("text", "tool_use", "step_start", "step_finish"):
            continue
        part = object_field(row.get("part"), "OpenCode part")
        if kind == "text":
            trace.message("assistant", part.get("text"), at)
        elif kind == "tool_use":
            state = object_field(part.get("state"), "OpenCode tool state")
            key = part.get("callID") or part.get("id")
            times = object_field(state.get("time") or {}, "OpenCode tool timing")
            trace.call(key, part.get("tool"), state.get("input"), times.get("start", at))
            if state.get("status") in ("completed", "error"):
                trace.result(
                    key,
                    state.get("output", state.get("error")),
                    times.get("end", at),
                    status="error" if state["status"] == "error" else "ok",
                )
        elif kind == "step_start":
            trace.completed = None
        elif kind == "step_finish":
            reason = part.get("reason")
            if reason in ("stop", "end_turn", "error", "length", "content-filter"):
                trace.completed = reason in ("stop", "end_turn")
            trace.emit(
                "api_call", at, status=reason, token_usage=part.get("tokens"), cost_usd=part.get("cost")
            )


CLI_IMPORTERS = {
    "codex_jsonl": _codex,
    "claude_code_jsonl": _claude,
    "gemini_cli_jsonl": _gemini,
    "opencode_jsonl": _opencode,
}
