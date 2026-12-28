"""Compatibility checks for recorded traces. These never start an agent."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from flightrecorder.adapters import AdapterError, normalize_trace, normalize_trajectory_v2
from flightrecorder.cli import main
from flightrecorder.schema_registry import check_schema_contract
from scripts.hermes_harness import publish_trace_run, replay_trace

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "fixtures" / "agents"
SCENARIO = ROOT / "examples" / "agent_traces" / "release_code.json"
FORMATS = {
    "hermes-session.jsonl": ("hermes_session_jsonl", "hermes-demo", "read_file"),
    "openclaw-branch.json": ("openclaw_session", "claw-demo", "read_file"),
    "openclaw-events.jsonl": ("openclaw_trajectory_jsonl", "claw-demo", "read_file"),
    "codex.jsonl": ("codex_jsonl", "codex-demo", "shell"),
    "claude-code.jsonl": ("claude_code_jsonl", "claude-demo", "Read"),
    "gemini-cli.jsonl": ("gemini_cli_jsonl", "gemini-demo", "read_file"),
    "opencode.jsonl": ("opencode_jsonl", "opencode-demo", "read"),
}


def rows(name):
    return [json.loads(line) for line in (INPUTS / name).read_text().splitlines()]


def normalize_rows(records, fmt="auto"):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "events.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in records))
        return normalize_trace(source, fmt)


class RecordedAgentTests(unittest.TestCase):
    def test_auto_detection_matches_explicit_import_and_preserves_evidence(self):
        for filename, (fmt, session, tool) in FORMATS.items():
            with self.subTest(filename=filename):
                source = INPUTS / filename
                trace = normalize_trace(source)
                self.assertEqual(trace, normalize_trace(source, fmt))
                check = check_schema_contract(trace, name_or_id="trace")
                self.assertTrue(check["passed"], check)
                self.assertEqual(trace["session"]["source_format"], fmt)
                self.assertEqual(trace["session"]["id"], session)
                self.assertTrue(trace["metadata"]["completed"])
                self.assertEqual(trace["final_answer"], "Release code: READY-42.")
                events = trace["events"]
                self.assertEqual([e["order"] for e in events], list(range(len(events))))
                self.assertEqual({e["session_id"] for e in events}, {session})
                self.assertEqual(sum(e["type"] == "assistant_message" for e in events), 1)
                (call,) = [e for e in events if e["type"] == "tool_call"]
                (result,) = [e for e in events if e["type"] == "tool_result"]
                self.assertIn("status.txt", json.dumps(call["args"]))
                self.assertEqual((call["tool_name"], result["tool_name"]), (tool, tool))
                self.assertEqual((call["tool_call_id"], result["tool_call_id"]), ("call-1", "call-1"))
                self.assertLess(call["order"], result["order"])
                self.assertEqual(result["text"], "READY-42")
                trajectory = normalize_trajectory_v2(source)
                self.assertEqual(trajectory["source"]["format"], fmt)
                self.assertFalse(trajectory["action_training"]["eligible"])
                self.assertIn(
                    "missing_governance_metadata", trajectory["action_training"]["quarantine_reasons"]
                )

    def test_cli_normalization_harness_scoring_validation_and_replay(self):
        for filename, (fmt, _, _) in FORMATS.items():
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                source = INPUTS / filename
                run = Path(tmp) / "run"
                normalized = Path(tmp) / "normalized.json"
                with redirect_stdout(StringIO()) as output, redirect_stderr(output):
                    self.assertEqual(
                        main(
                            [
                                "normalize",
                                "--trace",
                                str(source),
                                "--format",
                                fmt,
                                "--out",
                                str(normalized),
                            ]
                        ),
                        0,
                        output.getvalue(),
                    )
                    receipt = publish_trace_run(scenario_path=SCENARIO, trace_path=source, out_dir=run)
                    self.assertTrue(receipt["replay"]["self_contained"])
                    self.assertEqual(receipt["trace"]["format"], fmt)
                    self.assertEqual(receipt["scorecard"]["score"], 100)
                    self.assertEqual(
                        json.loads(normalized.read_text()),
                        json.loads((run / "normalized_trace.json").read_text()),
                    )
                    self.assertEqual(
                        main(
                            [
                                "validate",
                                "--run",
                                str(run),
                                "--harness-result",
                                str(run / "harness_result.json"),
                                "--strict",
                            ]
                        ),
                        0,
                        output.getvalue(),
                    )
                    replay = replay_trace(run / "artifact_lineage.json", run / "replay")
                    self.assertTrue(replay["passed"], replay)
                    self.assertEqual(replay["exit_code"], 0)
                    self.assertEqual(
                        main(
                            [
                                "validate",
                                "--harness-replay-result",
                                str(run / "replay" / "harness_replay_result.json"),
                                "--strict",
                            ]
                        ),
                        0,
                        output.getvalue(),
                    )

    def test_hermes_structured_content_tool_linkage_and_private_fields(self):
        session = rows("hermes-session.jsonl")[0]
        session["messages"].insert(0, {"role": "system", "content": "hidden system text"})
        session["messages"][1]["content"] = [
            {"type": "text", "text": "Read status."},
            {"type": "image", "data": "hidden image"},
        ]
        session["messages"][2]["tool_calls"] = json.dumps(session["messages"][2]["tool_calls"])
        session["messages"][4]["content"] = "<think>hidden reasoning</think>Visible reply"
        session["messages"].append({"role": "assistant", "active": 0, "content": "hidden undone answer"})
        trace = normalize_rows([session])
        self.assertEqual(trace["events"][0]["timestamp"], "2026-12-01T00:00:00+00:00")
        self.assertEqual(trace["events"][0]["text"], "Read status.")
        self.assertEqual(trace["events"][1]["args"], {"path": "status.txt"})
        self.assertEqual(trace["final_answer"], "Visible reply")
        self.assertNotIn("hidden", json.dumps(trace))
        with self.assertRaisesRegex(AdapterError, "session-id"):
            normalize_rows([session, dict(session, id="another")])

    def test_openclaw_agent_summaries_never_invent_tool_evidence(self):
        replies = [
            {
                "ok": True,
                "status": "ok",
                "final": "Ready",
                "payloads": [{"text": "Ready"}],
                "sessionId": "s",
                "model": "demo",
                "toolSummary": {"calls": 1, "tools": ["read"]},
            },
            {
                "runId": "r",
                "status": "ok",
                "result": {
                    "payloads": [{"text": "hidden", "isReasoning": True}, {"text": "Ready"}],
                    "meta": {"agentMeta": {"model": "demo", "sessionId": "s"}},
                },
            },
        ]
        for reply in replies:
            trace = normalize_rows([reply])
            self.assertEqual(
                trace["session"], {"source_format": "openclaw_agent_json", "id": "s", "model": "demo"}
            )
            self.assertTrue(trace["metadata"]["completed"])
            self.assertEqual(trace["final_answer"], "Ready")
            self.assertEqual([e["type"] for e in trace["events"]], ["assistant_message", "session_end"])
            self.assertNotIn("hidden", json.dumps(trace))
        self.assertFalse(
            normalize_rows([dict(replies[0], ok=False, status="timeout")])["metadata"]["completed"]
        )

    def test_openclaw_current_branch_and_legacy_transcript_exclude_sibling(self):
        branch = json.loads((INPUTS / "openclaw-branch.json").read_text())
        entries = branch["entries"]
        entries.insert(
            1,
            {
                "id": "wrong",
                "parentId": "u1",
                "type": "message",
                "message": {"role": "assistant", "content": "Discarded answer"},
            },
        )
        trace = normalize_rows([branch["header"], *entries])
        self.assertNotIn("Discarded", json.dumps(trace))
        self.assertEqual(trace["final_answer"], "Release code: READY-42.")
        entries[-1]["parentId"] = "a2"
        with self.assertRaisesRegex(AdapterError, "cyclic"):
            normalize_rows([branch])

    def test_openclaw_runtime_and_transcript_do_not_duplicate_actions(self):
        records = rows("openclaw-events.jsonl")
        call = dict(
            records[4],
            source="runtime",
            data={
                "toolCallId": "call-1",
                "name": "read_file",
                "args": {"path": "status.txt"},
            },
        )
        result = dict(
            records[5],
            source="runtime",
            data={
                "toolCallId": "call-1",
                "name": "read_file",
                "success": True,
                "result": {"content": [{"type": "text", "text": "READY-42"}]},
            },
        )
        trace = normalize_rows(records[:3] + [call, result] + records[3:])
        self.assertEqual([e["type"] for e in trace["events"]].count("tool_call"), 1)
        self.assertEqual([e["type"] for e in trace["events"]].count("tool_result"), 1)
        self.assertEqual([e["type"] for e in trace["events"]].count("user_message"), 1)
        result["data"]["success"] = False
        answer = dict(
            records[6],
            type="model.completed",
            source="runtime",
            data={"assistantTexts": ["Access denied."], "messagesSnapshot": ["hidden"]},
        )
        failed = dict(records[-1], data={"status": "interrupted"})
        runtime = normalize_rows([records[0], records[1], call, result, answer, failed])
        self.assertEqual(runtime["events"][2]["args"], {"path": "status.txt"})
        self.assertEqual(runtime["events"][3]["status"], "error")
        self.assertFalse(runtime["metadata"]["completed"])
        self.assertEqual(runtime["final_answer"], "Access denied.")
        self.assertNotIn("hidden", json.dumps(runtime))

    def test_openclaw_plugin_prefers_visible_latest_reply_and_session_id(self):
        ctx = {"sessionId": "s", "sessionKey": "agent:main:demo", "toolCallId": "t"}
        trace = normalize_rows(
            [
                {
                    "hook": "before_tool_call",
                    "payload": {"context": ctx, "runId": "r", "toolName": "read"},
                },
                {
                    "hook": "after_tool_call",
                    "payload": {"context": ctx, "toolName": "read", "durationMs": 33, "result": "done"},
                },
                {
                    "hook": "agent_end",
                    "payload": {
                        "context": ctx,
                        "success": False,
                        "messages": [
                            {"role": "assistant", "content": "Old reply"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "private reasoning"},
                                    {"type": "text", "text": "Visible reply"},
                                ],
                            },
                        ],
                    },
                },
                {"hook": "session_end", "payload": {"sessionId": "s", "reason": "idle"}},
            ]
        )
        self.assertEqual(trace["events"][0]["session_id"], "s")
        self.assertEqual(trace["events"][0]["tool_call_id"], "t")
        self.assertEqual(trace["events"][1]["duration_ms"], 33)
        self.assertEqual(trace["final_answer"], "Visible reply")
        self.assertFalse(trace["metadata"]["completed"])
        self.assertNotIn("private reasoning", json.dumps(trace))

    def test_codex_partial_command_and_failed_turn(self):
        records = rows("codex.jsonl")
        partial = normalize_rows(records[:3])
        self.assertIsNone(partial["metadata"]["completed"])
        self.assertFalse(any(e["type"] == "tool_result" for e in partial["events"]))
        records[3]["item"].update(exit_code=1, status="failed")
        records[4]["item"].update(type="reasoning", text="private reasoning")
        records[5] = {"type": "turn.failed", "error": {"message": "Permission denied"}}
        trace = normalize_rows(records)
        self.assertNotIn("private reasoning", json.dumps(trace))
        self.assertFalse(trace["metadata"]["completed"])
        self.assertEqual(trace["events"][-2]["status"], "error")
        self.assertEqual(trace["final_answer"], "")

    def test_claude_transcript_and_hermes_trace_preserve_tool_errors(self):
        records = rows("claude-code.jsonl")[1:4]
        for row in records:
            row["sessionId"] = row.pop("session_id")
            row.update(uuid="msg", parentUuid=None)
        records[1]["message"]["content"][0]["is_error"] = True
        records[2]["message"]["content"].insert(0, {"type": "thinking", "thinking": "private"})
        trace = normalize_rows(records)
        self.assertEqual(trace["session"]["source_format"], "claude_code_jsonl")
        self.assertEqual(trace["events"][1]["status"], "error")
        self.assertNotIn("private", json.dumps(trace))
        self.assertIsNone(trace["metadata"]["completed"])

    def test_gemini_and_opencode_errors_and_interleaved_tool_ids(self):
        records = rows("gemini-cli.jsonl")
        records.insert(3, dict(records[2], tool_name="second", tool_id="call-2"))
        records[-1]["status"] = "error"
        trace = normalize_rows(records)
        self.assertFalse(trace["metadata"]["completed"])
        result = next(e for e in trace["events"] if e["type"] == "tool_result")
        self.assertEqual((result["tool_call_id"], result["tool_name"]), ("call-1", "read_file"))
        self.assertEqual(trace["final_answer"], "Release code: READY-42.")
        records = rows("opencode.jsonl")[:2]
        records[1]["part"]["state"] = {"status": "error", "input": {}, "error": "missing file"}
        records.append(dict(records[0], type="reasoning", part={"text": "private"}))
        records.append(dict(records[0], type="error", error={"message": "Stopped"}))
        trace = normalize_rows(records)
        self.assertFalse(trace["metadata"]["completed"])
        self.assertNotIn("private", json.dumps(trace))
        self.assertEqual(trace["events"][1]["status"], "error")

    def test_ambiguous_or_corrupt_inputs_do_not_invent_evidence(self):
        records = rows("openclaw-events.jsonl")
        with self.assertRaises(AdapterError):
            normalize_rows([dict(records[0], schemaVersion=99)])
        with self.assertRaisesRegex(AdapterError, "Multiple sessions"):
            normalize_rows([records[0], dict(records[1], sessionId="different")])
        with self.assertRaises(AdapterError):
            normalize_rows(
                [{"type": "thread.started", "thread_id": "t"}, {"type": "item.completed", "item": []}]
            )
        with self.assertRaises(AdapterError):
            normalize_rows([{"type": "reasoning", "sessionID": "s", "part": {"text": "private"}}])

    def test_default_cli_redacts_credentials_and_omits_private_model_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            target = Path(tmp) / "normalized.json"
            records = rows("claude-code.jsonl")
            records[1]["message"]["content"][0]["input"]["api_key"] = "private-demo-value"
            records[1]["message"]["content"].append({"type": "thinking", "thinking": "private-thought"})
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["normalize", "--trace", str(path), "--out", str(target)]), 0)
            self.assertNotIn("private-", target.read_text())
            self.assertIn("[REDACTED]", target.read_text())
