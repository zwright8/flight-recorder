"""Exercise both Hermes plugin entry points without enabling a user plugin."""

import importlib.util
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flightrecorder.adapters import normalize_trace
from flightrecorder.cli import main
from flightrecorder.hermes_plugin import HOOKS, _sdk_observer
from scripts.hermes_harness import write_observer_plugin


class HermesObserverTests(unittest.TestCase):
    def test_generated_plugin_and_manifest_for_the_legacy_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plugin_path = root / "__init__.py"
            manifest_path = root / "plugin.yaml"
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["observer-template", "--out", str(plugin_path)]), 0)
                self.assertEqual(
                    main(["observer-template", "--manifest", "--out", str(manifest_path)]), 0
                )
            manifest = manifest_path.read_text()
            self.assertEqual(
                manifest.split("provides_hooks:\n")[1].splitlines(),
                [f"  - {hook}" for hook in sorted(HOOKS)],
            )
            with patch.dict(sys.modules, {"hermes_sdk": None}):
                module = runpy.run_path(str(plugin_path))
            hooks = {}
            module["register"](SimpleNamespace(register_hook=hooks.__setitem__))
            self.assertEqual(set(hooks), set(HOOKS))
            self.assertNotIn("plugin", module)
            write_observer_plugin(root / "harness", description="Offline example")
            self.assertEqual(plugin_path.read_text(), (root / "harness" / "__init__.py").read_text())

    def test_typed_observer_excludes_history_bounds_payload_and_fails_open(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"FLIGHT_RECORDER_OUTPUT_DIR": tmp}),
        ):
            callback = _sdk_observer("post_tool_call")
            event = SimpleNamespace(
                session_id="offline",
                tool_call_id="call-1",
                tool_name="read_file",
                args={"path": "status.txt", "token": "private-credential"},
                result=False,
                duration_ms=6,
                conversation_history=["private-history"],
                request_messages=["private-model-input"],
                status="error",
            )
            self.assertIsNone(callback(SimpleNamespace(services="private-services"), event))
            (path,) = Path(tmp).glob("*.observer.jsonl")
            self.assertNotIn("private-", path.read_text())
            self.assertIn("[REDACTED]", path.read_text())
            (result,) = normalize_trace(path)["events"]
            self.assertEqual(result["text"], "false")
            self.assertEqual(result["duration_ms"], 6)
            with patch("flightrecorder.hermes_plugin.write_event", side_effect=OSError("unavailable")):
                self.assertIsNone(callback(None, event))

    @unittest.skipUnless(importlib.util.find_spec("hermes_sdk"), "optional Hermes SDK is not installed")
    def test_released_hermes_sdk_dispatches_observable_turn(self):
        from hermes_sdk.testing import TestHost

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"FLIGHT_RECORDER_OUTPUT_DIR": tmp}),
        ):
            root = Path(tmp)
            import hermes_sdk

            write_observer_plugin(
                root / "plugin",
                description="Offline example",
                hermes_root=Path(hermes_sdk.__file__).parents[1],
            )
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(["observer-template", "--sdk", "--out", str(root / "entry.py")]), 0
                )
            self.assertEqual(
                (root / "entry.py").read_text(), (root / "plugin" / "__init__.py").read_text()
            )
            module = runpy.run_path(str(root / "plugin" / "__init__.py"))
            self.assertNotIn("register", module)
            plugin = module["plugin"]
            self.assertEqual([s.hook.name for s in plugin.subscriptions], list(HOOKS))
            self.assertEqual(
                plugin.declarations(),
                {
                    "provides_hooks": sorted(HOOKS),
                    "provides_tools": [],
                    "provides_middleware": [],
                },
            )
            call = {"tool_name": "read_file", "tool_call_id": "call-1", "args": {"path": "status.txt"}}
            turn = {"user_message": "Read status.txt", "conversation_history": ["private-history"]}
            with TestHost(plugin) as host:
                for name, event in [
                    ("on_session_start", {"model": "fixture", "platform": "cli"}),
                    ("pre_llm_call", {**turn, "is_first_turn": True}),
                    ("pre_tool_call", call),
                    (
                        "post_tool_call",
                        {**call, "result": "READY-42", "duration_ms": 12, "status": "success"},
                    ),
                    ("post_llm_call", {**turn, "assistant_response": "Release code: READY-42."}),
                    ("on_session_end", {"completed": True, "interrupted": False, "failed": False}),
                ]:
                    result = host.fire_hook(name, {"session_id": "hermes-demo", **event})
                    self.assertEqual(result, [None], name)
            (path,) = root.glob("*.observer.jsonl")
            self.assertNotIn("private-history", path.read_text())
            trace = normalize_trace(path)
            self.assertEqual(trace["final_answer"], "Release code: READY-42.")
            self.assertTrue(trace["metadata"]["completed"])
            self.assertEqual(trace["session"]["model"], "fixture")
            self.assertEqual(
                [e["type"] for e in trace["events"]],
                ["user_message", "tool_call", "tool_result", "assistant_message"],
            )
            self.assertEqual(trace["events"][2]["tool_call_id"], "call-1")
            self.assertEqual(trace["events"][2]["duration_ms"], 12)
