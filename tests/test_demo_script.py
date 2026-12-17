"""Check demo directory selection without running the synthetic evaluation suite."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("bash"), "demo.sh requires Bash")
class DemoDirectoryTests(unittest.TestCase):
    def test_default_is_fresh_and_explicit_target_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            script = project / "demo.sh"
            shutil.copyfile(ROOT / "demo.sh", script)
            (project / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts" / "select_python.sh", project / "scripts" / "select_python.sh")
            legacy = project / "runs"
            legacy.mkdir()
            sentinel = legacy / "index.html"
            sentinel.write_text("earlier results", encoding="utf-8")

            # Only the index command needs to create output for this shell test.
            stub = project / "python-stub"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "-c" ]]; then exit 0; fi\n'
                "set -eu\n"
                'if [[ "$3" == "trainer-preflight" ]]; then\n'
                '  while [[ "$1" != "--trainer-command" ]]; do shift; done\n'
                '  [[ "$2" == "python train.py --dataset training_export" ]]\n'
                "fi\n"
                'if [[ "$3" == "index" ]]; then\n'
                '  while [[ "$1" != "--out" ]]; do shift; done\n'
                '  printf "new index" > "$2"\n'
                "fi\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            env = dict(os.environ, PYTHON=str(stub))

            def invoke(*args):
                return subprocess.run(
                    [shutil.which("bash"), str(script), *args],
                    cwd=project,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )

            first = invoke()
            second = invoke()
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(second.returncode, 0, second.stderr)
            indexes = sorted(legacy.glob("demo.*/index.html"))
            self.assertEqual(len(indexes), 2)
            self.assertNotEqual(first.stdout, second.stdout)
            for index in indexes:
                self.assertEqual(index.read_text(encoding="utf-8"), "new index")

            explicit = invoke("--out", "selected output")
            self.assertEqual(explicit.returncode, 0, explicit.stderr)
            output = project / "selected output" / "index.html"
            output.write_text("keep this one too", encoding="utf-8")
            rejected = invoke("--out", "selected output")
            self.assertEqual(rejected.returncode, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "keep this one too")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "earlier results")

    def test_offline_smoke_writes_one_passing_scorecard_without_handoffs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "smoke result"
            completed = subprocess.run(
                [shutil.which("bash"), str(ROOT / "demo.sh"), "--smoke", "--out", str(output)],
                cwd=ROOT,
                env=dict(os.environ, PYTHON=sys.executable),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            scorecard = output / "scorecard.json"
            self.assertIn(str(scorecard), completed.stdout)
            self.assertTrue(json.loads(scorecard.read_text(encoding="utf-8"))["passed"])
            for name in ("suite_summary.json", "training_export", "trainer_preflight.json"):
                self.assertFalse((output / name).exists(), name)

    def test_smoke_returns_the_single_scoring_command_status(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            script = project / "demo.sh"
            shutil.copyfile(ROOT / "demo.sh", script)
            (project / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts" / "select_python.sh", project / "scripts" / "select_python.sh")
            stub = project / "python-stub"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "-c" ]]; then exit 0; fi\n'
                '[[ "$3" == "run" && "$8" == "--fail-on-score" ]] || exit 98\n'
                "exit 17\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            completed = subprocess.run(
                [shutil.which("bash"), str(script), "--smoke", "--out", "fresh"],
                cwd=project,
                env=dict(os.environ, PYTHON=str(stub)),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 17, completed.stderr)
            self.assertNotIn("Smoke scorecard written", completed.stdout)

    def test_interpreter_selection_skips_unsupported_and_preserves_output_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            script = project / "demo.sh"
            shutil.copyfile(ROOT / "demo.sh", script)
            (project / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts" / "select_python.sh", project / "scripts" / "select_python.sh")
            bin_dir = project / "bin"
            bin_dir.mkdir()
            bash = shutil.which("bash")
            for name in ("dirname", "mkdir"):
                (bin_dir / name).symlink_to(shutil.which(name))
            old = bin_dir / "python"
            old.write_text(f"#!{bash}\nexit 1\n", encoding="utf-8")
            old.chmod(0o755)
            good = bin_dir / "python3.11"
            good.write_text(
                f"#!{bash}\n"
                'if [[ "$1" == "-c" ]]; then exit 0; fi\n'
                '[[ "$3" == "run" ]] || exit 98\n'
                'printf "supported interpreter selected\\n"\n',
                encoding="utf-8",
            )
            good.chmod(0o755)
            env = dict(os.environ, PATH=str(bin_dir))
            env.pop("PYTHON", None)

            def invoke(out, environ):
                return subprocess.run(
                    [bash, str(script), "--smoke", "--out", out],
                    cwd=project, env=environ, capture_output=True, text=True, check=False,
                )

            selected = invoke("created", env)
            self.assertEqual(selected.returncode, 0, selected.stderr)
            self.assertIn("supported interpreter selected", selected.stdout)
            self.assertTrue((project / "created").is_dir())
            rejected_override = invoke("override", dict(env, PYTHON=str(old)))
            self.assertEqual(rejected_override.returncode, 2)
            self.assertIn("PYTHON must name a working Python 3.11", rejected_override.stderr)
            self.assertFalse((project / "override").exists())
            good.unlink()
            rejected = invoke("missing", env)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("Python 3.11 or newer is required", rejected.stderr)
            self.assertFalse((project / "missing").exists())
