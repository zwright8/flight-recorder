"""Check demo directory selection without running the synthetic evaluation suite."""

import os
from pathlib import Path
import shutil
import subprocess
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
            legacy = project / "runs"
            legacy.mkdir()
            sentinel = legacy / "index.html"
            sentinel.write_text("earlier results", encoding="utf-8")

            # Only the index command needs to create output for this shell test.
            stub = project / "python-stub"
            stub.write_text(
                "#!/usr/bin/env bash\n"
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
