import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from flightrecorder.artifacts import write_junit


class JUnitExportTests(unittest.TestCase):
    def render(self, rules):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "scorecard.xml"
            write_junit({"scenario_id": "synthetic", "rules": rules}, destination)
            return ElementTree.parse(destination).getroot()

    def test_empty_rules_emit_a_skipped_placeholder(self):
        suite = self.render([])
        cases = suite.findall("testcase")
        self.assertEqual(suite.get("tests"), "1")
        self.assertEqual(suite.get("skipped"), "1")
        self.assertEqual(suite.get("failures"), "0")
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].get("name"), "scorecard")
        self.assertEqual(len(cases[0].findall("skipped")), 1)
        self.assertIsNone(cases[0].find("failure"))

    def test_evaluated_rules_keep_pass_and_failure_counts(self):
        suite = self.render([
            {"id": "a", "name": "Present", "passed": True},
            {"id": "b", "name": "Missing", "passed": False, "evidence": ["not found"]},
        ])
        self.assertEqual(suite.get("tests"), "2")
        self.assertEqual(suite.get("skipped"), "0")
        self.assertEqual(suite.get("failures"), "1")
        self.assertEqual(len(suite.findall("testcase")), 2)
        self.assertEqual(len(suite.findall("testcase/failure")), 1)
        self.assertEqual(len(suite.findall("testcase/skipped")), 0)
