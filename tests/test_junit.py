import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from flightrecorder.artifacts import write_junit


class JunitTests(unittest.TestCase):
    def export(self, rules):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scorecard.xml"
            write_junit({"scenario_id": "demo", "rules": rules}, path)
            return ET.parse(path).getroot()

    def test_shared_display_name_keeps_distinct_rule_identities(self):
        label = 'Check <A> & "B"'
        suite = self.export([
            {"id": "first", "name": label, "passed": True},
            {"id": "second", "name": label, "passed": False, "evidence": ["mismatch"]},
        ])

        self.assertEqual(suite.get("tests"), "2")
        self.assertEqual(suite.get("failures"), "1")
        first, second = suite.findall("testcase")
        self.assertEqual(first.attrib, {"classname": "demo.first", "name": label})
        self.assertEqual(second.attrib, {"classname": "demo.second", "name": label})
        self.assertIsNone(first.find("failure"))
        self.assertEqual(second.findtext("failure"), "mismatch")

    def test_unique_names_keep_the_scenario_classname(self):
        suite = self.export([{"id": "other", "name": "Unique", "passed": True}])
        self.assertEqual(suite.find("testcase").attrib, {"classname": "demo", "name": "Unique"})

    def test_empty_scorecard_keeps_placeholder(self):
        suite = self.export([])
        self.assertEqual(suite.find("testcase").attrib, {"classname": "flightrecorder", "name": "scorecard"})
