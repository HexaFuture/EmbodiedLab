"""Exercise offline attainment reporting without starting the simulator."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmark.evaluation.attainment import main


class AttainmentCLITests(unittest.TestCase):
    def render(self, report, *flags):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "evaluation.json").write_text(json.dumps(report))
            output = io.StringIO()
            with redirect_stdout(output):
                main([directory, *flags])
            return output.getvalue()

    def test_filter_uses_stored_ranking_reference(self):
        stored = {"value": 2.0, "unit": "dB", "achieved": 12.0,
                  "reference": 10.0, "quantity": "attenuation_db"}
        report = {"exp_id": "active_filter", "metric": "filter_design", "attainment": stored,
                  "quantities": [{"name": "attenuation_db", "submitted": 12.0, "truth": 9.0}]}
        self.assertEqual(json.loads(self.render(report, "--json"))["attainment"], stored)
        self.assertTrue(self.render(report).startswith("active_filter\t2.0\tdB\t"))

    def test_legacy_report_recomputes_ratio(self):
        report = {"metric": "fiber_coupling",
                  "quantities": [{"name": "eta", "submitted": 0.4, "truth": 0.8}]}
        self.assertEqual(json.loads(self.render(report, "--json"))["attainment"]["value"], 0.5)

    def test_explicit_null_is_preserved(self):
        report = {"metric": "fiber_coupling", "attainment": None,
                  "quantities": [{"name": "eta", "submitted": 0.4, "truth": 0.8}]}
        self.assertIsNone(json.loads(self.render(report, "--json"))["attainment"])
