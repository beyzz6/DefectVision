"""Exercise actual pytest discovery and the renamed production CLI."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


class EvaluationCliDiscoveryTests(unittest.TestCase):
    def test_production_modules_are_not_collected_and_cli_remains_callable(self):
        root = Path(__file__).resolve().parents[2]
        environment = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        collected = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "src"],
            cwd=root, env=environment, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(collected.returncode, 5, collected.stdout + collected.stderr)
        self.assertIn("no tests collected", collected.stdout)
        cli = subprocess.run(
            [sys.executable, "-m", "src.evaluation.classical_test_evaluation", "--help"],
            cwd=root, env=environment, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(cli.returncode, 0, cli.stdout + cli.stderr)
        self.assertIn("--archive-sha256", cli.stdout)
