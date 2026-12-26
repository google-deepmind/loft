# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Regression tests for the evaluation CLI."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class RunEvaluationTest(unittest.TestCase):

  def _evaluate(self, task, dataset, as_array=False):
    root = Path(__file__).resolve().parent
    example = root / "evaluation" / "example_predictions" / dataset
    answers = example / "queries.jsonl"
    with tempfile.TemporaryDirectory() as tmp:
      predictions = Path(tmp) / "preds.jsonl"
      shutil.copyfile(example / "preds.jsonl", predictions)
      if as_array:
        rows = [json.loads(line) for line in answers.read_text().splitlines()]
        answers = Path(tmp) / "queries.json"
        answers.write_text(json.dumps(rows))
      subprocess.run(
          [
              sys.executable,
              str(root / "run_evaluation.py"),
              f"--answer_file_path={answers}",
              f"--pred_file_path={predictions}",
              f"--task_type={task}",
          ],
          check=True,
          stdout=subprocess.DEVNULL,
      )
      return json.loads((Path(tmp) / "preds_metrics.json").read_text())

  def test_icl_example_accepts_jsonl_and_json(self):
    metrics = self._evaluate("icl", "icl_date")
    self.assertAlmostEqual(metrics["quality"]["em"], 0.7)
    self.assertEqual(metrics, self._evaluate("icl", "icl_date", as_array=True))

  def test_retrieval_example_without_prediction_metadata(self):
    metrics = self._evaluate("retrieval", "retrieval_nq")
    self.assertEqual(metrics["num_unanswered_queries"], 0)
    self.assertEqual(metrics["quality"]["capped_recall@1"], 1.0)


if __name__ == "__main__":
  unittest.main()
