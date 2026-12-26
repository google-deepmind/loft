"""Regression test for repeated evaluations in one Python process."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import run_evaluation


class EvaluationRunsTest(unittest.TestCase):

  @mock.patch.object(run_evaluation, "_DEDUPLICATE_PIDS", mock.Mock(value=False))
  def test_recall_only_includes_current_predictions(self):
    with tempfile.TemporaryDirectory() as tmp:
      answers = Path(tmp) / "queries.jsonl"
      predictions = Path(tmp) / "preds.jsonl"
      query = {"qid": "q", "answers": [["doc1", 1]]}
      answers.write_text(json.dumps(query) + "\n")
      for pid, expected in [("doc1", 1), ("doc2", 0), ("doc1", 1)]:
        prediction = {
            "qid": "q", "num_turns": 1, "model_outputs": [[pid]], "metadata": {}
        }
        predictions.write_text(json.dumps(prediction) + "\n")
        rows, metrics = run_evaluation.run_evaluation(
            str(answers), str(predictions), "retrieval"
        )
        self.assertEqual(rows[0]["recall@1"], expected)
        self.assertEqual(metrics["quality"]["recall@1"], expected)
