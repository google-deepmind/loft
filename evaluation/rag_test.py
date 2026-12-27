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

"""Tests for multi-value RAG evaluation."""

from absl.testing import absltest
import evaluation
from evaluation import loft_evaluation
from evaluation import rag


def _instance(qid, gold_answers, prediction):
  return loft_evaluation.EvaluationInstance(
      qid=qid,
      gold_answers=gold_answers,
      model_output=[prediction],
      num_turns=1,
  )


class MultiValueSubspanEmTest(absltest.TestCase):

  def test_matching_answers(self):
    self.assertEqual(
        rag.compute_multi_value_subspan_em(['paris', 'rome'], ['rome', 'paris']),
        1.0,
    )

  def test_empty_prediction_matches_nothing(self):
    self.assertEqual(rag.compute_multi_value_subspan_em(['paris'], ['']), 0.0)


class MultiValueRagEvaluationTest(absltest.TestCase):

  def _evaluator(self):
    return rag.MultiValueRagEvaluation(
        config=evaluation.EVALUATION_TASKS['multi_value_rag'].config
    )

  def test_answers_that_normalize_to_empty_score_zero(self):
    evaluator = self._evaluator()
    for prediction in ([''], ['The'], ['.']):
      [metrics] = evaluator.evaluate(_instance('q', ['Paris'], prediction))
      self.assertEqual(metrics['subspan_em'], 0.0, prediction)

  def test_query_without_answer_counts_in_every_metric(self):
    evaluator = self._evaluator()
    evaluator.evaluate(_instance('q1', ['Paris'], ['Paris']))
    evaluator.evaluate(_instance('q2', ['Rome'], []))
    aggregated = evaluator.aggregate_metrics()
    self.assertEqual(aggregated['em'], 0.5)
    self.assertEqual(aggregated['coverage'], 0.5)
    self.assertEqual(aggregated['subspan_em'], 0.5)
    self.assertNotIn('f1', aggregated)


if __name__ == '__main__':
  absltest.main()
