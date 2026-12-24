"""Regression tests for multi-value RAG metrics."""

import unittest

from evaluation import EVALUATION_TASKS
from evaluation import loft_evaluation
from evaluation import rag


class MultiValueRagEvaluationTest(unittest.TestCase):

  def test_unanswered_queries_contribute_zero_coverage(self):
    for output in ('', []):
      with self.subTest(output=output):
        evaluator = rag.MultiValueRagEvaluation(
            EVALUATION_TASKS['multi_value_rag'].config
        )
        for qid, prediction in [('1', ['Paris']), ('2', output)]:
          evaluator.evaluate(
              loft_evaluation.EvaluationInstance(
                  qid=qid,
                  gold_answers=['Paris'],
                  model_output=[prediction],
                  num_turns=1,
              )
          )
        self.assertEqual(evaluator.metrics['coverage'], [1.0, 0.0])
        self.assertEqual(evaluator.aggregate_metrics()['coverage'], 0.5)
        self.assertNotIn('f1', evaluator.metrics)


if __name__ == '__main__':
  unittest.main()
