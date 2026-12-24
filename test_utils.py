# Copyright 2026 Google LLC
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

"""Tests for prediction extraction during inference."""

import unittest

import utils


class ExtractPredictionTest(unittest.TestCase):

  def test_plain_ids_require_opt_in(self):
    self.assertEqual(utils.extract_prediction("Document ID: 5"), [])

  def test_retrieval_ids_on_last_line(self):
    for response, expected in [
        ("5", ["5"]),
        ("**Document ID:** 5", ["5"]),
        ("Considered 4 candidates.\nIDs: 5, 2, 0", ["5", "2", "0"]),
        ("Final Answer: 2, 5", ["2", "5"]),
    ]:
      with self.subTest(response=response):
        self.assertEqual(
            utils.extract_prediction(response, retrieval_ids={"0", "2", "5"}),
            expected,
        )

  def test_formatting_does_not_join_separate_digits(self):
    for response, expected in [
        ("5*2", []),
        ("5**2", []),
        ("5`2", []),
        ("**52**", ["52"]),
        ("`5`, **2**", ["5", "2"]),
    ]:
      with self.subTest(response=response):
        self.assertEqual(
            utils.extract_prediction(response, retrieval_ids={"2", "5", "52"}),
            expected,
        )

  def test_bracketed_predictions_take_precedence(self):
    for response, expected in [
        ("[2, 5]\n0", [2, 5]),
        ("Final Answer: []\n5", []),
        ("Final Answer: ['5']", ["5"]),
    ]:
      with self.subTest(response=response):
        self.assertEqual(
            utils.extract_prediction(response, retrieval_ids={"0", "2", "5"}),
            expected,
        )

  def test_rejects_ambiguous_or_unknown_ids(self):
    for response in ("", "I found 5 documents.", "5\nNo match", "2.5", "5, 9"):
      with self.subTest(response=response):
        self.assertEqual(
            utils.extract_prediction(response, retrieval_ids={"2", "5"}), []
        )


if __name__ == "__main__":
  unittest.main()
