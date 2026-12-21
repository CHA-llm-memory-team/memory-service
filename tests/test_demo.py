"""These diagnostics are only attached to the completed offline replay."""

import unittest
from unittest.mock import patch

from experiments.demo import review_sources


class DisplayAuditTest(unittest.TestCase):
    def annotate(
        self, *, cited=(), retrieved=(), value=True, grounded=False, expected="a,b"
    ):
        row = {
            "id": "q",
            "ids": list(retrieved),
            "sources": list(cited),
            "value": value,
            "grounded": grounded,
        }
        original = dict(row)
        keys = [{"id": "q", "evidence": expected}]
        with patch("experiments.demo.questions", return_value=keys):
            review_sources([row])
        review = row.pop("review")
        self.assertEqual(row, original)
        return review

    def test_isolate_retrieval_and_citation_errors(self):
        lost = self.annotate(retrieved="a", cited="a")
        self.assertEqual(lost["stage"], "search")
        self.assertEqual(lost["not_found"], ["b"])
        self.assertFalse(lost["uncited"])
        missed = self.annotate(retrieved="ab", cited="a")
        self.assertEqual(missed["stage"], "citation")
        self.assertEqual(missed["uncited"], ["b"])
        self.assertFalse(missed["not_found"])

    def test_complete_value_and_refusal(self):
        for status, kwargs in [
            ("complete", {"grounded": True, "cited": "abc", "retrieved": "abc"}),
            ("answer", {"value": False, "cited": "ab", "retrieved": "ab"}),
            ("refusal", {"expected": "-", "grounded": True}),
        ]:
            with self.subTest(status=status):
                self.assertEqual(self.annotate(**kwargs)["stage"], status)

    def test_reject_stale_grades_or_unseen_citations(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.annotate(cited="a", retrieved="ab", grounded=True)
        with self.assertRaisesRegex(ValueError, "unseen"):
            self.annotate(cited="x", retrieved="ab")
