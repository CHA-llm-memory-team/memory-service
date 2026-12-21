import unittest

from experiments.pairs import align


class PairTest(unittest.TestCase):
    def setUp(self):
        self.text = {"domain": "one", "id": "q", "question": "?", "method": "lexical"}
        self.hybrid = {**self.text, "method": "linked"}

    def test_alignment_is_by_domain_and_id_regardless_of_order(self):
        other = [{**x, "domain": "two"} for x in (self.text, self.hybrid)]
        rows = [self.hybrid, *other, self.text]
        self.assertEqual(list(align(rows)), [(self.text, self.hybrid), tuple(other)])

    def test_do_not_silently_drop_or_mix_questions(self):
        for rows in [
            [self.text],
            [self.text, self.text, self.hybrid],
            [self.text, {**self.hybrid, "question": "different"}],
            [self.text, {**self.hybrid, "domain": "other"}],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(align(rows))
