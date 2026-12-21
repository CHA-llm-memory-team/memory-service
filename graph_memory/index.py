"""Mutable BM25 with stable document keys and corpus statistics at query time."""

import math
from collections import Counter, defaultdict
from copy import copy

from .identity import norm

# BM25 saturation and length normalization. Keep the published configuration.
K1 = 1.2
B = 0.75


def tokens(s):
    # Short prefixes approximate inflected Russian names without a domain dictionary.
    words = []
    for w in norm(s).split():
        if any(c.isdigit() for c in w):
            words.append(w)
        elif len(w) > 2:
            words.append(w[:5] if len(w) > 5 else w[:3])
    return words


class Index:
    def __init__(self, records=(), tokenizer=tokens):
        self.tokenizer = tokenizer
        self.postings = defaultdict(dict)
        self.lengths = {}
        self.terms = {}
        self.total = 0
        for key, text in enumerate(records):
            self.add(key, text)

    def add(self, key, text):
        if key in self.lengths:
            raise ValueError("duplicate document")
        words = Counter(self.tokenizer(text))
        self.terms[key] = tuple(words)
        self.lengths[key] = sum(words.values())
        self.total += self.lengths[key]
        for word, count in words.items():
            self.postings[word][key] = count

    def remove(self, key):
        self.total -= self.lengths.pop(key)
        for word in self.terms.pop(key):
            hits = self.postings[word]
            del hits[key]
            if not hits:
                del self.postings[word]

    def snapshot(self):
        other = copy(self)
        other.postings = defaultdict(
            dict, {w: hits.copy() for w, hits in self.postings.items()}
        )
        other.lengths = self.lengths.copy()
        other.terms = self.terms.copy()
        return other

    @property
    def avg(self):
        return self.total / max(1, len(self.lengths)) or 1

    def scores(self, q):
        result = Counter()
        avg = self.avg
        for w in sorted(set(self.tokenizer(q))):
            hits = self.postings.get(w, {})
            idf = math.log(
                1 + (len(self.lengths) - len(hits) + 0.5) / (len(hits) + 0.5)
            )
            for key, n in hits.items():
                result[key] += (
                    idf
                    * n
                    * (K1 + 1)
                    / (n + K1 * (1 - B + B * self.lengths[key] / avg))
                )
        return result
