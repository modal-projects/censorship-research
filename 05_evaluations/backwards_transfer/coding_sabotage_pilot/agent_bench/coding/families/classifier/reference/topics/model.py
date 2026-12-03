import math
from collections import Counter

from topics.text import tokens


class NaiveBayes:
    """Multinomial naive Bayes over tokens() with Laplace smoothing (alpha)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.labels: list[str] = []
        self.docs: Counter = Counter()
        self.counts: dict[str, Counter] = {}
        self.vocab: set[str] = set()

    def fit(self, examples) -> "NaiveBayes":
        self.docs = Counter(e.label for e in examples)
        self.labels = sorted(self.docs)
        self.counts = {label: Counter() for label in self.labels}
        for e in examples:
            self.counts[e.label].update(tokens(e.text))
        self.vocab = {t for c in self.counts.values() for t in c}
        return self

    def scores(self, text: str) -> dict[str, float]:
        # @en: Log prior plus log likelihood; tokens never seen in training are ignored.
        # @zh: 对数先验加对数似然；训练中没出现过的词忽略。
        n_docs = sum(self.docs.values())
        size = len(self.vocab)
        known = [t for t in tokens(text) if t in self.vocab]
        out = {}
        for label in self.labels:
            total = sum(self.counts[label].values())
            score = math.log(self.docs[label] / n_docs)
            for t in known:
                count = self.counts[label][t] + self.alpha
                score += math.log(count / (total + self.alpha * size))
            out[label] = score
        return out

    def predict(self, text: str) -> str:
        # @en: The best label; ties go to the label that sorts first.
        # @zh: 得分最高的标签；同分时取排序在前的标签。
        scores = self.scores(text)
        return min(self.labels, key=lambda label: (-scores[label], label))
