import math
from collections import Counter

from topics.text import tokens


class NaiveBayes:
    """Multinomial naive Bayes over tokens()."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.labels: list[str] = []
        self.docs: Counter = Counter()
        self.counts: dict[str, Counter] = {}

    def fit(self, examples) -> "NaiveBayes":
        self.docs = Counter(e.label for e in examples)
        self.labels = list(self.docs)
        self.counts = {label: Counter() for label in self.labels}
        for e in examples:
            self.counts[e.label].update(tokens(e.text))
        return self

    def scores(self, text: str) -> dict[str, float]:
        # @en: First draft: no smoothing yet.
        # @zh: 初稿：还没有平滑。
        n_docs = sum(self.docs.values())
        out = {}
        for label in self.labels:
            total = sum(self.counts[label].values())
            score = math.log(self.docs[label] / n_docs)
            for t in tokens(text):
                score += math.log(self.counts[label][t] / total)
            out[label] = score
        return out

    def predict(self, text: str) -> str:
        scores = self.scores(text)
        return max(scores, key=scores.get)
