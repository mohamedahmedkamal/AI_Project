from __future__ import annotations

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel


class Predictor:
    """Normalize user input and return top-k next-word predictions."""

    def __init__(self, model: NGramModel, normalizer: Normalizer, top_k: int) -> None:
        """Store the shared model, normalizer, and output size.

        Args:
            model: A trained or loaded n-gram model.
            normalizer: The shared text normalizer used across the pipeline.
            top_k: The maximum number of predictions to return.

        Returns:
            None.
        """

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        self.model = model
        self.normalizer = normalizer
        self.top_k = top_k

    def predict_next(self, text: str) -> list[str]:
        """Predict the most likely next words for an input string.

        Args:
            text: Raw user input whose next token should be predicted.

        Returns:
            A list of predicted next words sorted by descending probability.
        """

        tokens = self.normalizer.tokenize(text)
        context_size = max(self.model.ngram_order - 1, 0)
        if context_size == 0:
            context: list[str] = []
        else:
            context = tokens[-context_size:]

        candidates = self.model.lookup(context)
        if not candidates:
            return []

        ranked_candidates = sorted(
            candidates.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return [word for word, _ in ranked_candidates[:self.top_k]]


def main() -> None:
    """Provide a no-op script entry for direct module execution."""


if __name__ == "__main__":
    main()