from __future__ import annotations

import math
from typing import Any

from src.data_prep.normalizer import Normalizer
from src.model.ngram_model import NGramModel


class Evaluator:
    """Evaluate model quality using cross-entropy and perplexity."""

    def __init__(self, model: NGramModel, normalizer: Normalizer) -> None:
        """Store shared model and normalizer dependencies.

        Args:
            model: A trained or loaded n-gram model.
            normalizer: The shared text normalizer.

        Returns:
            None.
        """

        self.model = model
        self.normalizer = normalizer

    def run(self, eval_tokens: list[str]) -> dict[str, Any]:
        """Compute perplexity statistics over an evaluation token stream.

        Args:
            eval_tokens: Normalized evaluation corpus tokens.

        Returns:
            A dictionary with perplexity, words evaluated, words skipped, and
            coverage percent.
        """

        if not eval_tokens:
            raise ValueError("Evaluation tokens must not be empty")

        log_probability_sum = 0.0
        words_evaluated = 0
        words_skipped = 0

        for index, word in enumerate(eval_tokens):
            context_start = max(0, index - (self.model.ngram_order - 1))
            context = eval_tokens[context_start:index]
            probability = self.model.next_word_probability(context, word)
            if probability > 0:
                log_probability_sum += math.log2(probability)
                words_evaluated += 1
            else:
                words_skipped += 1

        if words_evaluated == 0:
            return {
                "perplexity": float("inf"),
                "words_evaluated": 0,
                "words_skipped": words_skipped,
                "coverage_percent": 0.0,
            }

        cross_entropy = -(log_probability_sum / words_evaluated)
        perplexity = 2 ** cross_entropy
        coverage_percent = (words_evaluated / len(eval_tokens)) * 100
        return {
            "perplexity": perplexity,
            "words_evaluated": words_evaluated,
            "words_skipped": words_skipped,
            "coverage_percent": coverage_percent,
        }


def main() -> None:
    """Provide a no-op script entry for direct module execution."""


if __name__ == "__main__":
    main()
