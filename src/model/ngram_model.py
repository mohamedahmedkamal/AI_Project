from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


class NGramModel:
    """Build, store, and query n-gram probability tables across all orders."""

    def __init__(self, ngram_order: int, unk_threshold: int) -> None:
        """Initialize the model configuration and empty learned state.

        Args:
            ngram_order: Highest n-gram order to train and query.
            unk_threshold: Minimum token count required to stay in-vocabulary.

        Returns:
            None.
        """

        if ngram_order < 1:
            raise ValueError("ngram_order must be at least 1")
        if unk_threshold < 1:
            raise ValueError("unk_threshold must be at least 1")

        self.ngram_order = ngram_order
        self.unk_threshold = unk_threshold
        self.vocabulary: set[str] = set()
        self.probabilities: dict[str, dict[str, float] | dict[str, dict[str, float]]] = {}

    def build_vocab(self, tokens: list[str]) -> set[str]:
        """Build the vocabulary and reserve <UNK> for rare words.

        Args:
            tokens: Normalized corpus token stream.

        Returns:
            The learned vocabulary set, including <UNK>.
        """

        token_counts = Counter(tokens)
        self.vocabulary = {
            token for token, count in token_counts.items()
            if count >= self.unk_threshold
        }
        self.vocabulary.add("<UNK>")
        return self.vocabulary

    def replace_rare_words(self, tokens: list[str]) -> list[str]:
        """Map tokens outside the learned vocabulary to <UNK>.

        Args:
            tokens: Normalized corpus token stream.

        Returns:
            A token sequence where out-of-vocabulary items are replaced with
            <UNK>.
        """

        if not self.vocabulary:
            raise ValueError("Vocabulary has not been built yet")

        return [token if token in self.vocabulary else "<UNK>" for token in tokens]

    def train(self, tokens: list[str]) -> None:
        """Train the vocabulary and MLE probability tables from tokens.

        Args:
            tokens: Normalized training token stream.

        Returns:
            None.
        """

        if not tokens:
            raise ValueError("Cannot train an n-gram model with no tokens")

        self.build_vocab(tokens)
        training_tokens = self.replace_rare_words(tokens)
        self.probabilities = self._build_probabilities(training_tokens)

    def save_model(self, model_path: str | Path, vocab_path: str | Path) -> None:
        """Save the learned probability tables and vocabulary to JSON files.

        Args:
            model_path: Destination JSON file for probability tables.
            vocab_path: Destination JSON file for the vocabulary list.

        Returns:
            None.
        """

        if not self.probabilities or not self.vocabulary:
            raise ValueError("Model must be trained before it can be saved")

        model_destination = Path(model_path)
        vocab_destination = Path(vocab_path)
        model_destination.parent.mkdir(parents=True, exist_ok=True)
        vocab_destination.parent.mkdir(parents=True, exist_ok=True)

        model_destination.write_text(
            json.dumps(self.probabilities, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        vocab_destination.write_text(
            json.dumps(sorted(self.vocabulary), indent=2),
            encoding="utf-8",
        )

    def load(self, model_path: str | Path, vocab_path: str | Path) -> None:
        """Load previously saved probability tables and vocabulary.

        Args:
            model_path: JSON file that stores the learned probability tables.
            vocab_path: JSON file that stores the learned vocabulary.

        Returns:
            None.

        Raises:
            FileNotFoundError: If either artifact file is missing.
            ValueError: If the artifact content is malformed.
        """

        model_source = Path(model_path)
        vocab_source = Path(vocab_path)
        if not model_source.exists():
            raise FileNotFoundError(f"Model file not found: {model_source}")
        if not vocab_source.exists():
            raise FileNotFoundError(f"Vocabulary file not found: {vocab_source}")

        try:
            loaded_probabilities = json.loads(model_source.read_text(encoding="utf-8"))
            loaded_vocabulary = json.loads(vocab_source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON artifact: {error}") from error

        if not isinstance(loaded_probabilities, dict):
            raise ValueError("Model artifact must contain a JSON object")
        if not isinstance(loaded_vocabulary, list):
            raise ValueError("Vocabulary artifact must contain a JSON list")

        self.probabilities = loaded_probabilities
        self.vocabulary = set(loaded_vocabulary)
        if "<UNK>" not in self.vocabulary:
            raise ValueError("Vocabulary artifact must include <UNK>")

    def lookup(self, context: list[str]) -> dict[str, float]:
        """Return candidates from the highest available order via backoff.

        Args:
            context: The normalized context words that precede the prediction.

        Returns:
            A mapping of candidate next words to probabilities from the first
            successful backoff level, or an empty mapping when no tables are
            available.
        """

        if not self.probabilities:
            raise ValueError("Model probabilities are not loaded or trained")

        normalized_context = self._normalize_context(context)
        max_order = min(self.ngram_order, len(normalized_context) + 1)

        for order in range(max_order, 1, -1):
            context_length = order - 1
            context_key = " ".join(normalized_context[-context_length:])
            candidates = self.probabilities.get(f"{order}gram", {}).get(context_key)
            if candidates:
                return dict(candidates)

        unigram_candidates = self.probabilities.get("1gram", {})
        return dict(unigram_candidates)

    def next_word_probability(self, context: list[str], word: str) -> float:
        """Return a non-zero backoff probability whenever supported by the model.

        Args:
            context: The normalized context words that precede the target word.
            word: Candidate next word whose probability should be estimated.

        Returns:
            The backoff probability for the target word. Falls back to unigram
            probability when higher-order contexts do not contain the word.
        """

        if not self.probabilities:
            raise ValueError("Model probabilities are not loaded or trained")

        normalized_context = self._normalize_context(context)
        normalized_word = self._normalize_token(word)
        max_order = min(self.ngram_order, len(normalized_context) + 1)

        for order in range(max_order, 1, -1):
            context_length = order - 1
            context_key = " ".join(normalized_context[-context_length:])
            candidates = self.probabilities.get(f"{order}gram", {}).get(context_key)
            if candidates is None:
                continue

            probability = float(candidates.get(normalized_word, 0.0))
            if probability > 0:
                return probability

        unigram_candidates = self.probabilities.get("1gram", {})
        return float(unigram_candidates.get(normalized_word, 0.0))

    def _build_probabilities(
        self,
        tokens: list[str],
    ) -> dict[str, dict[str, float] | dict[str, dict[str, float]]]:
        """Build MLE probability tables for every order up to ngram_order."""

        unigram_counts = Counter(tokens)
        probability_tables: dict[
            str,
            dict[str, float] | dict[str, dict[str, float]],
        ] = {}
        vocab_list = sorted(self.vocabulary)
        total_tokens = len(tokens)
        smoothed_denominator = total_tokens + len(vocab_list)
        probability_tables["1gram"] = {
            token: (unigram_counts.get(token, 0) + 1) / smoothed_denominator
            for token in vocab_list
        }

        for order in range(2, self.ngram_order + 1):
            context_counts: Counter[tuple[str, ...]] = Counter()
            next_word_counts: defaultdict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

            for index in range(len(tokens) - order + 1):
                ngram = tokens[index:index + order]
                context = tuple(ngram[:-1])
                next_word = ngram[-1]
                context_counts[context] += 1
                next_word_counts[context][next_word] += 1

            order_table: dict[str, dict[str, float]] = {}
            for context, candidates in sorted(next_word_counts.items()):
                context_key = " ".join(context)
                denominator = context_counts[context]
                order_table[context_key] = {
                    token: count / denominator
                    for token, count in sorted(candidates.items())
                }

            probability_tables[f"{order}gram"] = order_table

        return probability_tables

    def _normalize_context(self, context: list[str]) -> list[str]:
        """Map context words outside the vocabulary to <UNK>."""

        return [token if token in self.vocabulary else "<UNK>" for token in context]

    def _normalize_token(self, token: str) -> str:
        """Map a single token outside the vocabulary to <UNK>."""

        return token if token in self.vocabulary else "<UNK>"


def main() -> None:
    """Provide a no-op script entry for direct module execution."""


if __name__ == "__main__":
    main()