from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


class Normalizer:
    """Normalize raw text and corpora for training, inference, and evaluation."""

    _NON_LETTER_PATTERN = re.compile(r"[^a-z\s]+")
    _WHITESPACE_PATTERN = re.compile(r"\s+")

    def normalize(self, text: str) -> str:
        """Return a lowercase, punctuation-free, number-free string.

        Args:
            text: Raw text provided by the user or read from a corpus file.

        Returns:
            A normalized string that keeps only lowercase alphabetic words
            separated by single spaces.
        """

        lowered = text.lower()
        letters_only = self._NON_LETTER_PATTERN.sub(" ", lowered)
        normalized = self._WHITESPACE_PATTERN.sub(" ", letters_only).strip()
        return normalized

    def tokenize(self, text: str) -> list[str]:
        """Split normalized text into tokens.

        Args:
            text: Raw or normalized input text.

        Returns:
            A list of normalized word tokens. Returns an empty list when the
            input contains no remaining alphabetic words.
        """

        normalized = self.normalize(text)
        if not normalized:
            return []
        return normalized.split(" ")

    def load_training_tokens(self, raw_dir: str | Path) -> list[str]:
        """Read and normalize every training text file in a directory.

        Args:
            raw_dir: Directory that contains one or more .txt training files.

        Returns:
            A flat list of tokens aggregated from every training file.

        Raises:
            FileNotFoundError: If the training directory does not exist.
            ValueError: If the directory contains no .txt files or no tokens.
        """

        directory = Path(raw_dir)
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(
                f"Training directory not found: {directory}"
            )

        text_files = sorted(directory.glob("*.txt"))
        if not text_files:
            raise ValueError(
                f"No training text files found in directory: {directory}"
            )

        tokens: list[str] = []
        for file_path in text_files:
            file_text = file_path.read_text(encoding="utf-8")
            tokens.extend(self.tokenize(file_text))

        if not tokens:
            raise ValueError(
                f"Training directory contains no usable tokens: {directory}"
            )

        return tokens

    def write_tokens(self, tokens: Iterable[str], output_path: str | Path) -> None:
        """Persist a token sequence to disk as a space-delimited text file.

        Args:
            tokens: Token sequence to write.
            output_path: Destination file path for the normalized token stream.

        Returns:
            None.
        """

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(" ".join(tokens), encoding="utf-8")


def main() -> None:
    """Provide a no-op script entry for direct module execution."""


if __name__ == "__main__":
    main()