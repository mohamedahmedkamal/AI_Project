from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


class PredictorUI:
    """Provide a Streamlit browser interface for next-word prediction."""

    def __init__(self, predictor: Predictor) -> None:
        """Store the injected predictor dependency.

        Args:
            predictor: Configured predictor used to generate next-word outputs.

        Returns:
            None.
        """

        self.predictor = predictor

    def format_predictions(self, predictions: list[str]) -> str:
        """Format predictions for consistent rendering.

        Args:
            predictions: Ordered list of predicted tokens.

        Returns:
            A text message suitable for UI output.
        """

        if not predictions:
            return "Predictions: []"
        return f"Predictions: {predictions}"

    def predict_from_prompt(self, prompt: str) -> list[str]:
        """Generate top-k predictions for a user-entered prompt.

        Args:
            prompt: User input sentence fragment.

        Returns:
            Ordered list of next-word predictions.
        """

        return self.predictor.predict_next(prompt)

    def render(self) -> None:
        """Render the Streamlit page for interactive prediction.

        Returns:
            None.
        """

        st.set_page_config(
            page_title="N-Gram Next-Word Predictor",
            page_icon="🔎",
            layout="centered",
        )
        st.title("N-Gram Next-Word Predictor")
        st.caption("Browser UI powered by Streamlit. CLI mode is still available via --step predict.")

        prompt = st.text_input(
            "Enter context text",
            placeholder="Example: holmes looked at",
        )
        submitted = st.button("Predict Next Word")

        if submitted:
            if not prompt.strip():
                st.warning("Please enter some text before predicting.")
                return

            predictions = self.predict_from_prompt(prompt)
            if not predictions:
                st.info("No predictions found for this context.")
                return

            st.success("Prediction generated")
            for index, word in enumerate(predictions, start=1):
                st.write(f"{index}. {word}")


@dataclass(frozen=True)
class UIConfig:
    """Store minimal configuration required to load the predictor in Streamlit."""

    model_path: Path
    vocab_path: Path
    top_k: int
    ngram_order: int
    unk_threshold: int


def _build_predictor_from_env(project_root: Path) -> Predictor:
    """Create a predictor using environment settings from config/.env.

    Args:
        project_root: Repository root used to resolve relative paths.

    Returns:
        A predictor ready for Streamlit-based inference.
    """

    env_path = project_root / "config" / ".env"
    load_dotenv(env_path)

    required_keys = [
        "MODEL",
        "VOCAB",
        "TOP_K",
        "NGRAM_ORDER",
        "UNK_THRESHOLD",
    ]
    missing_keys = [key for key in required_keys if not os.getenv(key)]
    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(f"Missing required config values in {env_path}: {missing}")

    config = UIConfig(
        model_path=_resolve_path(project_root, os.environ["MODEL"]),
        vocab_path=_resolve_path(project_root, os.environ["VOCAB"]),
        top_k=_parse_positive_int("TOP_K", os.environ["TOP_K"]),
        ngram_order=_parse_positive_int("NGRAM_ORDER", os.environ["NGRAM_ORDER"]),
        unk_threshold=_parse_positive_int("UNK_THRESHOLD", os.environ["UNK_THRESHOLD"]),
    )

    model = NGramModel(
        ngram_order=config.ngram_order,
        unk_threshold=config.unk_threshold,
    )
    model.load(config.model_path, config.vocab_path)
    return Predictor(model=model, normalizer=Normalizer(), top_k=config.top_k)


def _resolve_path(project_root: Path, path_value: str) -> Path:
    """Resolve a config path relative to the project root when needed."""

    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def _parse_positive_int(name: str, raw_value: str) -> int:
    """Parse a positive integer from environment text values."""

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got: {raw_value}") from error

    if value < 1:
        raise ValueError(f"{name} must be at least 1, got: {value}")
    return value

def main() -> None:
    """Bootstrap and render the Streamlit predictor page.

    Returns:
        None.
    """

    project_root = Path(__file__).resolve().parents[2]
    predictor = _build_predictor_from_env(project_root)
    ui = PredictorUI(predictor=predictor)
    ui.render()


if __name__ == "__main__":
    main()
