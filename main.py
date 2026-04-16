from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


@dataclass(frozen=True)
class AppConfig:
    """Store the file-system paths and numeric settings for the project."""

    train_raw_dir: Path
    train_tokens: Path
    model_path: Path
    vocab_path: Path
    unk_threshold: int
    top_k: int
    ngram_order: int


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training and prediction flows.

    Returns:
        The parsed command-line namespace.
    """

    parser = argparse.ArgumentParser(description="N-gram next-word predictor")
    parser.add_argument(
        "--step",
        choices=["train", "predict"],
        required=True,
        help="Run model training or interactive prediction.",
    )
    parser.add_argument(
        "--text",
        help="Optional one-shot input string for prediction instead of the interactive loop.",
    )
    return parser.parse_args()


def load_config(project_root: Path) -> AppConfig:
    """Load and validate runtime settings from config/.env.

    Args:
        project_root: Repository root used to resolve relative paths.

    Returns:
        A validated application configuration object.
    """

    env_path = project_root / "config" / ".env"
    load_dotenv(env_path)

    required_keys = [
        "TRAIN_RAW_DIR",
        "TRAIN_TOKENS",
        "MODEL",
        "VOCAB",
        "UNK_THRESHOLD",
        "TOP_K",
        "NGRAM_ORDER",
    ]
    missing_keys = [key for key in required_keys if not os.getenv(key)]
    if missing_keys:
        missing = ", ".join(missing_keys)
        raise ValueError(f"Missing required config values in {env_path}: {missing}")

    return AppConfig(
        train_raw_dir=_resolve_path(project_root, os.environ["TRAIN_RAW_DIR"]),
        train_tokens=_resolve_path(project_root, os.environ["TRAIN_TOKENS"]),
        model_path=_resolve_path(project_root, os.environ["MODEL"]),
        vocab_path=_resolve_path(project_root, os.environ["VOCAB"]),
        unk_threshold=_parse_positive_int("UNK_THRESHOLD", os.environ["UNK_THRESHOLD"]),
        top_k=_parse_positive_int("TOP_K", os.environ["TOP_K"]),
        ngram_order=_parse_positive_int("NGRAM_ORDER", os.environ["NGRAM_ORDER"]),
    )


def run_training(config: AppConfig) -> None:
    """Build the training artifacts from the configured raw text corpus.

    Args:
        config: Validated application configuration.

    Returns:
        None.
    """

    normalizer = Normalizer()
    model = NGramModel(
        ngram_order=config.ngram_order,
        unk_threshold=config.unk_threshold,
    )

    tokens = normalizer.load_training_tokens(config.train_raw_dir)
    normalizer.write_tokens(tokens, config.train_tokens)
    model.train(tokens)
    model.save_model(config.model_path, config.vocab_path)

    print(f"Saved normalized training tokens to {config.train_tokens}")
    print(f"Saved model to {config.model_path}")
    print(f"Saved vocabulary to {config.vocab_path}")


def run_prediction(config: AppConfig, text: str | None = None) -> None:
    """Load the trained model and run one-shot or interactive prediction.

    Args:
        config: Validated application configuration.
        text: Optional one-shot text prompt to predict from.

    Returns:
        None.
    """

    predictor = build_predictor(config)
    if text is not None:
        predictions = predictor.predict_next(text)
        print(f"Predictions: {predictions}")
        return

    while True:
        user_input = input("> ").strip()
        if user_input.lower() == "quit":
            print("Goodbye.")
            break
        if not user_input:
            continue

        predictions = predictor.predict_next(user_input)
        print(f"Predictions: {predictions}")


def build_predictor(config: AppConfig) -> Predictor:
    """Construct a predictor backed by a loaded n-gram model.

    Args:
        config: Validated application configuration.

    Returns:
        A predictor ready for next-word inference.
    """

    normalizer = Normalizer()
    model = NGramModel(
        ngram_order=config.ngram_order,
        unk_threshold=config.unk_threshold,
    )
    model.load(config.model_path, config.vocab_path)
    return Predictor(model=model, normalizer=normalizer, top_k=config.top_k)


def _resolve_path(project_root: Path, path_value: str) -> Path:
    """Resolve a possibly relative config path against the repository root."""

    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root / path


def _parse_positive_int(name: str, raw_value: str) -> int:
    """Parse and validate a positive integer from an environment value."""

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got: {raw_value}") from error

    if value < 1:
        raise ValueError(f"{name} must be at least 1, got: {value}")
    return value


def main() -> None:
    """Route the requested CLI step and print user-facing errors cleanly."""

    project_root = Path(__file__).resolve().parent
    args = parse_args()

    try:
        config = load_config(project_root)
        if args.step == "train":
            run_training(config)
        else:
            run_prediction(config, text=args.text)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()