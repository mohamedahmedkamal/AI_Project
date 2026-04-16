from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.data_prep.normalizer import Normalizer
from src.evaluation.evaluator import Evaluator
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


@dataclass(frozen=True)
class AppConfig:
    """Store the file-system paths and numeric settings for the project."""

    train_raw_dir: Path
    train_tokens: Path
    model_path: Path
    vocab_path: Path
    eval_raw_dir: Path | None
    eval_tokens: Path | None
    unk_threshold: int
    top_k: int
    ngram_order: int
    log_level: str
    coverage_threshold: float


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the training and prediction flows.

    Returns:
        The parsed command-line namespace.
    """

    parser = argparse.ArgumentParser(description="N-gram next-word predictor")
    parser.add_argument(
        "--step",
        choices=["train", "predict", "evaluate", "ui"],
        required=True,
        help="Run model training, prediction, evaluation, or UI mode.",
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

    eval_raw_dir_value = os.getenv("EVAL_RAW_DIR")
    eval_tokens_value = os.getenv("EVAL_TOKENS")

    return AppConfig(
        train_raw_dir=_resolve_path(project_root, os.environ["TRAIN_RAW_DIR"]),
        train_tokens=_resolve_path(project_root, os.environ["TRAIN_TOKENS"]),
        model_path=_resolve_path(project_root, os.environ["MODEL"]),
        vocab_path=_resolve_path(project_root, os.environ["VOCAB"]),
        eval_raw_dir=_resolve_path(project_root, eval_raw_dir_value) if eval_raw_dir_value else None,
        eval_tokens=_resolve_path(project_root, eval_tokens_value) if eval_tokens_value else None,
        unk_threshold=_parse_positive_int("UNK_THRESHOLD", os.environ["UNK_THRESHOLD"]),
        top_k=_parse_positive_int("TOP_K", os.environ["TOP_K"]),
        ngram_order=_parse_positive_int("NGRAM_ORDER", os.environ["NGRAM_ORDER"]),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        coverage_threshold=_parse_percentage(
            "COVERAGE_THRESHOLD",
            os.getenv("COVERAGE_THRESHOLD", "98"),
        ),
    )


def run_training(config: AppConfig) -> None:
    """Build the training artifacts from the configured raw text corpus.

    Args:
        config: Validated application configuration.

    Returns:
        None.
    """

    logger = logging.getLogger(__name__)
    normalizer = Normalizer()
    model = NGramModel(
        ngram_order=config.ngram_order,
        unk_threshold=config.unk_threshold,
    )

    logger.info("Loading and normalizing training corpus")
    tokens = normalizer.load_training_tokens(config.train_raw_dir)
    normalizer.write_tokens(tokens, config.train_tokens)
    logger.info("Training n-gram model")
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


def run_evaluation(config: AppConfig) -> None:
    """Evaluate perplexity over the configured evaluation corpus.

    Args:
        config: Validated application configuration.

    Returns:
        None.
    """

    if config.eval_raw_dir is None or config.eval_tokens is None:
        raise ValueError(
            "EVAL_RAW_DIR and EVAL_TOKENS must be set in config/.env to run evaluation"
        )

    normalizer = Normalizer()
    model = NGramModel(
        ngram_order=config.ngram_order,
        unk_threshold=config.unk_threshold,
    )
    model.load(config.model_path, config.vocab_path)

    eval_tokens = normalizer.load_training_tokens(config.eval_raw_dir)
    normalizer.write_tokens(eval_tokens, config.eval_tokens)

    evaluator = Evaluator(model=model, normalizer=normalizer)
    result = evaluator.run(eval_tokens)
    print(f"Perplexity: {result['perplexity']:.2f}")
    print(f"Words evaluated: {result['words_evaluated']:,}")
    print(f"Words skipped (zero probability): {result['words_skipped']:,}")
    print(f"Coverage: {result['coverage_percent']:.2f}%")

    if result["coverage_percent"] < config.coverage_threshold:
        raise ValueError(
            "Coverage below threshold: "
            f"{result['coverage_percent']:.2f}% < {config.coverage_threshold:.2f}%"
        )


def run_ui(config: AppConfig) -> None:
    """Launch the Streamlit browser interface.

    Args:
        config: Validated application configuration.

    Returns:
        None.
    """

    del config  # Config is loaded in the Streamlit app process.
    project_root = Path(__file__).resolve().parent
    app_path = project_root / "src" / "ui" / "app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise ValueError("Failed to launch Streamlit UI")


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


def _parse_percentage(name: str, raw_value: str) -> float:
    """Parse and validate a percentage value in the range [0, 100]."""

    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be numeric, got: {raw_value}") from error

    if value < 0 or value > 100:
        raise ValueError(f"{name} must be between 0 and 100, got: {value}")
    return value


def main() -> None:
    """Route the requested CLI step and print user-facing errors cleanly."""

    project_root = Path(__file__).resolve().parent
    args = parse_args()

    try:
        config = load_config(project_root)
        _configure_logging(config.log_level)
        if args.step == "train":
            run_training(config)
        elif args.step == "evaluate":
            run_evaluation(config)
        elif args.step == "ui":
            run_ui(config)
        else:
            run_prediction(config, text=args.text)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")


def _configure_logging(log_level: str) -> None:
    """Set up global logging based on the configured log level.

    Args:
        log_level: Desired root logging level.

    Returns:
        None.
    """

    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid LOG_LEVEL value: {log_level}")

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


if __name__ == "__main__":
    main()