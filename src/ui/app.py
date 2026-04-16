from __future__ import annotations

from src.inference.predictor import Predictor


class PredictorUI:
    """Provide a lightweight user interface for next-word prediction."""

    def __init__(self, predictor: Predictor) -> None:
        """Store the injected predictor dependency.

        Args:
            predictor: Configured predictor used to generate next-word outputs.

        Returns:
            None.
        """

        self.predictor = predictor

    def format_predictions(self, predictions: list[str]) -> str:
        """Format a prediction list for human-readable display.

        Args:
            predictions: Ordered list of predicted tokens.

        Returns:
            A text message suitable for console or simple UI output.
        """

        if not predictions:
            return "Predictions: []"
        return f"Predictions: {predictions}"

    def run_cli(self) -> None:
        """Run a simple interactive CLI loop for predictions.

        Returns:
            None.
        """

        print("Type a prompt and press Enter. Type 'quit' to exit.")
        while True:
            user_input = input("> ").strip()
            if user_input.lower() == "quit":
                print("Goodbye.")
                break
            if not user_input:
                continue

            predictions = self.predictor.predict_next(user_input)
            print(self.format_predictions(predictions))


def main() -> None:
    """Document direct invocation behavior for this module.

    Run this module through main.py so the predictor can be constructed from
    the configured model and normalizer.
    """

    print("Use 'python main.py --step ui' to launch the predictor UI.")


if __name__ == "__main__":
    main()
