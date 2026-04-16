from src.data_prep.normalizer import Normalizer
from src.evaluation.evaluator import Evaluator
from src.model.ngram_model import NGramModel


def test_evaluator_returns_metrics() -> None:
    normalizer = Normalizer()
    model = NGramModel(ngram_order=2, unk_threshold=1)
    train_tokens = ["holmes", "looked", "at", "watson", "holmes", "looked", "at", "home"]
    model.train(train_tokens)

    evaluator = Evaluator(model=model, normalizer=normalizer)
    result = evaluator.run(["holmes", "looked", "at", "watson"])

    assert "perplexity" in result
    assert "words_evaluated" in result
    assert "words_skipped" in result
    assert "coverage_percent" in result
    assert result["words_evaluated"] > 0


def test_evaluator_handles_oov_tokens_with_low_skip_rate() -> None:
    normalizer = Normalizer()
    model = NGramModel(ngram_order=3, unk_threshold=2)
    train_tokens = ["holmes", "looked", "at", "home", "holmes", "looked", "at", "watson"]
    model.train(train_tokens)

    evaluator = Evaluator(model=model, normalizer=normalizer)
    result = evaluator.run(["holmes", "looked", "at", "unknownword", "anotherunknown"])

    assert result["words_evaluated"] == 5
    assert result["words_skipped"] == 0
    assert result["coverage_percent"] == 100.0
