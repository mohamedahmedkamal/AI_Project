from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel


def test_predict_next_returns_sorted_top_k() -> None:
    normalizer = Normalizer()
    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.train(
        [
            "holmes", "looked", "at", "watson",
            "holmes", "looked", "at", "home",
            "holmes", "looked", "at", "watson",
        ]
    )
    predictor = Predictor(model=model, normalizer=normalizer, top_k=2)

    predictions = predictor.predict_next("holmes looked")

    assert len(predictions) == 1
    assert predictions[0] == "at"


def test_predict_next_respects_top_k_with_multiple_candidates() -> None:
    normalizer = Normalizer()
    model = NGramModel(ngram_order=2, unk_threshold=1)
    model.train(["at", "home", "at", "night", "at", "home", "at", "work"])
    predictor = Predictor(model=model, normalizer=normalizer, top_k=2)

    predictions = predictor.predict_next("at")

    assert len(predictions) == 2
