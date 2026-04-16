from src.data_prep.normalizer import Normalizer
from src.inference.predictor import Predictor
from src.model.ngram_model import NGramModel
from src.ui.app import PredictorUI


def test_ui_formats_predictions() -> None:
    normalizer = Normalizer()
    model = NGramModel(ngram_order=2, unk_threshold=1)
    model.train(["holmes", "said", "holmes", "smiled"])
    predictor = Predictor(model=model, normalizer=normalizer, top_k=2)
    ui = PredictorUI(predictor=predictor)

    assert ui.format_predictions(["said", "smiled"]) == "Predictions: ['said', 'smiled']"
