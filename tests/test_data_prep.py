from src.data_prep.normalizer import Normalizer


def test_normalize_lowercases() -> None:
    normalizer = Normalizer()
    assert normalizer.normalize("Holmes") == "holmes"


def test_normalize_removes_punctuation() -> None:
    normalizer = Normalizer()
    assert normalizer.normalize("holmes, watson!") == "holmes watson"


def test_normalize_removes_numbers() -> None:
    normalizer = Normalizer()
    assert normalizer.normalize("room 221b") == "room b"
