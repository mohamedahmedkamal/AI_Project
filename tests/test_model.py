from src.model.ngram_model import NGramModel


def test_model_trains_and_has_unigram_table() -> None:
    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.train(["holmes", "looked", "at", "watson"])
    assert "1gram" in model.probabilities
    assert "holmes" in model.probabilities["1gram"]


def test_lookup_uses_backoff_and_returns_candidates() -> None:
    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.train(["holmes", "looked", "at", "watson", "holmes", "looked", "at", "home"])
    candidates = model.lookup(["holmes", "looked"])
    assert candidates
    assert "at" in candidates


def test_next_word_probability_backs_off_when_word_missing_in_higher_order() -> None:
    model = NGramModel(ngram_order=3, unk_threshold=1)
    model.train([
        "holmes", "looked", "at", "watson",
        "holmes", "looked", "at", "home",
        "looked", "at", "me",
    ])

    probability = model.next_word_probability(["holmes", "looked"], "me")

    assert probability > 0


def test_unigram_probability_for_unk_is_non_zero() -> None:
    model = NGramModel(ngram_order=2, unk_threshold=10)
    model.train(["holmes", "looked", "at", "watson"])

    probability = model.next_word_probability(["holmes"], "nonexistenttoken")

    assert probability > 0
