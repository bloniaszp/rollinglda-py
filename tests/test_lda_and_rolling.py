import numpy as np

from rollinglda import (
    LDARep, LDAprep, RollingLDA, compute_topics_matrix_from_assignments,
    getChunks, getEstimators, getK, getLDA, getTopics, simple_tokenize
)


def corpus():
    texts = {
        "d1": simple_tokenize("market stock bank market"),
        "d2": simple_tokenize("stock bank economy market"),
        "d3": simple_tokenize("health vaccine virus health"),
        "d4": simple_tokenize("virus vaccine hospital health"),
        "d5": simple_tokenize("market economy bank stock"),
        "d6": simple_tokenize("hospital vaccine virus disease"),
    }
    dates = {
        "d1": "2020-01-01",
        "d2": "2020-01-05",
        "d3": "2020-02-01",
        "d4": "2020-04-01",
        "d5": "2020-04-05",
        "d6": "2020-07-01",
    }
    return texts, dates


def test_ldaprep_and_topics_matrix_orientation():
    texts, _ = corpus()
    vocab = sorted(set(sum(texts.values(), [])))
    docs = LDAprep(texts, vocab)
    assignments = [np.zeros(d.shape[1], dtype=int) for d in docs.values()]
    topics = compute_topics_matrix_from_assignments(assignments, docs, K=2, vocab=vocab)
    assert topics.shape == (2, len(vocab))
    assert topics[0].sum() == sum(d.shape[1] for d in docs.values())
    assert topics[1].sum() == 0


def test_ldarep_estimators_normalize():
    texts, _ = corpus()
    vocab = sorted(set(sum(texts.values(), [])))
    docs = LDAprep(texts, vocab)
    rep = LDARep(docs, vocab, n=1, seeds=[123], K=2, num_iterations=5)
    lda = getLDA(rep)
    est = getEstimators(lda)
    assert getK(lda) == 2
    assert est["phi"].shape == (2, len(vocab))
    assert np.allclose(est["phi"].sum(axis=1), 1)
    assert np.allclose(est["theta"].sum(axis=0), 1)


def test_rollinglda_runs_and_monotone_vocab():
    texts, dates = corpus()
    model = RollingLDA(texts, dates, chunks="quarter", memory="2 quarter", init="2020-03-31",
                       K=2, type="lda", num_iterations=5, vocab_abs=0, vocab_fallback=0,
                       random_state=42)
    ch = getChunks(model)
    assert list(ch["n.vocab"]) == sorted(ch["n.vocab"].tolist())
    assert getTopics(model.lda).shape[0] == 2
    assert len(model.docs) == int(ch["n"].sum())


def test_ldarep_accepts_scalar_seed():
    texts, _ = corpus()
    vocab = sorted(set(sum(texts.values(), [])))
    docs = LDAprep(texts, vocab)
    rep = LDARep(docs, vocab, n=1, seeds=123, K=2, num_iterations=2)
    assert getK(getLDA(rep)) == 2
