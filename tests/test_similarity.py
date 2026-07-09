import numpy as np

from rollinglda import cosineTopics, jaccardTopics, jsTopics, rboTopics, topic_similarity_vector


def test_cosine_topics_matches_r_formula():
    topics = np.array([
        [10, 0, 2],
        [0, 5, 2],
        [5, 5, 1],
    ], dtype=int)
    names = ["Rep1.1", "Rep1.2", "Rep2.1"]
    sim = cosineTopics(topics, names=names)
    rel = topics / topics.sum(axis=0, keepdims=True)
    expected = (rel[:, 0] @ rel[:, 1]) / (np.linalg.norm(rel[:, 0]) * np.linalg.norm(rel[:, 1]))
    assert np.isclose(sim.sims[1, 0], expected)
    assert np.isnan(sim.sims[0, 1])
    assert sim.param["type"] == "Cosine Similarity"


def test_jaccard_atleast_keeps_ties():
    topics = np.array([
        [5, 5],
        [5, 0],
        [1, 5],
        [0, 5],
    ], dtype=int)
    sim = jaccardTopics(topics, names=["R1.1", "R2.1"], limit_abs=100, limit_rel=1.0, atLeast=2)
    # topic 1 threshold is 5 and keeps two tied 5s; topic 2 threshold is 5 and keeps three tied 5s.
    assert sim.wordsconsidered.tolist() == [2, 3]
    assert np.isclose(sim.sims[1, 0], 1/4)


def test_js_is_bounded_and_uses_lower_triangle():
    topics = np.array([[10, 0], [0, 10], [5, 5]], dtype=int)
    sim = jsTopics(topics, names=["R1.1", "R2.1"])
    assert 0 <= sim.sims[1, 0] <= 1
    assert np.isnan(sim.sims[0, 1])


def test_rbo_runs():
    topics = np.array([[10, 0], [5, 4], [0, 10], [1, 1]], dtype=int)
    sim = rboTopics(topics, names=["R1.1", "R2.1"], k=2, p=0.9)
    assert 0 <= sim.sims[1, 0] <= 1


def test_paper_vector_measures_identity():
    x = np.array([1, 2, 3, 4])
    for method in ["cosine", "manhattan", "chi-squared", "hellinger", "jensen-shannon"]:
        assert np.isclose(topic_similarity_vector(x, x, method), 1.0)
