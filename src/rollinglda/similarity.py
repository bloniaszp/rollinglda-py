"""Topic similarity functions for LDA topic matrices."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .objects import TopicSimilarity


def _validate_topics(topics: np.ndarray, names: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, List[str]]:
    arr = np.asarray(topics)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("topics must be a matrix with at least two rows and two columns")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("topics must contain finite non-negative counts")
    arr = arr.astype(np.int64)
    if names is None:
        names = [f"Topic.{i+1}" for i in range(arr.shape[1])]
    names = list(map(str, names))
    if len(names) != arr.shape[1] or len(set(names)) != len(names) or any(n == "" for n in names):
        raise ValueError("topic names must be non-empty and unique")
    return arr, names


def _lower_tri_matrix(N: int, names: Sequence[str]) -> np.ndarray:
    sims = np.full((N, N), np.nan, dtype=float)
    return sims


def cosineTopics(topics: np.ndarray, names: Optional[Sequence[str]] = None, progress: bool = True, **_: Any) -> TopicSimilarity:
    """Pairwise cosine similarity, matching ldaPrototype::cosineTopics.

    Input orientation is V x N: rows are words, columns are topics.
    """
    topics, names = _validate_topics(topics, names)
    N = topics.shape[1]
    rel = topics.astype(float) / topics.sum(axis=0, keepdims=True)
    squaresums = np.sqrt((rel ** 2).sum(axis=0))
    sims = _lower_tri_matrix(N, names)
    for i in range(N - 1):
        denom = squaresums[i] * squaresums[i + 1:]
        vals = (rel[:, [i]] * rel[:, i + 1:]).sum(axis=0) / denom
        sims[i + 1:, i] = vals
    wordsconsidered = np.repeat(topics.shape[0], N).astype(np.int64)
    return TopicSimilarity(sims=sims, names=list(names), wordslimit=wordsconsidered,
                           wordsconsidered=wordsconsidered,
                           param={"type": "Cosine Similarity"})


def jaccardTopics(topics: np.ndarray, names: Optional[Sequence[str]] = None,
                  limit_rel: float = 1/500, limit_abs: int = 10, atLeast: int = 0,
                  progress: bool = True, **_: Any) -> TopicSimilarity:
    """Modified Jaccard coefficients, matching ldaPrototype::jaccardTopics."""
    topics, names = _validate_topics(topics, names)
    if not (0 <= float(limit_rel) <= 1):
        raise ValueError("limit_rel must be in [0, 1]")
    if int(limit_abs) < 0 or int(atLeast) < 0 or int(atLeast) > topics.shape[0]:
        raise ValueError("invalid limit_abs or atLeast")
    N = topics.shape[1]
    index = (topics > int(limit_abs)) & (topics > (topics.sum(axis=0, keepdims=True) * float(limit_rel)))
    wordslimit = index.sum(axis=0).astype(np.int64)
    if int(atLeast) > 0:
        for j in np.where(wordslimit < int(atLeast))[0]:
            # R: x >= -sort.int(-x, partial = atLeast)[atLeast], keeping ties.
            x = topics[:, j]
            threshold = np.sort(x)[::-1][int(atLeast) - 1]
            index[:, j] = x >= threshold
    wordsconsidered = index.sum(axis=0).astype(np.int64)
    sims = _lower_tri_matrix(N, names)
    for i in range(N - 1):
        inter = (index[:, [i]] & index[:, i + 1:]).sum(axis=0)
        union = (index[:, [i]] | index[:, i + 1:]).sum(axis=0)
        vals = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union != 0)
        sims[i + 1:, i] = vals
    return TopicSimilarity(sims=sims, names=list(names), wordslimit=wordslimit,
                           wordsconsidered=wordsconsidered,
                           param={"type": "Jaccard Coefficient", "limit.rel": float(limit_rel),
                                  "limit.abs": int(limit_abs), "atLeast": int(atLeast)})


def jsTopics(topics: np.ndarray, names: Optional[Sequence[str]] = None,
             epsilon: float = 1e-6, progress: bool = True, **_: Any) -> TopicSimilarity:
    """Jensen-Shannon similarity, matching ldaPrototype::jsTopics.

    R formula: sims = 1 - [logrel_i + logrel_j - sum((p_i+p_j)log(p_i+p_j))]/2 - log(2).
    """
    topics, names = _validate_topics(topics, names)
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    N = topics.shape[1]
    rel = topics.astype(float) + float(epsilon)
    rel = rel / rel.sum(axis=0, keepdims=True)
    logrel = (rel * np.log(rel)).sum(axis=0)
    sims = _lower_tri_matrix(N, names)
    for i in range(N - 1):
        s = rel[:, [i]] + rel[:, i + 1:]
        vals = logrel[i] + logrel[i + 1:] - (s * np.log(s)).sum(axis=0)
        sims[i + 1:, i] = vals
    sims = 1 - sims / 2 - np.log(2)
    np.fill_diagonal(sims, np.nan)
    wordsconsidered = np.repeat(topics.shape[0], N).astype(np.int64)
    return TopicSimilarity(sims=sims, names=list(names), wordslimit=wordsconsidered,
                           wordsconsidered=wordsconsidered,
                           param={"type": "Jensen-Shannon Divergence", "epsilon": float(epsilon)})


def _rank_min_desc(x: np.ndarray) -> np.ndarray:
    # R data.table::frank(-topics, ties.method="min"): rank 1 is largest count; ties get minimum rank.
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.int64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = i + 1
        i = j
    return ranks


def rboTopics(topics: np.ndarray, names: Optional[Sequence[str]] = None,
              k: int = 10, p: float = 0.9, progress: bool = True, **_: Any) -> TopicSimilarity:
    """Rank-biased overlap similarity for topic rankings."""
    topics, names = _validate_topics(topics, names)
    if int(k) <= 0 or int(k) > topics.shape[0]:
        raise ValueError("k must be an integer in [1, n_words]")
    if not (np.finfo(float).eps < float(p) < 1 - np.finfo(float).eps):
        raise ValueError("p must be in (eps, 1-eps)")
    k = int(k); p = float(p)
    N = topics.shape[1]
    ranks = np.apply_along_axis(_rank_min_desc, 0, topics)
    sims = _lower_tri_matrix(N, names)
    for i in range(N - 1):
        vals = []
        for j in range(i + 1, N):
            tmp = []
            for d in range(1, k + 1):
                tmp1 = ranks[:, i] < d + 1
                tmp2 = ranks[:, j] < d + 1
                denom = tmp1.sum() + tmp2.sum()
                overlap = 0.0 if denom == 0 else 2 * np.logical_and(tmp1, tmp2).sum() / denom
                tmp.append(overlap * (p ** d))
            tmp_arr = np.asarray(tmp, dtype=float)
            vals.append(tmp_arr[-1] + tmp_arr.sum() * (1 - p) / p)
        sims[i + 1:, i] = vals
    wordsconsidered = (ranks < k + 1).sum(axis=0).astype(np.int64)
    return TopicSimilarity(sims=sims, names=list(names), wordslimit=wordsconsidered,
                           wordsconsidered=wordsconsidered,
                           param={"type": "RBO Similarity", "k": k, "p": p})


# Paper-level self-similarity measures ---------------------------------------

def topic_similarity_vector(a: np.ndarray, b: np.ndarray, method: str = "cosine", *, epsilon: float = 1e-6,
                            jaccard_rel: float = 0.002) -> float:
    """Similarity of two word-count vectors using measures in the RollingLDA paper."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    method = method.lower().replace("_", "-")
    if method in {"cos", "cosine"}:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return 0.0 if denom == 0 else float(np.dot(a, b) / denom)
    if method in {"jaccard", "tj", "thresholded-jaccard"}:
        ca = jaccard_rel * a.sum()
        cb = jaccard_rel * b.sum()
        aa = a > ca
        bb = b > cb
        union = np.logical_or(aa, bb).sum()
        return 0.0 if union == 0 else float(np.logical_and(aa, bb).sum() / union)
    pa = (a + epsilon) / (a + epsilon).sum()
    pb = (b + epsilon) / (b + epsilon).sum()
    if method in {"manhattan", "mh"}:
        return float(1 - 0.5 * np.abs(pa - pb).sum())
    if method in {"chi-squared", "chi2", "chi-sq"}:
        return float(1 - 0.5 * (((pa - pb) ** 2) / (pa + pb)).sum())
    if method in {"hellinger", "hl"}:
        return float(1 - np.sqrt(0.5 * ((np.sqrt(pa) - np.sqrt(pb)) ** 2).sum()))
    if method in {"jensen-shannon", "js"}:
        return float(1 - np.sum(pa * np.log(2 * pa / (pa + pb))) - np.sum(pb * np.log(2 * pb / (pa + pb))))
    raise ValueError(f"unknown similarity method {method!r}")
