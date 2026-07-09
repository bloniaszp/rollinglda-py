"""Collapsed Gibbs LDA and LDARep constructors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .objects import LDA, LDAObject, LDARepObject
from .preprocessing import compute_topics_matrix_from_assignments


def default_parameters(K: int) -> Dict[str, Any]:
    return {"K": int(K), "alpha": 1.0 / int(K), "eta": 1.0 / int(K), "num.iterations": 200}


def _rng(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _sample_categorical(prob: np.ndarray, rng: np.random.Generator) -> int:
    psum = float(prob.sum())
    if not np.isfinite(psum) or psum <= 0:
        prob = np.ones(len(prob), dtype=float) / len(prob)
    else:
        prob = prob / psum
    r = rng.random()
    c = 0.0
    for k, p in enumerate(prob):
        c += float(p)
        if r < c:
            return k
    return len(prob) - 1


def lda_collapsed_gibbs_sampler(documents: Mapping[str, np.ndarray] | Sequence[np.ndarray],
                                vocab: Sequence[str], *, K: int, alpha: Optional[float] = None,
                                eta: Optional[float] = None, num_iterations: int = 200,
                                seed: Optional[int] = None,
                                initial_assignments: Optional[Sequence[np.ndarray]] = None) -> LDAObject:
    """Collapsed Gibbs sampler for LDA.

    The full conditional is
    ``(n_mk + alpha) * (n_kv + eta) / (n_k + V * eta)``.
    """
    docs = list(documents.values()) if isinstance(documents, Mapping) else list(documents)
    doc_names = list(documents.keys()) if isinstance(documents, Mapping) else [str(i + 1) for i in range(len(docs))]
    K = int(K)
    if alpha is None: alpha = 1.0 / K
    if eta is None: eta = 1.0 / K
    V = len(vocab)
    rng = _rng(seed)

    assignments: List[np.ndarray] = []
    topics = np.zeros((K, V), dtype=np.int64)
    document_sums = np.zeros((K, len(docs)), dtype=np.int64)
    topic_sums = np.zeros(K, dtype=np.int64)

    for d_i, doc in enumerate(docs):
        words = doc[0].astype(np.int64)
        counts = doc[1].astype(np.int64)
        if initial_assignments is not None:
            z = np.asarray(initial_assignments[d_i], dtype=np.int64).copy()
            if len(z) != len(words):
                raise ValueError("initial assignment length mismatch")
        else:
            z = rng.integers(0, K, size=len(words), dtype=np.int64)
        assignments.append(z)
        for word, topic, count in zip(words, z, counts):
            topics[topic, word] += int(count)
            document_sums[topic, d_i] += int(count)
            topic_sums[topic] += int(count)

    for _ in range(int(num_iterations)):
        for d_i, doc in enumerate(docs):
            words = doc[0].astype(np.int64)
            counts = doc[1].astype(np.int64)
            z = assignments[d_i]
            for j, (word, count) in enumerate(zip(words, counts)):
                old = int(z[j])
                c = int(count)
                topics[old, word] -= c
                document_sums[old, d_i] -= c
                topic_sums[old] -= c
                p = (document_sums[:, d_i].astype(float) + alpha) * (topics[:, word].astype(float) + eta) / (topic_sums.astype(float) + V * eta)
                new = _sample_categorical(p, rng)
                z[j] = new
                topics[new, word] += c
                document_sums[new, d_i] += c
                topic_sums[new] += c

    param = {"K": K, "alpha": float(alpha), "eta": float(eta), "num.iterations": int(num_iterations)}
    return LDA(param=param, assignments=assignments, topics=topics,
               document_sums=document_sums, vocab=list(vocab), doc_names=doc_names)


def rollinglda_gibbs_update(documents: Mapping[str, np.ndarray] | Sequence[np.ndarray],
                            vocab: Sequence[str], *, K: int, alpha: float, eta: float,
                            num_iterations: int, assignments: Sequence[np.ndarray],
                            n_init: int, seed: Optional[int] = None,
                            r_compatible_initial_counts: bool = True) -> Dict[str, Any]:
    """Gibbs update for one sequential RollingLDA step.

    Documents before ``n_init`` are treated as the fixed memory state. New-document
    assignments are initialized before regular Gibbs updates begin.
    """
    docs = list(documents.values()) if isinstance(documents, Mapping) else list(documents)
    K = int(K)
    V = len(vocab)
    rng = _rng(seed)
    n_init = int(n_init)
    zs = [np.full(doc.shape[1], -1, dtype=np.int64) for doc in docs]
    initial = [np.asarray(a, dtype=np.int64).copy() for a in assignments]

    if r_compatible_initial_counts:
        topics = compute_topics_matrix_from_assignments(initial, docs, K, vocab)
    else:
        topics = compute_topics_matrix_from_assignments(initial[:n_init], docs[:n_init], K, vocab)
    topic_sums = topics.sum(axis=1).astype(np.int64)
    document_sums = np.zeros((K, len(docs)), dtype=np.int64)

    for _ in range(int(num_iterations)):
        for d_i in range(n_init, len(docs)):
            doc = docs[d_i]
            words = doc[0].astype(np.int64)
            counts = doc[1].astype(np.int64)
            for j, (word, count) in enumerate(zip(words, counts)):
                zold = int(zs[d_i][j])
                c = int(count)
                if zold != -1:
                    topics[zold, word] -= c
                    topic_sums[zold] -= c
                    document_sums[zold, d_i] -= c
                    if topics[zold, word] < 0 or topic_sums[zold] < 0 or document_sums[zold, d_i] < 0:
                        raise RuntimeError("counts became negative")
                    p = (document_sums[:, d_i].astype(float) + alpha) * (topics[:, word].astype(float) + eta) / (topic_sums.astype(float) + V * eta)
                else:
                    p = np.zeros(K, dtype=float)
                    p[int(initial[d_i][j])] = 1.0
                new = _sample_categorical(p, rng)
                zs[d_i][j] = new
                topics[new, word] += c
                topic_sums[new] += c
                document_sums[new, d_i] += c
    return {"assignments": zs, "topics": topics, "topic_sums": topic_sums, "document_sums": document_sums}


def _param_list(n: int, **kwargs: Any) -> Dict[str, List[Any]]:
    if "num_iterations" in kwargs and "num.iterations" not in kwargs:
        kwargs["num.iterations"] = kwargs.pop("num_iterations")
    if "K" not in kwargs:
        raise ValueError("Parameter K (number of modeled topics) must be set, no default")
    default = default_parameters(int(np.atleast_1d(kwargs["K"])[0]))
    for k, v in default.items():
        kwargs.setdefault(k, v)
    out: Dict[str, List[Any]] = {}
    for key, val in kwargs.items():
        if isinstance(val, (list, tuple, np.ndarray, pd.Series)) and not isinstance(val, str):
            vals = list(val)
        else:
            vals = [val]
        if len(vals) != n:
            vals = [vals[i % len(vals)] for i in range(n)]
        out[key] = vals
    return out


def LDARep(docs: Mapping[str, np.ndarray] | Sequence[np.ndarray], vocab: Sequence[str], n: int = 100,
           seeds: Optional[Sequence[int]] = None, id: str = "LDARep", **kwargs: Any) -> LDARepObject:
    """R-style ``LDARep``: multiple independent collapsed-Gibbs LDA runs."""
    n = int(n)
    args = _param_list(n, **kwargs)
    if seeds is not None and isinstance(seeds, (int, np.integer)):
        seeds = [int(seeds)]
    if seeds is None or len(seeds) != n:
        seeds = list(np.random.default_rng().integers(1, 10_000_000, size=n))
    args["seed"] = [int(s) for s in seeds]
    ldas: Dict[str, LDAObject] = {}
    rows = []
    for i in range(n):
        param = {k: args[k][i] for k in args if k != "seed"}
        K = int(param["K"])
        alpha = float(param.get("alpha", 1.0 / K))
        eta = float(param.get("eta", 1.0 / K))
        num_iterations = int(param.get("num.iterations", param.get("num_iterations", 200)))
        lda = lda_collapsed_gibbs_sampler(docs, vocab, K=K, alpha=alpha, eta=eta,
                                          num_iterations=num_iterations, seed=int(args["seed"][i]))
        job_id = str(i + 1)
        ldas[job_id] = lda
        row = {"job.id": i + 1, "K": K, "alpha": alpha, "eta": eta,
               "num.iterations": num_iterations, "seed": int(args["seed"][i])}
        rows.append(row)
    return LDARepObject(id=id, lda=ldas, jobs=pd.DataFrame(rows))
