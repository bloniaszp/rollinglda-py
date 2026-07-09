"""Preprocessing helpers mirroring the tosca::LDAprep usage in rollinglda."""
from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np


def ensure_named_texts(texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]]) -> Dict[str, List[str]]:
    if isinstance(texts, Mapping):
        return {str(k): [str(t) for t in v] for k, v in texts.items()}
    return {str(i + 1): [str(t) for t in doc] for i, doc in enumerate(texts)}


def simple_tokenize(text: str) -> List[str]:
    """Minimal tokenizer for examples; serious use should pass pre-tokenized texts."""
    import re
    return re.findall(r"[A-Za-z0-9_]+", text.lower())


def compute_word_counts(texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]]) -> Tuple[List[str], np.ndarray]:
    """Equivalent to rollinglda::.computewordcounts.

    Returns sorted unique words and integer counts. R uses ``sort(unique(unlist(texts)))``.
    """
    named = ensure_named_texts(texts)
    c: Counter[str] = Counter()
    for doc in named.values():
        c.update(doc)
    words = sorted(c.keys())
    counts = np.asarray([c[w] for w in words], dtype=np.int64)
    return words, counts


def LDAprep(texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]], vocab: Sequence[str]) -> Dict[str, np.ndarray]:
    """Python equivalent of the tosca::LDAprep format used by rollinglda.

    Each returned document is a 2 x N integer matrix with 0-based word IDs in row 0 and
    token counts in row 1. Like the R tests expect, row 1 is all ones because tokens are
    expanded, not collapsed into bag counts.
    """
    named = ensure_named_texts(texts)
    idx = {w: i for i, w in enumerate(vocab)}
    out: Dict[str, np.ndarray] = {}
    for name, toks in named.items():
        ids = [idx[t] for t in toks if t in idx]
        if len(ids) == 0:
            out[name] = np.zeros((2, 0), dtype=np.int64)
        else:
            out[name] = np.vstack([np.asarray(ids, dtype=np.int64), np.ones(len(ids), dtype=np.int64)])
    return out


def select_vocab_from_counts(words: Sequence[str], counts: np.ndarray, *, vocab_abs: int = 5,
                             vocab_rel: float = 0.0, vocab_fallback: int = 100) -> List[str]:
    """Exact rollinglda vocabulary rule.

    R code:
    ``wc$words[wc$wordcounts > vocab.abs & wc$wordcounts > min(vocab.rel * sum(wc$wordcounts), vocab.fallback)]``
    """
    counts = np.asarray(counts, dtype=np.int64)
    threshold2 = min(float(vocab_rel) * float(counts.sum()), float(vocab_fallback))
    mask = (counts > int(vocab_abs)) & (counts > threshold2)
    return [w for w, keep in zip(words, mask) if bool(keep)]


def docs_token_count(doc: np.ndarray) -> int:
    return int(doc.shape[1])


def filter_docs_by_doc_abs(docs: Dict[str, np.ndarray], doc_abs: int) -> Dict[str, np.ndarray]:
    return {k: v for k, v in docs.items() if v.shape[1] > int(doc_abs)}


def compute_topics_matrix_from_assignments(assignments: Sequence[np.ndarray], docs: Sequence[np.ndarray] | Mapping[str, np.ndarray],
                                           K: int, vocab: Sequence[str]) -> np.ndarray:
    """Exact orientation of rollinglda::compute_topics_matrix_from_assignments.

    Returns K x V counts using assignments and the tokenized document matrices.
    """
    docs_list = list(docs.values()) if isinstance(docs, Mapping) else list(docs)
    topics = np.zeros((int(K), len(vocab)), dtype=np.int64)
    for a, d in zip(assignments, docs_list):
        z = np.asarray(a, dtype=np.int64)
        words = d[0].astype(np.int64)
        counts = d[1].astype(np.int64)
        if len(z) != len(words):
            raise ValueError("assignment length does not match document token count")
        for word, topic, count in zip(words, z, counts):
            topics[int(topic), int(word)] += int(count)
    return topics
