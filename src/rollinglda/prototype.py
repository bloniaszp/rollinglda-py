"""LDAPrototype workflow port.

This module mirrors the core ldaPrototype workflow:

1. run ``LDARep`` to generate independent LDA fits;
2. ``mergeRepTopics`` to combine topic matrices into a V x total_topics matrix;
3. ``jaccardTopics`` to get pairwise topic similarities;
4. ``SCLOP.pairwise`` to get run-to-run stability;
5. choose the run maximizing column sums of the SCLOP matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import squareform

from .lda import LDARep
from .objects import LDAObject, LDARepObject, PrototypeLDAObject, TopicSimilarity, getK, getLDA, getTopics
from .similarity import jaccardTopics


def _default_vocab(x: LDARepObject | Mapping[str, LDAObject] | LDAObject) -> List[str]:
    if isinstance(x, LDAObject):
        if x.vocab is None:
            raise ValueError("LDAObject has no vocab")
        return list(x.vocab)
    if isinstance(x, LDARepObject):
        first = next(iter(x.lda.values()))
    else:
        first = next(iter(x.values()))
    if first.vocab is None:
        raise ValueError("first LDAObject has no vocab")
    return list(first.vocab)


def mergeRepTopics(x: Optional[LDARepObject] = None, *, lda: Optional[Mapping[str, LDAObject]] = None,
                   vocab: Optional[Sequence[str]] = None, id: str = "LDARep",
                   progress: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Merge topic matrices from multiple LDA runs.

    Returns ``(topics, names)`` where topics has orientation V x total_topics.
    """
    if x is not None:
        lda = x.lda
        id = x.id
    if lda is None:
        raise ValueError("provide LDARepObject x or lda mapping")
    if vocab is None:
        vocab = _default_vocab(lda)
    vocab = list(vocab)
    word_index = {w: i for i, w in enumerate(vocab)}
    n_topics = sum(getTopics(l).shape[0] for l in lda.values())
    topics = np.zeros((len(vocab), n_topics), dtype=np.int64)
    names: List[str] = []
    counter = 0
    for run_idx, (run_name, model) in enumerate(lda.items()):
        ltopics = getTopics(model)
        lvocab = model.vocab or [str(i) for i in range(ltopics.shape[1])]
        indices = [(src_i, word_index[w]) for src_i, w in enumerate(lvocab) if w in word_index]
        K = ltopics.shape[0]
        for k in range(K):
            col = counter + k
            for src_i, dst_i in indices:
                topics[dst_i, col] = int(ltopics[k, src_i])
            names.append(f"{id}{run_name}.{k+1}")
        counter += K
    return topics, names


def mergeTopics(x: LDARepObject, vocab: Optional[Sequence[str]] = None, progress: bool = True) -> Tuple[np.ndarray, List[str]]:
    return mergeRepTopics(x, vocab=vocab, progress=progress)


def _symmetrize_lower(sims: np.ndarray) -> np.ndarray:
    m = np.asarray(sims, dtype=float).copy()
    if m.shape[0] != m.shape[1]:
        raise ValueError("sims must be square")
    for i in range(m.shape[0]):
        m[i, i] = 1.0
    lower = np.tril_indices(m.shape[0], -1)
    m[(lower[1], lower[0])] = m[lower]
    m = np.where(np.isnan(m), m.T, m)
    return m


@dataclass
class _Tree:
    indices: List[int]
    left: Optional["_Tree"] = None
    right: Optional["_Tree"] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def _scipy_node_to_tree(node) -> _Tree:
    if node.is_leaf():
        return _Tree(indices=[int(node.id)])
    left = _scipy_node_to_tree(node.get_left())
    right = _scipy_node_to_tree(node.get_right())
    return _Tree(indices=left.indices + right.indices, left=left, right=right)


def _disparity_sum(tree: _Tree, run_labels: Sequence[str], nruns: int) -> float:
    if tree.is_leaf:
        return (nruns - 1) / nruns
    labels = [run_labels[i] for i in tree.indices]
    uniq = list(dict.fromkeys(run_labels))
    counts = np.asarray([labels.count(u) for u in uniq], dtype=float)
    tab = np.zeros(nruns, dtype=float)
    tab[:len(counts)] = counts
    cluster_disp = np.mean(np.abs(tab - 1.0)) * tab.sum()
    split_disp = _disparity_sum(tree.left, run_labels, nruns) + _disparity_sum(tree.right, run_labels, nruns)  # type: ignore[arg-type]
    return float(min(cluster_disp, split_disp))


def _sclop_for_subset(sims_full: np.ndarray, names: Sequence[str], keep: Sequence[int]) -> float:
    names_sub = [names[i] for i in keep]
    run_labels = [n.split(".")[0] for n in names_sub]
    nruns = len(set(run_labels))
    if nruns < 2:
        return np.nan
    sims = _symmetrize_lower(sims_full[np.ix_(keep, keep)])
    dist = 1.0 - sims
    np.fill_diagonal(dist, 0.0)
    if len(keep) == 2:
        tree = _Tree(indices=[0, 1], left=_Tree([0]), right=_Tree([1]))
    else:
        Z = linkage(squareform(dist, checks=False), method="complete")
        tree = _scipy_node_to_tree(to_tree(Z))
    disp = _disparity_sum(tree, run_labels, nruns)
    return float(1.0 - (nruns / (nruns - 1.0)) * disp / len(keep))


def SCLOP_pairwise(sims: TopicSimilarity | np.ndarray, names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Compute pairwise S-CLOP similarities from a topic-similarity matrix.

    Topic names must use the format ``<run>.<topic>``.
    """
    if isinstance(sims, TopicSimilarity):
        names = sims.names
        mat = sims.sims
    else:
        if names is None:
            raise ValueError("names are required when passing a raw similarity matrix")
        mat = np.asarray(sims, dtype=float)
    names = list(names)
    runs = list(dict.fromkeys([n.split(".")[0] for n in names]))
    out = pd.DataFrame(np.nan, index=runs, columns=runs, dtype=float)
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            pats = (runs[i], runs[j])
            keep = [idx for idx, nm in enumerate(names) if nm.split(".")[0] in pats]
            val = _sclop_for_subset(mat, names, keep)
            out.iloc[j, i] = val
            out.iloc[i, j] = val
    return out


def getPrototype_from_rep(x: LDARepObject, *, vocab: Optional[Sequence[str]] = None,
                          limit_rel: float = 1/500, limit_abs: int = 10,
                          atLeast: int = 0, progress: bool = True,
                          keepTopics: bool = False, keepSims: bool = False,
                          keepLDAs: bool = False, sclop: Optional[pd.DataFrame] = None) -> PrototypeLDAObject:
    lda = x.lda
    if vocab is None:
        vocab = _default_vocab(x)
    topics = None
    topic_names = None
    sims_mat = None
    wordslimit = None
    wordsconsidered = None
    if sclop is None:
        topics_arr, topic_names_arr = mergeRepTopics(x, vocab=vocab, progress=progress)
        sim_obj = jaccardTopics(topics_arr, names=topic_names_arr, limit_rel=limit_rel,
                                limit_abs=limit_abs, atLeast=atLeast, progress=progress)
        sclop = SCLOP_pairwise(sim_obj)
        if keepTopics:
            topics = topics_arr
            topic_names = topic_names_arr
        if keepSims:
            sims_mat = sim_obj.sims
            wordslimit = sim_obj.wordslimit
            wordsconsidered = sim_obj.wordsconsidered
    col_sums = sclop.sum(axis=0, skipna=True)
    proto_run = str(int(col_sums.index[int(np.nanargmax(col_sums.values))].replace(x.id, ""))) if False else str(int(np.nanargmax(col_sums.values)) + 1)
    row_name = col_sums.index[int(np.nanargmax(col_sums.values))]
    if row_name in lda:
        proto_key = row_name
        protoid = int(row_name)
    else:
        suffix = row_name.replace(x.id, "")
        proto_key = suffix if suffix in lda else list(lda.keys())[int(np.nanargmax(col_sums.values))]
        protoid = int(proto_key)
    lda_out = dict(lda) if keepLDAs else {proto_key: lda[proto_key]}
    return PrototypeLDAObject(id=x.id, protoid=protoid, lda=lda_out, jobs=x.jobs.copy(),
                              param={"limit.rel": float(limit_rel), "limit.abs": int(limit_abs), "atLeast": int(atLeast)},
                              topics=topics, topic_names=topic_names, sims=sims_mat,
                              wordslimit=wordslimit, wordsconsidered=wordsconsidered, sclop=sclop)


def LDAPrototype(docs: Mapping[str, np.ndarray] | Sequence[np.ndarray], vocabLDA: Sequence[str],
                 vocabMerge: Optional[Sequence[str]] = None, n: int = 100,
                 seeds: Optional[Sequence[int]] = None, id: str = "LDARep",
                 limit_rel: float = 1/500, limit_abs: int = 10, atLeast: int = 0,
                 progress: bool = True, keepTopics: bool = False,
                 keepSims: bool = False, keepLDAs: bool = False, **kwargs: Any) -> PrototypeLDAObject:
    if vocabMerge is None:
        vocabMerge = vocabLDA
    rep = LDARep(docs=docs, vocab=vocabLDA, n=n, seeds=seeds, id=id, **kwargs)
    return getPrototype_from_rep(rep, vocab=vocabMerge, limit_rel=limit_rel,
                                 limit_abs=limit_abs, atLeast=atLeast, progress=progress,
                                 keepTopics=keepTopics, keepSims=keepSims, keepLDAs=keepLDAs)
