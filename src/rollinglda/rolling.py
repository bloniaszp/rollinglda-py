"""RollingLDA model fitting and update routines."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from .lda import LDARep, rollinglda_gibbs_update
from .objects import LDA, LDAObject, RollingLDAObject, getAlpha, getAssignments, getDates, getDocs, getEta, getK, getLDA, getNum_iterations, getVocab
from .preprocessing import LDAprep, compute_word_counts, compute_topics_matrix_from_assignments, ensure_named_texts, filter_docs_by_doc_abs, select_vocab_from_counts
from .prototype import LDAPrototype


def _as_date(x: Any) -> date:
    return pd.to_datetime(x).date()


def _parse_period(s: str) -> relativedelta:
    s = str(s).strip().lower()
    parts = s.split()
    if len(parts) == 1:
        n = 1
        unit = parts[0]
    else:
        n = int(parts[0])
        unit = parts[1]
    if unit.endswith("s"):
        unit = unit[:-1]
    if unit == "quarter":
        return relativedelta(months=3*n)
    if unit == "month":
        return relativedelta(months=n)
    if unit == "year":
        return relativedelta(years=n)
    if unit == "week":
        return relativedelta(weeks=n)
    if unit == "day":
        return relativedelta(days=n)
    raise ValueError(f"unsupported date period {s!r}")


def _seq_date(start: date, end: date, by: str) -> List[date]:
    delta = _parse_period(by)
    out: List[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur = cur + delta
    return out


def _resolve_chunks(chunks: Sequence[Any] | str, dates: pd.Series, init: Optional[Any] = None) -> List[date]:
    if isinstance(chunks, str):
        if init is None:
            raise ValueError("init is required when chunks is a character interval")
        if isinstance(init, (int, np.integer)):
            sorted_dates = sorted(list(dates))
            init_date = sorted_dates[int(init) - 1]
        else:
            init_date = _as_date(init)
        return _seq_date(init_date + timedelta(days=1), max(dates), chunks)
    return sorted([_as_date(c) for c in chunks])


def _resolve_memory(memory: Sequence[Any] | str | int, chunks: Sequence[date], dates: pd.Series) -> List[date]:
    if isinstance(memory, (int, np.integer)):
        tmp = sorted(list(dates), reverse=True)
        out = []
        for c in chunks:
            before = [d for d in tmp if d < c]
            out.append(before[int(memory) - 1])
        return out
    if isinstance(memory, str):
        delta = _parse_period(memory if any(ch.isdigit() for ch in memory) else f"1 {memory}")
        return [c - delta for c in chunks]
    return sorted([_as_date(m) for m in memory])


def _series_dates(texts: Mapping[str, Sequence[str]], dates: Mapping[str, Any] | Sequence[Any]) -> pd.Series:
    if isinstance(dates, Mapping):
        ser = pd.Series({str(k): _as_date(v) for k, v in dates.items()})
        ser = ser.reindex(list(texts.keys()))
    else:
        ser = pd.Series([_as_date(v) for v in dates], index=list(texts.keys()))
    if ser.isna().any():
        raise ValueError("dates must match all texts")
    return ser


def rollinglda_one_step_fitting(assignments: Sequence[np.ndarray], docs: Mapping[str, np.ndarray], vocab: Sequence[str],
                                n_init: int, K: int, alpha: float, eta: float, num_iterations: int,
                                seed: Optional[int] = None,
                                r_compatible_initial_counts: bool = True) -> Dict[str, Any]:
    res = rollinglda_gibbs_update(docs, vocab, K=K, alpha=alpha, eta=eta,
                                  num_iterations=num_iterations, assignments=assignments,
                                  n_init=n_init, seed=seed,
                                  r_compatible_initial_counts=r_compatible_initial_counts)
    docs_len = len(docs)
    return {
        "assignments": res["assignments"][n_init:docs_len],
        "document_sums": res["document_sums"][:, n_init:docs_len],
    }


def rollinglda_one_step(lda: LDAObject, docs: Mapping[str, np.ndarray], texts: Mapping[str, Sequence[str]],
                        vocab: Sequence[str], *, vocab_abs: int = 5, vocab_rel: float = 0,
                        vocab_fallback: int = 100, doc_abs: int = 0,
                        seed: Optional[int] = None,
                        r_compatible_initial_counts: bool = True) -> Dict[str, Any]:
    words, counts = compute_word_counts(texts)
    vocab_new = select_vocab_from_counts(words, counts, vocab_abs=vocab_abs,
                                         vocab_rel=vocab_rel, vocab_fallback=vocab_fallback)
    vocab_out = list(vocab)
    for w in vocab_new:
        if w not in vocab_out:
            vocab_out.append(w)
    docs_new = filter_docs_by_doc_abs(LDAprep(texts, vocab_out), doc_abs)
    n_docs_new = len(docs_new)
    n_docs_deleted = len(texts) - n_docs_new
    n_memory = len(docs)
    docs_all = {**dict(docs), **docs_new}
    rng = np.random.default_rng(seed)
    assignments_new_sampled = [rng.integers(0, getK(lda), size=d.shape[1], dtype=np.int64) for d in docs_new.values()]
    old_assignments = getAssignments(lda) or []
    assignments_for_memory = old_assignments[-n_memory:] if n_memory > 0 else []
    fit_res = rollinglda_one_step_fitting(assignments=list(assignments_for_memory) + assignments_new_sampled,
                                          docs=docs_all, vocab=vocab_out, n_init=n_memory,
                                          K=getK(lda), alpha=getAlpha(lda), eta=getEta(lda),
                                          num_iterations=getNum_iterations(lda), seed=seed,
                                          r_compatible_initial_counts=r_compatible_initial_counts)
    all_assignments = list(old_assignments) + list(fit_res["assignments"])
    if lda.document_sums is None:
        old_doc_sums = np.zeros((getK(lda), 0), dtype=np.int64)
    else:
        old_doc_sums = lda.document_sums
    document_sums = np.concatenate([old_doc_sums, fit_res["document_sums"]], axis=1)
    lda_out = LDA(param=dict(lda.param), assignments=all_assignments,
                  topics=None, document_sums=document_sums, vocab=vocab_out)
    return {"lda": lda_out, "docs": docs_all, "vocab": vocab_out,
            "n.docs.new": n_docs_new, "n.docs.deleted": n_docs_deleted,
            "n.memory": n_memory}


def RollingLDA(texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]], dates: Mapping[str, Any] | Sequence[Any],
               chunks: Sequence[Any] | str, memory: Sequence[Any] | str | int,
               *, vocab_abs: int = 5, vocab_rel: float = 0.0, vocab_fallback: int = 100,
               doc_abs: int = 0, memory_fallback: int = 0, init: Optional[Any] = None,
               type: str = "ldaprototype", id: Optional[str] = None,
               K: Optional[int] = None, alpha: Optional[float] = None, eta: Optional[float] = None,
               num_iterations: int = 200, n: int = 100, seeds: Optional[Sequence[int]] = None,
               random_state: Optional[int] = None,
               r_compatible_initial_counts: bool = True,
               **kwargs: Any) -> RollingLDAObject:
    """Fit a RollingLDA model, closely following ``rollinglda::RollingLDA``.

    Parameters use Python spellings for names containing dots in R; for example
    ``vocab_abs`` corresponds to R's ``vocab.abs`` and ``num_iterations`` to
    ``num.iterations``.
    """
    if K is None:
        raise ValueError("K must be supplied")
    type = type.lower()
    if type not in {"ldaprototype", "lda"}:
        raise ValueError("type must be 'ldaprototype' or 'lda'")
    if alpha is None: alpha = 1.0 / int(K)
    if eta is None: eta = 1.0 / int(K)
    if id is None:
        id = f"rolling-{type}"
    named_texts = ensure_named_texts(texts)
    date_ser = _series_dates(named_texts, dates)

    # Keep chronological order so the memory window is a suffix of the fitted documents.
    _order = sorted(named_texts.keys(), key=lambda k: (date_ser[k], str(k)))
    named_texts = {k: named_texts[k] for k in _order}
    date_ser = date_ser.reindex(_order)

    chunk_starts = _resolve_chunks(chunks, date_ser, init=init)
    mem_starts = _resolve_memory(memory, chunk_starts, date_ser)
    if len(mem_starts) != len(chunk_starts):
        raise ValueError("memory must resolve to same length as chunks")
    if any(m > c for m, c in zip(mem_starts, chunk_starts)):
        raise ValueError("all memory dates must not be greater than chunk starts")
    if sorted(chunk_starts) != list(chunk_starts):
        raise ValueError("chunks must be sorted")
    if sorted(mem_starts) != list(mem_starts):
        raise ValueError("memory must be sorted")
    if sum(date_ser < chunk_starts[0]) == 0:
        raise ValueError("initial model would have no texts")
    init_date = max(date_ser[date_ser < chunk_starts[0]])

    initial_texts = {k: v for k, v in named_texts.items() if date_ser[k] < chunk_starts[0]}
    words, counts = compute_word_counts(initial_texts)
    vocab = select_vocab_from_counts(words, counts, vocab_abs=vocab_abs,
                                     vocab_rel=vocab_rel, vocab_fallback=vocab_fallback)
    docs = filter_docs_by_doc_abs(LDAprep(initial_texts, vocab), doc_abs)
    if len(docs) < 2:
        raise ValueError("after preprocessing there must be at least two texts for the initial model")
    if type == "ldaprototype":
        proto = LDAPrototype(docs=docs, vocabLDA=vocab, n=n, seeds=seeds, K=K,
                             alpha=alpha, eta=eta, num_iterations=num_iterations, **kwargs)
        lda = getLDA(proto)
    else:
        rep = LDARep(docs=docs, vocab=vocab, n=1, seeds=seeds if seeds is not None else ([random_state] if random_state is not None else None),
                     K=K, alpha=alpha, eta=eta, num_iterations=num_iterations)
        lda = getLDA(rep)
    # Ensure vocab/doc names retained.
    lda.vocab = list(vocab)
    lda.doc_names = list(docs.keys())
    dates_modeled = date_ser.reindex(list(docs.keys()))
    chunks_df = pd.DataFrame([{
        "chunk.id": 0,
        "start.date": min(date_ser),
        "end.date": init_date,
        "memory": pd.NaT,
        "n": len(docs),
        "n.discarded": int(sum(date_ser < chunk_starts[0]) - len(docs)),
        "n.memory": np.nan,
        "n.vocab": len(vocab),
    }])
    res = RollingLDAObject(id=id, lda=lda, docs=docs, dates=dates_modeled,
                           vocab=list(vocab), chunks=chunks_df,
                           param={"vocab.abs": int(vocab_abs), "vocab.rel": float(vocab_rel),
                                  "vocab.fallback": int(vocab_fallback), "doc.abs": int(doc_abs)})

    remaining_texts = {k: v for k, v in named_texts.items() if date_ser[k] >= chunk_starts[0]}
    remaining_dates = date_ser[[k for k in remaining_texts.keys()]]
    chunk_ends = list(chunk_starts[1:]) + [max(date_ser) + timedelta(days=1)]
    for i, end in enumerate(chunk_ends):
        subset = {k: v for k, v in remaining_texts.items() if remaining_dates[k] < end}
        subset_dates = remaining_dates[[k for k in subset.keys()]]
        res = updateRollingLDA_one_step(res, subset, subset_dates, mem_starts[i],
                                        memory_fallback=memory_fallback,
                                        compute_topics=False, seed=random_state,
                                        r_compatible_initial_counts=r_compatible_initial_counts)
        remaining_texts = {k: v for k, v in remaining_texts.items() if remaining_dates[k] >= end}
        remaining_dates = remaining_dates[[k for k in remaining_texts.keys()]]
    # R computes topics once at the end of multi-step updates.
    res.lda.topics = compute_topics_matrix_from_assignments(res.lda.assignments or [], res.docs, getK(res.lda), res.vocab)
    res.lda.vocab = list(res.vocab)
    res.lda.doc_names = list(res.docs.keys())
    return res


def updateRollingLDA_one_step(x: RollingLDAObject, texts: Mapping[str, Sequence[str]], dates: pd.Series,
                              memory: Any, *, param: Optional[Dict[str, Any]] = None,
                              compute_topics: bool = True, memory_fallback: int = 0,
                              seed: Optional[int] = None,
                              r_compatible_initial_counts: bool = True) -> RollingLDAObject:
    if param is None:
        param = x.param
    memory_date = _as_date(memory)
    named_texts = ensure_named_texts(texts)
    date_ser = pd.Series(pd.to_datetime(dates).dt.date, index=dates.index) if not isinstance(dates.iloc[0] if len(dates) else date.today(), date) else dates
    if len(date_ser) == 0:
        return x
    dates_memory = getDates(x)
    if not any(dates_memory >= memory_date):
        if int(memory_fallback) > 0:
            memory_date = sorted(list(dates_memory), reverse=True)[int(memory_fallback) - 1]
        else:
            return x
    id_memory = list(dates_memory[dates_memory >= memory_date].index)
    docs_memory = getDocs(x, names=id_memory)
    n_memory = len(docs_memory)
    step_new = rollinglda_one_step(lda=getLDA(x), docs=docs_memory, texts=named_texts,
                                   vocab=getVocab(x), vocab_abs=param["vocab.abs"],
                                   vocab_rel=param["vocab.rel"], vocab_fallback=param["vocab.fallback"],
                                   doc_abs=param["doc.abs"], seed=seed,
                                   r_compatible_initial_counts=r_compatible_initial_counts)
    # dates for kept new docs only
    new_doc_names = list(step_new["docs"].keys())[n_memory:]
    dates_new = date_ser.reindex(new_doc_names)
    dates_out = pd.concat([getDates(x), dates_new])
    docs_out = {**getDocs(x, names=id_memory, inverse=True), **step_new["docs"]}
    chunks_new = pd.concat([x.chunks, pd.DataFrame([{
        "chunk.id": int(x.chunks["chunk.id"].max()) + 1,
        "start.date": min(date_ser),
        "end.date": max(date_ser),
        "memory": memory_date,
        "n": int(step_new["n.docs.new"]),
        "n.discarded": int(step_new["n.docs.deleted"]),
        "n.memory": int(n_memory),
        "n.vocab": len(step_new["vocab"]),
    }])], ignore_index=True)
    res = RollingLDAObject(id=x.id, lda=step_new["lda"], docs=docs_out, dates=dates_out,
                           vocab=step_new["vocab"], chunks=chunks_new,
                           param=dict(param))
    if compute_topics:
        res.lda.topics = compute_topics_matrix_from_assignments(res.lda.assignments or [], res.docs, getK(res.lda), res.vocab)
        res.lda.vocab = list(res.vocab)
        res.lda.doc_names = list(res.docs.keys())
    return res


def updateRollingLDA(x: RollingLDAObject, texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]],
                     dates: Mapping[str, Any] | Sequence[Any], chunks: Optional[Sequence[Any] | str] = None,
                     memory: Sequence[Any] | str | int = "1 quarter", *, param: Optional[Dict[str, Any]] = None,
                     compute_topics: bool = True, memory_fallback: int = 0,
                     seed: Optional[int] = None) -> RollingLDAObject:
    named_texts = ensure_named_texts(texts)
    date_ser = _series_dates(named_texts, dates)
    if chunks is None:
        chunk_starts = [min(date_ser)]
    elif isinstance(chunks, str):
        chunk_starts = _seq_date(min(date_ser), max(date_ser), chunks)
    else:
        chunk_starts = sorted([_as_date(c) for c in chunks])
    all_dates = pd.concat([getDates(x), date_ser])
    mem_starts = _resolve_memory(memory, chunk_starts, all_dates)
    if len(chunk_starts) == 1:
        return updateRollingLDA_one_step(x, named_texts, date_ser, mem_starts[0], param=param,
                                         compute_topics=compute_topics, memory_fallback=memory_fallback,
                                         seed=seed)
    res = x
    chunk_ends = list(chunk_starts[1:]) + [max(date_ser) + timedelta(days=1)]
    remaining_texts = dict(named_texts)
    remaining_dates = date_ser
    for i, end in enumerate(chunk_ends):
        subset = {k: v for k, v in remaining_texts.items() if remaining_dates[k] < end}
        subset_dates = remaining_dates[[k for k in subset.keys()]]
        res = updateRollingLDA_one_step(res, subset, subset_dates, mem_starts[i], param=param,
                                        compute_topics=False, memory_fallback=memory_fallback, seed=seed)
        remaining_texts = {k: v for k, v in remaining_texts.items() if remaining_dates[k] >= end}
        remaining_dates = remaining_dates[[k for k in remaining_texts.keys()]]
    if compute_topics:
        res.lda.topics = compute_topics_matrix_from_assignments(res.lda.assignments or [], res.docs, getK(res.lda), res.vocab)
        res.lda.vocab = list(res.vocab)
        res.lda.doc_names = list(res.docs.keys())
    return res


class RollingLDAModel:
    """Small estimator-style wrapper around the R-style ``RollingLDA`` function."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.result_: Optional[RollingLDAObject] = None

    def fit(self, texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]], dates: Mapping[str, Any] | Sequence[Any]) -> RollingLDAObject:
        self.result_ = RollingLDA(texts=texts, dates=dates, **self.kwargs)
        return self.result_

    def update(self, texts: Mapping[str, Sequence[str]] | Sequence[Sequence[str]], dates: Mapping[str, Any] | Sequence[Any], **kwargs: Any) -> RollingLDAObject:
        if self.result_ is None:
            raise RuntimeError("call fit before update")
        self.result_ = updateRollingLDA(self.result_, texts=texts, dates=dates, **kwargs)
        return self.result_
