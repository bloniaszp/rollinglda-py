"""Data objects for LDA, LDAPrototype, and RollingLDA workflows.

Array orientation:

* topic matrices: K x V for an LDA object's ``topics`` field.
* merged topic matrices: V x total_topics for topic similarity functions.
* document_sums: K x D.
* assignments: list of integer arrays, one per document, using 0-based topic IDs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class LDAObject:
    param: Dict[str, Any] = field(default_factory=lambda: {
        "K": None, "alpha": None, "eta": None, "num.iterations": None
    })
    assignments: Optional[List[np.ndarray]] = None
    topics: Optional[np.ndarray] = None
    document_sums: Optional[np.ndarray] = None
    document_expects: Optional[np.ndarray] = None
    log_likelihoods: Optional[np.ndarray] = None
    vocab: Optional[List[str]] = None
    doc_names: Optional[List[str]] = None

    def __post_init__(self) -> None:
        self.__class_name__ = "LDA"
        if self.assignments is not None:
            self.assignments = [np.asarray(a, dtype=np.int64) for a in self.assignments]
        if self.topics is not None:
            self.topics = np.asarray(self.topics, dtype=np.int64)
        if self.document_sums is not None:
            self.document_sums = np.asarray(self.document_sums, dtype=np.int64)
        if self.document_expects is not None:
            self.document_expects = np.asarray(self.document_expects, dtype=np.int64)
        if self.log_likelihoods is not None:
            self.log_likelihoods = np.asarray(self.log_likelihoods, dtype=float)

    def __repr__(self) -> str:
        k = self.param.get("K")
        n_docs = None if self.document_sums is None else self.document_sums.shape[1]
        v = None if self.topics is None else self.topics.shape[1]
        return f"LDA Object(K={k}, documents={n_docs}, vocab={v})"


@dataclass
class LDARepObject:
    id: str
    lda: Dict[str, LDAObject]
    jobs: pd.DataFrame

    def __post_init__(self) -> None:
        self.__class_name__ = "LDARep"

    def __repr__(self) -> str:
        return f"LDARep Object {self.id!r} with {len(self.lda)} LDA runs"


@dataclass
class TopicSimilarity:
    sims: np.ndarray
    names: List[str]
    wordslimit: np.ndarray
    wordsconsidered: np.ndarray
    param: Dict[str, Any]

    def __post_init__(self) -> None:
        self.__class_name__ = "TopicSimilarity"
        self.sims = np.asarray(self.sims, dtype=float)
        self.wordslimit = np.asarray(self.wordslimit, dtype=np.int64)
        self.wordsconsidered = np.asarray(self.wordsconsidered, dtype=np.int64)

    def __repr__(self) -> str:
        return f"TopicSimilarity Object({self.sims.shape[0]} topics, type={self.param.get('type')!r})"


@dataclass
class PrototypeLDAObject:
    id: str
    protoid: int
    lda: Dict[str, LDAObject]
    jobs: pd.DataFrame
    param: Dict[str, Any]
    topics: Optional[np.ndarray] = None
    topic_names: Optional[List[str]] = None
    sims: Optional[np.ndarray] = None
    wordslimit: Optional[np.ndarray] = None
    wordsconsidered: Optional[np.ndarray] = None
    sclop: Optional[pd.DataFrame] = None

    def __post_init__(self) -> None:
        self.__class_name__ = "PrototypeLDA"

    def __repr__(self) -> str:
        return f"PrototypeLDA Object(id={self.id!r}, protoid={self.protoid})"


@dataclass
class RollingLDAObject:
    id: str
    lda: LDAObject
    docs: Dict[str, np.ndarray]
    dates: pd.Series
    vocab: List[str]
    chunks: pd.DataFrame
    param: Dict[str, Any]

    def __post_init__(self) -> None:
        self.__class_name__ = "RollingLDA"
        self.dates = pd.to_datetime(self.dates).dt.date if not isinstance(self.dates.index, pd.Index) else pd.Series(pd.to_datetime(self.dates).dt.date, index=self.dates.index)

    def __repr__(self) -> str:
        mn = min(self.dates) if len(self.dates) else None
        mx = max(self.dates) if len(self.dates) else None
        return f"RollingLDA Object {self.id!r}: {len(self.chunks)} chunks, texts {mn} to {mx}"


# Constructors ---------------------------------------------------------------

def LDA(x: Optional[Any] = None, *, param: Optional[Dict[str, Any]] = None,
        assignments: Optional[List[np.ndarray]] = None,
        topics: Optional[np.ndarray] = None,
        document_sums: Optional[np.ndarray] = None,
        document_expects: Optional[np.ndarray] = None,
        log_likelihoods: Optional[np.ndarray] = None,
        vocab: Optional[List[str]] = None,
        doc_names: Optional[List[str]] = None) -> LDAObject:
    """Construct an LDA object."""
    if isinstance(x, LDAObject):
        if param is None: param = dict(x.param)
        if assignments is None: assignments = x.assignments
        if topics is None: topics = x.topics
        if document_sums is None: document_sums = x.document_sums
        if document_expects is None: document_expects = x.document_expects
        if log_likelihoods is None: log_likelihoods = x.log_likelihoods
        if vocab is None: vocab = x.vocab
        if doc_names is None: doc_names = x.doc_names
    elif isinstance(x, Mapping):
        if param is None and "param" in x: param = dict(x["param"])
        if assignments is None: assignments = x.get("assignments")
        if topics is None: topics = x.get("topics")
        if document_sums is None: document_sums = x.get("document_sums")
        if document_expects is None: document_expects = x.get("document_expects")
        if log_likelihoods is None: log_likelihoods = x.get("log.likelihoods", x.get("log_likelihoods"))
        if vocab is None: vocab = x.get("vocab")
        if doc_names is None: doc_names = x.get("doc_names")
    if param is None:
        param = {"K": None, "alpha": None, "eta": None, "num.iterations": None}
    if "num_iterations" in param and "num.iterations" not in param:
        param["num.iterations"] = param.pop("num_iterations")
    return LDAObject(param=param, assignments=assignments, topics=topics,
                     document_sums=document_sums, document_expects=document_expects,
                     log_likelihoods=log_likelihoods, vocab=vocab, doc_names=doc_names)


def is_LDA(obj: Any) -> bool:
    return isinstance(obj, LDAObject)


def is_LDARep(obj: Any) -> bool:
    return isinstance(obj, LDARepObject)


def is_PrototypeLDA(obj: Any) -> bool:
    return isinstance(obj, PrototypeLDAObject)


def is_RollingLDA(obj: Any) -> bool:
    return isinstance(obj, RollingLDAObject)


# Getter functions ----------------------------------------------------------

def getTopics(x: Any) -> Optional[np.ndarray]:
    return x.topics


def getAssignments(x: LDAObject) -> Optional[List[np.ndarray]]:
    return x.assignments


def getDocument_sums(x: LDAObject) -> Optional[np.ndarray]:
    return x.document_sums


def getDocument_expects(x: LDAObject) -> Optional[np.ndarray]:
    return x.document_expects


def getLog_likelihoods(x: LDAObject) -> Optional[np.ndarray]:
    return x.log_likelihoods


def getParam(x: Any) -> Dict[str, Any]:
    return x.param


def getK(x: LDAObject) -> int:
    return int(x.param["K"])


def getAlpha(x: LDAObject) -> float:
    return float(x.param["alpha"])


def getEta(x: LDAObject) -> float:
    return float(x.param["eta"])


def getNum_iterations(x: LDAObject) -> int:
    return int(x.param["num.iterations"])


def getEstimators(x: LDAObject) -> Dict[str, np.ndarray]:
    topics = np.asarray(x.topics, dtype=float)
    docs = np.asarray(x.document_sums, dtype=float)
    alpha = getAlpha(x)
    eta = getEta(x)
    K = getK(x)
    V = topics.shape[1]
    phi = (topics + eta) / (topics.sum(axis=1, keepdims=True) + V * eta)
    theta = (docs + alpha) / (docs.sum(axis=0, keepdims=True) + K * alpha)
    return {"phi": phi, "theta": theta}


def getID(x: Any) -> str:
    return x.id


def getJob(x: LDARepObject | PrototypeLDAObject) -> pd.DataFrame:
    return x.jobs


def getLDA(x: Any, job: Optional[Sequence[int] | int | pd.DataFrame] = None,
           reduce: bool = True, all: bool = False) -> Any:
    if isinstance(x, LDAObject):
        return x
    if isinstance(x, PrototypeLDAObject):
        if all:
            return x.lda if not (reduce and len(x.lda) == 1) else next(iter(x.lda.values()))
        out = {str(x.protoid): x.lda[str(x.protoid)]}
        return next(iter(out.values())) if reduce else out
    if isinstance(x, RollingLDAObject):
        return x.lda
    if isinstance(x, LDARepObject):
        if job is None:
            ids = list(x.lda.keys())
        elif isinstance(job, pd.DataFrame):
            ids = [str(int(j)) for j in job["job.id"].to_list()]
        elif isinstance(job, (int, np.integer)):
            ids = [str(int(job))]
        else:
            ids = [str(int(j)) for j in job]
        out = {i: x.lda[i] for i in ids if i in x.lda}
        return next(iter(out.values())) if reduce and len(out) == 1 else out
    raise TypeError("getLDA expects LDAObject, LDARepObject, or PrototypeLDAObject")


def getPrototype(x: PrototypeLDAObject) -> LDAObject:
    return getLDA(x)


def getPrototypeID(x: PrototypeLDAObject) -> int:
    return x.protoid


def getSimilarity(x: TopicSimilarity) -> np.ndarray:
    return x.sims


def getRelevantWords(x: TopicSimilarity) -> np.ndarray:
    return x.wordslimit


def getConsideredWords(x: TopicSimilarity) -> np.ndarray:
    return x.wordsconsidered


def getDocs(x: RollingLDAObject, names: Optional[Sequence[str]] = None, inverse: bool = False) -> Dict[str, np.ndarray]:
    if names is None:
        return dict(x.docs)
    s = set(names)
    return {k: v for k, v in x.docs.items() if ((k in s) != inverse)}


def getDates(x: RollingLDAObject) -> pd.Series:
    return x.dates


def getVocab(x: RollingLDAObject | LDAObject) -> List[str]:
    if isinstance(x, RollingLDAObject):
        return x.vocab
    if x.vocab is None:
        raise ValueError("LDAObject has no vocab field")
    return x.vocab


def getChunks(x: RollingLDAObject) -> pd.DataFrame:
    return x.chunks.copy()
