"""Rolling LDA and LDAPrototype-style topic modeling utilities."""
from .objects import (
    LDA, LDAObject, LDARepObject, PrototypeLDAObject, RollingLDAObject, TopicSimilarity,
    getAlpha, getAssignments, getChunks, getConsideredWords, getDates, getDocs,
    getDocument_expects, getDocument_sums, getEstimators, getEta, getID, getJob,
    getK, getLDA, getLog_likelihoods, getNum_iterations, getParam, getPrototype,
    getPrototypeID, getRelevantWords, getSimilarity, getTopics, getVocab,
    is_LDA, is_LDARep, is_PrototypeLDA, is_RollingLDA,
)
from .preprocessing import LDAprep, compute_word_counts, compute_topics_matrix_from_assignments, simple_tokenize
from .lda import LDARep, default_parameters, lda_collapsed_gibbs_sampler, rollinglda_gibbs_update
from .similarity import cosineTopics, jaccardTopics, jsTopics, rboTopics, topic_similarity_vector
from .prototype import LDAPrototype, SCLOP_pairwise, getPrototype_from_rep, mergeRepTopics, mergeTopics
from .rolling import RollingLDA, RollingLDAModel, updateRollingLDA, updateRollingLDA_one_step, rollinglda_one_step
from .io import save_model, load_model

RollingLDAModeler = RollingLDAModel

__all__ = [name for name in globals() if not name.startswith("_")]
