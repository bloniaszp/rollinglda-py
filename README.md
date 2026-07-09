# rollinglda

Rolling Latent Dirichlet Allocation for temporally ordered text collections.

`rollinglda` is a Python package for fitting LDA-based topic models to document collections that evolve over time. It implements the RollingLDA update strategy of Rieger, Jentsch, and Rahnenführer (2021), together with LDAPrototype-style replicated-model selection utilities based on Rieger (2020). The package is designed for workflows where documents are observed sequentially and topic summaries should remain comparable across model updates.

## Methodological background

RollingLDA fits an initial LDA model and then updates the model over later time chunks. At each update, a memory window of previously modeled documents initializes the new fit, while the new documents in the current chunk are sampled under the current topic and vocabulary state. The vocabulary is monotonically expanded as new terms satisfy the vocabulary thresholds, so previously admitted words remain available in later chunks.

This package follows the RollingLDA algorithm described in:

> Rieger, J., Jentsch, C., & Rahnenführer, J. (2021). RollingLDA: An Update Algorithm of Latent Dirichlet Allocation to Construct Consistent Time Series from Textual Data. *Findings of the Association for Computational Linguistics: EMNLP 2021*, 2337–2347. <https://aclanthology.org/2021.findings-emnlp.201/>

The LDAPrototype-style utilities follow the replicated-LDA selection strategy described in:

> Rieger, J. (2020). ldaPrototype: A method in R to get a Prototype of multiple Latent Dirichlet Allocations. *Journal of Open Source Software*, 5(51), 2181. <https://doi.org/10.21105/joss.02181>

## Features

- collapsed-Gibbs LDA
- repeated LDA fitting with `LDARep`
- LDAPrototype-style selection using topic similarity and S-CLOP
- rolling updates over monthly, quarterly, yearly, or explicitly supplied chunk boundaries
- backward-looking memory windows
- fixed previous assignments by default, matching the efficient RollingLDA update variant
- monotonically growing vocabulary
- R-style getter functions, including `getChunks`, `getLDA`, `getTopics`, `getEstimators`, `getVocab`, and `getAssignments`
- topic similarity measures: Jaccard, cosine, Jensen-Shannon, rank-biased overlap, Manhattan, chi-squared, and Hellinger
- serialization helpers for fitted objects

## Installation

Create the package environment with mamba:

```bash
mamba env create -f environment.yml
mamba activate rollinglda-py
```

Install the package in editable mode:

```bash
python -m pip install -e .
```

Run the test suite:

```bash
python -m pytest
```

## Input format

Most modeling functions expect tokenized documents. A document collection can be supplied as a dictionary mapping document IDs to lists of tokens:

```python
texts = {
    "d1": ["market", "bank", "inflation"],
    "d2": ["hospital", "virus", "vaccine"],
}
```

Rolling models additionally require document dates:

```python
dates = {
    "d1": "2020-01-15",
    "d2": "2020-04-12",
}
```

The package includes a simple tokenizer for examples, but production workflows should usually perform their own preprocessing: lowercasing, tokenization, stopword removal, duplicate handling, and domain-specific vocabulary filtering.

## Quick start: RollingLDA

```python
from rollinglda import RollingLDA, getChunks, getLDA, getTopics, simple_tokenize

texts = {
    "d1": simple_tokenize("markets stocks inflation bank"),
    "d2": simple_tokenize("stocks bank economy growth"),
    "d3": simple_tokenize("hospital virus health vaccine"),
    "d4": simple_tokenize("virus vaccine hospital disease"),
}

dates = {
    "d1": "2020-01-01",
    "d2": "2020-01-10",
    "d3": "2020-04-01",
    "d4": "2020-04-10",
}

model = RollingLDA(
    texts=texts,
    dates=dates,
    chunks="quarter",
    memory="2 quarter",
    init="2020-03-31",
    K=2,
    type="lda",
    num_iterations=50,
    vocab_abs=0,
    vocab_fallback=0,
    random_state=42,
)

print(getChunks(model))

lda = getLDA(model)
topic_word_counts = getTopics(lda)
```

`getChunks(model)` reports the fitted time chunks, memory start dates, number of modeled documents, discarded documents, memory documents, and vocabulary size at each update.

## Reproducing the RollingLDA README example

The repository includes a Python reproduction of the original R package README example using the Wikinews economy data.

```bash
python -u examples/check_readme_equivalent.py
```

The expected chunk summary is:

```text
 chunk.id start.date   end.date     memory   n  n.discarded  n.memory  n.vocab
        0 2007-01-01 2008-07-03        NA 470            2        NA     2691
        1 2008-07-05 2008-09-30 2007-10-04  50            0       204     2720
        2 2008-10-04 2008-12-29 2008-01-04  54            0       186     2814
```

A successful run prints:

```text
=== Exact structural match ===
True
```

This check verifies structural parity with the reference RollingLDA example: chunk boundaries, memory windows, document counts, discarded-document counts, memory-document counts, and vocabulary growth. Topic assignments and topic-word rankings are stochastic and are not expected to be bit-identical to the R implementation under the same seed because the Python and R/C samplers use different random-number streams.

## Quick start: LDAPrototype-style model selection

`LDAPrototype` selects a representative LDA from a set of replicated LDA fits. The selected model is the run with the strongest average similarity to the other runs according to the chosen topic-similarity workflow.

```python
from rollinglda import (
    LDAprep,
    LDARep,
    mergeTopics,
    jaccardTopics,
    SCLOP_pairwise,
    getPrototype_from_rep,
    getLDA,
)

texts = {
    "d1": ["bank", "market", "stock"],
    "d2": ["hospital", "virus", "health"],
    "d3": ["bank", "inflation", "market"],
    "d4": ["vaccine", "virus", "health"],
}

vocab = sorted({token for doc in texts.values() for token in doc})
docs = LDAprep(texts, vocab)

reps = LDARep(
    docs=docs,
    vocab=vocab,
    n=4,
    K=2,
    seeds=[1, 2, 3, 4],
)

topics, names = mergeTopics(reps, vocab=vocab)
jaccard = jaccardTopics(topics, names=names)
sclop = SCLOP_pairwise(jaccard)
prototype = getPrototype_from_rep(reps, sclop=sclop)

selected_lda = getLDA(prototype)
```

The shortcut function `LDAPrototype` can be used when no intermediate objects are needed:

```python
from rollinglda import LDAPrototype, getLDA

result = LDAPrototype(
    docs=docs,
    vocabLDA=vocab,
    n=4,
    K=2,
    seeds=[1, 2, 3, 4],
)

selected_lda = getLDA(result)
```

## Inspecting fitted models

The package follows the getter-oriented style of the R packages where practical.

```python
from rollinglda import (
    getAssignments,
    getChunks,
    getEstimators,
    getK,
    getLDA,
    getTopics,
    getVocab,
)

lda = getLDA(model)

print(getK(lda))
print(getChunks(model))
print(getVocab(model)[:20])

estimators = getEstimators(lda)
phi = estimators["phi"]      # topic-word distributions
theta = estimators["theta"]  # document-topic distributions
assignments = getAssignments(lda)
topics = getTopics(lda)
```

## Working with a real corpus

A typical workflow is:

1. preprocess documents externally;
2. store one tokenized document per row;
3. provide a document identifier, date, and whitespace-separated token string;
4. fit a rolling model with an initial period, chunk cadence, and memory window.

Example CSV format:

```text
doc_id,date,tokens
d1,2020-01-01,market bank inflation
d2,2020-04-01,hospital virus vaccine
```

Example loader:

```python
import pandas as pd
from rollinglda import RollingLDA, getChunks

df = pd.read_csv("corpus.csv")
texts = {
    str(row.doc_id): str(row.tokens).split()
    for row in df.itertuples(index=False)
}
dates = {
    str(row.doc_id): str(row.date)
    for row in df.itertuples(index=False)
}

model = RollingLDA(
    texts=texts,
    dates=dates,
    chunks="quarter",
    memory="3 quarter",
    init="2020-12-31",
    K=20,
    type="ldaprototype",
    n=25,
    alpha=1 / 20,
    eta=1 / 20,
    num_iterations=200,
    seeds=list(range(25)),
)

print(getChunks(model))
```

For large corpora, start with a smaller `K`, fewer prototype replications, and fewer Gibbs iterations while checking preprocessing and chunk construction. Increase these settings only after the data pipeline is stable.

## Similarity measures

The package implements topic-similarity functions used in LDAPrototype-style model selection and RollingLDA diagnostics:

```python
from rollinglda import (
    cosineTopics,
    jaccardTopics,
    jsTopics,
    rboTopics,
    manhattan_similarity,
    chi2_similarity,
    hellinger_similarity,
)
```

For temporal topic monitoring, cosine similarity is often useful for comparing the same topic across adjacent time intervals. Other distributional similarities can be used when the application requires a different sensitivity to changes in high-frequency or low-frequency terms.

## Compatibility notes

This package is a Python implementation of the RollingLDA and LDAPrototype workflows, not a binary wrapper around the original R packages. The public API mirrors the R function names where practical, but some Python conventions are used for packaging, data structures, and serialization.

Validated parity currently includes the official RollingLDA README chunk summary. Stochastic internals are not expected to be bit-identical to R because random-number generation and sampler implementation details differ.

## Citation

If you use this package, cite the methodological sources for RollingLDA and LDAPrototype.

```bibtex
@inproceedings{rieger2021rollinglda,
  title = {RollingLDA: An Update Algorithm of Latent Dirichlet Allocation to Construct Consistent Time Series from Textual Data},
  author = {Rieger, Jonas and Jentsch, Carsten and Rahnenfuehrer, Joerg},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2021},
  pages = {2337--2347},
  year = {2021},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2021.findings-emnlp.201/}
}

@article{rieger2020ldaprototype,
  title = {{ldaPrototype}: A method in {R} to get a Prototype of multiple Latent Dirichlet Allocations},
  author = {Rieger, Jonas},
  journal = {Journal of Open Source Software},
  volume = {5},
  number = {51},
  pages = {2181},
  year = {2020},
  doi = {10.21105/joss.02181},
  url = {https://doi.org/10.21105/joss.02181}
}
```

## References

- Rieger, J., Jentsch, C., & Rahnenführer, J. (2021). RollingLDA: An Update Algorithm of Latent Dirichlet Allocation to Construct Consistent Time Series from Textual Data. *Findings of the Association for Computational Linguistics: EMNLP 2021*, 2337–2347. <https://aclanthology.org/2021.findings-emnlp.201/>
- Rieger, J. (2020). ldaPrototype: A method in R to get a Prototype of multiple Latent Dirichlet Allocations. *Journal of Open Source Software*, 5(51), 2181. <https://doi.org/10.21105/joss.02181>
- Rieger, J., Rahnenführer, J., & Jentsch, C. (2020). Improving Latent Dirichlet Allocation: On Reliability of the Novel Method LDAPrototype. *Natural Language Processing and Information Systems*, LNCS 12089, 118–125.
- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation. *Journal of Machine Learning Research*, 3, 993–1022.

## Related software

- [rollinglda](https://github.com/JonasRieger/rollinglda): original R package implementing RollingLDA.
- [ldaPrototype](https://github.com/JonasRieger/ldaPrototype): original R package implementing LDAPrototype model selection.
- [lda](https://CRAN.R-project.org/package=lda): R collapsed-Gibbs LDA implementation used by the original packages.
- [tm](https://CRAN.R-project.org/package=tm), [quanteda](https://quanteda.io/), and [tosca](https://github.com/Docma-TU/tosca): R text preprocessing and content-analysis packages used in related topic-modeling workflows.
- [topicmodels](https://CRAN.R-project.org/package=topicmodels), [stm](https://www.structuraltopicmodel.com/), and [MALLET](https://mimno.github.io/Mallet/): related topic-modeling software.

## Contributing

Bug reports, documentation improvements, and feature requests are welcome through the issue tracker. Pull requests should include tests for new behavior where possible.

## License

This package is distributed under GPL-3.0-or-later.
