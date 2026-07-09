# Implementation notes

## Model fitting

The LDA sampler uses the collapsed-Gibbs full conditional

```text
(n_mk + alpha) * (n_kv + eta) / (n_k + V * eta)
```

where `n_mk` is the document-topic count, `n_kv` is the topic-word count, `n_k` is the topic total, and `V` is the vocabulary size.

## Rolling updates

Rolling updates keep previously fitted documents fixed by default. For each new chunk, documents in the memory window provide the topic state used to initialize the update. Documents are ordered chronologically so the memory window corresponds to the suffix of the fitted document sequence.

## Compatibility notes

The public API keeps the main function names used in the R workflow where they are valid Python identifiers. R arguments containing dots use underscores in Python, for example `vocab.abs` becomes `vocab_abs`.

Exact topic assignments are stochastic. The Python implementation uses NumPy random-number streams, so identical seeds do not imply identical Markov-chain trajectories to the R/C implementation.
