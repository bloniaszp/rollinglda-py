from rollinglda import RollingLDA, getChunks, getTopics, simple_tokenize

texts = {
    "d1": simple_tokenize("markets stocks inflation bank"),
    "d2": simple_tokenize("stocks bank economy growth"),
    "d3": simple_tokenize("hospital virus health vaccine"),
    "d4": simple_tokenize("virus vaccine hospital disease"),
    "d5": simple_tokenize("stocks inflation bank growth"),
    "d6": simple_tokenize("vaccine disease health hospital"),
}

dates = {
    "d1": "2020-01-01",
    "d2": "2020-01-10",
    "d3": "2020-02-01",
    "d4": "2020-04-01",
    "d5": "2020-04-10",
    "d6": "2020-07-01",
}

model = RollingLDA(
    texts=texts,
    dates=dates,
    chunks="quarter",
    memory="2 quarter",
    init="2020-03-31",
    K=2,
    type="lda",
    num_iterations=20,
    vocab_abs=0,
    vocab_fallback=0,
    random_state=42,
)

print(getChunks(model))
print(getTopics(model.lda))
