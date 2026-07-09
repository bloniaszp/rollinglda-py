import json

import pandas as pd

from rollinglda import RollingLDA, getChunks

with open("examples/economy_texts.json", "r", encoding="utf-8") as f:
    economy_texts = json.load(f)

dates_df = pd.read_csv("examples/economy_dates.csv", dtype={"doc_id": str})
economy_dates = dict(zip(dates_df["doc_id"], dates_df["date"]))

roll_lda = RollingLDA(
    texts=economy_texts,
    dates=economy_dates,
    chunks="quarter",
    memory="3 quarter",
    init="2008-07-03",
    K=10,
    type="lda",
    seeds=42,
)

chunks = getChunks(roll_lda)

print("\n=== getChunks(roll_lda) ===")
print(chunks.to_string(index=False))

expected = pd.DataFrame(
    {
        "chunk.id": [0, 1, 2],
        "start.date": ["2007-01-01", "2008-07-05", "2008-10-04"],
        "end.date": ["2008-07-03", "2008-09-30", "2008-12-29"],
        "memory": [pd.NA, "2007-10-04", "2008-01-04"],
        "n": [470, 50, 54],
        "n.discarded": [2, 0, 0],
        "n.memory": [pd.NA, 204, 186],
        "n.vocab": [2691, 2720, 2814],
    }
)

cols = ["chunk.id", "start.date", "end.date", "memory", "n", "n.discarded", "n.memory", "n.vocab"]


def normalize(df):
    out = df[cols].copy()
    for c in ["start.date", "end.date", "memory"]:
        out[c] = pd.to_datetime(out[c], errors="coerce").dt.date.astype("string").fillna("NA")
    for c in ["chunk.id", "n", "n.discarded", "n.memory", "n.vocab"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64").astype("string").fillna("NA")
    return out

observed = normalize(chunks)
target = normalize(expected)

print("\n=== Expected output ===")
print(target.to_string(index=False))

print("\n=== Exact structural match ===")
print(observed.equals(target))

assert observed.equals(target), "RollingLDA chunk summary does not match the reference output."
