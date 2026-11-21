"""Make a small fake data package with the real schemas (no licensed content) to test the kit end to end.

    NM_DATA=/tmp/nm_fake/data python kit/tests/make_fake_data.py
"""
import os, json
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, FEATS, HORIZONS

rng = np.random.default_rng(0)
os.makedirs(DATA, exist_ok=True)
vocab = ["tariff", "inflation", "AI / Artificial Intelligence", "China", "headwind", "pricing", "Optimus", "robotaxi", "drive-thru",
         "Fleet (3+ times)", "cloud", "GLP-1", "loyalty", "recession", "dividend", "buyback"]
W = pd.DataFrame({"word_id": np.arange(len(vocab)), "title": vocab, "threshold": [3 if "3+" in v else 1 for v in vocab],
                  "alternatives": vocab, "query": [f"What can you tell us about {v.split(' (')[0]}?" for v in vocab],
                  "n_companies": rng.integers(1, 40, len(vocab))})
W["word_type"] = np.where(W.n_companies >= 10, "shared", np.where(W.n_companies >= 2, "some", "one_company"))
W.to_parquet(f"{DATA}/words.parquet", index=False)
firms = 12
calls = []
tid = 1000
for c in range(firms):
    dates = pd.date_range("2008-01-15", "2026-10-15", freq="QS") + pd.Timedelta(days=int(rng.integers(0, 40)))
    prev = [-1, -1]
    for d in dates:
        calls.append({"transcriptid": tid, "companyid": c, "firm": f"KXF{c}", "call_dt": d, "year": d.year, "prev1": prev[0], "prev2": prev[1],
                      "is_kalshi_firm": True})
        prev = [tid, prev[0]]
        tid += 1
C = pd.DataFrame(calls)
C.to_parquet(f"{DATA}/calls.parquet", index=False)
# passages with a planted signal: a call mentions a word in a passage when the word is "hot" for the firm
words_txt = ["revenue grew", "margins", "outlook", "demand", "costs", "customers"]
P, S = [], []
hot = rng.random((firms, len(vocab))) < 0.3
for r in C.itertuples():
    n = int(rng.integers(5, 12))
    for j in range(n):
        txt = " ".join(rng.choice(words_txt, 20))
        if j < 3:
            for w in np.flatnonzero(hot[r.companyid]):
                if rng.random() < 0.5:
                    txt += " " + vocab[w].split(" /")[0]
        P.append({"transcriptid": r.transcriptid, "seq": j, "section": "pres" if j < n // 2 else "qa", "n_words": len(txt.split()), "text": txt})
P = pd.DataFrame(P)
P.insert(0, "passage_id", np.arange(len(P)))
P.to_parquet(f"{DATA}/passages.parquet", index=False)
cid = 0
for r in C[C.prev1 >= 0].itertuples():
    for w in range(len(vocab)):
        pr = 0.6 if hot[r.companyid, w] else 0.08
        cnt = int(rng.poisson(3 * pr * 2)) if rng.random() < pr else 0
        f = {k: float(rng.random()) for k in FEATS}
        f["said_last"] = int(hot[r.companyid, w] and rng.random() < 0.7)
        f["count_threshold"] = int(W.threshold[w] > 1)
        y = int(cnt >= W.threshold[w])
        split = "train" if r.call_dt < pd.Timestamp("2024-01-01") else ("val" if r.call_dt < pd.Timestamp("2025-01-01") else "test")
        s12 = "train" if r.call_dt < pd.Timestamp("2012-01-01") else ("val" if r.call_dt < pd.Timestamp("2013-01-01") else ("test" if r.call_dt < pd.Timestamp("2024-01-01") else ""))
        S.append({"contract_id": cid, "transcriptid": r.transcriptid, "companyid": r.companyid, "firm": r.firm, "call_dt": r.call_dt, "year": r.year,
                  "prev1": r.prev1, "prev2": r.prev2, "word_id": w, "threshold": int(W.threshold[w]), "firm_word": 1, "y_count": cnt, "y": y,
                  **f, "split": split, "split_2012": s12})
        cid += 1
S = pd.DataFrame(S)
S.to_parquet(f"{DATA}/contracts_synth.parquet", index=False)
K = S[S.call_dt >= pd.Timestamp("2025-02-01")].copy()
K = K.rename(columns={"contract_id": "synth_contract_id", "y_count": "y_count_transcript"})
K.insert(0, "contract_id", np.arange(len(K)))
K["ticker"] = ["T%d" % i for i in range(len(K))]
K["event"] = K.firm + "-" + K.transcriptid.astype(str)
K["y_transcript"] = K.y
for h in HORIZONS:
    noise = rng.normal(0, 0.15, len(K))
    mid = np.clip(0.15 + 0.7 * K.y.values + noise, 0.02, 0.98)
    if h > 48:
        mid[:] = np.nan
    K[f"price_{h}h"], K[f"bid_{h}h"], K[f"ask_{h}h"] = mid, np.clip(mid - 0.02, 0.01, 0.99), np.clip(mid + 0.02, 0.01, 0.99)
K["kalshi_split"] = np.where(K.call_dt < pd.Timestamp("2026-04-01"), "train", "test")
K["new_word"] = (K.any_last8 < 0.5).astype(int)
K["volume"] = 1000.0
K = K.merge(W[["word_id", "word_type"]], on="word_id")
K.to_parquet(f"{DATA}/contracts_kalshi.parquet", index=False)
json.dump({"built": "fake"}, open(f"{DATA}/DATA_CARD.json", "w"))
print("fake data:", len(C), "calls,", len(P), "passages,", len(S), "synthetic,", len(K), "Kalshi contracts in", DATA)
