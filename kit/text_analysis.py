"""Text analysis and figures. Runs on whatever results exist.

    python kit/text_analysis.py

Writes RESULTS/text_analysis/:
    word_map_<encoder>.csv/.png   2-D PCA map of the Kalshi word queries in each encoder's space, by word type
    neighbours.csv                10 nearest Kalshi words to marquee words, per encoder (public Kalshi words only)
    by_word_type.csv              Brier, skill and AUC by word type, new/recurring, threshold and (if RESULTS/word_categories.csv
                                  exists) category, for every model and the price (Kalshi test: contracts with a 1-h price)
    per_word.csv                  Brier per word (words with at least 20 Kalshi test contracts), every model and the price
    attention.csv                 where the head looks: share of attention on the previous call and on prepared remarks
    yearly_mentions.csv/.png      predicted vs actual mention rate by year for marquee words (2013-2026)
No transcript text is used or written: only Kalshi's public words, counts and model outputs.
"""
import os, glob
import numpy as np
import pandas as pd
from config import EMB, RESULTS, ENCODERS
from common import load
from metrics import brier, auc

OUT = os.path.join(RESULTS, "text_analysis")
os.makedirs(OUT, exist_ok=True)
MARQUEE = ["Tariff", "AI / Artificial Intelligence", "Inflation", "China", "Recession", "Headwind", "Tailwind", "Shutdown / Shut Down", "Nvidia"]
W = load("words").set_index("word_id")
S, K = load("contracts_synth"), load("contracts_kalshi")


def qpath(e):
    for p in (os.path.join(RESULTS, e, "embed", "queries.npy"), os.path.join(EMB, e, "queries.npy")):
        if os.path.exists(p):
            return p


encs = [e for e in ENCODERS if qpath(e)]
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

# 1. word maps and neighbours (Kalshi vocabulary only)
used = sorted(set(K.word_id))
nb_rows = []
for e in encs:
    Q = np.load(qpath(e)).astype(np.float32)[used]
    Qc = Q - Q.mean(0)
    u, s, vt = np.linalg.svd(Qc, full_matrices=False)
    xy = Qc @ vt[:2].T
    m = pd.DataFrame({"word_id": used, "x": xy[:, 0], "y": xy[:, 1], "word": W.loc[used, "title"].values, "word_type": W.loc[used, "word_type"].values})
    m.to_csv(os.path.join(OUT, f"word_map_{e}.csv"), index=False)
    if plt:
        fig, ax = plt.subplots(figsize=(7, 6))
        for wt, g in m.groupby("word_type"):
            ax.scatter(g.x, g.y, s=8, label=wt, alpha=0.7)
        for w in MARQUEE:
            r = m[m.word == w]
            if len(r):
                ax.annotate(w.split(" /")[0], (r.x.iloc[0], r.y.iloc[0]), fontsize=8)
        ax.set_title(ENCODERS[e]["label"] + ": Kalshi words (PCA of query embeddings)")
        ax.legend()
        fig.savefig(os.path.join(OUT, f"word_map_{e}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    titles = W.loc[used, "title"].values
    for w in MARQUEE:
        if w not in titles:
            continue
        i = list(titles).index(w)
        sims = Qn @ Qn[i]
        top = [j for j in np.argsort(-sims) if j != i][:10]
        nb_rows.append({"encoder": e, "word": w, "neighbours": " | ".join(titles[j] for j in top)})
pd.DataFrame(nb_rows).to_csv(os.path.join(OUT, "neighbours.csv"), index=False)

# 2. predictability by word category and per word. Models (3-seed averages): each encoder's main_full and, on Kalshi
#    test, main_full+price at 1 h; the lexical baseline; the Kalshi price 1 h before the call. skill = 1 - Brier / Brier of
#    the group's own base rate. On Kalshi test every model is scored on the contracts that have a 1-h price.
cp = os.path.join(RESULTS, "word_categories.csv")
CAT = pd.read_csv(cp).set_index("word_id").category if os.path.exists(cp) else None
cat_rows, word_rows, att_rows = [], [], []
Kt = K[(K.kalshi_split == "test") & K.price_1h.notna()].set_index("contract_id")
St = S[S.split == "test"].set_index("contract_id")
runs = [(ENCODERS[e]["label"], os.path.join(RESULTS, e, "main_full", "preds.parquet"), None) for e in encs]
runs += [(ENCODERS[e]["label"] + " + price", os.path.join(RESULTS, e, "main_full+price", "preds.parquet"), 1) for e in encs]
runs += [("Word history", os.path.join(RESULTS, "baselines", "lexical", "preds.parquet"), None),
         ("Word history + price", os.path.join(RESULTS, "baselines", "lexical+price", "preds.parquet"), 1)]
preds = []   # (model, set, frame with p and extras indexed by contract_id)
for name, f, hz in runs:
    if not os.path.exists(f):
        continue
    P = pd.read_parquet(f)
    if hz is not None:
        P = P[P.horizon == hz]
    for st in ("kalshi_test", "synth_test"):
        g = P[P.set == st]
        if len(g):
            preds.append((name, st, g.groupby("contract_id").mean(numeric_only=True)))
preds.append(("Kalshi price 1 h", "kalshi_test", Kt[["price_1h"]].rename(columns={"price_1h": "p"})))
for name, st, ex in preds:
    base = Kt if st == "kalshi_test" else St
    ex = ex.loc[ex.index.intersection(base.index)]
    d = base.loc[ex.index].assign(p=ex.p.values)
    d["word_type"] = W.loc[d.word_id.values, "word_type"].values
    d["history"] = np.where(d.any_last8 > 0, "said in last 8 calls", "new to the firm")
    d["threshold_type"] = np.where(d.threshold > 1, "count threshold", "said at least once")
    cols = ["word_type", "history", "threshold_type"]
    if CAT is not None:   # word categories (RESULTS/word_categories.csv: word_id, category)
        d["category"] = CAT.reindex(d.word_id.values).fillna("uncategorised").values
        cols.append("category")
    for col in cols:
        for k, gg in d.groupby(col):
            said = float(gg.y.mean())
            b = brier(gg.p, gg.y)
            cat_rows.append({"model": name, "set": st, "by": col, "group": k, "n": len(gg), "said": said, "brier": b,
                             "skill": 1 - b / (said * (1 - said)) if 0 < said < 1 else np.nan, "auc": auc(gg.p, gg.y)})
    if st == "kalshi_test":
        for w, gg in d.groupby("word_id"):
            if len(gg) >= 20:
                word_rows.append({"model": name, "word": W.loc[w, "title"], "n": len(gg), "said": float(gg.y.mean()), "brier": brier(gg.p, gg.y)})
    if "attn_pres" in ex.columns:
        for yv, gg in d.groupby("y"):
            att_rows.append({"model": name, "set": st, "said": int(yv), "attn_prev1": float(ex.loc[gg.index, "attn_prev1"].mean()),
                             "attn_pres": float(ex.loc[gg.index, "attn_pres"].mean()), "cos_max": float(ex.loc[gg.index, "cos_max"].mean())})
pd.DataFrame(cat_rows).to_csv(os.path.join(OUT, "by_word_type.csv"), index=False)
pd.DataFrame(word_rows).to_csv(os.path.join(OUT, "per_word.csv"), index=False)
pd.DataFrame(att_rows).to_csv(os.path.join(OUT, "attention.csv"), index=False)

# 3. yearly predicted vs actual mention rate for marquee words (hindsight runs give 2013-23, main runs 2025-26)
yr_rows = []
mids = set(W[W.title.isin(MARQUEE)].index)
for e in encs:
    for run, sets in (("hindsight_full", ["h_synth_test"]), ("main_full", ["synth_test"])):
        f = os.path.join(RESULTS, e, run, "preds.parquet")
        if not os.path.exists(f):
            continue
        P = pd.read_parquet(f)
        P = P[P.set.isin(sets)].groupby("contract_id").p.mean()
        d = S.set_index("contract_id").loc[P.index].assign(p=P.values)
        d = d[d.word_id.isin(mids)]
        for (w, y), gg in d.groupby(["word_id", "year"]):
            yr_rows.append({"encoder": e, "word": W.loc[w, "title"], "year": int(y), "n": len(gg), "actual": float(gg.y.mean()), "predicted": float(gg.p.mean())})
Y = pd.DataFrame(yr_rows)
Y.to_csv(os.path.join(OUT, "yearly_mentions.csv"), index=False)
if plt and len(Y):
    words = [w for w in MARQUEE if w in set(Y.word)][:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for ax, w in zip(axes.ravel(), words):
        g = Y[Y.word == w]
        act = g.groupby("year").actual.mean()
        ax.plot(act.index, act.values, "k-", lw=2, label="actual")
        for e, ge in g.groupby("encoder"):
            ax.plot(ge.year, ge.predicted, lw=1, label=ENCODERS[e]["label"])
        ax.set_title(w.split(" /")[0])
    axes.ravel()[0].legend(fontsize=7)
    fig.savefig(os.path.join(OUT, "yearly_mentions.png"), dpi=150, bbox_inches="tight")
print("text analysis written to", OUT, "| encoders with embeddings:", encs)
