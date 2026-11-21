"""Model + price: better combiners and trading rules. Every choice is made on Kalshi train.

    python kit/price_plus.py brier      # combiners: blocked CV on Kalshi train, then Kalshi test
    python kit/price_plus.py trading    # trading rules on the selected combiners

Design. For each horizon h (168 h ... 1 h before the call) a combiner maps what is known at h to P(word said): the
market's price, bid and ask at h and its move since the previous horizon; the four 2023 encoders' main_full
probabilities (10-seed ensembles, results/seeds10/); the word-history features and the word-history baseline. The
encoders' heads never saw a Kalshi contract, so their Kalshi-train predictions are out of sample. Candidates (and their
regularisation) are compared by 5-fold blocked cross-validation on the Kalshi train contracts (calls Feb 2025 - Mar 2026;
folds = consecutive blocks of events), out-of-fold Brier averaged over horizons. The Kalshi test contracts (calls Apr -
Nov 2026) are scored once, for every candidate; the selected candidates are marked. A market-only combiner with the same
flexibility (no text) is the fair reference for what the text adds.
Trading rules are chosen the same way, on the out-of-fold Kalshi-train probabilities, and then applied to test.
Writes RESULTS/price_plus/. No transcript text is read.
"""
import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from config import RESULTS, FEATS, N_BOOT
from common import load
from metrics import brier, auc, _boot_weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

warnings.filterwarnings("ignore")
PART = sys.argv[1] if len(sys.argv) > 1 else "brier"
OUT = os.path.join(RESULTS, "price_plus")
os.makedirs(OUT, exist_ok=True)
HZ = [168, 96, 72, 48, 24, 12, 1]
PREV = {168: None, 96: 168, 72: 96, 48: 72, 24: 48, 12: 24, 1: 12}
ENCS = ["nolbert_calls_2023", "finbert_calls_2023", "deberta_calls_2023", "chronobert_calls_2023"]
FOLDS = 5


def lg(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


K = load("contracts_kalshi").set_index("contract_id")
for e in ENCS:
    P = pd.read_parquet(os.path.join(RESULTS, "seeds10", e, "main_full", "preds.parquet"), columns=["set", "contract_id", "p"])
    K["p_" + e] = P[P.set.isin(["kalshi_train", "kalshi_test"])].groupby("contract_id").p.mean()
L = pd.read_parquet(os.path.join(RESULTS, "baselines", "lexical", "preds.parquet"), columns=["set", "contract_id", "p"])
K["p_lex"] = L[L.set.isin(["kalshi_train", "kalshi_test"])].groupby("contract_id").p.mean()
assert K[[f"p_{e}" for e in ENCS] + ["p_lex"]].notna().all().all(), "missing model predictions"

# folds: consecutive blocks of Kalshi-train events in call order
ev = K[K.kalshi_split == "train"].groupby("event").call_dt.min().sort_values()
FOLD_OF = {e: i for i, block in enumerate(np.array_split(ev.index.values, FOLDS)) for e in block}


def frame(h):
    d = K[K[f"price_{h}h"].notna()].copy()
    d[FEATS] = d[FEATS].fillna(0.0)
    d["zp"] = lg(d[f"price_{h}h"])
    bid, ask = d[f"bid_{h}h"], d[f"ask_{h}h"]
    q = bid.notna() & ask.notna() & (ask > bid)
    d["quoted"] = q.astype(float)
    d["spread"] = np.where(q, ask - bid, 0.10)          # unquoted: a wide spread
    d["zmid"] = np.where(q, lg((bid + ask) / 2), d.zp)
    if PREV[h]:
        m = lg(d[f"price_{PREV[h]}h"])
        d["move"] = np.where(d[f"price_{PREV[h]}h"].notna(), d.zp - m, 0.0)
        d["has_move"] = d[f"price_{PREV[h]}h"].notna().astype(float)
    else:
        d["move"], d["has_move"] = 0.0, 0.0
    for e in ENCS:
        d["z_" + e] = lg(d["p_" + e])
    d["z_lex"] = lg(d.p_lex)
    d["z_ens"] = d[["z_" + e for e in ENCS]].mean(1)
    d["gap"] = d.z_ens - d.zp
    d["gap_x_spread"] = d.gap * d.spread
    d["gap_x_quoted"] = d.gap * d.quoted
    d["fold"] = d.event.map(FOLD_OF).fillna(-1).astype(int)
    return d


TXT = ["z_" + e for e in ENCS]
MKT = ["zp", "zmid", "spread", "quoted", "move", "has_move"]
HIST = FEATS + ["z_lex"]
INC = {"zp", "zmid", "z_ens", "z_lex", *TXT}           # monotone (increasing) inputs for the boosted trees
LR = [("C=0.01", 0.01), ("C=0.1", 0.1), ("C=1", 1.0)]
GB = [("leaves4", dict(num_leaves=4, n_estimators=150, learning_rate=0.05)),
      ("leaves8", dict(num_leaves=8, n_estimators=300, learning_rate=0.03))]
# name: (features, kind, uses text)
CAND = {
    "price":                         (["zp"], "lr", False),
    "market":                        (MKT, "lr", False),
    "market+history":                (MKT + HIST, "lr", False),
    "gbm: market+history":           (MKT + HIST, "gbm", False),
    "NoLBERT + price":               (["zp", "z_nolbert_calls_2023"], "lr", True),
    "FinBERT + price":               (["zp", "z_finbert_calls_2023"], "lr", True),
    "4-encoder average + price":     (["zp", "z_ens"], "lr", True),
    "4 encoders + price":            (["zp"] + TXT, "lr", True),
    "average + market":              (MKT + ["z_ens", "gap_x_spread", "gap_x_quoted"], "lr", True),
    "average + market + history":    (MKT + HIST + ["z_ens", "gap_x_spread", "gap_x_quoted"], "lr", True),
    "gbm: average + market + history": (MKT + HIST + ["z_ens"], "gbm", True),
}


def model(kind, par, feats):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=par, max_iter=2000))
    mono = [1 if f in INC else 0 for f in feats]
    return lgb.LGBMClassifier(min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=5.0, monotone_constraints=mono, verbose=-1, random_state=0, **par)


def fit_predict(d, feats, kind, par):
    """Out-of-fold predictions on Kalshi train and predictions on test from a fit on all of train."""
    tr, te = d[d.kalshi_split == "train"], d[d.kalshi_split == "test"]
    oof = pd.Series(np.nan, index=tr.index)
    for k in range(FOLDS):
        a, b = tr[tr.fold != k], tr[tr.fold == k]
        if len(b) == 0 or a.y.nunique() < 2:
            continue
        m = model(kind, par, feats).fit(a[feats].values, a.y.values)
        oof.loc[b.index] = m.predict_proba(b[feats].values)[:, 1]
    m = model(kind, par, feats).fit(tr[feats].values, tr.y.values)
    return oof, pd.Series(m.predict_proba(te[feats].values)[:, 1], index=te.index)


def paired(a, b, y, ev, n_boot=N_BOOT):
    """Brier(a) - Brier(b) with an event-clustered bootstrap interval and two-sided p."""
    qa, qb = (a - y) ** 2, (b - y) ** 2
    d0 = qa.mean() - qb.mean()
    bt = np.array([((w * qa).sum() - (w * qb).sum()) / w.sum() for w in _boot_weights(ev, n_boot, 0)])
    return d0, np.percentile(bt, 2.5), np.percentile(bt, 97.5), float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))


if PART == "brier":
    cv_rows, preds = [], []
    for h in HZ:
        d = frame(h)
        ytr = d[d.kalshi_split == "train"].y.values
        for name, (feats, kind, txt) in CAND.items():
            grid = LR if kind == "lr" else GB
            if name == "price":
                grid = [("C=1", 1.0)]
            for vname, par in grid:
                oof, pte = fit_predict(d, feats, kind, par)
                ok = oof.notna().values
                cv_rows.append({"horizon": h, "candidate": name, "variant": vname, "text": txt, "n_train": int(ok.sum()),
                                "cv_brier": brier(oof.values[ok], ytr[ok])})
                preds.append(pd.DataFrame({"horizon": h, "candidate": name, "variant": vname, "contract_id": oof.index, "set": "train_oof", "q": oof.values}))
                preds.append(pd.DataFrame({"horizon": h, "candidate": name, "variant": vname, "contract_id": pte.index, "set": "test", "q": pte.values}))
        print(f"{h:>4} h: {len(d)} priced contracts ({(d.kalshi_split == 'train').sum()} train)", flush=True)
    CV = pd.DataFrame(cv_rows)
    PR = pd.concat(preds, ignore_index=True)
    # each candidate's variant chosen per horizon on CV; candidates ranked by mean CV Brier over horizons
    best_v = CV.loc[CV.groupby(["horizon", "candidate"]).cv_brier.idxmin()]
    score = best_v.groupby("candidate").cv_brier.mean().sort_values()
    txt = {n for n, v in CAND.items() if v[2]}
    sel = {"text": score[[c for c in score.index if c in txt]].index[0],
           "market": score[[c for c in score.index if c not in txt and c != "price"]].index[0]}
    json.dump({"selected": sel, "cv_score": score.to_dict(),
               "variants": {f"{r.candidate}|{r.horizon}": r.variant for r in best_v.itertuples()}}, open(os.path.join(OUT, "selection.json"), "w"), indent=1)
    CV.to_csv(os.path.join(OUT, "cv_brier.csv"), index=False)
    keep = best_v[["horizon", "candidate", "variant"]]
    PR = PR.merge(keep, on=["horizon", "candidate", "variant"])
    PR.to_parquet(os.path.join(OUT, "preds.parquet"), index=False)
    # test: every candidate vs the price alone, and the selected text combiner vs the selected market-only one
    rows = []
    Kt = K[K.kalshi_split == "test"]
    for h in HZ:
        T = PR[(PR.horizon == h) & (PR.set == "test")].pivot_table(index="contract_id", columns="candidate", values="q")
        y, ev = Kt.loc[T.index, "y"].values.astype(float), Kt.loc[T.index, "event"].values
        for c in T.columns:
            d0, lo, hi, p = paired(T[c].values, T["price"].values, y, ev)
            rows.append({"horizon": h, "candidate": c, "text": c in txt, "selected": c in sel.values(), "n": len(T),
                         "brier": brier(T[c].values, y), "auc": auc(T[c].values, y), "vs_price": d0, "lo": lo, "hi": hi, "p": p})
        d0, lo, hi, p = paired(T[sel["text"]].values, T[sel["market"]].values, y, ev)
        rows.append({"horizon": h, "candidate": f"{sel['text']}  vs  {sel['market']}", "text": True, "selected": True, "n": len(T),
                     "brier": np.nan, "auc": np.nan, "vs_price": d0, "lo": lo, "hi": hi, "p": p})
    TE = pd.DataFrame(rows)
    TE.to_csv(os.path.join(OUT, "test_brier.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nselected (CV on Kalshi train):", sel)
    print("\nCV Brier on Kalshi train, mean over horizons (best variant per horizon):")
    print(score.round(5).to_string())
    T2 = TE[~TE.candidate.str.contains("  vs  ")].copy()
    T2["cell"] = [f"{b:.4f} ({x:+.4f}{'*' if p < 0.05 else ''})" for b, x, p in zip(T2.brier, T2.vs_price, T2.p)]
    print("\nKalshi test: Brier (difference vs the price alone; * p < 0.05)")
    print(T2.pivot_table(index="candidate", columns="horizon", values="cell", aggfunc="first")[HZ].loc[score.index].to_string())
    V = TE[TE.candidate.str.contains("  vs  ")]
    print("\nwhat the text adds to the selected market-only combiner (Kalshi test):")
    for r in V.itertuples():
        print(f"  {r.horizon:>4} h  {r.vs_price:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]  p={r.p:.3f}")

if PART == "trading":
    from config import FEE
    sel = json.load(open(os.path.join(OUT, "selection.json")))["selected"]
    PR = pd.read_parquet(os.path.join(OUT, "preds.parquet"))
    use = {"price": "price", "market": sel["market"], "NoLBERT + price": "NoLBERT + price", "text": sel["text"]}

    def fee(x):
        return FEE * x * (1 - x)

    def q_of(cand, h, split):
        s = PR[(PR.candidate == cand) & (PR.horizon == h) & (PR.set == ("train_oof" if split == "train" else "test"))]
        return s.set_index("contract_id").q

    def legs(h, q):
        """Entry signals at horizon h for probability q: side (+1 YES, -1 NO, 0 none), cost incl. fee, edge."""
        d = K.loc[q.index]
        ask, bid = d[f"ask_{h}h"].values, d[f"bid_{h}h"].values
        ok = ~np.isnan(ask) & ~np.isnan(bid) & (ask > bid)
        cy, cn = ask + fee(ask), (1 - bid) + fee(1 - bid)
        ey, en = q.values - cy, (1 - q.values) - cn
        side = np.where(ok & (ey >= en) & (ey > 0), 1, np.where(ok & (en > ey) & (en > 0), -1, 0))
        cost = np.where(side == 1, cy, np.where(side == -1, cn, np.nan))
        edge = np.where(side == 1, ey, np.where(side == -1, en, 0.0))
        return d, side, cost, edge

    def settle(d, side):
        return np.where(side == 1, d.y.values, 1 - d.y.values)

    def exit_1h(d, side):
        """Value of the position sold at the 1-h quote after the exit fee; held to settlement if no 1-h quote."""
        a1, b1 = d["ask_1h"].values, d["bid_1h"].values
        ok = ~np.isnan(a1) & ~np.isnan(b1) & (a1 > b1)
        sell_yes, sell_no = b1 - fee(b1), (1 - a1) - fee(1 - a1)
        v = np.where(side == 1, sell_yes, sell_no)
        return np.where(ok, v, settle(d, side))

    def summarize(pnl, size, events, cost):
        t = size > 0
        if t.sum() == 0:
            return {"trades": 0, "contracts": 0}
        g = pd.DataFrame({"e": events[t], "p": (pnl * size)[t], "n": size[t], "c": (cost * size)[t]}).groupby("e").sum()
        mean = g.p.sum() / g.n.sum()
        G = len(g)
        se = np.sqrt(((g.p - mean * g.n) ** 2).sum() * G / max(G - 1, 1)) / g.n.sum()
        return {"trades": int(t.sum()), "contracts": int(g.n.sum()), "events": G, "cents_per_contract": 100 * mean,
                "se_cents": 100 * se, "t": mean / se if se > 0 else np.nan, "total_dollars": g.p.sum(),
                "capital_dollars": g.c.sum(), "return_on_capital": g.p.sum() / g.c.sum(), "hit_rate": float((pnl[t] > 0).mean())}

    def run(rule, split, cand):
        """rule: dict(kind=settle|exit|first, h, m, sizing=one|edge)."""
        if rule["kind"] == "first":   # one entry per contract: the earliest horizon whose signal clears the margin
            pnl_all, size_all, ev_all, cost_all, taken = [], [], [], [], set()
            for h in [168, 96, 72, 48, 24]:
                q = q_of(cand, h, split)
                q = q[~q.index.isin(taken)]
                if not len(q):
                    continue
                d, side, cost, edge = legs(h, q)
                go = (side != 0) & (edge >= rule["m"])
                taken |= set(q.index[go])
                pnl_all.append(np.where(go, settle(d, side) - cost, 0)[go])
                size_all.append(np.ones(go.sum()))
                ev_all.append(d.event.values[go])
                cost_all.append(cost[go])
            if not pnl_all:
                return {"trades": 0}
            return summarize(np.concatenate(pnl_all), np.concatenate(size_all), np.concatenate(ev_all), np.concatenate(cost_all))
        q = q_of(cand, rule["h"], split)
        d, side, cost, edge = legs(rule["h"], q)
        go = (side != 0) & (edge >= rule["m"])
        value = exit_1h(d, side) if rule["kind"] == "exit" else settle(d, side)
        pnl = np.where(go, value - cost, 0.0)
        size = np.where(go, 1.0 if rule["sizing"] == "one" else np.clip(np.round(edge / 0.02), 1, 10), 0.0)
        return summarize(pnl, size, d.event.values, np.where(go, cost, 0.0))

    RULES = [{"kind": "settle", "h": h, "m": m, "sizing": s} for h in [168, 96, 72, 48, 24, 12] for m in [0.02, 0.05, 0.08, 0.12] for s in ["one", "edge"]]
    RULES += [{"kind": "exit", "h": h, "m": m, "sizing": "one"} for h in [168, 96, 72] for m in [0.02, 0.05, 0.08, 0.12]]
    RULES += [{"kind": "first", "m": m} for m in [0.02, 0.05, 0.08, 0.12]]
    rows = []
    for who, cand in use.items():
        for r in RULES:
            for split in ("train", "test"):
                rows.append({"probability": who, "combiner": cand, "rule": r["kind"], "h": r.get("h", 0), "margin": r["m"],
                             "sizing": r.get("sizing", "one"), "split": split, **run(r, split, cand)})
    TR = pd.DataFrame(rows)
    TR.to_csv(os.path.join(OUT, "trading_grid.csv"), index=False)
    # selection on Kalshi train (out-of-fold probabilities): best t-statistic with at least 100 trades, per rule family
    tr = TR[(TR.split == "train") & (TR.trades >= 100)]
    best = tr.loc[tr.groupby(["probability", "rule"]).t.idxmax()][["probability", "rule", "h", "margin", "sizing"]]
    S = TR.merge(best, on=["probability", "rule", "h", "margin", "sizing"], how="inner") if len(best) else pd.DataFrame()
    S.to_csv(os.path.join(OUT, "trading_selected.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["probability", "rule", "h", "margin", "sizing", "split", "trades", "contracts", "events", "cents_per_contract", "se_cents", "t", "total_dollars", "return_on_capital", "hit_rate"]
    print("rules chosen on Kalshi train (out-of-fold), then applied to Kalshi test:")
    print(S[cols].round(3).to_string(index=False))
