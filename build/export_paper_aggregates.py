"""Aggregates for the NoLBERT-Mentions paper. Writes only aggregate files (counts, scores, public Kalshi words), never
transcript text or per-contract data. Run from the repository folder once every results folder below exists:

    python build/export_paper_aggregates.py view      # 10-seed view + temporal/text analysis on it
    python build/export_paper_aggregates.py main      # main table with intervals
    python build/export_paper_aggregates.py rest      # data, hindsight, trading; copies everything

Output: paper/figures/src/agg/ (or NM_AGG), which is what the paper's figure, table and number scripts read.
Also reads the match summary and the Kalshi inventory in the work folder (../work, or NM_WORK; see the README).
The four 2023 encoders' main-protocol results use the 10-seed ensembles (results/seeds10/); every other run (text-only
heads, hindsight, forecast the forecast) uses the 3-seed protocol runs in results/<encoder>/.
"""
import os, sys, json, glob, shutil, subprocess, time
import numpy as np
import pandas as pd

NM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(NM, "kit"))
from config import FEATS, DATA, RESULTS  # noqa: E402
from common import load  # noqa: E402
from metrics import summarize, brier, auc, ece  # noqa: E402

R = RESULTS
VIEW = os.path.join(R, "seeds10_view")
AGG = os.environ.get("NM_AGG") or os.path.join(NM, "paper", "figures", "src", "agg")
os.makedirs(AGG, exist_ok=True)
E23 = ["nolbert_calls_2023", "finbert_calls_2023", "deberta_calls_2023", "chronobert_calls_2023"]
ALL = E23[:1] + ["nolbert_calls_2012"] + E23[1:] + ["chronobert_calls_2012"]
PART = sys.argv[1] if len(sys.argv) > 1 else "rest"


def save(df, name):
    df.to_csv(os.path.join(AGG, name), index=False)
    print("wrote", name, df.shape)


if PART == "view":
    os.makedirs(VIEW, exist_ok=True)
    for e in E23:
        d = os.path.join(VIEW, e)
        os.makedirs(d, exist_ok=True)
        for run in ("main_full", "main_full+price", "main_full+recal", "embed"):
            dst = os.path.join(d, run)
            if not os.path.lexists(dst):
                os.symlink(os.path.join(R, "seeds10", e, run), dst)
    for x in ("baselines", "word_categories.csv"):
        if not os.path.lexists(os.path.join(VIEW, x)):
            os.symlink(os.path.join(R, x), os.path.join(VIEW, x))
    env = dict(os.environ, NM_RESULTS=VIEW)
    for s in ("temporal.py", "text_analysis.py"):
        r = subprocess.run([sys.executable, os.path.join(NM, "kit", s)], env=env, capture_output=True, text=True)
        print(s, "exit", r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:] if (r.stdout + r.stderr).strip() else "")

if PART == "main":
    S = load("contracts_synth").set_index("contract_id")
    K = load("contracts_kalshi").set_index("contract_id")
    priced = K.index[(K.kalshi_split == "test") & K.price_1h.notna()]
    rows = []

    def add(label, kind, p, st):
        if st == "synth_test":
            ids = p.index.intersection(S.index[S.split == "test"])
            y, cl = S.loc[ids, "y"].values, S.loc[ids, "transcriptid"].values
        else:
            ids = p.index.intersection(priced)
            y, cl = K.loc[ids, "y"].values, K.loc[ids, "event"].values
        if len(ids) == 0:
            print("skip (no predictions):", label, st)
            return
        s = summarize(p.loc[ids].values, y, cl)
        rows.append({"model": label, "kind": kind, "set": st, "n": s["n"], "said": s["said_share"], "brier": s["brier"],
                     "brier_lo": s["brier_ci"][0], "brier_hi": s["brier_ci"][1], "auc": s["auc"], "auc_lo": s["auc_ci"][0],
                     "auc_hi": s["auc_ci"][1], "ece": s["ece"], "logloss": s["logloss"]})

    def ens(path, st):
        P = pd.read_parquet(path, columns=["set", "contract_id", "p"])
        return P[P.set == st].groupby("contract_id").p.mean()

    for st in ("synth_test", "kalshi_test"):
        for b, kind in (("base_rate", "baseline"), ("history_rule", "baseline"), ("lexical", "baseline")):
            add(b, kind, ens(os.path.join(R, "baselines", b, "preds.parquet"), st), st)
        for e in E23:
            add(e, "text+history (10 seeds)", ens(os.path.join(R, "seeds10", e, "main_full", "preds.parquet"), st), st)
            add(e, "text only (3 seeds)", ens(os.path.join(R, e, "main_text", "preds.parquet"), st), st)
        if st == "kalshi_test":
            add("price_1h", "market", K.loc[priced, "price_1h"], st)
    save(pd.DataFrame(rows), "main_table.csv")

if PART == "rest":
    S = load("contracts_synth")
    K = load("contracts_kalshi")
    # ---- data
    k = K.assign(month=K.call_dt.dt.to_period("M").astype(str))
    save(k.groupby(["month", "kalshi_split"]).agg(contracts=("y", "size"), events=("event", "nunique"), said=("y", "mean")).reset_index(), "kalshi_by_month.csv")
    save(K.groupby("event").size().value_counts().sort_index().rename_axis("words_per_call").reset_index(name="calls"), "kalshi_words_per_call.csv")
    save(K.groupby("kalshi_split").agg(contracts=("y", "size"), calls=("event", "nunique"), firms=("companyid", "nunique"),
                                       said=("y", "mean"), first=("call_dt", "min"), last=("call_dt", "max")).reset_index().astype(str), "kalshi_splits.csv")
    rows = []
    for col in ("split", "split_2012"):
        g = S.groupby(["year", col]).agg(contracts=("y", "size"), calls=("transcriptid", "nunique"), said=("y", "mean")).reset_index()
        rows.append(g.rename(columns={col: "split"}).assign(protocol="main" if col == "split" else "hindsight"))
    save(pd.concat(rows), "synth_by_year.csv")
    if "word_type" not in S.columns:
        S = S.assign(word_type=load("words").set_index("word_id").word_type.reindex(S.word_id.values).values)
    save(S.groupby("word_type").agg(contracts=("y", "size"), said=("y", "mean")).reset_index(), "synth_by_word_type.csv")
    facts = {"data_card": json.load(open(os.path.join(DATA, "DATA_CARD.json")))}
    fp = os.environ.get("NM_WORK") or os.path.join(os.path.dirname(NM), "work")
    facts["match_summary"] = json.load(open(os.path.join(fp, "feasibility", "out", "match_summary.json")))
    ag = json.load(open(os.path.join(fp, "feasibility", "out", "agreement.json")))
    facts["agreement"] = {k2: ag[k2] for k2 in ("events_matched", "contracts", "definitions", "events_agreement")}
    inv = {"markets": 0, "settled": 0, "yes": 0, "no": 0, "events": set(), "series": set(), "volume": 0.0, "first_close": None}
    inv_path = os.path.join(fp, "data", "kalshi", "kalshi_earnings_mention_markets.jsonl")
    with open(inv_path) as f:
        for line in f:
            m = json.loads(line)
            inv["markets"] += 1
            inv["events"].add(m.get("event_ticker"))
            inv["series"].add(m.get("series"))
            r = m.get("result")
            inv["settled"] += r in ("yes", "no")
            inv["yes"] += r == "yes"
            inv["no"] += r == "no"
            try:
                inv["volume"] += float(m.get("volume_fp") or 0)
            except Exception:
                pass
    inv["events"], inv["series"] = len(inv["events"]), len(inv["series"])
    facts["inventory"] = inv
    facts["pulled"] = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(inv_path)))  # the paper's pull: 2026-11-18
    json.dump(facts, open(os.path.join(AGG, "facts.json"), "w"), indent=1, default=str)
    print("wrote facts.json")
    # ---- hindsight by call year (3-seed protocol runs)
    rows = []
    for e in ALL + ["baselines"]:
        f = os.path.join(R, e, "metrics_by_period.csv")
        m = pd.read_csv(f)
        run = "lexical_hindsight" if e == "baselines" else "hindsight_full"
        m = m[(m.run == run) & m.set.isin(["h_synth_test", "h_synth_test_2025"])]
        rows.append(m.assign(model=e)[["model", "period", "n", "said_share", "brier", "auc"]])
    save(pd.concat(rows), "hindsight_by_year.csv")
    rows = []
    for e in ALL + ["baselines"]:
        m = pd.read_csv(os.path.join(R, e, "metrics.csv"))
        rows.append(m[m.run.isin(["hindsight_full", "lexical_hindsight", "base_rate_hindsight"]) & (m["sample"] == "all")].assign(model=e))
    save(pd.concat(rows), "hindsight_metrics.csv")
    # ---- trading: the first-signal rule on Kalshi test (10-seed combiners from price_plus) and its cumulative profit
    PR = pd.read_parquet(os.path.join(R, "price_plus", "preds.parquet"))
    Kc = K.set_index("contract_id")

    def fee(x, rounded=False):
        f = 0.07 * x * (1 - x)
        return np.ceil(f * 100 - 1e-9) / 100 if rounded else f

    def first(cand, m, split, rounded=False):
        out, taken = [], set()
        for h in [168, 96, 72, 48, 24]:
            q = PR[(PR.candidate == cand) & (PR.horizon == h) & (PR.set == split)].set_index("contract_id").q
            q = q[~q.index.isin(taken)]
            d = Kc.loc[q.index]
            ask, bid = d[f"ask_{h}h"].values, d[f"bid_{h}h"].values
            ok = ~np.isnan(ask) & ~np.isnan(bid) & (ask > bid)
            cy, cn = ask + fee(ask, rounded), (1 - bid) + fee(1 - bid, rounded)
            ey, en = q.values - cy, (1 - q.values) - cn
            side = np.where(ok & (ey >= en) & (ey > 0), 1, np.where(ok & (en > ey) & (en > 0), -1, 0))
            edge = np.where(side == 1, ey, np.where(side == -1, en, 0))
            go = (side != 0) & (edge >= m)
            taken |= set(q.index[go])
            cost = np.where(side == 1, cy, cn)
            pnl = np.where(side == 1, d.y.values, 1 - d.y.values) - cost
            out.append(pd.DataFrame({"h": h, "side": np.where(side[go] == 1, "YES", "NO"), "pnl": pnl[go], "cost": cost[go],
                                     "event": d.event.values[go], "date": d.call_dt.values[go]}))
        return pd.concat(out)

    def stat(t):
        g = t.groupby("event").agg(p=("pnl", "sum"), n=("pnl", "size"), c=("cost", "sum"))
        mean = g.p.sum() / g.n.sum()
        G = len(g)
        se = np.sqrt(((g.p - mean * g.n) ** 2).sum() * G / (G - 1)) / g.n.sum() if G > 1 else np.nan
        return {"contracts": int(len(t)), "events": G, "cents": 100 * mean, "se_cents": 100 * se, "t": mean / se,
                "dollars": g.p.sum(), "capital": g.c.sum(), "roc": g.p.sum() / g.c.sum(), "hit": float((t.pnl > 0).mean())}

    rows, cum = [], []
    for label, cand, m in [("NoLBERT + price", "NoLBERT + price", 0.05), ("4-encoder average + price", "4-encoder average + price", 0.02),
                           ("Price alone", "price", 0.05), ("Market features, no text", "market", 0.05)]:
        for split in ("train_oof", "test"):
            t = first(cand, m, split)
            rows.append({"probability": label, "margin": m, "split": split, "slice": "all", **stat(t)})
            if split == "test":
                t["quarter"] = pd.to_datetime(t.date).dt.to_period("Q").astype(str)
                for col in ("quarter", "side", "h"):
                    for v, g in t.groupby(col):
                        rows.append({"probability": label, "margin": m, "split": split, "slice": f"{col}={v}", **stat(g)})
                rows.append({"probability": label, "margin": m, "split": split, "slice": "fees rounded up", **stat(first(cand, m, split, True))})
                c = t.groupby("event").agg(date=("date", "min"), p=("pnl", "sum"), n=("pnl", "size")).sort_values("date")
                cum.append(pd.DataFrame({"probability": label, "date": c.date.astype(str), "cum_dollars": c.p.cumsum().values, "cum_contracts": c.n.cumsum().values}))
    save(pd.DataFrame(rows), "trading_first.csv")
    save(pd.concat(cum), "trading_first_cum.csv")
    # ---- copy the aggregate tables
    copies = {os.path.join(R, "tables"): ["T*.csv", "trading_all.csv"], os.path.join(R, "temporal"): ["*.csv"],
              os.path.join(R, "seeds10", "seed_check"): ["*.csv"], os.path.join(R, "price_plus"): ["*.csv", "selection.json"],
              os.path.join(VIEW, "temporal"): ["*.csv"], os.path.join(VIEW, "text_analysis"): ["by_word_type.csv", "per_word.csv", "neighbours.csv", "word_map_nolbert_calls_2023.csv"],
              os.path.join(R, "text_analysis"): ["by_word_type.csv", "attention.csv", "yearly_mentions.csv"]}
    for src, pats in copies.items():
        tag = os.path.relpath(src, R).replace(os.sep, "__")
        for pat in pats:
            for f in glob.glob(os.path.join(src, pat)):
                shutil.copy(f, os.path.join(AGG, f"{tag}__{os.path.basename(f)}"))
    for e in ALL + ["baselines"]:
        shutil.copy(os.path.join(R, e, "metrics.csv"), os.path.join(AGG, f"metrics__{e}.csv"))
    shutil.copy(os.path.join(R, "word_categories.csv"), os.path.join(AGG, "word_categories.csv"))
    print("copied; files in agg:", len(os.listdir(AGG)))
