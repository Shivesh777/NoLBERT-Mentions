"""Build the NoLBERT-Mentions data package (reads licensed Capital IQ data on your machine).

Steps (run in order from work/, see the README; each prints counts only):
    python ../NoLBERT-Mentions/build/build_dataset.py calls       # calls.parquet, words.parquet
    python ../NoLBERT-Mentions/build/build_dataset.py contracts   # contracts_synth.parquet, contracts_kalshi.parquet
    python ../NoLBERT-Mentions/build/build_dataset.py passages    # passages.parquet (resumable; repeat until "left 0"; work files in _work/)
    python ../NoLBERT-Mentions/build/build_dataset.py card        # DATA_CARD.json (sizes and rates, aggregates only)

Inputs (made by build/match/01-03 and build/kalshi/):
    feasibility/out/scan/*.parquet, *_calls.parquet, words.json   word counts per call by speaker group
    feasibility/out/matches.csv                                    Kalshi event -> Capital IQ call
    data/kalshi/kalshi_earnings_mention_markets.jsonl              Kalshi contracts
    data/kalshi/kalshi_mention_candles_*.jsonl                     hourly candles before market close
    ../data/ciq_transcript_list.parquet, ../data/ciq_company_info.parquet, ../data/raw/ciq_components/
Output: ../NoLBERT-Mentions/data/, or NM_DATA if set (licensed-derived: git-ignored; never commit or upload it)
"""
import sys, os, re, json, glob, math, time, collections, hashlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

STEP = sys.argv[1] if len(sys.argv) > 1 else "calls"
BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 150
ROOT = "../"
SCAN = "feasibility/out/scan"
OUT = os.environ.get("NM_DATA") or "../NoLBERT-Mentions/data"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

# splits (fixed; every result in the paper uses them)
TRAIN_END, VAL_END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")      # main: train <2024, val 2024, test >=2025
H_TRAIN_END, H_VAL_END, H_TEST_END = pd.Timestamp("2012-01-01"), pd.Timestamp("2013-01-01"), pd.Timestamp("2024-01-01")  # hindsight
KALSHI_SPLIT = pd.Timestamp("2026-04-01")                                         # Kalshi train < this date <= Kalshi test
HORIZONS = [168, 96, 72, 48, 24, 12, 6, 3, 2, 1]                                  # hours before the Capital IQ call start
SHARED_MIN_COMPANIES = 10
WORDS_PER_PASSAGE, MAX_PASSAGES = 180, 64
FEATS = ["said_last", "log_count_last", "share_last4", "share_last8", "any_last8", "analyst_said_last",
         "season_30d", "count_threshold", "history_len"]


def ts(s):
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, rest = s.split(".", 1)
        i = max(rest.find("+"), rest.find("-"))
        s = h + (rest[i:] if i >= 0 else "")
    return pd.Timestamp(s).tz_convert(None) if pd.Timestamp(s).tzinfo else pd.Timestamp(s)


def query_text(title):
    t = re.sub(r"\(\d+\+\s*times\)", "", title.replace(" ", " ")).strip()
    alts = [a.strip() for a in t.split("/") if a.strip()]
    return "What can you tell us about " + " or ".join(alts) + "?"


def kalshi_markets():
    mk = {}
    for l in open("data/kalshi/kalshi_earnings_mention_markets.jsonl"):
        r = json.loads(l)
        if r["ticker"] not in mk or (r["status"] in ("finalized", "settled") and mk[r["ticker"]]["status"] not in ("finalized", "settled")):
            mk[r["ticker"]] = r
    return mk


# ---------------------------------------------------------------- calls + words
if STEP == "calls":
    calls = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{SCAN}/*_calls.parquet")]).drop_duplicates("transcriptid")
    tl = pd.read_parquet(ROOT + "data/ciq_transcript_list.parquet",
                         columns=["companyid", "transcriptid", "mostimportantdateutc", "mostimportanttimeutc", "gvkey"])
    tl = tl[tl.transcriptid.isin(set(calls.transcriptid))].drop_duplicates("transcriptid").copy()
    tl["transcriptid"] = tl.transcriptid.astype("int64")
    tl["call_dt"] = pd.to_datetime(tl.mostimportantdateutc.dt.strftime("%Y-%m-%d") + " " + tl.mostimportanttimeutc.fillna("00:00:00"), errors="coerce")
    ci = pd.read_parquet(ROOT + "data/ciq_company_info.parquet", columns=["companyid", "is_us", "simpleindustryid", "gsector"])
    c = calls.merge(tl[["transcriptid", "companyid", "gvkey", "call_dt"]], on="transcriptid").merge(ci, on="companyid", how="left")
    c = c.dropna(subset=["call_dt"]).copy()
    c["companyid"] = c.companyid.astype("int64")
    m = pd.read_csv("feasibility/out/matches.csv")
    firm_of = m.drop_duplicates("companyid").set_index("companyid")["series"].to_dict()
    c["firm"] = c.companyid.map(firm_of).fillna("")
    c["is_kalshi_firm"] = c.firm != ""
    c = c.sort_values(["companyid", "call_dt"]).reset_index(drop=True)
    c = c[~c.duplicated(["companyid", "call_dt"])]
    c["prev1"] = c.groupby("companyid").transcriptid.shift(1).fillna(-1).astype("int64")
    c["prev2"] = c.groupby("companyid").transcriptid.shift(2).fillna(-1).astype("int64")
    c["year"] = c.call_dt.dt.year
    c.rename(columns={"tok_exe": "n_tok_exe", "tok_op": "n_tok_op", "tok_ana": "n_tok_ana", "tok_oth": "n_tok_oth"}).to_parquet(f"{OUT}/calls.parquet", index=False)

    words = json.load(open(f"{SCAN}/words.json"))
    mk = kalshi_markets()
    comp = collections.defaultdict(set)
    for r in mk.values():
        comp[r["yes_sub_title"]].add(r["series"])
    W = pd.DataFrame([{"word_id": w["id"], "title": w["title"], "threshold": w["threshold"], "alternatives": " | ".join(w["alts"]),
                       "query": query_text(w["title"]), "n_companies": len(comp.get(w["title"], ()))} for w in words])
    W["word_type"] = np.where(W.n_companies >= SHARED_MIN_COMPANIES, "shared", np.where(W.n_companies >= 2, "some", "one_company"))
    W.to_parquet(f"{OUT}/words.parquet", index=False)
    print("calls", len(c), "| Kalshi-firm calls", int(c.is_kalshi_firm.sum()), "| firms", c[c.is_kalshi_firm].companyid.nunique(),
          "| years", int(c.year.min()), "-", int(c.year.max()), "| words", len(W), "| shared words", int((W.word_type == "shared").sum()))

# ---------------------------------------------------------------- contracts (synthetic + Kalshi)
if STEP == "contracts":
    C = pd.read_parquet(f"{OUT}/calls.parquet")
    W = pd.read_parquet(f"{OUT}/words.parquet")
    thr_arr = np.zeros(int(W.word_id.max()) + 1, dtype=np.int32)
    thr_arr[W.word_id.values] = W.threshold.values
    mk = kalshi_markets()
    wid = dict(zip(W.title, W.word_id))
    shared = set(W.loc[W.word_type == "shared", "word_id"])
    firm_words = collections.defaultdict(set)
    for r in mk.values():
        firm_words[r["series"]].add(int(wid[r["yes_sub_title"]]))
    kc = C[C.is_kalshi_firm].sort_values(["companyid", "call_dt"])
    need_t = set(kc.transcriptid)
    call_sec = dict(zip(C.transcriptid, C.call_dt.values.astype("datetime64[s]").astype(np.int64)))
    # counts for Kalshi-firm calls, and (word, date) of every company-speaker mention for the season feature
    kparts, pw, pd_ = [], [], []
    for f in glob.glob(f"{SCAN}/*_part_*.parquet"):
        if f.endswith("_calls.parquet"):
            continue
        d = pd.read_parquet(f)
        rep = (d.n_exe + d.n_op).astype(np.int32)
        dd = d.transcriptid.map(call_sec)
        ok = (rep > 0).values & dd.notna().values
        pw.append(d.word_id.values[ok].astype(np.int32))
        pd_.append(dd.values[ok].astype(np.int64))
        k = d[d.transcriptid.isin(need_t)]
        kparts.append(pd.DataFrame({"transcriptid": k.transcriptid.values, "word_id": k.word_id.values.astype(np.int32),
                                    "rep": (k.n_exe + k.n_op).values.astype(np.int32), "ana": k.n_ana.values.astype(np.int32)}))
    KC = pd.concat(kparts).drop_duplicates(["transcriptid", "word_id"])
    pw, pd_ = np.concatenate(pw), np.concatenate(pd_)
    o = np.lexsort((pd_, pw))
    pw, pd_ = pw[o], pd_[o]
    starts = np.r_[0, np.flatnonzero(np.diff(pw)) + 1]
    ends = np.r_[starts[1:], len(pw)]
    mention_dates = {int(pw[a]): pd_[a:b] for a, b in zip(starts, ends)}
    all_dates = np.sort(np.array(list(call_sec.values()), dtype=np.int64))
    del pw, kparts
    # contract grid: every Kalshi-firm call x (words Kalshi listed for that firm + shared words)
    firm_of = kc.drop_duplicates("companyid").set_index("companyid").firm.to_dict()
    grid = []
    for cid, g in kc.groupby("companyid"):
        ws = np.array(sorted(firm_words[firm_of[cid]] | shared), dtype=np.int32)
        fw = np.array([w in firm_words[firm_of[cid]] for w in ws], dtype=np.int32)
        t = g.transcriptid.values
        grid.append(pd.DataFrame({"transcriptid": np.repeat(t, len(ws)), "companyid": cid, "word_id": np.tile(ws, len(t)), "firm_word": np.tile(fw, len(t))}))
    S = pd.concat(grid, ignore_index=True)
    S = S.merge(KC, on=["transcriptid", "word_id"], how="left").fillna({"rep": 0, "ana": 0})
    S["call_sec"] = S.transcriptid.map(call_sec)
    S = S.sort_values(["companyid", "word_id", "call_sec"]).reset_index(drop=True)
    S["threshold"] = thr_arr[S.word_id.values]
    S["y_count"] = S.rep.astype(np.int32)
    S["y"] = (S.rep >= S.threshold).astype(np.int32)
    g = S.groupby(["companyid", "word_id"], sort=False)
    said_prev = g.y.shift(1)
    S["history_n"] = g.cumcount()
    S["said_last"] = said_prev.fillna(0).astype(np.int32)
    S["log_count_last"] = np.log1p(g.rep.shift(1).fillna(0))
    tmp = said_prev.groupby([S.companyid, S.word_id], sort=False)
    S["share_last4"] = tmp.transform(lambda x: x.rolling(4, min_periods=1).mean()).fillna(0)
    S["share_last8"] = tmp.transform(lambda x: x.rolling(8, min_periods=1).mean()).fillna(0)
    S["any_last8"] = (tmp.transform(lambda x: x.rolling(8, min_periods=1).max()).fillna(0) > 0).astype(np.int32)
    S["analyst_said_last"] = (g.ana.shift(1).fillna(0) > 0).astype(np.int32)
    S["count_threshold"] = (S.threshold > 1).astype(np.int32)
    S["history_len"] = np.minimum(S.history_n, 8) / 8
    # season: share of all calls in the 30 days before this call in which company speakers said the word
    seas = np.zeros(len(S))
    t_arr = S.call_sec.values
    for w, idx in S.groupby("word_id").indices.items():
        tt = t_arr[idx]
        lo, hi = tt - 30 * 86400, tt - 3600
        n_all = np.searchsorted(all_dates, hi) - np.searchsorted(all_dates, lo)
        md = mention_dates.get(int(w))
        n_m = np.zeros(len(idx)) if md is None else np.searchsorted(md, hi) - np.searchsorted(md, lo)
        seas[idx] = np.where(n_all > 0, n_m / np.maximum(n_all, 1), 0.0)
    S["season_30d"] = seas
    S = S[S.history_n > 0].drop(columns=["rep", "ana", "call_sec", "history_n"])
    S = S.merge(C[["transcriptid", "firm", "call_dt", "year", "prev1", "prev2"]], on="transcriptid")
    S["split"] = np.where(S.call_dt < TRAIN_END, "train", np.where(S.call_dt < VAL_END, "val", "test"))
    S["split_2012"] = np.where(S.call_dt < H_TRAIN_END, "train", np.where(S.call_dt < H_VAL_END, "val", np.where(S.call_dt < H_TEST_END, "test", "")))
    S = S.sort_values(["call_dt", "transcriptid", "word_id"]).reset_index(drop=True)
    S.insert(0, "contract_id", np.arange(len(S)))
    cols = ["contract_id", "transcriptid", "companyid", "firm", "call_dt", "year", "prev1", "prev2", "word_id", "threshold", "firm_word",
            "y_count", "y"] + FEATS + ["split", "split_2012"]
    S[cols].to_parquet(f"{OUT}/contracts_synth.parquet", index=False)

    # Kalshi contracts: Kalshi's result, our transcript count, the same features, prices at horizons before the call start
    m = pd.read_csv("feasibility/out/matches.csv")
    ev = {r.event_ticker: r for r in m.itertuples()}
    cd = {}
    for f in sorted(glob.glob("data/kalshi/kalshi_mention_candles_*.jsonl")):
        for l in open(f):
            x = json.loads(l)
            if x["ticker"] not in cd or len(x.get("h") or []) > len(cd[x["ticker"]].get("h") or []):
                cd[x["ticker"]] = x   # several pulls (72 h, 168 h windows): keep the longest history
    feat = S.set_index(["transcriptid", "word_id"])[["contract_id", "y_count"] + FEATS]
    rows = []
    for r in mk.values():
        if r["status"] not in ("finalized", "settled") or r["result"] not in ("yes", "no") or r["event_ticker"] not in ev:
            continue
        e = ev[r["event_ticker"]]
        t, w = int(e.transcriptid), int(wid[r["yes_sub_title"]])
        if (t, w) not in feat.index:
            continue
        call_ts = int(pd.Timestamp(e.call_dt_utc).timestamp())
        fr = feat.loc[(t, w)]
        rec = {"ticker": r["ticker"], "event": r["event_ticker"], "transcriptid": t, "word_id": w, "threshold": int(thr_arr[w]),
               "y": int(r["result"] == "yes"), "synth_contract_id": int(fr.contract_id), "y_count_transcript": int(fr.y_count),
               "volume": float(r.get("volume_fp") or 0)}
        for k_ in FEATS:
            rec[k_] = float(fr[k_])
        c = cd.get(r["ticker"])
        for h in HORIZONS:
            mid = bid = ask = np.nan
            if c and c.get("n"):
                lim = call_ts - h * 3600
                best = None
                for hh, b, a, px in zip(c["h"], c["bid"], c["ask"], c["px"]):
                    end_ = c["close_ts"] - hh * 3600
                    if end_ <= lim and (best is None or end_ > best[0]):
                        best = (end_, b, a, px)
                if best is not None:
                    _, b, a, px = best
                    if b is not None and a is not None and 0 < b <= a < 1 and a - b <= 0.25:
                        mid, bid, ask = (a + b) / 2, b, a
                    elif px is not None:
                        mid = px
            rec[f"price_{h}h"], rec[f"bid_{h}h"], rec[f"ask_{h}h"] = mid, bid, ask
        rows.append(rec)
    K = pd.DataFrame(rows).merge(C[["transcriptid", "companyid", "firm", "call_dt", "year", "prev1", "prev2"]], on="transcriptid")
    K["y_transcript"] = (K.y_count_transcript >= K.threshold).astype(int)
    K["kalshi_split"] = np.where(K.call_dt < KALSHI_SPLIT, "train", "test")
    K["new_word"] = (K.any_last8 == 0).astype(int)
    K = K.merge(W[["word_id", "word_type"]], on="word_id").sort_values(["call_dt", "event", "word_id"]).reset_index(drop=True)
    K.insert(0, "contract_id", np.arange(len(K)))
    K.to_parquet(f"{OUT}/contracts_kalshi.parquet", index=False)
    print("synthetic contracts", len(S), {k: int(v) for k, v in S.split.value_counts().items()}, "| said share", round(float(S.y.mean()), 3),
          "| Kalshi contracts", len(K), {k: int(v) for k, v in K.kalshi_split.value_counts().items()}, "| events", K.event.nunique(),
          "| with 1h price", int(K.price_1h.notna().sum()), "| elapsed", round(time.time() - t0))

# ---------------------------------------------------------------- passages (executives' speech of Kalshi-firm calls)
if STEP == "passages":
    C = pd.read_parquet(f"{OUT}/calls.parquet")
    need = set(C.loc[C.is_kalshi_firm, "transcriptid"])
    # work folder outside the data folder; a different set of calls (new data version) gets a fresh folder
    PD = "_work/passages_parts_" + hashlib.md5(",".join(map(str, sorted(need))).encode()).hexdigest()[:8]
    os.makedirs(PD, exist_ok=True)
    files = sorted(glob.glob(ROOT + "data/raw/ciq_components/*/part_*.parquet"))
    done = 0
    for f in files:
        tag = f"{os.path.basename(os.path.dirname(f))}_{os.path.basename(f).replace('.parquet', '')}"
        if os.path.exists(f"{PD}/{tag}.parquet"):
            continue
        if time.time() - t0 > BUDGET:
            break
        ids = pq.read_table(f, columns=["transcriptid"]).column(0).to_numpy()
        tids = [int(x) for x in set(ids.tolist()) & need]
        out = []
        if tids:
            d = pq.read_table(f, columns=["transcriptid", "componentorder", "speakertypename", "transcriptcomponenttypename", "componenttext"],
                              filters=[("transcriptid", "in", tids)]).to_pandas()
            d = d[d.speakertypename == "Executives"].sort_values(["transcriptid", "componentorder"])
            d["section"] = np.where(d.transcriptcomponenttypename == "Answer", "qa", "pres")
            for t, g in d.groupby("transcriptid"):
                ps = []
                for sec, gg in g.groupby("section", sort=False):
                    words = " ".join(x for x in gg.componenttext if isinstance(x, str)).split()
                    ps += [(sec, " ".join(words[i:i + WORDS_PER_PASSAGE])) for i in range(0, len(words), WORDS_PER_PASSAGE)]
                if len(ps) > MAX_PASSAGES:
                    keep = sorted(set(np.linspace(0, len(ps) - 1, MAX_PASSAGES).round().astype(int)))
                    ps = [ps[i] for i in keep]
                for j, (sec, txt) in enumerate(ps):
                    out.append((int(t), j, sec, len(txt.split()), txt))
        pd.DataFrame(out, columns=["transcriptid", "seq", "section", "n_words", "text"]).to_parquet(f"{PD}/{tag}.parquet", index=False)
        done += 1
    left = sum(1 for f in files if not os.path.exists(f"{PD}/{os.path.basename(os.path.dirname(f))}_{os.path.basename(f).replace('.parquet', '')}.parquet"))
    print("part files done", done, "| left", left)
    if left == 0:
        P = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{PD}/*.parquet"))]).sort_values(["transcriptid", "seq"]).reset_index(drop=True)
        P.insert(0, "passage_id", np.arange(len(P)))
        P.to_parquet(f"{OUT}/passages.parquet", index=False, compression="zstd")
        print("passages", len(P), "| calls with passages", P.transcriptid.nunique(), "of", len(need), "| mean per call", round(len(P) / max(1, P.transcriptid.nunique()), 1),
              "| file MB", round(os.path.getsize(f"{OUT}/passages.parquet") / 1e6, 1))

# ---------------------------------------------------------------- data card (aggregates only)
if STEP == "card":
    C = pd.read_parquet(f"{OUT}/calls.parquet")
    S = pd.read_parquet(f"{OUT}/contracts_synth.parquet")
    K = pd.read_parquet(f"{OUT}/contracts_kalshi.parquet")
    W = pd.read_parquet(f"{OUT}/words.parquet")
    P = pq.ParquetFile(f"{OUT}/passages.parquet").metadata.num_rows if os.path.exists(f"{OUT}/passages.parquet") else None
    card = {"built": time.strftime("%Y-%m-%d %H:%M"), "calls_all": int(len(C)), "calls_kalshi_firms": int(C.is_kalshi_firm.sum()),
            "kalshi_firms_with_calls": int(C[C.is_kalshi_firm].companyid.nunique()), "words": int(len(W)),
            "word_types": {k: int(v) for k, v in W.word_type.value_counts().items()},
            "synthetic": {sp: {"contracts": int(len(g)), "calls": int(g.transcriptid.nunique()), "said_share": float(g.y.mean())}
                          for sp, g in S.groupby("split")},
            "synthetic_hindsight": {sp: {"contracts": int(len(g)), "said_share": float(g.y.mean())} for sp, g in S[S.split_2012 != ""].groupby("split_2012")},
            "synthetic_said_share_by_year": {int(y): round(float(g.y.mean()), 4) for y, g in S.groupby("year")},
            "kalshi": {sp: {"contracts": int(len(g)), "events": int(g.event.nunique()), "said_share": float(g.y.mean()),
                            "price_coverage": {h: float(g[f"price_{h}h"].notna().mean()) for h in HORIZONS}}
                       for sp, g in K.groupby("kalshi_split")},
            "kalshi_label_agreement": float((K.y == K.y_transcript).mean()),
            "passages": P}
    json.dump(card, open(f"{OUT}/DATA_CARD.json", "w"), indent=1)
    print(json.dumps(card, indent=1))
