# Run inside work/ (see the README). Uses the counts from 03 (no text).
# Labels every settled Kalshi contract of a matched call from our transcript and compares with Kalshi's result.
# Writes feasibility/out/agreement.json (aggregates and public Kalshi words only). Prints aggregates only.
import json, glob, collections, os
import pandas as pd

OUT = "feasibility/out"
words = json.load(open(f"{OUT}/scan/words.json"))
wid = {w["title"]: w["id"] for w in words}
thr = {w["id"]: w["threshold"] for w in words}

m = pd.read_csv(f"{OUT}/matches.csv")
have = set()
for f in glob.glob(f"{OUT}/scan/*_calls.parquet"):
    have |= set(pd.read_parquet(f, columns=["transcriptid"])["transcriptid"])
m["has_text"] = m["transcriptid"].isin(have)
need = set(m.loc[m.has_text, "transcriptid"])
cnt = []
for f in glob.glob(f"{OUT}/scan/202[56]_part_*.parquet"):
    if f.endswith("_calls.parquet"):
        continue
    d = pd.read_parquet(f)
    cnt.append(d[d.transcriptid.isin(need)])
cnt = pd.concat(cnt).set_index(["transcriptid", "word_id"])

ev2tid = dict(zip(m.event_ticker, m.transcriptid))
ev2txt = dict(zip(m.event_ticker, m.has_text))
rows = []
seen = set()
for l in open("data/kalshi/kalshi_earnings_mention_markets.jsonl"):
    r = json.loads(l)
    if r["ticker"] in seen or r["status"] not in ("finalized", "settled") or r["result"] not in ("yes", "no"):
        continue
    seen.add(r["ticker"])
    e = r["event_ticker"]
    if e not in ev2tid or not ev2txt[e]:
        continue
    w = wid[r["yes_sub_title"]]
    key = (ev2tid[e], w)
    c = cnt.loc[key] if key in cnt.index else None
    n = {k: (int(c[k]) if c is not None else 0) for k in ("n_exe", "n_op", "n_ana", "n_oth")}
    rows.append({"event": e, "word": r["yes_sub_title"], "wid": w, "thr": thr[w], "y": int(r["result"] == "yes"), **n})
d = pd.DataFrame(rows)
d["rep"] = d.n_exe + d.n_op
defs = {"company speakers incl. operator (Kalshi's rule)": d.rep >= d.thr,
        "executives only": d.n_exe >= d.thr,
        "company speakers + unidentified attendees": (d.rep + d.n_oth) >= d.thr,
        "everyone incl. analysts": (d.rep + d.n_oth + d.n_ana) >= d.thr}
res = {"events_matched": int(len(m)), "events_with_text": int(m.has_text.sum()), "contracts": int(len(d)),
       "kalshi_yes_share": float(d.y.mean()), "definitions": []}
for name, lab in defs.items():
    lab = lab.astype(int)
    agree = float((lab == d.y).mean())
    po, pe = agree, float(lab.mean() * d.y.mean() + (1 - lab.mean()) * (1 - d.y.mean()))
    res["definitions"].append({"definition": name, "agreement": agree, "kappa": (po - pe) / (1 - pe),
                               "ours_yes_kalshi_no": int(((lab == 1) & (d.y == 0)).sum()),
                               "ours_no_kalshi_yes": int(((lab == 0) & (d.y == 1)).sum())})
lab = (d.rep >= d.thr).astype(int)
d["lab"] = lab
fn = d[(lab == 0) & (d.y == 1)]
fp = d[(lab == 1) & (d.y == 0)]
res["kalshi_yes_ours_no"] = {
    "n": int(len(fn)),
    "said_by_analysts_only": int(((fn.n_ana > 0) & (fn.rep == 0)).sum()),
    "said_by_unidentified_speaker_only": int(((fn.n_oth > 0) & (fn.rep == 0) & (fn.n_ana == 0)).sum()),
    "below_count_threshold": int(((fn.rep > 0) & (fn.rep < fn.thr)).sum()),
    "not_in_transcript_at_all": int(((fn.rep + fn.n_ana + fn.n_oth) == 0).sum())}
res["kalshi_no_ours_yes"] = {
    "n": int(len(fp)),
    "said_once": int((fp.rep == 1).sum()),
    "said_2_plus": int((fp.rep >= 2).sum()),
    "said_by_operator_only": int(((fp.n_exe < fp.thr) & (fp.n_op > 0)).sum())}
# per event: share of contracts that agree (a wrong-call match would show as a very low share)
pe = d.assign(ok=(d.lab == d.y)).groupby("event")["ok"].mean()
res["events_agreement"] = {"median": float(pe.median()), "share_events_all_agree": float((pe == 1).mean()),
                           "events_below_70pct": int((pe < 0.7).sum()), "n_events": int(len(pe))}
# per word: most frequent disagreements (public Kalshi words)
g = d.assign(miss=(d.lab != d.y)).groupby("word").agg(n=("y", "size"), miss=("miss", "sum"))
res["most_disagreed_words"] = [{"word": k, "contracts": int(v.n), "disagree": int(v.miss)}
                               for k, v in g.sort_values(["miss", "n"], ascending=False).head(15).iterrows()]
# agreement by word form
d["multi"] = d.word.str.contains("/") | d.word.str.contains(" ")
res["agreement_by_form"] = {k: float((d[d.multi == v].lab == d[d.multi == v].y).mean()) for k, v in
                            (("single word, no alternatives", False), ("phrase or alternatives", True))}
res["agreement_threshold_words"] = float((d[d.thr > 1].lab == d[d.thr > 1].y).mean()) if (d.thr > 1).any() else None
res["n_threshold_contracts"] = int((d.thr > 1).sum())
json.dump(res, open(f"{OUT}/agreement.json", "w"), indent=1)
print(json.dumps(res, indent=1))
