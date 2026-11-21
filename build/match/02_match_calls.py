# Run inside work/ (see the README). Uses Capital IQ metadata only (no transcript text).
# Maps Kalshi companies to Capital IQ companyid and each settled Kalshi call (event) to a Capital IQ earnings call.
# Writes feasibility/out/matches.csv (licensed-derived: keep it on your machine) and prints aggregate match rates only.
import csv, json, re, unicodedata, collections, datetime as dt, os
import pandas as pd

ROOT = "../"  # the workspace: data/ from build/wrds/1_download_ciq_transcripts.py
os.makedirs("feasibility/out", exist_ok=True)

STOP = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd", "limited", "plc", "llc", "lp",
        "holdings", "holding", "group", "the", "sa", "nv", "ag", "se", "de", "class", "com", "and"}
# Kalshi names that need a hand-checked Capital IQ name (renames, short names, ambiguous names)
OVERRIDE = {"AMC": "AMC Entertainment Holdings, Inc.", "MicroStrategy Incorporated": "Strategy Inc",
            "Victorias Secret & Co.": "Victoria's Secret & Co.", "JM Smucker": "The J. M. Smucker Company",
            "IBM": "International Business Machines Corporation", "GE Aerospace": "General Electric Company"}


def norm(s):
    s = unicodedata.normalize("NFKD", (s or "").replace("\u2019", "'")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"(?<=\w)&(?=\w)", "", s)  # AT&T -> att
    s = re.sub(r"['\u2019]s\b", "", s.replace("&", " and ")).replace("'", "").replace("\u2019", "")
    toks = re.findall(r"[a-z0-9]+", s)
    out = []
    for t in toks:  # collapse runs of single letters: "j m smucker" -> "jm smucker"
        if len(t) == 1 and out and out[-1].isalpha() and len(out[-1]) <= 3 and getattr(norm, "_prev1", False):
            out[-1] += t
        else:
            out.append(t)
        norm._prev1 = len(t) == 1
    norm._prev1 = False
    return " ".join(t for t in out if t not in STOP and len(t) > 1 or t.isdigit())


def ts(s):
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, rest = s.split(".", 1)
        i = max(rest.find("+"), rest.find("-"))
        s = h + (rest[i:] if i >= 0 else "")
    return dt.datetime.fromisoformat(s).replace(tzinfo=None)


# --- Kalshi side (public)
comp = list(csv.DictReader(open("data/kalshi/kalshi_series_companies.csv")))
mk = {}
for l in open("data/kalshi/kalshi_earnings_mention_markets.jsonl"):
    r = json.loads(l)
    mk.setdefault(r["ticker"], r)
ev = collections.defaultdict(list)
for r in mk.values():
    if r["status"] in ("finalized", "settled") and r["result"] in ("yes", "no"):
        ev[r["event_ticker"]].append(r)

# --- Capital IQ side (metadata)
ci = pd.read_parquet(ROOT + "data/ciq_company_info.parquet", columns=["companyid", "companyname", "gvkey", "is_us", "n_calls", "last_call"])
ci = ci[ci["last_call"] >= "2024-06-01"].copy()
ci["key"] = ci["companyname"].map(norm)
tl = pd.read_parquet(ROOT + "data/ciq_transcript_list.parquet",
                     columns=["companyid", "transcriptid", "mostimportantdateutc", "mostimportanttimeutc", "is_final", "version_rank", "year"])
tl = tl[(tl["year"] >= 2024)].copy()
tl["call_dt"] = pd.to_datetime(tl["mostimportantdateutc"].dt.strftime("%Y-%m-%d") + " " + tl["mostimportanttimeutc"].fillna("00:00:00"), errors="coerce")
tl = tl.sort_values(["companyid", "call_dt", "is_final", "version_rank"], ascending=[True, True, False, True])
tl = tl.drop_duplicates(["companyid", "call_dt"])
# in_bundle (informational only; nothing downstream uses it): the call is in the NoLBERT-Calls US bundle, if you built it
_bp = ROOT + "NoLBERT-Calls/_bundle/calls_us.parquet"
bundle = set(pd.read_parquet(_bp, columns=["transcriptid"])["transcriptid"].astype("int64")) if os.path.exists(_bp) else set()

# --- company match
keyidx = collections.defaultdict(list)
for row in ci.itertuples():
    keyidx[row.key].append(row)
cmatch = {}
stats = collections.Counter()
fuzzy_report = []
for c in comp:
    k = norm(OVERRIDE.get(c["company"], c["company"]) or c["series_title"].replace("Earnings Call", ""))
    cand = keyidx.get(k, [])
    method = "exact"
    if not cand:
        kt = set(k.split())
        best, bs = None, 0.0
        for row in ci.itertuples():
            rt = set(row.key.split())
            if not rt or not kt:
                continue
            j = len(kt & rt) / len(kt | rt)
            if (kt <= rt or rt <= kt) and max(len(t) for t in (kt & rt or {""})) >= 4:
                j = max(j, 0.75)  # one name contains the other (e.g. "winnebago" in "winnebago industries")
            if j > bs or (j == bs and best is not None and (row.is_us, row.n_calls) > (best.is_us, best.n_calls)):
                best, bs = row, j
        if best is not None and bs >= 0.6:
            cand, method = [best], f"fuzzy {bs:.2f}"
            fuzzy_report.append((c["company"] or c["series_title"], best.companyname, round(bs, 2)))
    if cand:
        best = sorted(cand, key=lambda r: (-int(bool(r.is_us)), -r.n_calls))[0]
        cmatch[c["series"]] = (int(best.companyid), best.gvkey, bool(best.is_us))
        stats["exact" if method == "exact" else "fuzzy"] += 1
    else:
        stats["none"] += 1
print("companies:", dict(stats), "of", len(comp))
print("fuzzy matches (Kalshi name -> Capital IQ name, Jaccard):")
for a, b, s in fuzzy_report:
    print("   ", a, "->", b, s)
print("unmatched Kalshi companies:", [c["company"] or c["series_title"] for c in comp if c["series"] not in cmatch])

# --- call match: latest Capital IQ earnings call within 96 h before the market close (or 3 h after)
calls_by_c = {cid: g for cid, g in tl.groupby("companyid")}
rows = []
qstat = collections.defaultdict(collections.Counter)
for e, g in ev.items():
    s = g[0]["series"]
    close = max(ts(r["close_time"]) for r in g)
    q = f"{close.year}Q{(close.month - 1) // 3 + 1}"
    qstat[q]["events"] += 1
    if s not in cmatch:
        qstat[q]["no_company"] += 1
        continue
    cid, gv, us = cmatch[s]
    g2 = calls_by_c.get(cid)
    if g2 is None:
        qstat[q]["no_call"] += 1
        continue
    w = g2[(g2["call_dt"] <= close + pd.Timedelta(hours=3)) & (g2["call_dt"] >= close - pd.Timedelta(hours=96))]
    if len(w) == 0:
        qstat[q]["no_call"] += 1
        continue
    r = w.iloc[-1]
    tid = int(r["transcriptid"])
    gap = (close - r["call_dt"].to_pydatetime()).total_seconds() / 3600
    qstat[q]["matched"] += 1
    qstat[q]["in_bundle"] += int(tid in bundle)
    rows.append({"event_ticker": e, "series": s, "companyid": cid, "gvkey": gv, "is_us": us, "transcriptid": tid,
                 "call_dt_utc": r["call_dt"].isoformat(), "close_utc": close.isoformat(), "gap_h": round(gap, 2),
                 "in_bundle": int(tid in bundle), "n_contracts": len(g)})
pd.DataFrame(rows).to_csv("feasibility/out/matches.csv", index=False)
print("events matched:", len(rows), "of", len(ev), "| contracts in matched events:", sum(r["n_contracts"] for r in rows))
print("by quarter:", {k: dict(v) for k, v in sorted(qstat.items())})
gaps = sorted(r["gap_h"] for r in rows)
print("hours from call start to market close: median", gaps[len(gaps) // 2], "p10", gaps[len(gaps) // 10], "p90", gaps[9 * len(gaps) // 10])
json.dump({"companies": dict(stats), "n_companies": len(comp), "events_settled": len(ev), "events_matched": len(rows),
           "contracts_matched": sum(r["n_contracts"] for r in rows), "by_quarter": {k: dict(v) for k, v in sorted(qstat.items())},
           "gap_h": {"median": gaps[len(gaps) // 2], "p10": gaps[len(gaps) // 10], "p90": gaps[9 * len(gaps) // 10]}},
          open("feasibility/out/match_summary.json", "w"), indent=1)
