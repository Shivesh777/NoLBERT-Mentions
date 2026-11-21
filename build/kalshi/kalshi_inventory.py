# Run inside work/data/kalshi/ (see the README). Public Kalshi API, no key needed. Resumable: run until all series are done.
import json, urllib.request, urllib.parse, time, sys
B = "https://api.elections.kalshi.com/trade-api/v2"
def get(path, params):
    q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{B}{path}?{q}", timeout=30) as r:
                return json.load(r)
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return {}
t0 = time.time()
ser = get("/series", {"category": "Mentions"})["series"]
earn = [x for x in ser if "EARNINGSMENTION" in x["ticker"].upper() or x["ticker"].upper().startswith("KXMENTIONEAR")]
done = set()
try:
    for line in open("done_series.txt"): done.add(line.strip())
except FileNotFoundError:
    pass
out = open("kalshi_earnings_mention_markets.jsonl", "a"); dn = open("done_series.txt", "a")
for s in earn:
    if s["ticker"] in done: continue
    if time.time() - t0 > 150: break
    recs = []
    for path in ("/markets", "/historical/markets"):
        cursor = None
        while True:
            d = get(path, {"series_ticker": s["ticker"], "limit": 1000, "cursor": cursor})
            for m in d.get("markets", []):
                rec = {k: m.get(k) for k in ["ticker", "event_ticker", "status", "result", "volume_fp", "open_time", "close_time",
                                              "last_price_dollars", "previous_price_dollars", "yes_sub_title", "occurrence_datetime",
                                              "expiration_time", "settlement_ts", "open_interest_fp"]}
                rec["series"] = s["ticker"]; rec["series_title"] = s.get("title"); rec["src"] = path
                recs.append(rec)
            cursor = d.get("cursor")
            if not cursor: break
            time.sleep(0.05)
    for r in recs: out.write(json.dumps(r) + "\n")
    out.flush(); dn.write(s["ticker"] + "\n"); dn.flush()
print("series done:", len(set(open("done_series.txt").read().split())), "of", len(earn), "elapsed", round(time.time() - t0))
