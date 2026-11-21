# Run inside work/data/kalshi/ (see the README). Public Kalshi API, no key needed.
# Live (not yet archived) settled contracts: batch candlesticks endpoint, one request per event.
import json, urllib.request, urllib.parse, time, datetime as dt
from collections import defaultdict
import os
WINDOW_H = int(os.environ.get("KALSHI_WINDOW_H", "240"))   # hours of hourly candles before the market closes
B = "https://api.elections.kalshi.com/trade-api/v2"
def ts(s):
    s = s.replace("Z", "+00:00")
    if "." in s:
        h, rest = s.split(".", 1); i = max(rest.find("+"), rest.find("-")); s = h + (rest[i:] if i >= 0 else "")
    return int(dt.datetime.fromisoformat(s).timestamp())
done = set(json.loads(l)["ticker"] for l in open(f"kalshi_mention_candles_{WINDOW_H}h.jsonl"))
recs = {}
for l in open("kalshi_earnings_mention_markets.jsonl"):
    r = json.loads(l)
    if r["status"] in ("finalized", "settled") and r["result"] in ("yes", "no") and r["src"] == "/markets" and r["ticker"] not in done:
        recs[r["ticker"]] = r
ev = defaultdict(list)
for r in recs.values(): ev[r["event_ticker"]].append(r)
out = open(f"kalshi_mention_candles_{WINDOW_H}h.jsonl", "a"); n = 0; fails = 0; t0 = time.time()
def f(x, k):
    v = x.get(k + "_dollars", x.get(k)) if isinstance(x, dict) else None
    return float(v) if v not in (None, "") else None
for e, grp in ev.items():
    if time.time() - t0 > 150: break
    cts = {r["ticker"]: ts(r["close_time"]) for r in grp}
    st = min(cts.values()) - WINDOW_H * 3600; en = max(cts.values())
    tick = [r["ticker"] for r in grp]
    for i in range(0, len(tick), 100):
        q = urllib.parse.urlencode({"market_tickers": ",".join(tick[i:i+100]), "start_ts": st, "end_ts": en, "period_interval": 60})
        d = None
        for a in range(4):
            try:
                with urllib.request.urlopen(f"{B}/markets/candlesticks?{q}", timeout=30) as resp: d = json.load(resp); break
            except Exception: time.sleep(2 * (a + 1))
        time.sleep(0.25)
        if d is None: fails += 1; continue
        for m in d.get("markets", []):
            t = m.get("market_ticker") or m.get("ticker"); ct = cts.get(t)
            if ct is None: continue
            rec = {"ticker": t, "close_ts": ct, "n": 0, "h": [], "bid": [], "ask": [], "px": [], "vol": [], "via": "batch"}
            for k in m.get("candlesticks", []):
                if k["end_period_ts"] > ct or k["end_period_ts"] < ct - WINDOW_H * 3600: continue
                rec["h"].append(round((ct - k["end_period_ts"]) / 3600, 2))
                rec["bid"].append(f(k.get("yes_bid", {}), "close")); rec["ask"].append(f(k.get("yes_ask", {}), "close"))
                rec["px"].append(f(k.get("price", {}), "close"))
                vv = k.get("volume_fp", k.get("volume")); rec["vol"].append(float(vv) if vv not in (None, "") else 0.0)
            rec["n"] = len(rec["h"])
            out.write(json.dumps(rec) + "\n"); n += 1
out.flush()
print("live markets todo", len(recs), "events", len(ev), "written", n, "fail requests", fails, "elapsed", round(time.time() - t0))
