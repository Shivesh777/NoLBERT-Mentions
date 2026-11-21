# Run inside work/data/kalshi/ (see the README). Public Kalshi API, no key needed.
# Pull hourly candlesticks (public Kalshi API) for settled earnings-mention contracts.
# Window: WINDOW_H hours (env KALSHI_WINDOW_H, default 240 = 10 days) before close_time to close_time. Stores compact arrays; resumable; stops after BUDGET seconds.
import json, urllib.request, urllib.parse, time, sys, threading, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import os
WINDOW_H = int(os.environ.get("KALSHI_WINDOW_H", "240"))   # hours of hourly candles before the market closes
B = "https://api.elections.kalshi.com/trade-api/v2"
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 140
lock = threading.Lock(); last = [0.0]; codes = {}
def throttle(rate=4.6):
    with lock:
        now = time.time(); wait = last[0] + 1.0 / rate - now
        if wait > 0: time.sleep(wait)
        last[0] = time.time()
def get(path, params):
    q = urllib.parse.urlencode(params)
    for attempt in range(4):
        throttle()
        try:
            with urllib.request.urlopen(f"{B}{path}?{q}", timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            codes[e.code] = codes.get(e.code, 0) + 1
            if e.code == 404: return {"_404": True}
            time.sleep((3.0 if e.code == 429 else 1.0) * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None
def ts(s):
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, rest = s.split(".", 1)
        i = max(rest.find("+"), rest.find("-"))
        s = head + (rest[i:] if i >= 0 else "")
    return int(dt.datetime.fromisoformat(s).timestamp())
seen = {}
for l in open("kalshi_earnings_mention_markets.jsonl"):
    r = json.loads(l)
    if r["status"] in ("finalized", "settled") and r["result"] in ("yes", "no"):
        seen[r["ticker"]] = r
done = set()
try:
    for l in open(f"kalshi_mention_candles_{WINDOW_H}h.jsonl"): done.add(json.loads(l)["ticker"])
except FileNotFoundError: pass
todo = [r for t, r in seen.items() if t not in done]
t0 = time.time(); out = open(f"kalshi_mention_candles_{WINDOW_H}h.jsonl", "a"); wl = threading.Lock(); n_ok = [0]; n_fail = [0]
def dollars(x, k):
    v = x.get(k + "_dollars", x.get(k)) if isinstance(x, dict) else None
    return float(v) if v not in (None, "") else None
def f(r):
    if time.time() - t0 > BUDGET: return
    ct = ts(r["close_time"]); st = ct - WINDOW_H * 3600
    if r["src"] == "/historical/markets":
        path = f"/historical/markets/{r['ticker']}/candlesticks"
    else:
        path = f"/series/{r['series']}/markets/{r['ticker']}/candlesticks"
    d = get(path, {"start_ts": st, "end_ts": ct, "period_interval": 60})
    if d is None: n_fail[0] += 1; return
    c = d.get("candlesticks", []) if isinstance(d, dict) else []
    rec = {"ticker": r["ticker"], "close_ts": ct, "n": len(c), "h": [], "bid": [], "ask": [], "px": [], "vol": []}
    for k in c:
        rec["h"].append(round((ct - k["end_period_ts"]) / 3600, 2))
        # historical endpoint: "close" in dollars; live endpoint: "close_dollars" strings (same as kalshi_candles_live.py)
        yb, ya, px = (dollars(k.get(x), "close") for x in ("yes_bid", "yes_ask", "price"))
        rec["bid"].append(yb); rec["ask"].append(ya); rec["px"].append(px)
        vv = k.get("volume_fp", k.get("volume")); rec["vol"].append(float(vv) if vv not in (None, "") else 0.0)
    if d.get("_404"): rec["err"] = 404
    with wl:
        out.write(json.dumps(rec) + "\n"); out.flush(); n_ok[0] += 1
with ThreadPoolExecutor(6) as ex:
    list(ex.map(f, todo))
print("codes", codes); print("settled", len(seen), "done before", len(done), "new", n_ok[0], "fail", n_fail[0], "elapsed", round(time.time() - t0))
