# Run inside work/ (see the README). Public Kalshi API only.
# For each earnings-call mention series, reads the company's legal name from one contract's rules
# ("If X is said by any <Company> representative ...") and writes data/kalshi/kalshi_series_companies.csv.
import csv, json, re, time, urllib.request, collections

B = "https://api.elections.kalshi.com/trade-api/v2"
rows = [json.loads(l) for l in open("data/kalshi/kalshi_earnings_mention_markets.jsonl")]
by_series = collections.defaultdict(list)
for r in rows:
    by_series[r["series"]].append(r)


def get(path):
    for a in range(4):
        try:
            with urllib.request.urlopen(B + path, timeout=30) as resp:
                return json.load(resp)
        except Exception:
            time.sleep(1.5 * (a + 1))
    return {}


out = []
for s, g in sorted(by_series.items()):
    g = sorted(g, key=lambda r: r["src"] != "/historical/markets")  # try archived first
    name = None
    for r in g[:3]:
        path = f"/historical/markets/{r['ticker']}" if r["src"] == "/historical/markets" else f"/markets/{r['ticker']}"
        m = get(path).get("market", {})
        rp = m.get("rules_primary") or ""
        mm = re.search(r"said by any (.+?) representative", rp)
        time.sleep(0.25)
        if mm:
            name = mm.group(1).strip()
            break
    suffix = s.replace("KXEARNINGSMENTION", "").replace("KXMENTIONEARN", "")
    out.append({"series": s, "suffix": suffix, "series_title": g[0].get("series_title"), "company": name or "",
                "n_events": len({r["event_ticker"] for r in g}), "n_contracts": len({r["ticker"] for r in g})})

with open("data/kalshi/kalshi_series_companies.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
print("series", len(out), "with company name", sum(1 for o in out if o["company"]))
