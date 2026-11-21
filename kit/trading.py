"""Trading rules on Kalshi test contracts after fees (step R6, for every main-protocol encoder and the baselines).

    python kit/trading.py deberta_calls_2023          # all runs of that model
    python kit/trading.py baselines

Rule, for the 3-seed average probability p at horizon h (runs without a horizon are traded at every horizon):
    buy YES at the ask  if p >= ask + fee(ask) + margin
    buy NO at 1 - bid   if 1 - p >= (1 - bid) + fee(1 - bid) + margin
held to settlement; fee(x) = 0.07 x (1 - x) per contract; one contract per signal.
Reports trades, mean profit per contract in cents with a standard error clustered by Kalshi event, hit rate.
Writes RESULTS/<model>/trading.csv.
"""
import os, sys, glob
import numpy as np
import pandas as pd
from config import RESULTS, FEE, MARGINS
from common import load, available_horizons

model = sys.argv[1]
K = load("contracts_kalshi").set_index("contract_id")
H = available_horizons(K.reset_index())
rows = []
for f in sorted(glob.glob(os.path.join(RESULTS, model, "*", "preds.parquet"))):
    run = os.path.basename(os.path.dirname(f))
    P = pd.read_parquet(f)
    P = P[P.set == "kalshi_test"]
    if P.empty or run == "price":
        continue
    for h in H:
        g = P[P.horizon == h] if P.horizon.notna().any() else P
        if g.empty:
            continue
        p = g.groupby("contract_id").p.mean()
        d = K.loc[p.index, ["y", "event", f"bid_{h}h", f"ask_{h}h"]].assign(p=p.values).dropna()
        b, a, y = d[f"bid_{h}h"].values, d[f"ask_{h}h"].values, d.y.values
        for m in MARGINS:
            buy_yes = d.p.values >= a + FEE * a * (1 - a) + m
            buy_no = (~buy_yes) & ((1 - d.p.values) >= (1 - b) + FEE * (1 - b) * b + m)
            pnl = np.where(buy_yes, y - a - FEE * a * (1 - a), np.where(buy_no, (1 - y) - (1 - b) - FEE * (1 - b) * b, np.nan))
            t = ~np.isnan(pnl)
            if t.sum() < 10:
                rows.append({"run": run, "horizon": h, "margin": m, "trades": int(t.sum())})
                continue
            x = pd.DataFrame({"pnl": pnl[t], "ev": d.event.values[t]})
            mu = x.pnl.mean()
            G = x.ev.nunique()
            se = np.sqrt(((x.groupby("ev").pnl.sum() - x.groupby("ev").size() * mu) ** 2).sum() / len(x) ** 2 * G / max(G - 1, 1))
            rows.append({"run": run, "horizon": h, "margin": m, "trades": int(t.sum()), "events": int(G), "yes_share": float(buy_yes[t].mean()),
                         "mean_cents": 100 * mu, "se_cents": 100 * se, "hit_rate": float((x.pnl > 0).mean()), "total_dollars": float(x.pnl.sum())})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(RESULTS, model, "trading.csv"), index=False)
print(T.round(3).to_string(index=False))
