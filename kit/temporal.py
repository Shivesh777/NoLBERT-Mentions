"""Temporal analysis on Kalshi test contracts (runs on whatever results exist).

    python kit/temporal.py

Writes RESULTS/temporal/:
    market_by_horizon.csv     the market alone by horizon: n, Brier, AUC, mean spread, share quoted, calibration error
    calibration_price.csv     calibration of the price at each horizon (10 bins)
    price_discovery.csv       does the price move toward the model? For each model and early horizon e (and late
                              horizon 1 h): slope of  price_1h - price_e  on  p_model - price_e  (event-clustered SE),
                              and the same for the outcome  y - price_e. A positive slope means the market later
                              moves in the direction the text model pointed to.
    gain_by_horizon.csv       Brier of model+price minus Brier of price alone, by horizon, for every +price run
Models: each encoder's main_text and main_full (3-seed average), and the lexical baseline.
"""
import os, glob
import numpy as np
import pandas as pd
from config import RESULTS, ENCODERS
from common import load, available_horizons
from metrics import brier, auc, ece, calibration_table

OUT = os.path.join(RESULTS, "temporal")
os.makedirs(OUT, exist_ok=True)
K = load("contracts_kalshi")
K = K[K.kalshi_split == "test"].set_index("contract_id")
H = available_horizons(K.reset_index())

# 1. the market alone
rows, cal = [], []
for h in H:
    d = K[K[f"price_{h}h"].notna()]
    sp = (d[f"ask_{h}h"] - d[f"bid_{h}h"]).dropna()
    rows.append({"horizon": h, "n": len(d), "share_priced": len(d) / len(K), "brier": brier(d[f"price_{h}h"], d.y),
                 "auc": auc(d[f"price_{h}h"], d.y), "ece": ece(d[f"price_{h}h"], d.y), "mean_spread": float(sp.mean()) if len(sp) else None})
    cal += [{"horizon": h, **r} for r in calibration_table(d[f"price_{h}h"].values, d.y.values)]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "market_by_horizon.csv"), index=False)
pd.DataFrame(cal).to_csv(os.path.join(OUT, "calibration_price.csv"), index=False)


def slope(x, yv, cl):
    """OLS slope of yv on x with intercept; standard error clustered by cl."""
    X = np.c_[np.ones(len(x)), x]
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ yv
    u = yv - X @ b
    S = pd.DataFrame(X * u[:, None]).groupby(np.asarray(cl)).sum().values
    G = len(S)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * G / max(G - 1, 1)
    return float(b[1]), float(np.sqrt(V[1, 1]))


# 2. price discovery: does the market move toward the model?
models = {}
for e in ENCODERS:
    for run in ("main_text", "main_full"):
        f = os.path.join(RESULTS, e, run, "preds.parquet")
        if os.path.exists(f):
            P = pd.read_parquet(f)
            models[(ENCODERS[e]["label"], run)] = P[P.set == "kalshi_test"].groupby("contract_id").p.mean()
f = os.path.join(RESULTS, "baselines", "lexical", "preds.parquet")
if os.path.exists(f):
    P = pd.read_parquet(f)
    models[("baselines", "lexical")] = P[P.set == "kalshi_test"].groupby("contract_id").p.mean()
disc = []
for (label, run), p in models.items():
    for e_h in [h for h in H if h > 1]:
        d = K.loc[p.index].assign(p=p.values)
        d = d[d[f"price_{e_h}h"].notna() & d.price_1h.notna()]
        if len(d) < 50:
            continue
        x = (d.p - d[f"price_{e_h}h"]).values
        b1, s1 = slope(x, (d.price_1h - d[f"price_{e_h}h"]).values, d.event.values)
        b2, s2 = slope(x, (d.y - d[f"price_{e_h}h"]).values, d.event.values)
        disc.append({"model": label, "run": run, "early_horizon": e_h, "n": len(d), "events": d.event.nunique(),
                     "slope_price_move": b1, "se_price_move": s1, "slope_outcome": b2, "se_outcome": s2,
                     "corr_model_gap_price_move": float(np.corrcoef(x, d.price_1h - d[f"price_{e_h}h"])[0, 1])})
pd.DataFrame(disc).to_csv(os.path.join(OUT, "price_discovery.csv"), index=False)

# 3. gain over the price by horizon (from each model's metrics.csv; same contracts at each horizon)
g = []
for f in glob.glob(os.path.join(RESULTS, "*", "metrics.csv")):
    M = pd.read_csv(f)
    M = M[(M.set == "kalshi_test") & (M["sample"] == "all")]
    ref = None
    bp = os.path.join(RESULTS, "baselines", "metrics.csv")
    if os.path.exists(bp):
        B = pd.read_csv(bp)
        ref = B[(B.run == "price_recal") & (B.set == "kalshi_test") & (B["sample"] == "all")].set_index("horizon").brier
    for r in M[M.run.str.endswith("+price")].itertuples():
        if ref is not None and r.horizon in ref.index:
            g.append({"model": r.model, "run": r.run, "horizon": r.horizon, "n": r.n, "brier": r.brier,
                      "brier_price": float(ref.loc[r.horizon]), "gain": float(ref.loc[r.horizon] - r.brier)})
pd.DataFrame(g).to_csv(os.path.join(OUT, "gain_by_horizon.csv"), index=False)
print("temporal analysis written to", OUT, "| horizons", H, "| models", len(models))
print(pd.DataFrame(rows).round(4).to_string(index=False))
if disc:
    print(pd.DataFrame(disc).round(3).to_string(index=False))
