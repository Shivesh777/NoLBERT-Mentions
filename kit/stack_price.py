"""Step R3: add the Kalshi price to the model (every encoder gets the price as an input).

    python kit/stack_price.py nolbert_calls_2023            # uses main_full and main_text

For each run, seed and horizon h, fits on Kalshi train contracts and scores Kalshi train and test:
    <run>+recal : logistic on logit(p_model)                  (model recalibrated to Kalshi, no price)
    <run>+price : logistic on logit(price_h) and logit(p_model) (the model with the price as an input)
The price-only reference (logistic on logit(price_h)) is in RESULTS/baselines/price_recal, the same for every model.
"""
import os, sys, json
import numpy as np
import pandas as pd
from config import RESULTS
from common import load, logit, fit_logistic, write_preds, available_horizons

enc = sys.argv[1]
runs = sys.argv[2:] or ["main_full", "main_text"]
K = load("contracts_kalshi").set_index("contract_id")
H = available_horizons(K.reset_index())
for run in runs:
    f = os.path.join(RESULTS, enc, run, "preds.parquet")
    if not os.path.exists(f):
        print("missing", f)
        continue
    P = pd.read_parquet(f)
    P = P[P.set.isin(["kalshi_train", "kalshi_test"])]
    rec, stk, coefs = [], [], {}
    for s, g in P.groupby("seed"):
        g = g.join(K[["y"] + [f"price_{h}h" for h in H]], on="contract_id")
        tr = g[g.set == "kalshi_train"]
        f_r, b_r = fit_logistic(logit(tr.p.values)[:, None], tr.y.values)
        rec.append(pd.DataFrame({"set": g.set.values, "contract_id": g.contract_id.values, "seed": s, "p": f_r(logit(g.p.values)[:, None]), "horizon": np.nan}))
        for h in H:
            col = f"price_{h}h"
            a = tr[tr[col].notna()]
            f_s, b_s = fit_logistic(np.c_[logit(a[col].values), logit(a.p.values)], a.y.values)
            gg = g[g[col].notna()]
            stk.append(pd.DataFrame({"set": gg.set.values, "contract_id": gg.contract_id.values, "seed": s,
                                     "p": f_s(np.c_[logit(gg[col].values), logit(gg.p.values)]), "horizon": h}))
            coefs[f"seed{s}_h{h}"] = {"const": float(b_s[0]), "price": float(b_s[1]), "model": float(b_s[2])}
    write_preds(enc, f"{run}+recal", pd.concat(rec), {"base_run": run, "fit_on": "kalshi_train"})
    write_preds(enc, f"{run}+price", pd.concat(stk), {"base_run": run, "fit_on": "kalshi_train", "horizons": H, "standardized_coefficients": coefs})
    print(enc, run, "-> +recal, +price for horizons", H)
