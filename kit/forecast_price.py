"""Step R4: forecast the forecast. How well does each encoder's representation predict the Kalshi price itself?

    python kit/forecast_price.py nolbert_calls_2023 [run]      # run defaults to main_full

Regressors: the head's last hidden layer (256 numbers per contract, from hidden.npz) for each seed.
Target: logit(price_h). Ridge regression, alpha chosen on the last 25% (by date) of Kalshi train, scored on Kalshi test.
Also reports, with no fitting at all, how close the head's own probability is to the price (correlation and MAE).
Writes RESULTS/<encoder>/forecast_price/forecast.parquet and closeness.json.
"""
import os, sys, json
import numpy as np
import pandas as pd
from config import RESULTS
from common import load, logit, ridge_select, available_horizons

enc = sys.argv[1]
run = sys.argv[2] if len(sys.argv) > 2 else "main_full"
K = load("contracts_kalshi").set_index("contract_id")
H = available_horizons(K.reset_index())
z = np.load(os.path.join(RESULTS, enc, run, "hidden.npz"))
P = pd.read_parquet(os.path.join(RESULTS, enc, run, "preds.parquet"))
seeds = sorted(P.seed.unique())
out, close = [], {}
for s in seeds:
    ids_tr, X_tr = z[f"kalshi_train_seed{s}_ids"], z[f"kalshi_train_seed{s}_h"].astype(np.float32)
    ids_te, X_te = z[f"kalshi_test_seed{s}_ids"], z[f"kalshi_test_seed{s}_h"].astype(np.float32)
    for h in H:
        col = f"price_{h}h"
        mtr = K.loc[ids_tr, col].notna().values
        mte = K.loc[ids_te, col].notna().values
        f, alpha = ridge_select(X_tr[mtr], logit(K.loc[ids_tr[mtr], col].values), K.loc[ids_tr[mtr], "call_dt"].values)
        for name, ids, X, msk in (("kalshi_train", ids_tr, X_tr, mtr), ("kalshi_test", ids_te, X_te, mte)):
            pl = f(X[msk])
            out.append(pd.DataFrame({"set": name, "contract_id": ids[msk], "seed": s, "horizon": h, "pred_logit": pl,
                                     "target_logit": logit(K.loc[ids[msk], col].values), "price": K.loc[ids[msk], col].values,
                                     "pred_price": 1 / (1 + np.exp(-pl)), "alpha": alpha}))
ens = P[P.set == "kalshi_test"].groupby("contract_id").p.mean()
for h in H:
    pr = K.loc[ens.index, f"price_{h}h"]
    m = pr.notna().values
    close[str(h)] = {"n": int(m.sum()), "corr": float(np.corrcoef(ens.values[m], pr.values[m])[0, 1]), "mae": float(np.mean(np.abs(ens.values[m] - pr.values[m])))}
od = os.path.join(RESULTS, enc, "forecast_price")
os.makedirs(od, exist_ok=True)
pd.concat(out).to_parquet(os.path.join(od, "forecast.parquet"), index=False)
json.dump({"run": run, "zero_shot_closeness_kalshi_test": close}, open(os.path.join(od, "closeness.json"), "w"), indent=1)
print(enc, "forecast-the-forecast written; zero-shot closeness:", {h: (round(v["corr"], 3), round(v["mae"], 3)) for h, v in close.items()})
