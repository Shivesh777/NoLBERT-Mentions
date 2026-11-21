"""Score every prediction file of a model with the shared metrics.

    python kit/evaluate.py nolbert_calls_2023        # or: baselines

Reads RESULTS/<model>/*/preds.parquet (and */forecast.parquet), writes RESULTS/<model>/metrics.csv, metrics.json and
metrics_by_period.csv (Brier and AUC by call year for synthetic sets and by calendar quarter for Kalshi sets, no intervals).
For each run, set and horizon it reports the 3-seed ensemble (mean probability over seeds) with cluster-bootstrap intervals
(clusters: the target call for synthetic sets, the Kalshi event for Kalshi sets) and the spread of the single-seed scores.
Kalshi sets are scored on all contracts and on the common sample that has a 1-hour price ("priced_1h"), so every model,
with or without prices, can be compared on the same contracts.
"""
import os, sys, glob, json
import numpy as np
import pandas as pd
from config import RESULTS, N_BOOT
from common import load
from metrics import summarize, brier, auc, regression_summary

model = sys.argv[1]
S, K = load("contracts_synth"), load("contracts_kalshi")
ys = S.set_index("contract_id")[["y", "transcriptid"]]
yk = K.set_index("contract_id")[["y", "event", "price_1h"]]
rows, js, per = [], {}, []
per_s, per_k = S.set_index("contract_id").year.astype(str), K.set_index("contract_id").call_dt.dt.to_period("Q").astype(str)
for f in sorted(glob.glob(os.path.join(RESULTS, model, "*", "preds.parquet"))):
    run = os.path.basename(os.path.dirname(f))
    P = pd.read_parquet(f)
    P["horizon"] = P["horizon"].fillna(-1)
    for (st, h), g in P.groupby(["set", "horizon"]):
        lab = yk if st.startswith("kalshi") or st.startswith("h_kalshi") else ys
        ens = g.groupby("contract_id").p.mean()
        ids = ens.index.values
        y = lab.loc[ids, "y"].values
        cl = lab.loc[ids, "event" if "event" in lab.columns else "transcriptid"].values
        pr = (per_k if lab is yk else per_s).loc[ids].values
        for k, msk in pd.Series(np.arange(len(ids))).groupby(pr):
            msk = msk.values
            per.append({"model": model, "run": run, "set": st, "horizon": None if h == -1 else h, "period": k, "n": len(msk),
                        "said_share": float(y[msk].mean()), "brier": brier(ens.values[msk], y[msk]), "auc": auc(ens.values[msk], y[msk]),
                        "mean_p": float(ens.values[msk].mean())})
        samples = {"all": np.ones(len(ids), bool)}
        if "price_1h" in lab.columns:
            samples["priced_1h"] = lab.loc[ids, "price_1h"].notna().values
        for sname, msk in samples.items():
            if msk.sum() < 20:
                continue
            m = summarize(ens.values[msk], y[msk], cl[msk], n_boot=N_BOOT)
            seed_scores = [brier(gg.set_index("contract_id").p.loc[ids[msk]].values, y[msk])
                           for _, gg in g.groupby("seed") if set(ids[msk]) <= set(gg.contract_id)]
            row = {"model": model, "run": run, "set": st, "horizon": None if h == -1 else h, "sample": sname,
                   "seeds": int(g.seed.nunique()), **{k: v for k, v in m.items() if not k.endswith("_ci")},
                   "brier_lo": m["brier_ci"][0], "brier_hi": m["brier_ci"][1], "auc_lo": m["auc_ci"][0], "auc_hi": m["auc_ci"][1],
                   "brier_seed_sd": float(np.std(seed_scores)) if len(seed_scores) > 1 else None}
            rows.append(row)
for f in sorted(glob.glob(os.path.join(RESULTS, model, "*", "forecast.parquet"))):
    run = os.path.basename(os.path.dirname(f))
    F = pd.read_parquet(f)
    for (st, h), g in F.groupby(["set", "horizon"]):
        e = g.groupby("contract_id")[["pred_logit", "target_logit", "price", "pred_price"]].mean()
        js[f"{run}|{st}|{h}"] = regression_summary(e.pred_logit, e.target_logit, e.price, e.pred_price)
M = pd.DataFrame(rows)
M.to_csv(os.path.join(RESULTS, model, "metrics.csv"), index=False)
pd.DataFrame(per).to_csv(os.path.join(RESULTS, model, "metrics_by_period.csv"), index=False)
json.dump({"forecast_the_forecast": js}, open(os.path.join(RESULTS, model, "metrics.json"), "w"), indent=1)
with pd.option_context("display.width", 200, "display.max_rows", 400):
    show = M[(M["sample"] == "all") | M.set.str.startswith("kalshi")][["run", "set", "horizon", "sample", "n", "brier", "brier_lo", "brier_hi", "auc", "logloss"]]
    print(show.round(4).to_string(index=False))
for k, v in js.items():
    print("forecast", k, {a: round(b, 4) for a, b in v.items()})
