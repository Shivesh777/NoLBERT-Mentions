"""Collect the results of every model into the summary tables.

    python kit/make_tables.py

Needs RESULTS/<model>/metrics.csv for every model (run kit/evaluate.py <model> first) and the preds files for paired tests.
Writes RESULTS/tables/:
    T1_kalshi_test.csv        Kalshi test, common priced sample: every model's Brier/AUC/log loss with 95% intervals
    T2_synth_test.csv         synthetic 2025-26 test: every encoder (text, full) and the baselines
    T3_with_price.csv         each encoder + price vs price alone, by horizon
    T4_forecast_price.csv     forecast-the-forecast: R2 and correlation with the price, by encoder and horizon
    T5_hindsight.csv          2023 vs 2012 vintages: lead on 2013-23 (seen) vs 2025-26 (unseen), and the premium
    T6_paired_vs_nolbert.csv  paired Brier differences, every encoder vs NoLBERT-Calls-2023, same contracts
    T7_paired_vs_price.csv    paired Brier and AUC differences, every model + price vs the price alone (1 h, Kalshi test)
    trading_all.csv           every model's trading.csv stacked
"""
import os, glob, json
import numpy as np
import pandas as pd
from config import RESULTS, ENCODERS, N_BOOT
from common import load
from metrics import paired_diff, brier

OUT = os.path.join(RESULTS, "tables")
os.makedirs(OUT, exist_ok=True)
M = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RESULTS, "*", "metrics.csv"))], ignore_index=True)
M["label"] = M.model.map(lambda m: ENCODERS.get(m, {}).get("label", m))
cols = ["label", "run", "horizon", "n", "brier", "brier_lo", "brier_hi", "auc", "auc_lo", "auc_hi", "logloss", "ece", "brier_seed_sd"]

t1 = M[(M.set == "kalshi_test") & (M["sample"] == "priced_1h") & (M.horizon.isna() | (M.horizon == 1))]
t1.sort_values("brier")[cols].to_csv(os.path.join(OUT, "T1_kalshi_test.csv"), index=False)
t2 = M[(M.set == "synth_test") & (M["sample"] == "all")]
t2.sort_values("brier")[cols].to_csv(os.path.join(OUT, "T2_synth_test.csv"), index=False)

price = M[(M.model == "baselines") & (M.run == "price_recal") & (M.set == "kalshi_test") & (M["sample"] == "all")][["horizon", "brier"]].rename(columns={"brier": "brier_price"})
t3 = M[M.run.str.endswith("+price") & (M.set == "kalshi_test") & (M["sample"] == "all")].merge(price, on="horizon")
t3["gain_over_price"] = t3.brier_price - t3.brier
t3[["label", "run", "horizon", "n", "brier", "brier_price", "gain_over_price", "auc"]].sort_values(["horizon", "brier"]).to_csv(os.path.join(OUT, "T3_with_price.csv"), index=False)

rows = []
for f in glob.glob(os.path.join(RESULTS, "*", "metrics.json")):
    model = os.path.basename(os.path.dirname(f))
    for k, v in json.load(open(f)).get("forecast_the_forecast", {}).items():
        run, st, h = k.split("|")
        if st == "kalshi_test":
            rows.append({"label": ENCODERS.get(model, {}).get("label", model), "run": run, "horizon": int(float(h)), **v})
pd.DataFrame(rows).sort_values(["horizon", "r2_logit"], ascending=[True, False]).to_csv(os.path.join(OUT, "T4_forecast_price.csv"), index=False)

h = M[(M.run == "hindsight_full") & (M["sample"] == "all") & M.set.isin(["h_synth_test", "h_synth_test_2025"])]
t5 = []
for fam in ("nolbert", "chronobert"):
    a, b = h[h.model == f"{fam}_calls_2023"], h[h.model == f"{fam}_calls_2012"]
    if len(a) and len(b):
        lead_seen = b[b.set == "h_synth_test"].brier.iloc[0] - a[a.set == "h_synth_test"].brier.iloc[0]
        lead_unseen = b[b.set == "h_synth_test_2025"].brier.iloc[0] - a[a.set == "h_synth_test_2025"].brier.iloc[0]
        t5.append({"family": fam, "lead_2013_23_brier": lead_seen, "lead_2025_26_brier": lead_unseen, "premium": lead_seen - lead_unseen})
pd.DataFrame(t5).to_csv(os.path.join(OUT, "T5_hindsight.csv"), index=False)

# paired tests on identical contracts: every encoder's main_full (+price at 1h) vs NoLBERT-Calls-2023
K = load("contracts_kalshi").set_index("contract_id")
S = load("contracts_synth").set_index("contract_id")


def ens(model, run, st, horizon=None):
    f = os.path.join(RESULTS, model, run, "preds.parquet")
    if not os.path.exists(f):
        return None
    P = pd.read_parquet(f)
    P = P[P.set == st]
    if horizon is not None:
        P = P[P.horizon == horizon]
    return P.groupby("contract_id").p.mean()


t6 = []
for run, st, hz in (("main_full", "synth_test", None), ("main_text", "synth_test", None), ("main_full", "kalshi_test", None),
                    ("main_full+price", "kalshi_test", 1)):
    ref = ens("nolbert_calls_2023", run, st, hz)
    if ref is None:
        continue
    for e in ENCODERS:
        if e == "nolbert_calls_2023":
            continue
        o = ens(e, run, st, hz)
        if o is None:
            continue
        ids = ref.index.intersection(o.index)
        lab = K if st.startswith("kalshi") else S
        y = lab.loc[ids, "y"].values
        cl = lab.loc[ids, "event" if st.startswith("kalshi") else "transcriptid"].values
        r = paired_diff(o.loc[ids].values, ref.loc[ids].values, y, cl, "brier", N_BOOT)
        t6.append({"run": run, "set": st, "horizon": hz, "other": ENCODERS[e]["label"], "n": len(ids),
                   "brier_other_minus_nolbert": r["diff"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "p": r["p"]})
pd.DataFrame(t6).to_csv(os.path.join(OUT, "T6_paired_vs_nolbert.csv"), index=False)
# T7: does the text add to the price? every +price run vs the recalibrated price alone, 1 h before the call, same contracts
t7 = []
ref = ens("baselines", "price_recal", "kalshi_test", 1)
if ref is not None:
    for model in list(ENCODERS) + ["baselines"]:
        for run in ("main_full+price", "main_text+price", "lexical+price"):
            o = ens(model, run, "kalshi_test", 1)
            if o is None:
                continue
            ids = ref.index.intersection(o.index)
            y, cl = K.loc[ids, "y"].values, K.loc[ids, "event"].values
            r = paired_diff(o.loc[ids].values, ref.loc[ids].values, y, cl, "brier", N_BOOT)
            ra = paired_diff(o.loc[ids].values, ref.loc[ids].values, y, cl, "auc", N_BOOT)
            t7.append({"model": ENCODERS.get(model, {}).get("label", model), "run": run, "n": len(ids),
                       "brier_minus_price": r["diff"], "ci_lo": r["ci"][0], "ci_hi": r["ci"][1], "p": r["p"],
                       "auc_minus_price": ra["diff"], "auc_ci_lo": ra["ci"][0], "auc_ci_hi": ra["ci"][1]})
pd.DataFrame(t7).to_csv(os.path.join(OUT, "T7_paired_vs_price.csv"), index=False)
tr = [pd.read_csv(f).assign(model=os.path.basename(os.path.dirname(f))) for f in glob.glob(os.path.join(RESULTS, "*", "trading.csv"))]
if tr:
    pd.concat(tr).to_csv(os.path.join(OUT, "trading_all.csv"), index=False)
print("tables in", OUT)
for f in sorted(glob.glob(os.path.join(OUT, "T*.csv"))):
    print("\n##", os.path.basename(f))
    try:
        print(pd.read_csv(f).round(4).head(25).to_string(index=False))
    except pd.errors.EmptyDataError:
        print("(empty: the runs it needs are not in RESULTS yet)")
