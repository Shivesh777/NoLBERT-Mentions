"""Encoder-free baselines (run once; they are the reference rows of every table).

    python kit/baselines.py

Writes RESULTS/baselines/<run>/preds.parquet for:
    base_rate        constant: share said in synthetic training contracts
    history_rule     P(said | said on the last call) from synthetic training contracts
    lexical          logistic regression on the 9 word-history features, trained on synthetic training contracts
    price            the Kalshi price at each horizon, as is
    price_recal      logistic on logit(price), fitted on Kalshi train
    lexical_recal    logistic on logit(lexical), fitted on Kalshi train
    lexical+price    logistic on logit(price) and logit(lexical), fitted on Kalshi train
    lexical_hindsight, base_rate_hindsight   the same, trained on calls before 2012 (hindsight protocol reference rows)
and RESULTS/baselines/forecast_price/forecast.parquet (ridge from the 9 features to logit(price)).
"""
import numpy as np
import pandas as pd
from config import FEATS, RESULTS
from common import load, logit, fit_logistic, ridge_select, write_preds, kalshi_sets, available_horizons
import os

S, K = load("contracts_synth"), load("contracts_kalshi")
tr = S[S.split == "train"]
sets_s = {"synth_val": S[S.split == "val"], "synth_test": S[S.split == "test"]}
sets_k = kalshi_sets(K)
H = available_horizons(K)


def rows(set_name, ids, p, horizon=np.nan):
    return pd.DataFrame({"set": set_name, "contract_id": np.asarray(ids), "seed": -1, "p": np.asarray(p, float), "horizon": horizon})


# 1. base rate and history rule
base = tr.y.mean()
p1, p0 = tr[tr.said_last == 1].y.mean(), tr[tr.said_last == 0].y.mean()
out_b, out_r = [], []
for name, d in {**sets_s, **sets_k}.items():
    out_b.append(rows(name, d.contract_id, np.full(len(d), base)))
    out_r.append(rows(name, d.contract_id, np.where(d.said_last == 1, p1, p0)))
write_preds("baselines", "base_rate", pd.concat(out_b), {"base_rate": base})
write_preds("baselines", "history_rule", pd.concat(out_r), {"p_said_last": p1, "p_not_said_last": p0})

# 2. lexical logistic
f_lex, coef = fit_logistic(tr[FEATS].values, tr.y.values)
out = [rows(n, d.contract_id, f_lex(d[FEATS].values)) for n, d in {**sets_s, **sets_k}.items()]
write_preds("baselines", "lexical", pd.concat(out), {"features": FEATS, "coef_standardized": coef.tolist()})
K["p_lex"] = f_lex(K[FEATS].values)
sets_k = kalshi_sets(K)

# 2b. hindsight protocol references (trained on calls before 2012), for the 2012-vs-2023 comparison
trh = S[S.split_2012 == "train"]
sets_h = {"h_synth_test": S[S.split_2012 == "test"], "h_synth_test_2025": S[S.split == "test"]}
f_lh, coef_h = fit_logistic(trh[FEATS].values, trh.y.values)
write_preds("baselines", "lexical_hindsight", pd.concat([rows(n, d.contract_id, f_lh(d[FEATS].values)) for n, d in sets_h.items()]),
            {"features": FEATS, "trained_on": "split_2012 == train", "coef_standardized": coef_h.tolist()})
write_preds("baselines", "base_rate_hindsight", pd.concat([rows(n, d.contract_id, np.full(len(d), trh.y.mean())) for n, d in sets_h.items()]),
            {"base_rate": float(trh.y.mean())})

# 3. price, recalibrated price, recalibrated lexical, lexical + price (fitted on Kalshi train, scored on Kalshi train and test)
ktr = K[K.kalshi_split == "train"]
out_p, out_pr, out_lr, out_lp = [], [], [], []
f_lr, _ = fit_logistic(logit(ktr.p_lex.values)[:, None], ktr.y.values)
for name, d in sets_k.items():
    out_lr.append(rows(name, d.contract_id, f_lr(logit(d.p_lex.values)[:, None])))
for h in H:
    col = f"price_{h}h"
    a = ktr[ktr[col].notna()]
    f_pr, _ = fit_logistic(logit(a[col].values)[:, None], a.y.values)
    f_lp, _ = fit_logistic(np.c_[logit(a[col].values), logit(a.p_lex.values)], a.y.values)
    for name, d in sets_k.items():
        d = d[d[col].notna()]
        out_p.append(rows(name, d.contract_id, d[col].values, h))
        out_pr.append(rows(name, d.contract_id, f_pr(logit(d[col].values)[:, None]), h))
        out_lp.append(rows(name, d.contract_id, f_lp(np.c_[logit(d[col].values), logit(d.p_lex.values)]), h))
write_preds("baselines", "price", pd.concat(out_p), {"horizons": H})
write_preds("baselines", "price_recal", pd.concat(out_pr), {"horizons": H})
write_preds("baselines", "lexical_recal", pd.concat(out_lr), {})
write_preds("baselines", "lexical+price", pd.concat(out_lp), {"horizons": H})

# 4. forecast the forecast: predict logit(price) from the 9 features (ridge, alpha chosen on the last 25% of Kalshi train)
fc = []
for h in H:
    col = f"price_{h}h"
    a = ktr[ktr[col].notna()]
    f, alpha = ridge_select(a[FEATS].values, logit(a[col].values), a.call_dt.values)
    for name, d in sets_k.items():
        d = d[d[col].notna()]
        pl = f(d[FEATS].values)
        fc.append(pd.DataFrame({"set": name, "contract_id": d.contract_id.values, "seed": -1, "horizon": h, "pred_logit": pl,
                                "target_logit": logit(d[col].values), "price": d[col].values, "pred_price": 1 / (1 + np.exp(-pl)), "alpha": alpha}))
od = os.path.join(RESULTS, "baselines", "forecast_price")
os.makedirs(od, exist_ok=True)
pd.concat(fc).to_parquet(os.path.join(od, "forecast.parquet"), index=False)
print("baselines written to", os.path.join(RESULTS, "baselines"), "| horizons", H)
