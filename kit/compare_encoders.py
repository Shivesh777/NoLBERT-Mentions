"""Encoder comparison: is any encoder better than NoLBERT-Calls? Runs on whatever results exist.

    python kit/compare_encoders.py            # all three parts
    python kit/compare_encoders.py main       # or one part: main | hindsight | price
    python kit/compare_encoders.py hindsight h_synth_test   # hindsight, one test set at a time (keeps the others)
    python kit/compare_encoders.py premium    # T8c only

Writes RESULTS/tables/:
    T8a_main_vs_nolbert.csv       main protocol: every encoder vs NoLBERT-Calls-2023 on identical contracts. main_full and
                                  main_text on synthetic test (2025-26) and Kalshi test; main_full+price and main_text+price
                                  on Kalshi test at every horizon
    T8b_hindsight_vs_nolbert.csv  hindsight protocol (train <2012): every encoder vs NoLBERT-Calls-2023, and the 2012
                                  encoders also vs NoLBERT-Calls-2012 (same cutoff), on 2013-23, 2025-26 and Kalshi test
    T8c_lookahead_premium.csv     look-ahead premium of every 2023 vintage with a hindsight run, against NoLBERT-Calls-2012:
                                  its lead on 2013-23 (years its text covers) minus its lead on 2025-26 (seen by none)
    T9_text_vs_price.csv          every '+price' stack (and word history + price) vs the recalibrated price alone, at every
                                  horizon, Kalshi test
Columns: n, brier (the model), brier_ref, brier_diff = model - reference with a paired cluster-bootstrap 95% interval
(clusters: calls; Kalshi: events) and two-sided p, and the same for AUC. Negative brier_diff = the model is better.
Predictions are 3-seed averages per contract. No transcript text is read.
"""
import os
import sys
import numpy as np
import pandas as pd
from config import RESULTS, ENCODERS, N_BOOT, HORIZONS
from common import load
from metrics import paired_diff, brier, auc, _boot_weights

OUT = os.path.join(RESULTS, "tables")
os.makedirs(OUT, exist_ok=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "all"
K = load("contracts_kalshi").set_index("contract_id")
S = load("contracts_synth").set_index("contract_id")
REF = "nolbert_calls_2023"
_cache = {}


def ens(model, run, st, horizon=None):
    """3-seed average p per contract for one run and set (and horizon, for the +price stacks); None if absent."""
    f = os.path.join(RESULTS, model, run, "preds.parquet")
    if not os.path.exists(f):
        return None
    if f not in _cache:
        _cache[f] = pd.read_parquet(f)
    P = _cache[f]
    P = P[P.set == st]
    if horizon is not None:
        P = P[P.horizon == horizon]
    return P.groupby("contract_id").p.mean() if len(P) else None


def compare(a, b, st):
    ids = a.index.intersection(b.index)
    L, c = (K, "event") if "kalshi" in st else (S, "transcriptid")
    y, cl = L.loc[ids, "y"].values.astype(float), L.loc[ids, c].values
    pa, pb = a.loc[ids].values, b.loc[ids].values
    rb = paired_diff(pa, pb, y, cl, "brier", N_BOOT)
    ra = paired_diff(pa, pb, y, cl, "auc", N_BOOT)
    return {"n": len(ids), "brier": brier(pa, y), "brier_ref": brier(pb, y), "brier_diff": rb["diff"], "ci_lo": rb["ci"][0],
            "ci_hi": rb["ci"][1], "p": rb["p"], "auc": auc(pa, y), "auc_ref": auc(pb, y), "auc_diff": ra["diff"],
            "auc_ci_lo": ra["ci"][0], "auc_ci_hi": ra["ci"][1]}


def label(m):
    return ENCODERS[m]["label"] if m in ENCODERS else m


def show(df, title, idx, col):
    if not len(df):
        print(f"\n## {title}\n(empty: the runs it needs are not in RESULTS yet)")
        return
    d = df.assign(cell=[f"{x:+.4f} [{lo:+.4f},{hi:+.4f}]{'*' if p < 0.05 else ''}" for x, lo, hi, p in
                        zip(df.brier_diff, df.ci_lo, df.ci_hi, df.p)])
    print(f"\n## {title} (Brier difference, model - reference; * p < 0.05)")
    print(d.pivot_table(index=idx, columns=col, values="cell", aggfunc="first").fillna("").to_string())


if PART in ("all", "main"):
    rows = []
    CMP = [(r, st, None) for r in ("main_full", "main_text") for st in ("synth_test", "kalshi_test")]
    CMP += [(r, "kalshi_test", h) for r in ("main_full+price", "main_text+price") for h in HORIZONS]
    for run, st, hz in CMP:
        b = ens(REF, run, st, hz)
        if b is None:
            continue
        for e in ENCODERS:
            a = None if e == REF else ens(e, run, st, hz)
            if a is not None:
                rows.append({"run": run, "set": st, "horizon": hz, "encoder": label(e), "vs": label(REF), **compare(a, b, st)})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "T8a_main_vs_nolbert.csv"), index=False)
    show(T.fillna({"horizon": 0}), "T8a main protocol vs NoLBERT-Calls-2023", ["run", "set", "horizon"], "encoder")

if PART in ("all", "hindsight"):
    # 2013-23 has ~310k contracts, so its bootstrap is slow: a set can be given to run one at a time
    # (python kit/compare_encoders.py hindsight h_synth_test); the other sets' rows in the CSV are kept
    # encoders can be given too (python kit/compare_encoders.py hindsight h_synth_test finbert_calls_2023): only their
    # rows are recomputed for those sets
    SETS = [x for x in sys.argv[2:] if x.startswith("h_")] or ["h_synth_test", "h_synth_test_2025", "h_kalshi_test"]
    ONLY = [x for x in sys.argv[2:] if x in ENCODERS]
    rows = []
    for st in SETS:
        for e, spec in ENCODERS.items():
            if ONLY and e not in ONLY:
                continue
            for r in [REF] + (["nolbert_calls_2012"] if spec["cutoff"] == 2012 else []):
                if e == r:
                    continue
                a, b = ens(e, "hindsight_full", st), ens(r, "hindsight_full", st)
                if a is not None and b is not None:
                    rows.append({"run": "hindsight_full", "set": st, "encoder": label(e), "vs": label(r), **compare(a, b, st)})
    T = pd.DataFrame(rows)
    f = os.path.join(OUT, "T8b_hindsight_vs_nolbert.csv")
    if sys.argv[2:] and os.path.exists(f) and os.path.getsize(f) > 1:
        old = pd.read_csv(f)
        redo = old.set.isin(SETS) & (old.encoder.isin([label(e) for e in ONLY]) if ONLY else True)
        T = pd.concat([old[~redo], T], ignore_index=True)
    T.to_csv(f, index=False)
    if len(T):
        T["pair"] = T.encoder + " vs " + T.vs
    show(T, "T8b hindsight protocol", "set", "pair")

if PART in ("all", "premium"):
    # T8c: look-ahead premium of every 2023 vintage, as in the NoLBERT-Calls time test. Lead = Brier of the clean
    # reference (NoLBERT-Calls-2012, text up to 2012) minus the model's, on identical contracts; premium = lead on
    # 2013-23 (calls the 2023 vintages' text covers) minus lead on 2025-26 (seen by no model). Positive = the model does
    # better on the years it has read about. 95% intervals: independent call bootstraps of the two (disjoint) sets.
    R12, rows = "nolbert_calls_2012", []
    for e, spec in ENCODERS.items():
        if spec["cutoff"] != 2023:
            continue
        rec, boots = {"encoder": label(e), "reference": label(R12)}, []
        for tag, st, sd in (("2013_23", "h_synth_test", 0), ("2025_26", "h_synth_test_2025", 1)):
            a, b = ens(e, "hindsight_full", st), ens(R12, "hindsight_full", st)
            if a is None or b is None:
                break
            ids = a.index.intersection(b.index)
            y, cl = S.loc[ids, "y"].values.astype(float), S.loc[ids, "transcriptid"].values
            qa, qb = (a.loc[ids].values - y) ** 2, (b.loc[ids].values - y) ** 2
            bt = np.array([((w * qb).sum() - (w * qa).sum()) / w.sum() for w in _boot_weights(cl, N_BOOT, sd)])
            rec.update({f"n_{tag}": len(ids), f"lead_{tag}": qb.mean() - qa.mean(),
                        f"lead_{tag}_lo": np.percentile(bt, 2.5), f"lead_{tag}_hi": np.percentile(bt, 97.5)})
            boots.append(bt)
        if len(boots) == 2:
            d = boots[0] - boots[1]
            rec.update({"premium": rec["lead_2013_23"] - rec["lead_2025_26"], "premium_lo": np.percentile(d, 2.5),
                        "premium_hi": np.percentile(d, 97.5), "p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
            rows.append(rec)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "T8c_lookahead_premium.csv"), index=False)
    print("\n## T8c look-ahead premium vs NoLBERT-Calls-2012 (Brier; lead = reference minus model)")
    print(T.round(5).to_string(index=False) if len(T) else "(empty: the runs it needs are not in RESULTS yet)")

if PART in ("all", "price"):
    rows = []
    for h in HORIZONS:
        b = ens("baselines", "price_recal", "kalshi_test", h)
        if b is None:
            continue
        for m, run in [(e, r) for e in ENCODERS for r in ("main_full+price", "main_text+price")] + [("baselines", "lexical+price")]:
            a = ens(m, run, "kalshi_test", h)
            if a is not None:
                rows.append({"model": "Word history" if m == "baselines" else label(m), "run": run, "horizon": h, **compare(a, b, "kalshi_test")})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "T9_text_vs_price.csv"), index=False)
    if len(T):
        T["model_run"] = T.model + " | " + T.run.str.replace("main_", "").str.replace("lexical", "history")
    show(T, "T9 model + price vs price alone, Kalshi test", "horizon", "model_run")
