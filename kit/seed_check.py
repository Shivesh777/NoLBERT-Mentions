"""Seed check: are the differences between encoders larger than the training noise?

    python kit/seed_check.py [ROOT]          # ROOT defaults to RESULTS/seeds10 (see the README: ten seeds per encoder)

Reads ROOT/<encoder>/main_full/preds.parquet and main_full+price/preds.parquet (seeds 0-9) for the four 2023 encoders,
all trained on Kaggle T4s with the standard protocol, and writes ROOT/seed_check/:
    per_seed.csv     Brier and AUC of every single seed on synthetic val, synthetic test and Kalshi test (1-h priced)
    ensembles.csv    Brier and AUC of the 3-seed (0-2) and all-seed ensembles, next to the original 3-seed protocol
                     run (RESULTS/<encoder>/main_full)
    vs_nolbert.csv   all-seed ensemble minus NoLBERT-Calls-2023 (Brier), with 95% intervals from three bootstraps:
                     calls only (seeds fixed), seeds only (contracts fixed; each encoder's seeds resampled with
                     replacement) and both together (the honest one); plus the mean single-seed Brier of each side and
                     the share of all seed pairs in which the encoder beats NoLBERT
    with_price.csv   the same for main_full+price at each horizon, against NoLBERT-Calls-2023 + price and against the
                     recalibrated price alone (RESULTS/baselines/price_recal, which has no seed noise)
Negative differences = the encoder (or the stack) is better. No transcript text is read.
"""
import os
import sys
import numpy as np
import pandas as pd
from config import RESULTS, ENCODERS, N_BOOT
from common import load
from metrics import brier, auc, _boot_weights

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "seeds10")
OUT = os.path.join(ROOT, "seed_check")
os.makedirs(OUT, exist_ok=True)
ENCS = ["nolbert_calls_2023", "finbert_calls_2023", "deberta_calls_2023", "chronobert_calls_2023"]
REF = ENCS[0]
HZ = [168, 96, 72, 48, 24, 12, 1]
K = load("contracts_kalshi").set_index("contract_id")
S = load("contracts_synth").set_index("contract_id")
PRICED = set(K.index[(K.kalshi_split == "test") & K.price_1h.notna()])
SETS = ["synth_val", "synth_test", "kalshi_test"]


def matrix(f, st, horizon=None):
    """seeds x contracts matrix of p for one set (and horizon of a +price stack); Kalshi test without a horizon is the
    1-h priced sample. Only contracts predicted by every seed. None if absent."""
    if not os.path.exists(f):
        return None
    P = pd.read_parquet(f, columns=["set", "contract_id", "seed", "p", "horizon"])
    P = P[P.set == st]
    if horizon is not None:
        P = P[P.horizon == horizon]
    elif st == "kalshi_test":
        P = P[P.contract_id.isin(PRICED)]
    if not len(P):
        return None
    return P.pivot_table(index="seed", columns="contract_id", values="p").dropna(axis=1)


def labels(st, ids):
    L, c = (K, "event") if st.startswith("kalshi") else (S, "transcriptid")
    return L.loc[ids, "y"].values.astype(float), L.loc[ids, c].values


def ci(v):
    v = np.asarray(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def compare(Ma, Mb, st, n_boot=N_BOOT, seed=0):
    ids = Ma.columns.intersection(Mb.columns)
    A, B = Ma[ids].values, Mb[ids].values
    y, cl = labels(st, ids)
    ea, eb = A.mean(0), B.mean(0)
    rng = np.random.default_rng(seed)
    ca = rng.multinomial(len(A), np.ones(len(A)) / len(A), size=n_boot) / len(A)
    cb = rng.multinomial(len(B), np.ones(len(B)) / len(B), size=n_boot) / len(B)
    qa0, qb0 = (ea - y) ** 2, (eb - y) ** 2
    calls, seeds, both = [], [], []
    for i, w in enumerate(_boot_weights(cl, n_boot, seed)):
        ws = w.sum()
        calls.append(((w * qa0).sum() - (w * qb0).sum()) / ws)
        qa, qb = (ca[i] @ A - y) ** 2, (cb[i] @ B - y) ** 2
        seeds.append(qa.mean() - qb.mean())
        both.append(((w * qa).sum() - (w * qb).sum()) / ws)
    both = np.array(both)
    sa = np.array([brier(r, y) for r in A])
    sb = np.array([brier(r, y) for r in B])
    return {"n": len(ids), "seeds_a": len(A), "seeds_b": len(B), "brier_a": brier(ea, y), "brier_b": brier(eb, y),
            "diff": brier(ea, y) - brier(eb, y), "ci_calls": ci(calls), "ci_seeds": ci(seeds), "ci_both": ci(both),
            "p_both": float(min(1.0, 2 * min((both <= 0).mean(), (both >= 0).mean()))),
            "single_a_mean": sa.mean(), "single_a_sd": sa.std(ddof=1) if len(sa) > 1 else np.nan,
            "single_b_mean": sb.mean(), "single_b_sd": sb.std(ddof=1) if len(sb) > 1 else np.nan,
            "share_pairs_a_better": float((sa[:, None] < sb[None, :]).mean()),
            "auc_a": auc(ea, y), "auc_b": auc(eb, y)}


def flat(d):
    o = {}
    for k, v in d.items():
        if isinstance(v, tuple):
            o[k + "_lo"], o[k + "_hi"] = v
        else:
            o[k] = v
    return o


def lab(e):
    return ENCODERS[e]["label"] if e in ENCODERS else e


M = {e: {st: matrix(os.path.join(ROOT, e, "main_full", "preds.parquet"), st) for st in SETS} for e in ENCS}
have = [e for e in ENCS if M[e]["synth_test"] is not None]
print("encoders with seed-check results:", {e: len(M[e]["synth_test"]) for e in have})

rows, ens = [], []
for e in have:
    for st in SETS:
        X = M[e][st]
        if X is None:
            continue
        y, _ = labels(st, X.columns)
        for s, r in zip(X.index, X.values):
            rows.append({"encoder": lab(e), "set": st, "seed": int(s), "n": X.shape[1], "brier": brier(r, y), "auc": auc(r, y)})
        o = matrix(os.path.join(RESULTS, e, "main_full", "preds.parquet"), st)
        r3 = X.loc[[s for s in X.index if s < 3]].mean(0).values
        rec = {"encoder": lab(e), "set": st, "n": X.shape[1], "seeds": len(X), "brier_3seed": brier(r3, y),
               "brier_all": brier(X.mean(0).values, y), "auc_3seed": auc(r3, y), "auc_all": auc(X.mean(0).values, y)}
        if o is not None:
            ids = X.columns.intersection(o.columns)
            yo, _ = labels(st, ids)
            rec["brier_original_3seed"] = brier(o[ids].mean(0).values, yo)
        ens.append(rec)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
E = pd.DataFrame(ens)
E.to_csv(os.path.join(OUT, "ensembles.csv"), index=False)

vs = []
if REF in have:
    for e in have[1:] if have[0] == REF else [x for x in have if x != REF]:
        for st in SETS:
            if M[e][st] is not None and M[REF][st] is not None:
                vs.append({"encoder": lab(e), "vs": lab(REF), "run": "main_full", "set": st, **flat(compare(M[e][st], M[REF][st], st))})
V = pd.DataFrame(vs)
V.to_csv(os.path.join(OUT, "vs_nolbert.csv"), index=False)

wp = []
pr = os.path.join(RESULTS, "baselines", "price_recal", "preds.parquet")
for h in HZ:
    Mp = {e: matrix(os.path.join(ROOT, e, "main_full+price", "preds.parquet"), "kalshi_test", h) for e in have}
    price = matrix(pr, "kalshi_test", h)
    if price is not None:
        price = price.mean(0).to_frame().T          # one row: the price has no seeds
    for e in have:
        if Mp[e] is None:
            continue
        if e != REF and Mp.get(REF) is not None:
            wp.append({"encoder": lab(e) + " + price", "vs": lab(REF) + " + price", "horizon": h, **flat(compare(Mp[e], Mp[REF], "kalshi_test"))})
        if price is not None:
            wp.append({"encoder": lab(e) + " + price", "vs": "price alone", "horizon": h, **flat(compare(Mp[e], price, "kalshi_test"))})
W = pd.DataFrame(wp)
W.to_csv(os.path.join(OUT, "with_price.csv"), index=False)


def cell(r):
    return f"{r['diff']:+.4f} calls[{r['ci_calls_lo']:+.4f},{r['ci_calls_hi']:+.4f}] seeds[{r['ci_seeds_lo']:+.4f},{r['ci_seeds_hi']:+.4f}] both[{r['ci_both_lo']:+.4f},{r['ci_both_hi']:+.4f}]{'*' if r['p_both'] < 0.05 else ''}"


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 120)
print("\n## Ensembles (Brier)")
print(E.round(4).to_string(index=False))
if len(V):
    print("\n## main_full, all-seed ensemble minus NoLBERT-Calls-2023 (95% intervals; * = 'both' excludes 0)")
    for r in V.to_dict("records"):
        print(f"{r['encoder']:24s} {r['set']:12s} {cell(r)} | single seeds {r['single_a_mean']:.4f}±{r['single_a_sd']:.4f} vs {r['single_b_mean']:.4f}±{r['single_b_sd']:.4f}, beats NoLBERT in {r['share_pairs_a_better']:.0%} of seed pairs")
if len(W):
    print("\n## + price, Kalshi test")
    for r in W.to_dict("records"):
        print(f"{r['horizon']:>4} h {r['encoder']:32s} vs {r['vs']:28s} {r['diff']:+.4f} both[{r['ci_both_lo']:+.4f},{r['ci_both_hi']:+.4f}]{'*' if r['p_both'] < 0.05 else ''}")
