"""Check that an encoder's results folder is complete and follows the protocol.

    python kit/check_results.py nolbert_calls_2023

Prints one line per check (OK / MISSING / WRONG) and exits with an error if anything required is missing.
"""
import os, sys, json, hashlib
import numpy as np
import pandas as pd
from config import RESULTS, DATA, ENCODERS, SEEDS, KIT_VERSION
from common import load

enc = sys.argv[1]
R = os.path.join(RESULTS, enc)
spec = ENCODERS[enc]
S, K = load("contracts_synth"), load("contracts_kalshi")
card = json.load(open(os.path.join(DATA, "DATA_CARD.json"))) if os.path.exists(os.path.join(DATA, "DATA_CARD.json")) else {}
expect = {
    "main": {"synth_val": int((S.split == "val").sum()), "synth_test": int((S.split == "test").sum()),
             "kalshi_train": int((K.kalshi_split == "train").sum()), "kalshi_test": int((K.kalshi_split == "test").sum())},
    "hindsight": {"h_synth_test": int((S.split_2012 == "test").sum()), "h_synth_test_2025": int((S.split == "test").sum()),
                  "h_kalshi_test": int((K.kalshi_split == "test").sum())},
}
bad = []


def say(ok, msg, required=True):
    print(("OK      " if ok else ("MISSING " if required else "optional")) + " " + msg)
    if not ok and required:
        bad.append(msg)


KIT = os.path.dirname(os.path.abspath(__file__))
man = os.path.join(KIT, "MANIFEST.md5")
if os.path.exists(man):
    changed = [n for h, n in (l.split() for l in open(man) if l.strip())
               if not os.path.exists(os.path.join(KIT, n)) or hashlib.md5(open(os.path.join(KIT, n), "rb").read()).hexdigest() != h]
    say(not changed, f"kit {KIT_VERSION} files unchanged" + (f" (changed: {', '.join(changed)})" if changed else ""))
m = os.path.join(R, "embed", "meta.json")
say(os.path.exists(m), "embed/meta.json")
if os.path.exists(m):
    meta = json.load(open(m))
    say(meta.get("passages") == meta.get("of") and not meta.get("limit_calls"), f"all passages embedded ({meta.get('passages')} of {meta.get('of')}, limit_calls={meta.get('limit_calls')})")
    say(meta.get("data_built") == card.get("built"), f"embedded with the current data version ({meta.get('data_built')} vs {card.get('built')})")
say(os.path.exists(os.path.join(R, "embed", "queries.npy")), "embed/queries.npy")
runs = [f"{p}_{v}" for p in spec["protocols"] for v in (("text", "full") if p == "main" else ("full",))]
for run in runs:
    f = os.path.join(R, run, "preds.parquet")
    say(os.path.exists(f), f"{run}/preds.parquet")
    if not os.path.exists(f):
        continue
    P = pd.read_parquet(f)
    info = json.load(open(os.path.join(R, run, "run.json")))
    loaded = bool(info.get("heads"))  # predictions from released heads (train_head.py --heads): no training to check
    say(loaded or sorted(P.seed.unique().tolist()) == SEEDS, f"{run}: seeds {sorted(P.seed.unique().tolist())}" + (" (loaded heads)" if loaded else ""))
    say(info.get("data_built") == card.get("built"), f"{run}: trained on the current data version ({info.get('data_built')})")
    say(loaded or not info.get("max_train_calls"), f"{run}: full training set ({info.get('train_calls')} calls)")
    for st, nexp in expect[run.split("_")[0]].items():
        got = P[(P.set == st) & (P.seed == 0)].contract_id.nunique()
        say(got == nexp, f"{run}: {st} has {got} of {nexp} contracts")
    say(loaded or all(os.path.exists(os.path.join(R, run, f"head_seed{s}.pt")) for s in SEEDS), f"{run}: trained heads head_seed0-2.pt")
    if run.startswith("main"):
        say(os.path.exists(os.path.join(R, run, "hidden.npz")), f"{run}/hidden.npz")
if "main" in spec["protocols"]:
    for run in ("main_full+price", "main_text+price", "main_full+recal", "main_text+recal"):
        say(os.path.exists(os.path.join(R, run, "preds.parquet")), f"{run}/preds.parquet (stack_price.py)")
    say(os.path.exists(os.path.join(R, "forecast_price", "forecast.parquet")), "forecast_price/forecast.parquet (forecast_price.py)")
    say(os.path.exists(os.path.join(R, "trading.csv")), "trading.csv (trading.py)")
for f in ("metrics.csv", "metrics.json", "metrics_by_period.csv"):
    say(os.path.exists(os.path.join(R, f)), f"{f} (evaluate.py)")
say(any(f.startswith("run_") and f.endswith(".log") for f in os.listdir(R)), "run_<encoder>.log (the full log of run_encoder.sh)", required=False)
# headline numbers (3-seed ensembles; Brier lower is better, AUC higher)
mp = os.path.join(R, "metrics.csv")
if os.path.exists(mp):
    M = pd.read_csv(mp)
    M["horizon"] = M.horizon.fillna(-1)
    want = [("main_text", "synth_test", -1, "all"), ("main_full", "synth_test", -1, "all"), ("main_full", "kalshi_test", -1, "priced_1h"),
            ("main_full+price", "kalshi_test", 1, "all"), ("hindsight_full", "h_synth_test", -1, "all"), ("hindsight_full", "h_synth_test_2025", -1, "all")]
    print("\nHeadline numbers for", spec["label"])
    for run, st, h, smp in want:
        x = M[(M.run == run) & (M.set == st) & (M.horizon == h) & (M["sample"] == smp)]
        if len(x):
            x = x.iloc[0]
            print(f"  {run:16s} {st:18s} {'1 h' if h == 1 else '   '} n={int(x.n):6d}  Brier {x.brier:.4f} [{x.brier_lo:.4f}, {x.brier_hi:.4f}]  AUC {x.auc:.3f}")
    jp = os.path.join(R, "metrics.json")
    if os.path.exists(jp):
        f = json.load(open(jp)).get("forecast_the_forecast", {}).get("forecast_price|kalshi_test|1")
        if f:
            print(f"  forecast the forecast, Kalshi test, 1 h: R2 {f['r2_logit']:.3f}, corr {f['corr_price']:.3f} (n={f['n']})")
print("\n" + ("COMPLETE: " + R if not bad else f"INCOMPLETE: {len(bad)} problem(s)"))
sys.exit(1 if bad else 0)
