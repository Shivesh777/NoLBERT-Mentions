"""Tables of the NoLBERT-Mentions paper, written as complete tabular environments into tables/*.tex.

Usage: python make_tables.py <agg dir> <tables dir>
Every number comes from the aggregate files; the three best cells of a column are shaded with \\topA, \\topB, \\topC.
"""
import json, os, sys
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
MINUS = "\\textminus{}"


def rd(n):
    return pd.read_csv(os.path.join(SRC, n))


def f(x, d=4, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    if round(x, d) == 0:          # no "-0.0000"
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", MINUS)


def ci(lo, hi, d=4):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def shade(vals, best="min"):
    """Rank cells of a column: returns a list of wrappers (topA/B/C or none)."""
    v = np.array([np.nan if x is None else x for x in vals], float)
    order = np.argsort(v if best == "min" else -v)
    order = [i for i in order if not np.isnan(v[i])]
    w = [""] * len(v)
    for k, i in enumerate(order[:3]):
        w[i] = ["\\topA", "\\topB", "\\topC"][k]
    return w


def cell(w, s):
    return f"{w}{{{s}}}" if w else s


def write(name, text):
    open(os.path.join(OUT, name), "w").write(text)
    print("wrote", name)


card = json.load(open(os.path.join(SRC, "facts.json")))["data_card"]

# ---------------------------------------------------------------- Table 1: samples
sb = rd("synth_by_year.csv")
sp = rd("kalshi_splits.csv").set_index("kalshi_split")


def calls(protocol, split, years=None):
    g = sb[(sb.protocol == protocol) & (sb.split == split)]
    if years:
        g = g[g.year.between(*years)]
    return int(g.calls.sum()), int(g.contracts.sum()), float((g.said * g.contracts).sum() / g.contracts.sum())


rows = []
for lab, (proto, split, yrs, period) in [("Train", ("main", "train", None, "2006--2023")), ("Validation", ("main", "val", None, "2024")),
                                         ("Test", ("main", "test", None, "2025--2026"))]:
    c, n, s = calls(proto, split, yrs)
    rows.append(f"\\quad {lab} & {period} & {c:,} & {n:,} & {100 * s:.1f} \\\\")
rows.append("\\addlinespace\\multicolumn{5}{l}{\\textit{Synthetic, pre-2012 protocol}} \\\\")
for lab, (proto, split, yrs, period) in [("Train", ("hindsight", "train", None, "2006--2011")), ("Validation", ("hindsight", "val", None, "2012")),
                                         ("Test, years the 2023 encoders read", ("hindsight", "test", None, "2013--2023"))]:
    c, n, s = calls(proto, split, yrs)
    rows.append(f"\\quad {lab} & {period} & {c:,} & {n:,} & {100 * s:.1f} \\\\")
c, n, s = calls("main", "test")
rows.append(f"\\quad Test, years no encoder read & 2025--2026 & {c:,} & {n:,} & {100 * s:.1f} \\\\")
rows.append("\\addlinespace\\multicolumn{5}{l}{\\textit{Kalshi mention markets}} \\\\")
for lab, k, period in (("Train (combiner, trading margin)", "train", "Feb 2025--Mar 2026"), ("Test", "test", "Apr--Nov 2026")):
    rows.append(f"\\quad {lab} & {period} & {int(sp.loc[k, 'calls']):,} & {int(sp.loc[k, 'contracts']):,} & {100 * float(sp.loc[k, 'said']):.1f} \\\\")
write("tab_samples.tex", "\\begin{tabular}{@{}lllrr@{}}\n\\toprule\nSample & Calls held & Calls & Contracts & Said (\\%) \\\\\n\\midrule\n"
      "\\multicolumn{5}{l}{\\textit{Synthetic, main protocol}} \\\\\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table 2: main results
mt = rd("main_table.csv")
labels = [("base_rate", "baseline", "Base rate"), ("history_rule", "baseline", "Said on the last call"), ("lexical", "baseline", "Word history (9 features)")]
enc = [("nolbert_calls_2023", "NoLBERT-Calls-2023"), ("finbert_calls_2023", "FinBERT-Calls-2023"), ("deberta_calls_2023", "DeBERTa-Calls-2023"), ("chronobert_calls_2023", "ChronoBERT-Calls-2023")]
spec = labels + [(e, "text only", f"{n}") for e, n in enc] + [(e, "text+history", f"{n}") for e, n in enc] + [("price_1h", "market", "Kalshi price, 1 h before")]
data = []
for key, kind, lab in spec:
    row = {"lab": lab, "kind": kind}
    for st in ("synth_test", "kalshi_test"):
        r = mt[(mt.model == key) & mt.kind.str.startswith(kind) & (mt.set == st)]
        row[st] = r.iloc[0] if len(r) else None
    data.append(row)
cols = {}
for st in ("synth_test", "kalshi_test"):
    b = [r[st].brier if r[st] is not None and r["kind"] != "market" else None for r in data]
    a = [r[st].auc if r[st] is not None and r["kind"] != "market" else None for r in data]
    cols[st] = (shade(b, "min"), shade(a, "max"))
lines = []
groups = {0: "\\multicolumn{7}{l}{\\textit{No text}} \\\\", 3: "\\addlinespace\\multicolumn{7}{l}{\\textit{Text only: the head reads the two previous calls, 3 seeds}} \\\\",
          7: "\\addlinespace\\multicolumn{7}{l}{\\textit{Text and word history (NoLBERT-Mentions and its rivals), 10 seeds}} \\\\",
          11: "\\addlinespace\\multicolumn{7}{l}{\\textit{The market}} \\\\"}
for i, r in enumerate(data):
    if i in groups:
        lines.append(groups[i])
    cells = [("\\quad " + r["lab"])]
    for st in ("synth_test", "kalshi_test"):
        x = r[st]
        if x is None:
            cells += ["---", "", "---"]
            continue
        wb, wa = cols[st][0][i], cols[st][1][i]
        cells += [cell(wb, f(x.brier)), f"\\footnotesize{{{ci(x.brier_lo, x.brier_hi)}}}", cell(wa, f(x.auc, 3))]
    lines.append(" & ".join(cells) + " \\\\")
write("tab_main.tex", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n& \\multicolumn{3}{c}{Synthetic test, 2025--26} & \\multicolumn{3}{c}{Kalshi test, Apr--Nov 2026} \\\\\n"
      "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nModel & Brier & 95\\% interval & AUC & Brier & 95\\% interval & AUC \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table 3: encoders, 10 seeds
vs = rd("seeds10__seed_check__vs_nolbert.csv")
ens = rd("seeds10__seed_check__ensembles.csv")
wp = rd("seeds10__seed_check__with_price.csv")
ps = rd("seeds10__seed_check__per_seed.csv")
LABS = ("NoLBERT-Calls-2023", "FinBERT-Calls-2023", "DeBERTa-Calls-2023", "ChronoBERT-Calls-2023")
lines = []
panels = [("synth_test", f"\\textit{{Panel A. Synthetic test, 2025--26 calls}}"),
          ("kalshi_test", f"\\textit{{Panel B. Kalshi test, contracts priced an hour before the call}}"),
          (168, f"\\textit{{Panel C. Kalshi test, each encoder combined with the price a week before the call}}")]
for k, (st, title) in enumerate(panels):
    lines.append(("\\addlinespace" if k else "") + f"\\multicolumn{{7}}{{l}}{{{title}}} \\\\")
    for lab in LABS:
        ref = lab.startswith("NoLBERT")
        if st == 168:
            g = wp[(wp.encoder == lab + " + price") & (wp.horizon == 168) & (wp.vs == ("price alone" if ref else "NoLBERT-Calls-2023 + price"))].iloc[0]
            brier, sd = g.brier_a, g.single_a_sd
            r = None if ref else g
        else:
            e = ens[(ens.encoder == lab) & (ens.set == st)].iloc[0]
            brier, sd = e.brier_all, ps[(ps.encoder == lab) & (ps.set == st)].brier.std()
            r = None if ref else vs[(vs.encoder == lab) & (vs.set == st)].iloc[0]
        cells = ["\\quad " + lab + (" (reference)" if ref else ""), f(brier), f(sd)]
        if r is None:
            cells += ["---", "", "", "---"]
        else:
            cells += [f(r["diff"], 4, True), "\\footnotesize{" + ci(r.ci_both_lo, r.ci_both_hi) + "}", "\\footnotesize{" + ci(r.ci_calls_lo, r.ci_calls_hi) + "}",
                      f"{100 * r.share_pairs_a_better:.0f}"]
        lines.append(" & ".join(cells) + " \\\\")
write("tab_encoders.tex", "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n& & Seed & $\\Delta$ vs & \\multicolumn{2}{c}{95\\% interval of $\\Delta$, resampling} & Seed \\\\\n"
      "\\cmidrule(lr){5-6}\nEncoder & Brier & SD & NoLBERT & calls and seeds & calls only & pairs (\\%) \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table 4: heads trained before 2012
hm = rd("hindsight_metrics.csv")
t8c = rd("tables__T8c_lookahead_premium.csv").set_index("encoder")
spec = [("nolbert_calls_2012", "hindsight_full", "NoLBERT-Calls-2012 (reference)", "2012"), ("chronobert_calls_2012", "hindsight_full", "ChronoBERT-Calls-2012", "2012"),
        ("nolbert_calls_2023", "hindsight_full", "NoLBERT-Calls-2023", "2023"), ("chronobert_calls_2023", "hindsight_full", "ChronoBERT-Calls-2023", "2023"),
        ("deberta_calls_2023", "hindsight_full", "DeBERTa-Calls-2023", "2023$^{\\dagger}$"), ("finbert_calls_2023", "hindsight_full", "FinBERT-Calls-2023", "2023$^{\\ddagger}$"),
        ("baselines", "lexical_hindsight", "Word history (9 features)", "2011")]
vals = {st: [] for st in ("h_synth_test", "h_synth_test_2025", "h_kalshi_test")}
for key, run, lab, cut in spec:
    for st in vals:
        r = hm[(hm.model == key) & (hm.run == run) & (hm.set == st)]
        vals[st].append(float(r.brier.iloc[0]) if len(r) else None)
w = {st: shade(v, "min") for st, v in vals.items()}
lines = []
for i, (key, run, lab, cut) in enumerate(spec):
    cells = [lab, cut] + [cell(w[st][i], f(vals[st][i])) if vals[st][i] is not None else "---" for st in vals]
    full = {"NoLBERT-Calls-2023": "NoLBERT-Calls-2023", "ChronoBERT-Calls-2023": "ChronoBERT-Calls-2023", "DeBERTa-Calls-2023": "DeBERTa-Calls-2023", "FinBERT-Calls-2023": "FinBERT-Calls-2023"}
    if lab in full:
        r = t8c.loc[full[lab]]
        cells.append(f"{f(r.premium, 4, True)} \\footnotesize{{{ci(r.premium_lo, r.premium_hi)}}}")
    else:
        cells.append("---")
    lines.append(" & ".join(cells) + " \\\\")
write("tab_lookahead.tex", "\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\n& Text up to & 2013--23 & 2025--26 & Kalshi test & Premium vs NoLBERT-Calls-2012 \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Table 5: trading
tf = rd("trading_first.csv")
lines = []
for p, lab, mg in (("NoLBERT + price", "NoLBERT-Mentions + price", "5"), ("4-encoder average + price", "Four-encoder average + price", "2"),
                   ("Price alone", "Price alone (recalibrated)", "5"), ("Market features, no text", "Market features, no text", "5")):
    q = tf[(tf.probability == p) & (tf.split == "train_oof") & (tf["slice"] == "all")].iloc[0]
    r = tf[(tf.probability == p) & (tf.split == "test") & (tf["slice"] == "all")].iloc[0]
    dol = ("\\textminus{}" if r.dollars < 0 else "") + f"{abs(r.dollars):,.0f}"
    lines.append(" & ".join([lab, mg, f"{f(q.cents, 1, True)} ({q.t:.1f})".replace("-", MINUS), f"{f(r.cents, 1, True)} ({r.se_cents:.1f})",
                             f"{r.t:.1f}".replace("-", MINUS), f"{int(r.contracts):,}", f"{int(r.events):,}", dol, f"{100 * r.roc:.0f}".replace("-", MINUS), f"{100 * r.hit:.0f}"]) + " \\\\")
write("tab_trading.tex", "\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n& Margin & Train, out of fold & \\multicolumn{7}{c}{Kalshi test} \\\\\n\\cmidrule(lr){3-3}\\cmidrule(l){4-10}\n"
      "Probability used & (cents) & cents ($t$) & cents (SE) & $t$ & Contracts & Calls & Profit (\\$) & Return (\\%) & Hit (\\%) \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Appendix: combiners
cv = json.load(open(os.path.join(SRC, "price_plus__selection.json")))
te = rd("price_plus__test_brier.csv")
te = te[~te.candidate.str.contains("  vs  ")]
hs = [168, 96, 72, 48, 24, 1]
order = sorted(cv["cv_score"], key=lambda k: cv["cv_score"][k])
lines = []
for cand in order:
    name = {"NoLBERT + price": "NoLBERT-Mentions + price", "FinBERT + price": "FinBERT-Calls + price", "4 encoders + price": "four encoders + price",
            "market+history": "market + history", "gbm: market+history": "boosted trees: market + history"}.get(cand, cand)
    name = name.replace("4-encoder", "four-encoder").replace("gbm:", "boosted trees:")
    cells = [name + (" $\\star$" if cand == cv["selected"]["text"] else ""), f(cv["cv_score"][cand], 5)]
    for h in hs:
        r = te[(te.candidate == cand) & (te.horizon == h)].iloc[0]
        star = "$^{*}$" if r.p < 0.05 and cand != "price" else ""
        cells.append(f"{f(r.brier)}" if cand == "price" else f"{f(-r.vs_price, 4, True)}{star}")
    lines.append(" & ".join(cells) + " \\\\")
write("tab_combiners.tex", "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n& Train CV & \\multicolumn{6}{c}{Kalshi test: gain over the price, by hours before the call} \\\\\n"
      "\\cmidrule(lr){2-2}\\cmidrule(l){3-8}\nCombiner & Brier & 168 & 96 & 72 & 48 & 24 & 1 \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Appendix: trading slices
lines = []
names = {"quarter=2026Q2": "Calls in Apr--Jun 2026", "quarter=2026Q3": "Calls in Jul--Sep 2026", "quarter=2026Q4": "Calls in Oct--Nov 2026",
         "side=NO": "Bought NO", "side=YES": "Bought YES", "h=168": "Entered 168 h before", "h=96": "Entered 96 h before", "h=72": "Entered 72 h before",
         "h=48": "Entered 48 h before", "h=24": "Entered 24 h before", "fees rounded up": "Fees rounded up to the cent"}
for sl, lab in names.items():
    r = tf[(tf.probability == "NoLBERT + price") & (tf.split == "test") & (tf["slice"] == sl)]
    if not len(r):
        continue
    r = r.iloc[0]
    lines.append(f"{lab} & {int(r.contracts):,} & {int(r.events):,} & {f(r.cents, 1, True)} & {r.se_cents:.1f} & {r.t:.1f} \\\\".replace("-", MINUS) if False else
                 f"{lab} & {int(r.contracts):,} & {int(r.events):,} & {f(r.cents, 1, True)} & {r.se_cents:.1f} & {f(r.t, 1)} \\\\")
write("tab_trading_slices.tex", "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nSlice of the Kalshi test trades & Contracts & Calls & Cents & SE & $t$ \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Appendix: the three trading-rule families
ts = rd("price_plus__trading_selected.csv")
fam = {"first": "First signal, 168--24 h", "settle": "One horizon, to settlement", "exit": "One horizon, sold 1 h before"}
labs = {"NoLBERT + price": "NoLBERT-Mentions + price", "text": "Four-encoder average + price", "price": "Price alone", "market": "Market features, no text"}
lines = []
for who, lab in labs.items():
    for k, (rule, fl) in enumerate(fam.items()):
        q = ts[(ts.probability == who) & (ts.rule == rule) & (ts.split == "train")]
        r = ts[(ts.probability == who) & (ts.rule == rule) & (ts.split == "test")]
        if not len(r):
            continue
        q, r = q.iloc[0], r.iloc[0]
        setting = (f"{int(r.h)} h, " if rule != "first" else "") + f"{100 * r.margin:.0f}" + ("" if r.sizing == "one" else ", sized by edge")
        lines.append(" & ".join([lab if k == 0 else "", fl, setting, f"{f(q.cents_per_contract, 1, True)} ({f(q.t, 1)})", f"{f(r.cents_per_contract, 1, True)} ({r.se_cents:.1f})",
                                 f(r.t, 1), f"{int(r.contracts):,}"]) + " \\\\")
    lines.append("\\addlinespace")
write("tab_trading_families.tex", "\\begin{tabular}{@{}lllrrrr@{}}\n\\toprule\n& & Horizon, margin & Train, out of fold & \\multicolumn{3}{c}{Kalshi test} \\\\\n\\cmidrule(lr){4-4}\\cmidrule(l){5-7}\n"
      "Probability used & Rule & (cents) & cents ($t$) & cents (SE) & $t$ & Contracts \\\\\n\\midrule\n" + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Appendix: hyperparameters
cfg = json.load(open(os.path.join(SRC, "config.json")))
rows = [("Context", f"the firm's two previous calls, up to {cfg['MAX_PASSAGES_PER_CALL']} passages each ({cfg['P_LEN']} tokens), typed by call and section"),
        ("Word query", f"``What can you tell us about \\emph{{word}}?'' ({cfg['Q_LEN']} tokens)"),
        ("Encoders", "frozen; mean-pooled, unit-length embeddings"),
        ("Head", f"projection to {cfg['PROJ']}, scaled dot-product attention from the word to the passages, 7 similarity statistics, MLP {cfg['HIDDEN']}--{cfg['HIDDEN']} (GELU, dropout {cfg['DROPOUT']})"),
        ("Output", "negative binomial count of mentions; P(said at least the contract's threshold)"),
        ("Loss", f"negative binomial log likelihood (count capped at {cfg['COUNT_CAP']}) + binary cross-entropy"),
        ("Word-history features", "said last call, log count last call, share said in the last 4 and 8 calls, said in any of the last 8, analysts said it last call, share of all calls in the past 30 days that said it, count threshold, length of history"),
        ("Optimisation", f"AdamW, weight decay {cfg['WEIGHT_DECAY']}, {cfg['BATCH_CALLS']} calls per batch, up to {cfg['EPOCHS']} epochs, early stopping after {cfg['PATIENCE']}"),
        ("Learning rate", "chosen from \\{" + ", ".join(f"{x:g}" for x in cfg["LR_GRID"]) + "\\} by validation loss with seed 0, then used for every seed"),
        ("Seeds", "3 per run (protocol); 10 for the main runs of the four 2023 encoders"),
        ("Intervals", f"{cfg['N_BOOT']:,} cluster-bootstrap draws (calls; Kalshi events), percentile 95\\%"),
        ("Kalshi fee", f"{cfg['FEE']} $\\times$ price $\\times$ (1 $-$ price) per contract (taker)")]
write("tab_hyper.tex", "\\begin{tabular}{@{}lp{0.74\\linewidth}@{}}\n\\toprule\nSetting & Value \\\\\n\\midrule\n"
      + "\n".join(f"{a} & {b} \\\\" for a, b in rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- Appendix: word categories
wc = rd("word_categories.csv")
cb = rd("category_by_horizon.csv")
defs = {"own_product": ("Own products and units", "the firm's products, brands, segments, programmes, acquisitions"),
        "business_finance": ("Business and finance", "margins, buybacks, guidance, pricing, demand, costs"),
        "other_company": ("Other companies", "named firms other than the firm itself"),
        "technology": ("Technology", "AI, cloud, GPUs, electric vehicles, crypto (not one firm's brand)"),
        "macro_policy": ("Macro and policy", "tariffs, inflation, rates, regulation, government, shutdowns"),
        "place": ("Places", "countries, regions, cities"),
        "person": ("People", "named people"),
        "other": ("Other", "everything else")}
lines = []
for k, (lab, d) in defs.items():
    n = int((wc.category == k).sum())
    r = cb[(cb.horizon == 1) & (cb.category == k)]
    nk = int(r.n.iloc[0]) if len(r) else 0
    lines.append(f"{lab} & {d} & {n:,} & {nk:,} \\\\")
write("tab_categories.tex", "\\begin{tabular}{@{}lp{0.52\\linewidth}rr@{}}\n\\toprule\nCategory & What it holds & Words & Kalshi test contracts \\\\\n\\midrule\n"
      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
