"""Number macros of the NoLBERT-Mentions paper: numbers.tex, generated from the aggregate files, never typed by hand.

Usage: python make_numbers.py <agg dir> <numbers.tex>
In the text, \\V{name} prints a value; negative numbers carry a typographic minus.
"""
import json, os, sys
import numpy as np
import pandas as pd

SRC, OUTF = sys.argv[1], sys.argv[2]
V = {}


def rd(n):
    return pd.read_csv(os.path.join(SRC, n))


def num(x, d=4, sign=False):
    if round(x, d) == 0:          # no "-0.0000"
        x = 0.0
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "\\textminus{}").replace("+", "+" if sign else "")


def ci(lo, hi, d=4):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def pct(x, d=0):
    return f"{100 * x:.{d}f}\\%".replace("-", "\\textminus{}")


def comma(x):
    return f"{int(round(x)):,}"


def setv(k, v):
    assert k not in V, k
    V[k] = v


facts = json.load(open(os.path.join(SRC, "facts.json")))
card = facts["data_card"]
inv = facts["inventory"]
ms = facts["match_summary"]
# ---------------------------------------------------------------- data
setv("invMarkets", comma(inv["markets"]))
setv("invSettled", comma(inv["settled"]))
setv("invEvents", comma(inv["events"]))
setv("invSeries", comma(inv["series"]))
setv("invVolume", f"{inv['volume'] / 1e6:.1f}")
setv("matchCompanies", comma(ms["companies"]["exact"] + ms["companies"]["fuzzy"]))
setv("nCompanies", comma(ms["n_companies"]))
setv("settledCalls", comma(ms["events_settled"]))
setv("matchedCalls", comma(ms["events_matched"]))
kal = [d for d in facts["agreement"]["definitions"] if d["definition"].startswith("company speakers incl. operator")][0]
ana = [d for d in facts["agreement"]["definitions"] if d["definition"].startswith("everyone")][0]
setv("agreeRule", pct(card["kalshi_label_agreement"], 1))
setv("kappaRule", f"{kal['kappa']:.3f}")
setv("agreeEveryone", pct(ana["agreement"], 1))
setv("callsAll", comma(card["calls_all"]))
setv("callsKalshiFirms", comma(card["calls_kalshi_firms"]))
setv("kalshiFirms", comma(card["kalshi_firms_with_calls"]))
setv("nWords", comma(card["words"]))
setv("wordsOne", comma(card["word_types"]["one_company"]))
setv("wordsSome", comma(card["word_types"]["some"]))
setv("wordsShared", comma(card["word_types"]["shared"]))
setv("nPassages", comma(card["passages"]))
sy = card["synthetic"]
setv("synthTotal", comma(sum(sy[k]["contracts"] for k in ("train", "val", "test"))))
for k, n in (("train", "Train"), ("val", "Val"), ("test", "Test")):
    setv(f"synth{n}", comma(sy[k]["contracts"]))
    setv(f"synth{n}Calls", comma(sy[k]["calls"]))
    setv(f"synth{n}Said", pct(sy[k]["said_share"]))
hs = card["synthetic_hindsight"]
for k, n in (("train", "Train"), ("val", "Val"), ("test", "Test")):
    setv(f"h{n}", comma(hs[k]["contracts"]))
by = card["synthetic_said_share_by_year"]
setv("said2006", pct(by["2006"]))
setv("said2024", pct(by["2024"]))
setv("said2026", pct(by["2026"]))
sp = rd("kalshi_splits.csv").set_index("kalshi_split")
for k, n in (("train", "Train"), ("test", "Test")):
    setv(f"k{n}", comma(sp.loc[k, "contracts"]))
    setv(f"k{n}Calls", comma(sp.loc[k, "calls"]))
    setv(f"k{n}Firms", comma(sp.loc[k, "firms"]))
    setv(f"k{n}Said", pct(float(sp.loc[k, "said"])))
_mt = rd("main_table.csv")
setv("kTestPriced1", comma(_mt[_mt.set == "kalshi_test"].n.iloc[0]))
cov = card["kalshi"]["test"]["price_coverage"]
for h in ("168", "96", "48", "24", "1"):
    setv(f"cov{h}", pct(cov[h]))
wpc = rd("kalshi_words_per_call.csv")
setv("wordsPerCallMedian", str(int(np.repeat(wpc.words_per_call, wpc.calls).median())))
cfg = json.load(open(os.path.join(SRC, "config.json")))
setv("maxPassages", str(cfg["MAX_PASSAGES_PER_CALL"]))
setv("pLen", str(cfg["P_LEN"]))
setv("qLen", str(cfg["Q_LEN"]))
setv("hidden", str(cfg["HIDDEN"]))
setv("epochs", str(cfg["EPOCHS"]))
setv("patience", str(cfg["PATIENCE"]))
setv("nBoot", comma(cfg["N_BOOT"]))
# ---------------------------------------------------------------- main table (10-seed ensembles)
mt = rd("main_table.csv")


def m(model, kind_prefix, st, col):
    r = mt[(mt.model == model) & mt.kind.str.startswith(kind_prefix) & (mt.set == st)]
    return float(r[col].iloc[0])


for st, S in (("synth_test", "Syn"), ("kalshi_test", "K")):
    setv(f"briBase{S}", num(m("base_rate", "baseline", st, "brier")))
    setv(f"briRule{S}", num(m("history_rule", "baseline", st, "brier")))
    setv(f"aucRule{S}", num(m("history_rule", "baseline", st, "auc"), 3))
    setv(f"briLex{S}", num(m("lexical", "baseline", st, "brier")))
    setv(f"aucLex{S}", num(m("lexical", "baseline", st, "auc"), 3))
    for e, E in (("nolbert_calls_2023", "Nol"), ("finbert_calls_2023", "Fin"), ("deberta_calls_2023", "Deb"), ("chronobert_calls_2023", "Chr")):
        setv(f"bri{E}{S}", num(m(e, "text+history", st, "brier")))
        setv(f"auc{E}{S}", num(m(e, "text+history", st, "auc"), 3))
        setv(f"briText{E}{S}", num(m(e, "text only", st, "brier")))
        setv(f"aucText{E}{S}", num(m(e, "text only", st, "auc"), 3))
    vals = [m(e, "text+history", st, "brier") for e in ("nolbert_calls_2023", "finbert_calls_2023", "deberta_calls_2023", "chronobert_calls_2023")]
    setv(f"briEncRange{S}", f"{min(vals):.4f}--{max(vals):.4f}")
setv("briPriceK", num(m("price_1h", "market", "kalshi_test", "brier")))
setv("aucPriceK", num(m("price_1h", "market", "kalshi_test", "auc"), 3))
vh = rd("vs_history.csv")
for st, S in (("synth_test", "Syn"), ("kalshi_test", "K")):
    for e, E in (("nolbert_calls_2023", "Nol"), ("finbert_calls_2023", "Fin"), ("deberta_calls_2023", "Deb"), ("chronobert_calls_2023", "Chr")):
        r = vh[(vh.encoder == e) & (vh.set == st)].iloc[0]
        setv(f"d{E}Lex{S}", num(r["diff"]))
        setv(f"d{E}Lex{S}CI", ci(r.lo, r.hi))
        setv(f"dAuc{E}Lex{S}", num(r.auc_diff, 3, True))
setv("pctNolLexSyn", pct(-float(vh[(vh.encoder == "nolbert_calls_2023") & (vh.set == "synth_test")]["diff"].iloc[0]) / float(vh[(vh.encoder == "nolbert_calls_2023") & (vh.set == "synth_test")].brier_history.iloc[0]), 1))
setv("pctNolLexK", pct(-float(vh[(vh.encoder == "nolbert_calls_2023") & (vh.set == "kalshi_test")]["diff"].iloc[0]) / float(vh[(vh.encoder == "nolbert_calls_2023") & (vh.set == "kalshi_test")].brier_history.iloc[0]), 1))
# ---------------------------------------------------------------- horizons
h = rd("horizon_table.csv").set_index("horizon")
for hh in (168, 96, 72, 48, 24, 12, 1):
    setv(f"price{hh}", num(h.loc[hh, "price_recal"]))
    setv(f"rawPrice{hh}", num(h.loc[hh, "price_raw"]))
    setv(f"nolAlone{hh}", num(h.loc[hh, "nolbert_calls_2023_alone"]))
    setv(f"nolPlus{hh}", num(h.loc[hh, "nolbert_calls_2023_plus_price"]))
    setv(f"spread{hh}", f"{100 * h.loc[hh, 'mean_spread']:.1f}")
setv("aucRaw168", num(h.loc[168, "price_raw_auc"], 3))
setv("aucNolAlone168", num(h.loc[168, "nolbert_calls_2023_alone_auc"], 3))
wp = rd("seeds10__seed_check__with_price.csv")
for lab, E in (("NoLBERT-Calls-2023 + price", "Nol"), ("FinBERT-Calls-2023 + price", "Fin"), ("DeBERTa-Calls-2023 + price", "Deb"), ("ChronoBERT-Calls-2023 + price", "Chr")):
    g = wp[(wp.encoder == lab) & (wp.vs == "price alone")].set_index("horizon")
    for hh in (168, 96, 72, 48, 24, 12, 1):
        r = g.loc[hh]
        setv(f"gain{E}{hh}", num(-r["diff"]))
        setv(f"gain{E}{hh}CI", ci(-r.ci_both_hi, -r.ci_both_lo))
    setv(f"gainPct{E}168", pct(-g.loc[168, "diff"] / g.loc[168, "brier_b"], 1))
t9 = rd("tables__T9_text_vs_price.csv")
g = t9[t9.run == "lexical+price"].set_index("horizon")
for hh in (168, 96, 72):
    setv(f"gainLex{hh}", num(-g.loc[hh, "brier_diff"]))
    setv(f"gainLex{hh}CI", ci(-g.loc[hh, "ci_hi"], -g.loc[hh, "ci_lo"]))
# ---------------------------------------------------------------- price discovery (10 seeds) and forecast the forecast
pdv = rd("seeds10_view__temporal__price_discovery.csv")
for model, run, E in (("NoLBERT-Calls-2023", "main_full", "Nol"), ("baselines", "lexical", "Lex"), ("FinBERT-Calls-2023", "main_full", "Fin")):
    g = pdv[(pdv.model == model) & (pdv.run == run)].set_index("early_horizon")
    for hh in (168, 96, 48, 24, 12):
        setv(f"slopeOut{E}{hh}", f"{g.loc[hh, 'slope_outcome']:.2f}")
        setv(f"seOut{E}{hh}", f"{g.loc[hh, 'se_outcome']:.2f}")
        setv(f"slopeMove{E}{hh}", f"{g.loc[hh, 'slope_price_move']:.2f}")
        setv(f"seMove{E}{hh}", f"{g.loc[hh, 'se_price_move']:.2f}")
t4 = rd("tables__T4_forecast_price.csv")
for lab, E in (("NoLBERT-Calls-2023", "Nol"), ("FinBERT-Calls-2023", "Fin"), ("DeBERTa-Calls-2023", "Deb"), ("ChronoBERT-Calls-2023", "Chr"), ("baselines", "Lex")):
    g = t4[t4.label == lab].set_index("horizon")
    for hh in (168, 1):
        setv(f"rsq{E}{hh}", f"{g.loc[hh, 'r2_logit']:.3f}")
    setv(f"corr{E}1", f"{g.loc[1, 'corr_price']:.2f}")
# ---------------------------------------------------------------- encoders, 10 seeds
vs = rd("seeds10__seed_check__vs_nolbert.csv")
for lab, E in (("FinBERT-Calls-2023", "Fin"), ("DeBERTa-Calls-2023", "Deb"), ("ChronoBERT-Calls-2023", "Chr")):
    for st, S in (("synth_test", "Syn"), ("kalshi_test", "K"), ("synth_val", "Val")):
        r = vs[(vs.encoder == lab) & (vs.set == st)].iloc[0]
        setv(f"e{E}{S}", num(r["diff"]))
        setv(f"e{E}{S}CI", ci(r.ci_both_lo, r.ci_both_hi))
        setv(f"e{E}{S}CIcalls", ci(r.ci_calls_lo, r.ci_calls_hi))
        setv(f"e{E}{S}Pairs", pct(r.share_pairs_a_better))
    g = wp[(wp.encoder == lab + " + price") & (wp.vs == "NoLBERT-Calls-2023 + price")].set_index("horizon")
    setv(f"e{E}Plus168", num(g.loc[168, "diff"]))
    setv(f"e{E}Plus168CI", ci(g.loc[168, "ci_both_lo"], g.loc[168, "ci_both_hi"]))
    setv(f"e{E}PlusMaxAbs", num(g["diff"].abs().max()))
ps = rd("seeds10__seed_check__per_seed.csv")
sds = ps[ps.set == "synth_test"].groupby("encoder").brier.std()
setv("seedSdSynLo", num(sds.min()))
setv("seedSdSynHi", num(sds.max()))
r = ps[(ps.set == "synth_test") & (ps.encoder == "FinBERT-Calls-2023")].brier
setv("finSeedMin", num(r.min()))
setv("finSeedMax", num(r.max()))
r = ps[(ps.set == "synth_test") & (ps.encoder == "NoLBERT-Calls-2023")].brier
setv("nolSeedMin", num(r.min()))
setv("nolSeedMax", num(r.max()))
# ---------------------------------------------------------------- look-ahead (heads trained before 2012)
hm = rd("hindsight_metrics.csv")


def hb(model, run, st):
    return float(hm[(hm.model == model) & (hm.run == run) & (hm.set == st)].brier.iloc[0])


for model, E in (("nolbert_calls_2012", "NolTw"), ("nolbert_calls_2023", "Nol"), ("finbert_calls_2023", "Fin"), ("deberta_calls_2023", "Deb"),
                 ("chronobert_calls_2023", "Chr"), ("chronobert_calls_2012", "ChrTw")):
    for st, S in (("h_synth_test", "Seen"), ("h_synth_test_2025", "Unseen"), ("h_kalshi_test", "K")):
        setv(f"h{E}{S}", num(hb(model, "hindsight_full", st)))
setv("hLexSeen", num(hb("baselines", "lexical_hindsight", "h_synth_test")))
setv("hLexUnseen", num(hb("baselines", "lexical_hindsight", "h_synth_test_2025")))
t8c = rd("tables__T8c_lookahead_premium.csv").set_index("encoder")
for lab, E in (("FinBERT-Calls-2023", "Fin"), ("DeBERTa-Calls-2023", "Deb"), ("NoLBERT-Calls-2023", "Nol"), ("ChronoBERT-Calls-2023", "Chr")):
    r = t8c.loc[lab]
    setv(f"prem{E}", num(r.premium))
    setv(f"prem{E}CI", ci(r.premium_lo, r.premium_hi))
setv("premRatioFin", f"{t8c.loc['FinBERT-Calls-2023', 'premium'] / t8c.loc['NoLBERT-Calls-2023', 'premium']:.1f}")
hy = rd("hindsight_by_year.csv")
hy["year"] = hy.period.astype(int)
pv = hy.pivot_table(index="year", columns="model", values="brier")
gap = pv["finbert_calls_2023"] - pv["nolbert_calls_2012"]
for y in (2013, 2023, 2025, 2026):
    setv(f"finGap{y}", num(gap.loc[y]))
others = [c for c in pv.columns if c not in ("nolbert_calls_2012", "baselines")]
lead = pv[others].sub(pv["nolbert_calls_2012"], axis=0)   # positive = worse than the 2012 model
enc_only = lead[[c for c in lead.columns if c != "baselines"]]
setv("minOtherGap", num(enc_only.min().min()))          # most negative = an encoder beating the 2012 model in some year
setv("lexBeatsNolTwUnseen", num(hb("nolbert_calls_2012", "hindsight_full", "h_synth_test_2025") - hb("baselines", "lexical_hindsight", "h_synth_test_2025")))
t8b = rd("tables__T8b_hindsight_vs_nolbert.csv")
r = t8b[(t8b.encoder == "ChronoBERT-Calls-2012") & (t8b.vs == "NoLBERT-Calls-2012")].set_index("set")
for st, S in (("h_synth_test", "Seen"), ("h_synth_test_2025", "Unseen"), ("h_kalshi_test", "K")):
    setv(f"chrTwVsNolTw{S}", num(r.loc[st, "brier_diff"], 4, True))
    setv(f"chrTwVsNolTw{S}CI", ci(r.loc[st, "ci_lo"], r.loc[st, "ci_hi"]))
# ---------------------------------------------------------------- word categories, 168 h and 1 h
cb = rd("category_by_horizon.csv")
for hh in (168, 1):
    for cat, C in (("place", "Place"), ("technology", "Tech"), ("business_finance", "Bus"), ("macro_policy", "Macro"), ("own_product", "Own"),
                   ("other_company", "OtherCo"), ("other", "Other"), ("all", "All")):
        r = cb[(cb.horizon == hh) & (cb.category == cat)].iloc[0]
        setv(f"cat{C}{hh}Gain", num(-r.gain))
        setv(f"cat{C}{hh}GainCI", ci(-r.hi, -r.lo))
        setv(f"cat{C}{hh}N", comma(r.n))
        setv(f"cat{C}{hh}Price", num(r.brier_price, 3))
        setv(f"cat{C}{hh}Model", num(r.brier_model, 3))
wc = rd("word_categories.csv").category.value_counts()
for cat, C in (("own_product", "Own"), ("business_finance", "Bus"), ("other_company", "OtherCo"), ("technology", "Tech"), ("other", "Other"),
               ("macro_policy", "Macro"), ("place", "Place"), ("person", "Person")):
    setv(f"nCat{C}", comma(wc[cat]))
# ---------------------------------------------------------------- trading
tf = rd("trading_first.csv")


def tr(p, split="test", sl="all"):
    return tf[(tf.probability == p) & (tf.split == split) & (tf["slice"] == sl)].iloc[0]


for p, E in (("NoLBERT + price", "Nol"), ("4-encoder average + price", "Avg"), ("Price alone", "Price"), ("Market features, no text", "Mkt")):
    r = tr(p)
    setv(f"tr{E}Cents", num(r.cents, 1, True))
    setv(f"tr{E}Se", f"{r.se_cents:.1f}")
    setv(f"tr{E}T", f"{r.t:.1f}".replace("-", "\\textminus{}"))
    setv(f"tr{E}N", comma(r.contracts))
    setv(f"tr{E}Events", comma(r.events))
    setv(f"tr{E}Dollars", ("\\textminus{}" if r.dollars < 0 else "") + f"\\${abs(r.dollars):,.0f}")
    setv(f"tr{E}Capital", f"\\${r.capital:,.0f}")
    setv(f"tr{E}Roc", pct(r.roc))
    setv(f"tr{E}Hit", pct(r.hit))
    q = tr(p, "train_oof")
    setv(f"tr{E}TrainCents", num(q.cents, 1, True))
    setv(f"tr{E}TrainT", f"{q.t:.1f}".replace("-", "\\textminus{}"))
for sl, K in (("quarter=2026Q2", "Qtwo"), ("quarter=2026Q3", "Qthree"), ("quarter=2026Q4", "Qfour"), ("side=NO", "No"), ("side=YES", "Yes"), ("h=168", "HOne"), ("fees rounded up", "Round")):
    r = tr("NoLBERT + price", "test", sl)
    setv(f"trNol{K}Cents", num(r.cents, 1, True))
    setv(f"trNol{K}N", comma(r.contracts))
    setv(f"trNol{K}T", f"{r.t:.1f}")
ta = rd("tables__trading_all.csv")
r = ta[(ta.model == "nolbert_calls_2023") & (ta.run == "main_full+price") & (ta.margin == 0.05) & (ta.horizon == 168)].iloc[0]
setv("trOldCents", num(r.mean_cents, 1, True))
setv("trOldSe", f"{r.se_cents:.1f}")
setv("trOldN", comma(r.trades))
# ---------------------------------------------------------------- combiners
sel = json.load(open(os.path.join(SRC, "price_plus__selection.json")))
setv("cvSelected", sel["selected"]["text"].replace("4-encoder", "four-encoder"))
setv("cvSelectedScore", num(sel["cv_score"][sel["selected"]["text"]], 5))
setv("cvNolScore", num(sel["cv_score"]["NoLBERT + price"], 5))
setv("cvPriceScore", num(sel["cv_score"]["price"], 5))
te = rd("price_plus__test_brier.csv")
r = te[(te.candidate == "4-encoder average + price") & (te.horizon == 168)].iloc[0]
setv("cmbAvg168", num(-r.vs_price))
r = te[(te.candidate == "NoLBERT + price") & (te.horizon == 168)].iloc[0]
setv("cmbNol168", num(-r.vs_price))

# ---------------------------------------------------------------- trading: the other rule families (chosen on Kalshi train)
ts = rd("price_plus__trading_selected.csv")


def fam(who, rule, split):
    return ts[(ts.probability == who) & (ts.rule == rule) & (ts.split == split)].iloc[0]


for rule, R in (("first", "First"), ("settle", "Settle"), ("exit", "Exit")):
    q, r = fam("NoLBERT + price", rule, "train"), fam("NoLBERT + price", rule, "test")
    setv(f"trNol{R}TrainT", f"{q.t:.1f}".replace("-", "\\textminus{}"))
    setv(f"trNol{R}TestCents", num(r.cents_per_contract, 1, True))
    setv(f"trNol{R}TestT", f"{r.t:.1f}".replace("-", "\\textminus{}"))
    setv(f"trNol{R}H", f"{int(r.h)}")
    setv(f"trNol{R}Margin", f"{100 * r.margin:.0f}")
for who, W in (("price", "Price"), ("market", "Mkt")):
    tr_ = ts[(ts.probability == who) & (ts.split == "train")]
    best = tr_.loc[tr_.t.idxmax()]
    r = ts[(ts.probability == who) & (ts.split == "test") & (ts.rule == best.rule) & (ts.h == best.h)].iloc[0]
    setv(f"tr{W}BestRule", {"first": "first-signal", "settle": "one-horizon", "exit": "exit"}[best.rule])
    setv(f"tr{W}BestCents", num(r.cents_per_contract, 1, True))
    setv(f"tr{W}BestT", f"{r.t:.1f}".replace("-", "\\textminus{}"))

with open(OUTF, "w") as f:
    f.write("% Number macros. Generated by figures/src/make_numbers.py from figures/src/agg/, never typed by hand.\n")
    f.write("%   \\setV{name}{value} defines a value; \\V{name} prints it; an undefined name prints a gray placeholder.\n")
    f.write("\\newcommand{\\setV}[2]{\\expandafter\\gdef\\csname val@#1\\endcsname{#2}}\n")
    f.write("\\newcommand{\\V}[1]{\\ifcsname val@#1\\endcsname\\csname val@#1\\endcsname\\else\\todo{\\detokenize{#1}}\\fi}\n\n")
    for k, v in V.items():
        f.write(f"\\setV{{{k}}}{{{v}}}\n")
print(len(V), "macros ->", OUTF)
