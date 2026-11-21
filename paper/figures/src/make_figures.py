"""Figures of the NoLBERT-Mentions paper ("NoLBERT Calls It").

Inputs are aggregate files only (counts, scores and public Kalshi words; no transcript text), written by
build/export_paper_aggregates.py of the NoLBERT-Mentions repository into agg/.

Usage: python make_figures.py <agg dir> <output dir>

Style: the companion papers' theme (Inter, recessive grid, left titles). Colours carry identity only and keep one
meaning in every figure: NoLBERT-Calls orange, FinBERT-Calls blue, ChronoBERT-Calls teal, DeBERTa-Calls violet; the
Kalshi price ink, word history grey. 2012 vintages are dashed. The four hues pass the adjacent-pair colour-blind checks
(validate_palette.js); every figure also carries markers and a legend or direct labels, so no line depends on colour.
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
for f in ["Inter-Regular.otf", "Inter-Medium.otf", "Inter-SemiBold.otf", "Inter-Italic.otf"]:
    p = "/usr/share/fonts/opentype/inter/" + f
    if os.path.exists(p):
        fm.fontManager.addfont(p)
mpl.rcParams.update({
    "font.family": "Inter", "font.size": 7, "axes.titlesize": 7.4, "axes.titleweight": "semibold",
    "axes.labelsize": 6.9, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.3,
    "axes.edgecolor": "#9AA3AD", "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#4A525A", "ytick.color": "#4A525A", "axes.labelcolor": "#2A2F35", "text.color": "#2A2F35",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "axes.grid": True, "grid.color": "#E4E8EC", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.35,
    "legend.frameon": False, "axes.titlepad": 5, "axes.titlelocation": "left", "legend.handlelength": 2.2,
})
ORANGE, BLUE, TEAL, VIOLET = "#D35A22", "#2B6CC4", "#1A9B7E", "#7558C6"
INK, GRAY, LGRAY, MUTED = "#2A2F35", "#8A939C", "#C9D0D6", "#5F6872"
SOFTORANGE, SOFTTEAL, SOFTBLUE, SOFTGRAY = "#FDF0E6", "#EAF5F1", "#EAF1FA", "#F3F5F7"
W = 6.5
ENC = {  # key: (label, colour, marker, linestyle)
    "nolbert_calls_2023": ("NoLBERT-Calls-2023", ORANGE, "o", "-"),
    "finbert_calls_2023": ("FinBERT-Calls-2023", BLUE, "s", "-"),
    "deberta_calls_2023": ("DeBERTa-Calls-2023", VIOLET, "D", "-"),
    "chronobert_calls_2023": ("ChronoBERT-Calls-2023", TEAL, "^", "-"),
    "chronobert_calls_2012": ("ChronoBERT-Calls-2012", TEAL, "^", (0, (3.2, 1.6))),
    "nolbert_calls_2012": ("NoLBERT-Calls-2012", ORANGE, "o", (0, (3.2, 1.6))),
}
LAB2KEY = {v[0]: k for k, v in ENC.items()}
HZ = [168, 96, 72, 48, 24, 12, 6, 3, 2, 1]


def rd(name):
    return pd.read_csv(os.path.join(SRC, name))


def hx(ax, hs, labels=True):
    """Horizons on a categorical axis, a week before the call on the left."""
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"{h}" for h in hs] if labels else [])
    ax.set_xlim(-0.4, len(hs) - 0.6)
    ax.set_xlabel("hours before the call")


def hlog(ax, ticks=(168, 72, 24, 6, 1)):
    """Hours before the call on a log axis, a week before on the left."""
    ax.set_xscale("log")
    ax.set_xlim(230, 0.78)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("hours before the call (log scale)")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------------------------------ Figure 1: data
def fig_data():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.05), gridspec_kw={"width_ratios": [1.05, 1.32, 0.9], "wspace": 0.36})
    # (a) synthetic contracts per call year; the two protocols' splits as bands on top
    ax = axes[0]
    s = rd("synth_by_year.csv")
    m = s[s.protocol == "main"].groupby("year").contracts.sum() / 1000
    ax.bar(m.index.values, m.values, width=0.74, color="#B8C9DC", linewidth=0)
    top = m.max()
    ax.set_ylim(0, top * 1.55)
    roles = {"train": "#7FA3CF", "val": "#E9B48C", "test": ORANGE}
    for row, (yv, lab, segs) in enumerate(((top * 1.40, "main", [(2005.6, 2023.4, "train"), (2023.6, 2024.4, "val"), (2024.6, 2026.4, "test")]),
                                           (top * 1.17, "pre-2012", [(2005.6, 2011.4, "train"), (2011.6, 2012.4, "val"), (2012.6, 2023.4, "test"), (2024.6, 2026.4, "test")]))):
        for a, b, r in segs:
            ax.plot([a, b], [yv, yv], color=roles[r], lw=3.2, solid_capstyle="butt")
        ax.text(2005.6, yv + top * 0.05, lab, fontsize=5.7, color=MUTED, ha="left", va="bottom")
    hs = [Patch(color=roles[r], label={"train": "train", "val": "validation", "test": "test"}[r]) for r in ("train", "val", "test")]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.0, 0.70), handlelength=0.9, handleheight=0.7, borderaxespad=0.1)
    ax.set_xlim(2005.2, 2026.8)
    ax.set_xticks([2006, 2010, 2014, 2018, 2022, 2026])
    ax.set_ylabel("contracts per call year (thousands)")
    ax.set_title("(a) Synthetic mention markets", loc="left")
    ax.grid(axis="x", visible=False)
    # (b) Kalshi contracts per call month
    ax = axes[1]
    k = rd("kalshi_by_month.csv")
    k["d"] = pd.PeriodIndex(k.month, freq="M").to_timestamp() + pd.Timedelta(days=14)
    for sp, col, lab in (("train", "#9DBCE3", "Kalshi train"), ("test", ORANGE, "Kalshi test")):
        g = k[k.kalshi_split == sp]
        ax.bar(g.d, g.contracts, width=22, color=col, linewidth=0, label=lab)
    cut = pd.Timestamp("2026-04-01")
    ax.axvline(cut, ymax=0.74, color=INK, lw=0.7, ls=(0, (3, 2)))
    sp = rd("kalshi_splits.csv").set_index("kalshi_split")
    ax.text(0.03, 0.98, f"train\n{int(sp.loc['train', 'contracts']):,} contracts\n{int(sp.loc['train', 'calls'])} calls",
            transform=ax.transAxes, fontsize=5.6, color=MUTED, ha="left", va="top", linespacing=1.05)
    ax.text(0.97, 0.98, f"test\n{int(sp.loc['test', 'contracts']):,} contracts\n{int(sp.loc['test', 'calls'])} calls",
            transform=ax.transAxes, fontsize=5.6, color=MUTED, ha="right", va="top", linespacing=1.05)
    ax.set_ylim(0, k.contracts.max() * 1.42)
    ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b '%y"))
    ax.set_ylabel("contracts per month")
    ax.set_title("(b) Kalshi mention contracts", loc="left")
    ax.grid(axis="x", visible=False)
    # (c) the market's accuracy by horizon
    ax = axes[2]
    h = rd("horizon_table.csv").set_index("horizon").loc[HZ]
    ax.plot(HZ, h.price_raw.values, color=INK, marker="x", ms=3.2, lw=1.3)
    ax.text(168, h.loc[168, "price_raw"] + 0.0011, f"{h.loc[168, 'price_raw']:.3f}, {h.loc[168, 'coverage']:.0%} priced",
            fontsize=5.6, color=MUTED, ha="left", va="bottom")
    ax.text(1, h.loc[1, "price_raw"] - 0.0011, f"{h.loc[1, 'price_raw']:.3f}, {h.loc[1, 'coverage']:.0%} priced",
            fontsize=5.6, color=MUTED, ha="right", va="top")
    hlog(ax)
    ax.set_ylim(0.158, 0.181)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("(c) The market by horizon", loc="left")
    save(fig, "fig_data")


# ------------------------------------------------------------------------------------------ Figure 3: horizons
def fig_horizon():
    h = rd("horizon_table.csv").set_index("horizon").loc[HZ]
    wp = rd("seeds10__seed_check__with_price.csv")
    t9 = rd("tables__T9_text_vs_price.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.25), gridspec_kw={"width_ratios": [1, 1.12], "wspace": 0.28})
    ax = axes[0]
    x = np.array(HZ, float)
    ax.plot(x, h.price_recal.values, color=INK, marker="x", ms=3.2, lw=1.4, label="Kalshi price")
    ax.plot(x, h.nolbert_calls_2023_alone.values, color=ORANGE, marker="o", ms=2.8, mfc="white", mew=0.9, lw=1.1, ls=(0, (3.2, 1.6)), label="NoLBERT-Mentions alone")
    ax.plot(x, h.nolbert_calls_2023_plus_price.values, color=ORANGE, marker="o", ms=3.0, lw=1.6, label="NoLBERT-Mentions + price")
    ax.plot(x, h.lexical_alone.values, color=GRAY, marker=".", ms=3.0, lw=1.0, ls=":", label="word history alone")
    hlog(ax)
    ax.set_ylabel("Brier score, Kalshi test")
    ax.set_title("(a) Forecasts by hours before the call", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.52), ncol=1, handlelength=2.4, borderaxespad=0.2)
    ax.set_ylim(0.156, 0.199)
    # (b) improvement of model + price over the price alone, with 95% intervals over seeds and calls
    ax = axes[1]
    hs = [168, 96, 72, 48, 24, 12, 1]
    xx = np.arange(len(hs))
    ax.axhline(0, color=INK, lw=0.7)
    series = [("NoLBERT-Calls-2023 + price", "nolbert_calls_2023"), ("FinBERT-Calls-2023 + price", "finbert_calls_2023"),
              ("DeBERTa-Calls-2023 + price", "deberta_calls_2023"), ("ChronoBERT-Calls-2023 + price", "chronobert_calls_2023")]
    off = np.linspace(-0.27, 0.27, len(series) + 1)
    for j, (lab, key) in enumerate(series):
        g = wp[(wp.encoder == lab) & (wp.vs == "price alone")].set_index("horizon").loc[hs]
        name, col, mk, _ = ENC[key]
        imp, lo, hi = -1000 * g["diff"].values, -1000 * g.ci_both_hi.values, -1000 * g.ci_both_lo.values
        ax.errorbar(xx + off[j], imp, yerr=[imp - lo, hi - imp], fmt=mk, color=col, ms=3.0, mew=0.8, elinewidth=0.8, capsize=0, label=name.replace("-2023", ""))
    g = t9[(t9.run == "lexical+price")].set_index("horizon").loc[hs]
    imp, lo, hi = -1000 * g.brier_diff.values, -1000 * g.ci_hi.values, -1000 * g.ci_lo.values
    ax.errorbar(xx + off[-1], imp, yerr=[imp - lo, hi - imp], fmt=".", color=GRAY, ms=4.0, elinewidth=0.8, capsize=0, label="word history")
    ax.set_xticks(xx)
    ax.set_xticklabels([str(v) for v in hs])
    ax.set_xlim(-0.5, len(hs) - 0.5)
    ax.set_xlabel("hours before the call")
    ax.set_ylabel("improvement over the price (Brier × 10³)")
    ax.set_title("(b) Model + price vs the price alone", loc="left")
    ax.legend(loc="upper right", ncol=1, handlelength=1.0, borderaxespad=0.2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_horizon")


# ------------------------------------------------------------------------------------------ Figure 4: price discovery
def fig_discovery():
    pdisc = rd("seeds10_view__temporal__price_discovery.csv")
    t4 = rd("tables__T4_forecast_price.csv")
    hs = [168, 96, 72, 48, 24, 12]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.0), gridspec_kw={"wspace": 0.36})
    for ax, col, title, ylab in ((axes[0], "outcome", "(a) Gap and outcome", "slope of outcome − early price"),
                                 (axes[1], "price_move", "(b) Gap and later price move", "slope of 1-h price − early price")):
        for j, (model, run, lab, c, mk) in enumerate((("NoLBERT-Calls-2023", "main_full", "NoLBERT-Mentions", ORANGE, "o"),
                                                      ("FinBERT-Calls-2023", "main_full", "FinBERT-Calls", BLUE, "s"),
                                                      ("baselines", "lexical", "word history", GRAY, "."))):
            g = pdisc[(pdisc.model == model) & (pdisc.run == run)].set_index("early_horizon").loc[hs]
            b, se = g[f"slope_{col}"].values, g[f"se_{col}"].values
            xx = np.arange(len(hs)) + (j - 1) * 0.17
            ax.errorbar(xx, b, yerr=1.96 * se, fmt=mk, color=c, ms=3.0 if mk != "." else 4.2, mew=0.8, elinewidth=0.8, capsize=0, label=lab)
            ax.plot(xx, b, color=c, lw=0.8, alpha=0.6)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(range(len(hs)))
        ax.set_xticklabels([str(v) for v in hs])
        ax.set_xlim(-0.5, len(hs) - 0.5)
        ax.set_xlabel("hours before the call (early price)")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.05, 0.56)
    axes[0].legend(loc="upper right", handlelength=1.0, borderaxespad=0.1)
    ax = axes[2]
    hs2 = [168, 96, 72, 48, 24, 12, 6, 3, 2, 1]
    for lab, key in (("NoLBERT-Calls-2023", "nolbert_calls_2023"), ("FinBERT-Calls-2023", "finbert_calls_2023"),
                     ("DeBERTa-Calls-2023", "deberta_calls_2023"), ("ChronoBERT-Calls-2023", "chronobert_calls_2023")):
        g = t4[t4.label == lab].set_index("horizon").loc[hs2]
        name, c, mk, _ = ENC[key]
        ax.plot(hs2, g.r2_logit.values, color=c, marker=mk, ms=2.4, lw=1.1, label=name.replace("-2023", ""))
    g = t4[t4.label == "baselines"].set_index("horizon").loc[hs2]
    ax.plot(hs2, g.r2_logit.values, color=GRAY, marker=".", ms=3, lw=1.0, ls=":", label="word-history features")
    hlog(ax)
    ax.set_ylabel("R² of the price (logit)")
    ax.set_title("(c) Predicting the price", loc="left")
    ax.legend(loc="lower right", handlelength=1.8, borderaxespad=0.1)
    save(fig, "fig_discovery")


# ------------------------------------------------------------------------------------------ Figure 5: look-ahead
def fig_lookahead():
    hb = rd("hindsight_by_year.csv")
    hb["year"] = hb.period.astype(int)
    piv = hb.pivot_table(index="year", columns="model", values="brier")
    ref = piv["nolbert_calls_2012"]
    t8c = rd("tables__T8c_lookahead_premium.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw={"width_ratios": [1.65, 1], "wspace": 0.46})
    ax = axes[0]
    yrs = [y for y in piv.index if y != 2024]
    pos = {2025: 2024.9, 2026: 2026.3}
    pos = {y: (y if y <= 2023 else pos[y]) for y in yrs}
    ax.axvspan(2012.5, 2023.5, color=SOFTTEAL, lw=0, zorder=0)
    ax.axvspan(2024.15, 2027.0, color=SOFTORANGE, lw=0, zorder=0)
    tr = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(2017.6, 0.03, "years in the 2023 vintages' training text", transform=tr, fontsize=5.7, color=MUTED, ha="center", va="bottom")
    ax.text(2025.6, 0.03, "read by\nno model", transform=tr, fontsize=5.7, color=MUTED, ha="center", va="bottom", linespacing=1.0)
    ax.axhline(0, color=ORANGE, lw=1.0, ls=(0, (3.2, 1.6)))
    for key in ("nolbert_calls_2023", "chronobert_calls_2023", "chronobert_calls_2012", "deberta_calls_2023", "finbert_calls_2023"):
        name, c, mk, ls = ENC[key]
        lead = 1000 * (ref - piv[key])
        xs = [pos[y] for y in yrs]
        for seg in ([y for y in yrs if y <= 2023], [y for y in yrs if y >= 2025]):
            ax.plot([pos[y] for y in seg], lead.loc[seg].values, color=c, ls=ls, lw=1.2, marker=mk, ms=2.4,
                    mfc="white" if key.endswith("2012") else c, mew=0.8)
    lex = 1000 * (ref - piv["baselines"])
    for seg in ([y for y in yrs if y <= 2023], [y for y in yrs if y >= 2025]):
        ax.plot([pos[y] for y in seg], lex.loc[seg].values, color=GRAY, ls=":", lw=1.0, marker=".", ms=3)
    hs = [Line2D([], [], color=ENC[k][1], ls=ENC[k][3], marker=ENC[k][2], ms=2.4, mfc="white" if k.endswith("2012") else ENC[k][1], lw=1.2, label=ENC[k][0])
          for k in ("nolbert_calls_2023", "chronobert_calls_2023", "chronobert_calls_2012", "deberta_calls_2023", "finbert_calls_2023")]
    hs.append(Line2D([], [], color=GRAY, ls=":", marker=".", lw=1.0, label="word history"))
    hs.insert(0, Line2D([], [], color=ORANGE, ls=(0, (3.2, 1.6)), lw=1.0, label="NoLBERT-Calls-2012 (zero line)"))
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=4, handlelength=2.2, borderaxespad=0.0, columnspacing=1.4, fontsize=5.9, frameon=False)
    ax.set_xticks([2013, 2015, 2017, 2019, 2021, 2023, pos[2025], pos[2026]])
    ax.set_xticklabels(["2013", "2015", "2017", "2019", "2021", "2023", "2025", "2026"])
    ax.set_xlim(2012.4, 2027.0)
    lo = min(1000 * (ref - piv[k]).min() for k in ("finbert_calls_2023", "baselines"))
    hi = max(1000 * (ref - piv[k]).max() for k in ("baselines", "nolbert_calls_2023", "chronobert_calls_2023"))
    ax.set_ylim(lo * 1.25, hi + 0.8)
    ax.set_ylabel("lead over the 2012 model (Brier × 10³)")
    ax.set_title("(a) Heads trained before 2012: lead by call year", loc="left")
    ax.grid(axis="x", visible=False)
    # (b) premium
    ax = axes[1]
    order = ["FinBERT-Calls-2023", "DeBERTa-Calls-2023", "NoLBERT-Calls-2023", "ChronoBERT-Calls-2023"]
    g = t8c.set_index("encoder").loc[order]
    for i, lab in enumerate(order):
        name, c, mk, _ = ENC[LAB2KEY[lab]]
        v, lo_, hi_ = 1000 * g.loc[lab, "premium"], 1000 * g.loc[lab, "premium_lo"], 1000 * g.loc[lab, "premium_hi"]
        ax.plot([lo_, hi_], [i, i], color=c, lw=1.6, solid_capstyle="round")
        ax.plot([v], [i], marker=mk, color=c, ms=4.0, mec="white", mew=0.5)
        ax.text(hi_ + 0.12, i, f"{v:+.1f}", fontsize=6.0, color=INK, ha="left", va="center")
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o.replace("-2023", "") for o in order])
    ax.invert_yaxis()
    ax.set_xlim(-0.3, 1000 * g.premium_hi.max() + 1.0)
    ax.set_xlabel("lead on 2013–23 minus lead on 2025–26 (× 10³)")
    ax.set_title("(b) How much backtests flatter each model", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_lookahead")


# ------------------------------------------------------------------------------------------ Figure 6: words
def fig_words():
    c = rd("category_by_horizon.csv")
    names = {"place": "places", "technology": "technology", "business_finance": "business and finance", "macro_policy": "macro and policy",
             "other": "other", "other_company": "other companies", "own_product": "own products and units", "person": "people"}
    a = c[(c.horizon == 168) & (c.category != "all") & (c.category != "person")].sort_values("gain")
    b = c[(c.horizon == 1)].set_index("category")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.08})
    ax = axes[0]
    y = np.arange(len(a))
    for i, r in enumerate(a.itertuples()):
        ax.plot([min(r.skill_price, r.skill_model, r.skill_model_price), max(r.skill_price, r.skill_model, r.skill_model_price)], [i, i], color=LGRAY, lw=1.0, zorder=1)
    ax.plot(a.skill_price, y, "x", color=INK, ms=3.6, mew=1.0, label="Kalshi price", zorder=3)
    ax.plot(a.skill_model, y, "o", color=ORANGE, ms=3.4, mfc="white", mew=0.9, label="model alone", zorder=3)
    ax.plot(a.skill_model_price, y, "o", color=ORANGE, ms=3.6, label="model + price", zorder=4)
    ax.set_xlim(0.085, 0.375)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{names[k]}  ({n})" for k, n in zip(a.category, a.n)])
    ax.invert_yaxis()
    ax.set_xlabel("Brier skill over the category's base rate")
    ax.set_title("(a) A week before the call (168 h), Kalshi test", loc="left")
    ax.legend(loc="lower left", handlelength=1.0, borderaxespad=0.1)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for i, r in enumerate(a.itertuples()):
        for dy, hh, col, mk in ((-0.14, 168, ORANGE, "o"), (0.14, 1, MUTED, "o")):
            rr = r if hh == 168 else b.loc[r.category]
            v, lo, hi = -1000 * rr.gain, -1000 * rr.hi, -1000 * rr.lo
            ax.plot([lo, hi], [i + dy, i + dy], color=col, lw=1.3, solid_capstyle="round", alpha=0.9)
            ax.plot([v], [i + dy], marker=mk, color=col, ms=3.2, mfc=col if hh == 168 else "white", mew=0.9)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("improvement of model + price over the price (Brier × 10³)")
    ax.set_title("(b) What the text adds, by category", loc="left")
    hs = [Line2D([], [], color=ORANGE, marker="o", ms=3.2, lw=1.3, label="168 h before"), Line2D([], [], color=MUTED, marker="o", mfc="white", ms=3.2, lw=1.3, label="1 h before")]
    ax.legend(handles=hs, loc="lower right", handlelength=1.4, borderaxespad=0.1)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_words")


# ------------------------------------------------------------------------------------------ Figure 7: trading
def fig_trading():
    cum = rd("trading_first_cum.csv")
    cum["date"] = pd.to_datetime(cum.date)
    tf = rd("trading_first.csv")
    styles = {"NoLBERT + price": (ORANGE, "-", "NoLBERT-Mentions + price"), "4-encoder average + price": (ORANGE, (0, (3.2, 1.6)), "four-encoder average + price"),
              "Price alone": (INK, "-", "price alone"), "Market features, no text": (GRAY, ":", "market features only")}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.62})
    ax = axes[0]
    for p, (c, ls, lab) in styles.items():
        g = cum[cum.probability == p]
        ax.step(g.date, g.cum_dollars, where="post", color=c, ls=ls, lw=1.3, label=lab)
        v = g.cum_dollars.iloc[-1]
        ax.text(g.date.iloc[-1] + pd.Timedelta(days=3), v, ("−$" if v < 0 else "$") + f"{abs(v):,.0f}", fontsize=5.9, color=INK, ha="left", va="center")
    ax.axhline(0, color=INK, lw=0.6)
    ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[4, 6, 8, 10]))
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b %Y"))
    ax.set_ylabel("cumulative profit, $ (one contract per signal)")
    ax.set_title("(a) First-signal rule on the Kalshi test calls", loc="left")
    ax.legend(loc="upper left", handlelength=2.2, borderaxespad=0.1)
    ax = axes[1]
    order = ["NoLBERT + price", "4-encoder average + price", "Price alone", "Market features, no text"]
    for i, p in enumerate(order):
        c = styles[p][0]
        for dy, split, fill in ((-0.15, "train_oof", False), (0.15, "test", True)):
            r = tf[(tf.probability == p) & (tf.split == split) & (tf["slice"] == "all")].iloc[0]
            v, lo, hi = r.cents, r.cents - 1.96 * r.se_cents, r.cents + 1.96 * r.se_cents
            ax.plot([lo, hi], [i + dy, i + dy], color=c, lw=1.3, alpha=0.9 if fill else 0.55, solid_capstyle="round")
            ax.plot([v], [i + dy], "o", color=c, ms=3.4, mfc=c if fill else "white", mew=0.9)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["NoLBERT-Mentions\n+ price", "four-encoder\naverage + price", "price alone", "market features,\nno text"], linespacing=1.0)
    ax.invert_yaxis()
    ax.set_xlabel("profit per contract after fees (cents, 95% interval)")
    ax.set_title("(b) Train (open) and test (filled)", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_trading")


# ------------------------------------------------------------------------------------------ Appendix: seeds
def fig_seeds():
    ps = rd("seeds10__seed_check__per_seed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw={"wspace": 0.25})
    order = ["NoLBERT-Calls-2023", "FinBERT-Calls-2023", "DeBERTa-Calls-2023", "ChronoBERT-Calls-2023"]
    for ax, st, title in ((axes[0], "synth_test", "(a) Synthetic test, single seeds"), (axes[1], "kalshi_test", "(b) Kalshi test, single seeds")):
        for i, lab in enumerate(order):
            name, c, mk, _ = ENC[LAB2KEY[lab]]
            v = ps[(ps.encoder == lab) & (ps.set == st)].brier.values
            jit = np.linspace(-0.18, 0.18, len(v))
            ax.plot(v, i + jit, mk, color=c, ms=3.0, mew=0.6, mec="white", alpha=0.95)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.0)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([o.replace("-2023", "") for o in order] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel("Brier score (bar: mean of 10 seeds)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    save(fig, "fig_seeds")


if __name__ == "__main__":
    for f in (fig_data, fig_horizon, fig_discovery, fig_lookahead, fig_words, fig_trading, fig_seeds):
        f()
