"""Shared figure style: the same colours, markers, line styles and sizes in every figure of the paper.

    import figstyle as fs
    fs.setup()
    ax.plot(x, y, **fs.line("nolbert_calls_2023"))

Okabe-Ito colours, checked for colour-blind separation (all pairs pass) in the plotting order ORDER. Orange and pink are
low-contrast on white, so every figure keeps a legend or direct labels, and each model also has its own marker.
2012 vintages use their family's colour with a dashed line. The price is black, word history (lexical) grey dotted.
"""
import matplotlib

ORDER = ["nolbert_calls_2023", "finbert_calls_2023", "chronobert_calls_2023", "deberta_calls_2023",
         "nolbert_calls_2012", "chronobert_calls_2012", "price", "lexical"]
COLORS = {"nolbert": "#0072B2", "finbert": "#009E73", "chronobert": "#E69F00", "deberta": "#CC79A7",
          "price": "#222222", "lexical": "#8A8A8A"}
MARKERS = {"nolbert": "o", "finbert": "s", "chronobert": "^", "deberta": "D", "price": "x", "lexical": "."}
LABELS = {"nolbert_calls_2023": "NoLBERT-Calls-2023", "nolbert_calls_2012": "NoLBERT-Calls-2012",
          "chronobert_calls_2023": "ChronoBERT-Calls-2023", "chronobert_calls_2012": "ChronoBERT-Calls-2012",
          "finbert_calls_2023": "FinBERT-Calls-2023", "deberta_calls_2023": "DeBERTa-Calls-2023",
          "price": "Kalshi price", "lexical": "Word history"}
FULL, HALF = 6.5, 3.2   # figure widths in inches (full text width, half width)


def family(key):
    return key.split("_")[0]


def line(key):
    """matplotlib keyword arguments for one model's line."""
    f = family(key)
    ls = "--" if key.endswith("2012") else (":" if f == "lexical" else "-")
    return {"color": COLORS[f], "marker": MARKERS[f], "linestyle": ls, "label": LABELS.get(key, key), "linewidth": 1.6, "markersize": 4}


def setup():
    matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                                "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                                "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "pdf.fonttype": 42,
                                "savefig.bbox": "tight", "savefig.dpi": 300})
