"""Metrics used in every table. Do not change: all results must be computed with this file."""
import numpy as np
import pandas as pd


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p, y = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank(method="average").values
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def skill(p, y):
    """1 - Brier / Brier of the sample base rate."""
    y = np.asarray(y, float)
    return 1 - brier(p, y) / brier(np.full(len(y), y.mean()), y)


METRICS = {"brier": brier, "logloss": logloss, "auc": auc, "ece": ece, "skill": skill}


def cluster_boot_idx(clusters, n_boot, seed=0):
    """Index arrays for a bootstrap that resamples whole clusters (calls or Kalshi events)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(np.asarray(clusters))
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[k] for k in pick])


def _boot_weights(clusters, n_boot, seed=0):
    """Cluster bootstrap as contract weights: each draw resamples whole clusters with replacement (same draws as
    cluster_boot_idx), and a contract's weight is the number of times its cluster was drawn."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(np.asarray(clusters))
    G = len(uniq)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, G, G), minlength=G)[codes].astype(float)


class _Sorted:
    """Pre-sorts p once so that weighted AUC is O(n) per bootstrap draw (ties count one half)."""

    def __init__(self, p, y):
        self.order = np.argsort(p, kind="mergesort")
        ps = p[self.order]
        self.ys = y[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]

    def auc(self, w):
        w = w[self.order]
        wp = np.add.reduceat(w * self.ys, self.starts)
        wn = np.add.reduceat(w * (1 - self.ys), self.starts)
        tp, tn = wp.sum(), wn.sum()
        if tp == 0 or tn == 0:
            return float("nan")
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (tp * tn))


def _wmetrics(p, y, w, srt):
    ws = w.sum()
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": float((w * (p - y) ** 2).sum() / ws),
            "logloss": float(-(w * (y * np.log(pc) + (1 - y) * np.log(1 - pc))).sum() / ws),
            "auc": srt.auc(w)}


def summarize(p, y, clusters, n_boot=1000, seed=0):
    """Point estimates and 95% cluster-bootstrap intervals for every metric."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = {"n": int(len(y)), "said_share": float(y.mean())}
    for k, f in METRICS.items():
        out[k] = f(p, y)
    srt = _Sorted(p, y)
    boots = {k: [] for k in ("brier", "logloss", "auc")}
    for w in _boot_weights(clusters, n_boot, seed):
        for k, v in _wmetrics(p, y, w, srt).items():
            boots[k].append(v)
    for k, v in boots.items():
        v = np.array(v)
        v = v[~np.isnan(v)]
        out[k + "_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]
    return out


def paired_diff(p_a, p_b, y, clusters, metric="brier", n_boot=1000, seed=0):
    """metric(a) - metric(b) on the same contracts, with a paired cluster-bootstrap 95% interval and a two-sided p-value."""
    p_a, p_b, y = np.asarray(p_a, float), np.asarray(p_b, float), np.asarray(y, float)
    f = METRICS[metric]
    d0 = f(p_a, y) - f(p_b, y)
    sa, sb = _Sorted(p_a, y), _Sorted(p_b, y)
    ds = np.array([_wmetrics(p_a, y, w, sa)[metric] - _wmetrics(p_b, y, w, sb)[metric] for w in _boot_weights(clusters, n_boot, seed)])
    ds = ds[~np.isnan(ds)]
    pval = float(min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean())))
    return {"diff": float(d0), "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "p": pval}


def calibration_table(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()), "mean_p": float(p[m].mean()), "said": float(y[m].mean())})
    return rows


def regression_summary(pred_logit, target_logit, price_true, pred_price):
    """For 'forecast the forecast': R2 in logit space, correlation and MAE in price space."""
    a, b = np.asarray(pred_logit, float), np.asarray(target_logit, float)
    r2 = 1 - np.sum((a - b) ** 2) / np.sum((b - b.mean()) ** 2)
    pt, pp = np.asarray(price_true, float), np.asarray(pred_price, float)
    return {"n": int(len(a)), "r2_logit": float(r2), "corr_price": float(np.corrcoef(pt, pp)[0, 1]), "mae_price": float(np.mean(np.abs(pt - pp)))}
