"""Data loading, small models (logistic, ridge) and the standard prediction-file format."""
import os, json, time
import numpy as np
import pandas as pd
from config import DATA, RESULTS, FEATS, HORIZONS, KIT_VERSION

PRED_COLS = ["set", "contract_id", "seed", "p", "horizon"]


def load(name):
    return pd.read_parquet(os.path.join(DATA, f"{name}.parquet"))


def logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def fit_logistic(X, y, lam=1e-3, iters=100):
    """L2-penalised logistic regression (Newton). Returns predict(X) -> p, and the coefficients."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    b = np.zeros(Z.shape[1])
    pen = lam * np.diag(np.r_[0, np.ones(Z.shape[1] - 1)])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        g = Z.T @ (y - p) - pen @ b
        H = (Z * (p * (1 - p))[:, None]).T @ Z + pen + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-9:
            break

    def predict(Xn):
        Zn = np.c_[np.ones(len(Xn)), (np.asarray(Xn, float) - mu) / sd]
        return 1 / (1 + np.exp(-np.clip(Zn @ b, -30, 30)))

    return predict, b


def fit_ridge(X, y, alpha):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd, ym = X.mean(0), X.std(0) + 1e-9, y.mean()
    Z = (X - mu) / sd
    b = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((np.asarray(Xn, float) - mu) / sd) @ b + ym


def ridge_select(X, y, dates, alphas=(0.1, 1, 10, 100, 1000, 10000)):
    """Choose alpha on the last 25% (by date) of the training rows, refit on all of them."""
    order = np.argsort(np.asarray(dates))
    cut = int(len(order) * 0.75)
    tr, va = order[:cut], order[cut:]
    best = min(alphas, key=lambda a: np.mean((fit_ridge(X[tr], y[tr], a)(X[va]) - y[va]) ** 2))
    return fit_ridge(X, y, best), best


def write_preds(model, run, df, meta):
    """df must have the PRED_COLS columns (extra columns are kept). Writes RESULTS/model/run/preds.parquet and run.json."""
    d = os.path.join(RESULTS, model, run)
    os.makedirs(d, exist_ok=True)
    missing = [c for c in PRED_COLS if c not in df.columns]
    assert not missing, f"missing columns {missing}"
    df = df.copy()
    df["seed"] = df["seed"].astype(int)
    df["contract_id"] = df["contract_id"].astype(int)
    df["p"] = df["p"].astype(float).clip(1e-6, 1 - 1e-6)
    df.to_parquet(os.path.join(d, "preds.parquet"), index=False)
    card = {}
    cp = os.path.join(DATA, "DATA_CARD.json")
    if os.path.exists(cp):
        card = json.load(open(cp))
    meta = {**meta, "model": model, "run": run, "kit": KIT_VERSION, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data_built": card.get("built"), "rows": int(len(df))}
    json.dump(meta, open(os.path.join(d, "run.json"), "w"), indent=1, default=str)
    return d


def kalshi_sets(K):
    return {"kalshi_train": K[K.kalshi_split == "train"], "kalshi_test": K[K.kalshi_split == "test"]}


def available_horizons(K):
    return [h for h in HORIZONS if f"price_{h}h" in K.columns and K[f"price_{h}h"].notna().mean() > 0.5]
