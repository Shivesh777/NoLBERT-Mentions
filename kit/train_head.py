"""Steps R1/R2 (and R5 for the 2012 vintages): train the mention head on frozen embeddings and write predictions.

    python kit/train_head.py nolbert_calls_2023 --variant text            # R1: text only
    python kit/train_head.py nolbert_calls_2023 --variant full            # R2: text + word-history features
    python kit/train_head.py nolbert_calls_2012 --variant full --protocol hindsight   # R5: the hindsight test
    python kit/train_head.py nolbert_calls_2023 --variant full --heads heads/nolbert_mentions/main_full
                                                                          # no training: predict with the released heads

main protocol:      train on synthetic contracts of calls before 2024, select on 2024, predict 2025-26 and Kalshi
hindsight protocol: train before 2012, select on 2012, predict 2013-23 (seen by 2023 vintages) and 2025-26 (seen by none)

Learning rate is chosen from LR_GRID by validation loss with seed 0; then seeds 0,1,2 are trained with it.
Writes RESULTS/<encoder>/<protocol>_<variant>/preds.parquet, run.json (settings, training curves, times), hidden.npz
(the head's hidden layer for Kalshi contracts) and head_seed<s>.pt (the trained heads).
With --heads DIR the heads in DIR (head_seed<s>.pt, every seed found unless --seeds is given) are loaded instead of
trained, with the word-history standardisation saved in them, and the same files are written (except the heads).
"""
import os, sys, time, json, argparse, glob, re
import numpy as np
import pandas as pd
import torch
from config import EMB, RESULTS, FEATS, SEEDS, LR_GRID, EPOCHS, PATIENCE, BATCH_CALLS, HIDDEN, PROJ, DROPOUT, WEIGHT_DECAY, COUNT_CAP, MAX_PASSAGES_PER_CALL
from common import load, write_preds
from head import MentionHead, loss_fn, p_at_least, load_head

ap = argparse.ArgumentParser()
ap.add_argument("encoder")
ap.add_argument("--variant", choices=["text", "full"], required=True)
ap.add_argument("--protocol", choices=["main", "hindsight"], default="main")
ap.add_argument("--seeds", type=int, nargs="*", default=None, help=f"default {SEEDS} (with --heads: every seed in DIR)")
ap.add_argument("--epochs", type=int, default=EPOCHS)
ap.add_argument("--max_train_calls", type=int, default=0, help="smoke tests only")
ap.add_argument("--heads", default=None, metavar="DIR", help="load trained heads from DIR instead of training")
a = ap.parse_args()
if a.seeds is None:
    a.seeds = (sorted(int(re.search(r"head_seed(\d+)\.pt$", f).group(1)) for f in glob.glob(os.path.join(a.heads, "head_seed*.pt")))
               if a.heads else list(SEEDS))
    if not a.seeds:
        sys.exit(f"no head_seed<s>.pt files in {a.heads}")
t0 = time.time()
dev = "cuda" if torch.cuda.is_available() else "cpu"
E = os.path.join(EMB, a.encoder)
emb = torch.as_tensor(np.load(os.path.join(E, "passages.npy")))           # (N,d) float16
have = np.load(os.path.join(E, "passages_have.npy"))
qemb = torch.as_tensor(np.load(os.path.join(E, "queries.npy"))).float()  # (V,d)
d = emb.shape[1]
emb = emb.to(dev)
qemb = qemb.to(dev)

Pm = load("passages")[["passage_id", "transcriptid", "section"]].sort_values("passage_id")
first = Pm.groupby("transcriptid").passage_id.agg(["min", "count"])
start_of, count_of = first["min"].to_dict(), first["count"].to_dict()
is_qa = (Pm.section.values == "qa").astype(np.int64)
L = 2 * MAX_PASSAGES_PER_CALL + 1


def context(prev1, prev2):
    """Passage ids, types and mask for a target call's context (prev1 then prev2, then a null slot)."""
    ids, typ = [], []
    for k, t in enumerate((prev1, prev2)):
        if t in start_of:
            r = np.arange(start_of[t], start_of[t] + count_of[t])[:MAX_PASSAGES_PER_CALL]
            r = r[have[r]]
            ids += r.tolist()
            typ += (2 * k + is_qa[r]).tolist()
    n = len(ids)
    pid = np.zeros(L, np.int64)
    tp = np.full(L, 4, np.int64)
    mk = np.zeros(L, bool)
    pid[:n], tp[:n], mk[:n] = ids, typ, True
    mk[n] = True  # null slot (zero vector, type 4) so attention is always defined
    return pid, tp, mk, n


class Split:
    def __init__(self, df, label_col="y", count_col="y_count"):
        df = df.reset_index(drop=True)
        self.df = df
        self.calls = df.drop_duplicates("transcriptid")[["transcriptid", "prev1", "prev2"]].reset_index(drop=True)
        cx = [context(int(r.prev1), int(r.prev2)) for r in self.calls.itertuples()]
        self.pid = torch.as_tensor(np.stack([c[0] for c in cx]))
        self.typ = torch.as_tensor(np.stack([c[1] for c in cx]))
        self.msk = torch.as_tensor(np.stack([c[2] for c in cx]))
        self.ctx_n = np.array([c[3] for c in cx])
        pos = {t: i for i, t in enumerate(self.calls.transcriptid)}
        self.ci = df.transcriptid.map(pos).values
        self.rows_of = pd.Series(np.arange(len(df))).groupby(self.ci).apply(np.array).to_dict()
        self.word = torch.as_tensor(df.word_id.values.astype(np.int64))
        self.thr = torch.as_tensor(df.threshold.values.astype(np.int64))
        self.lex = torch.as_tensor(df[FEATS].values.astype(np.float32))
        self.y = torch.as_tensor(df[label_col].values.astype(np.int64)) if label_col in df else torch.zeros(len(df), dtype=torch.long)
        self.cnt = torch.as_tensor(df[count_col].values.astype(np.int64)) if count_col in df else self.y.clone()

    def batches(self, rng=None):
        order = np.arange(len(self.calls)) if rng is None else rng.permutation(len(self.calls))
        for lo in range(0, len(order), BATCH_CALLS):
            cb = order[lo:lo + BATCH_CALLS]
            rows = np.concatenate([self.rows_of[c] for c in cb])
            local = {c: i for i, c in enumerate(cb)}
            call_idx = torch.as_tensor(np.array([local[c] for c in self.ci[rows]]))
            pid = self.pid[cb]
            ctx = emb[pid.to(dev)].float()
            ctx = ctx * self.msk[cb].unsqueeze(-1).to(dev) * (self.typ[cb] < 4).unsqueeze(-1).to(dev)
            yield rows, ctx, self.typ[cb].to(dev), self.msk[cb].to(dev), call_idx.to(dev)


lex_mu = lex_sd = None


def run_epoch(model, sp, opt=None, rng=None):
    tot, n = 0.0, 0
    for rows, ctx, typ, msk, cidx in sp.batches(rng):
        r = torch.as_tensor(rows)
        lex = ((sp.lex[r] - lex_mu) / lex_sd).to(dev)
        with torch.set_grad_enabled(opt is not None):
            lm, la, _, _ = model(qemb[sp.word[r].to(dev)], ctx, typ, msk, cidx, lex)
            loss, _ = loss_fn(lm, la, sp.cnt[r].to(dev), sp.thr[r].to(dev), sp.y[r].to(dev), COUNT_CAP)
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        tot += loss.item() * len(rows)
        n += len(rows)
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, sp):
    model.eval()
    p = np.zeros(len(sp.df))
    mu = np.zeros(len(sp.df))
    hid = np.zeros((len(sp.df), HIDDEN), np.float32)
    ex = {k: np.zeros(len(sp.df)) for k in ("attn_prev1", "attn_pres", "cos_max")}
    for rows, ctx, typ, msk, cidx in sp.batches(None):
        r = torch.as_tensor(rows)
        lex = ((sp.lex[r] - lex_mu) / lex_sd).to(dev)
        lm, la, h, extras = model(qemb[sp.word[r].to(dev)], ctx, typ, msk, cidx, lex)
        p[rows] = p_at_least(sp.thr[r].to(dev), lm, la).cpu().numpy()
        mu[rows] = torch.exp(lm).cpu().numpy()
        hid[rows] = h.cpu().numpy()
        for k in ex:
            ex[k][rows] = extras[k].cpu().numpy()
    return p, mu, hid, ex


def train(seed, lr, tr, va):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MentionHead(d, len(FEATS), a.variant == "full", PROJ, HIDDEN, DROPOUT).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    best, best_state, bad, log = 1e9, None, 0, []
    for ep in range(a.epochs):
        model.train()
        trl = run_epoch(model, tr, opt, rng)
        model.eval()
        val = run_epoch(model, va)
        log.append({"epoch": ep, "train_loss": trl, "val_loss": val, "seconds": round(time.time() - t0)})
        print(f"seed {seed} lr {lr} epoch {ep}: train {trl:.4f} val {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_state, bad = val, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, log


S = load("contracts_synth")
K = load("contracts_kalshi")
if a.protocol == "main":
    tr_df, va_df = S[S.split == "train"], S[S.split == "val"]
    pred_sets = {"synth_val": S[S.split == "val"], "synth_test": S[S.split == "test"],
                 "kalshi_train": K[K.kalshi_split == "train"], "kalshi_test": K[K.kalshi_split == "test"]}
else:
    tr_df, va_df = S[S.split_2012 == "train"], S[S.split_2012 == "val"]
    pred_sets = {"h_synth_test": S[S.split_2012 == "test"], "h_synth_test_2025": S[S.split == "test"], "h_kalshi_test": K[K.kalshi_split == "test"]}
run = f"{a.protocol}_{a.variant}"
if a.heads:  # released (or earlier) heads: check that they fit this run, then predict without training
    models, loaded = {}, []
    for s in a.seeds:
        f = os.path.join(a.heads, f"head_seed{s}.pt")
        model, hd = load_head(f, dev)
        bad = [k for k, want in (("d", d), ("feats", FEATS), ("use_lex", a.variant == "full"), ("run", run)) if hd.get(k) != want]
        if bad:
            sys.exit(f"{f} does not fit this run: " + ", ".join(f"{k} is {hd.get(k)!r} in the file" for k in bad))
        if hd.get("encoder") != a.encoder:
            print(f"warning: {f} was trained on {hd.get('encoder')} embeddings, not {a.encoder}", flush=True)
        models[s] = (model, None, [])
        loaded.append({"seed": s, "file": os.path.basename(f), "encoder": hd.get("encoder"), "lr": hd.get("lr")})
        lex_mu, lex_sd = hd["lex_mu"].float().cpu(), hd["lex_sd"].float().cpu()   # training-set statistics, same in every seed
    print(f"loaded {len(models)} heads from {a.heads} (seeds {a.seeds}), device {dev}", flush=True)
else:
    if a.max_train_calls:
        keep = tr_df.drop_duplicates("transcriptid").transcriptid.sample(min(a.max_train_calls, tr_df.transcriptid.nunique()), random_state=0)
        tr_df = tr_df[tr_df.transcriptid.isin(set(keep))]
    lex_mu = torch.as_tensor(tr_df[FEATS].values.mean(0).astype(np.float32))
    lex_sd = torch.as_tensor(tr_df[FEATS].values.std(0).astype(np.float32) + 1e-6)
    tr, va = Split(tr_df), Split(va_df)
    print(f"train {len(tr.df)} contracts / {len(tr.calls)} calls, val {len(va.df)}, mean context passages {tr.ctx_n.mean():.1f}, device {dev}", flush=True)

    grid = {}
    for lr in LR_GRID:
        m, v, log = train(0, lr, tr, va)
        grid[lr] = (v, m, log)
    lr_best = min(grid, key=lambda k: grid[k][0])
    models = {0: (grid[lr_best][1], grid[lr_best][0], grid[lr_best][2])}
    for s in a.seeds:
        if s not in models:
            models[s] = train(s, lr_best, tr, va)

out, hidden_k = [], {}
splits = {name: Split(df.rename(columns={"y_count_transcript": "y_count"})) for name, df in pred_sets.items()}
for s in a.seeds:
    model = models[s][0]
    for name, sp in splits.items():
        p, mu, hid, ex = predict(model, sp)
        out.append(pd.DataFrame({"set": name, "contract_id": sp.df.contract_id.values, "seed": s, "p": p, "mu": mu, "horizon": np.nan, **ex}))
        if name.startswith("kalshi"):
            hidden_k[f"{name}_seed{s}"] = (sp.df.contract_id.values, hid.astype(np.float16))
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
if a.heads:
    meta = {"encoder": a.encoder, "variant": a.variant, "protocol": a.protocol, "heads": os.path.abspath(a.heads), "loaded": loaded,
            "seeds": a.seeds, "seconds": round(time.time() - t0), "device": dev, "gpu": gpu}
else:
    meta = {"encoder": a.encoder, "variant": a.variant, "protocol": a.protocol, "lr_grid": {str(k): v[0] for k, v in grid.items()},
            "lr": lr_best, "seeds": a.seeds, "val_loss": {s: models[s][1] for s in a.seeds}, "logs": {s: models[s][2] for s in a.seeds},
            "lr_grid_logs": {str(k): v[2] for k, v in grid.items()},
            "train_contracts": len(tr.df), "train_calls": len(tr.calls), "max_train_calls": a.max_train_calls, "epochs": a.epochs,
            "seconds": round(time.time() - t0), "device": dev, "gpu": gpu}
dd = write_preds(a.encoder, run, pd.concat(out), meta)
np.savez(os.path.join(dd, "hidden.npz"), **{k + "_ids": v[0] for k, v in hidden_k.items()}, **{k + "_h": v[1] for k, v in hidden_k.items()})
for s in ([] if a.heads else a.seeds):   # the trained heads (about 2.6 MB each), so the results can be re-used without re-training
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in models[s][0].state_dict().items()}, "lex_mu": lex_mu, "lex_sd": lex_sd,
                "d": d, "n_feats": len(FEATS), "feats": FEATS, "use_lex": a.variant == "full", "proj": PROJ, "hidden": HIDDEN,
                "dropout": DROPOUT, "lr": lr_best, "seed": s, "encoder": a.encoder, "run": run}, os.path.join(dd, f"head_seed{s}.pt"))
print("wrote", dd, "in", round(time.time() - t0), "s")
