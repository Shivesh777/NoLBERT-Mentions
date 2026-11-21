"""Step R0: embed every passage and every word query with one encoder (frozen).

    python kit/embed.py nolbert_calls_2023 [--batch 64] [--limit_calls N]

Writes EMB/<encoder>/passages.npy (float16, row i = passage_id i), passages_have.npy, queries.npy (float16, row = word_id)
and meta.json, and copies queries.npy and meta.json to RESULTS/<encoder>/embed/.
Passage embeddings are cached by a hash of the passage text in EMB/<encoder>/cache_p<P_LEN>/ (20,000 per file), so a run
that stops can simply be restarted, and a new data version only embeds the passages whose text is new.
On one T4 in fp32 expect roughly 1 hour for all passages; meta.json records the real speed.
"""
import os, sys, json, time, argparse, glob, hashlib, shutil
import numpy as np
import pandas as pd
import torch
import transformers
from config import DATA, EMB, RESULTS, Q_LEN, P_LEN
from common import load
from encoders import load_encoder, embed_texts, model_dir

ap = argparse.ArgumentParser()
ap.add_argument("encoder")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--limit_calls", type=int, default=0, help="smoke test: embed only the context passages of the last N target calls")
ap.add_argument("--chunk", type=int, default=20000)
a = ap.parse_args()
t0 = time.time()
out = os.path.join(EMB, a.encoder)
cache = os.path.join(out, f"cache_p{P_LEN}")
os.makedirs(cache, exist_ok=True)
tok, model, device = load_encoder(a.encoder)
dim = int(model.config.hidden_size)
W = load("words").sort_values("word_id")
P = load("passages")[["passage_id", "transcriptid", "text"]].sort_values("passage_id")
n = len(P)
assert (P.passage_id.values == np.arange(n)).all(), "passage_id must be 0..n-1"
if a.limit_calls:
    S = load("contracts_synth")
    calls = S.drop_duplicates("transcriptid").sort_values("call_dt").tail(a.limit_calls)
    P = P[P.transcriptid.isin(set(calls.prev1) | set(calls.prev2))]

# word queries (always recomputed: 2-3 thousand short texts)
q = np.zeros((int(W.word_id.max()) + 1, dim), dtype=np.float16)
q[W.word_id.values] = embed_texts(tok, model, device, W["query"].tolist(), Q_LEN, a.batch).astype(np.float16)
np.save(os.path.join(out, "queries.npy"), q)

# passages: embed only texts that are not in the cache yet
P = P.assign(key=[hashlib.md5(t.encode("utf-8")).hexdigest()[:24] for t in P.text])
cached = set()
for f in sorted(glob.glob(os.path.join(cache, "part_*.npz"))):
    cached.update(np.load(f)["keys"].tolist())
todo = P[~P.key.isin(cached)].drop_duplicates("key")
print(f"{a.encoder}: {len(P)} passages requested, {len(P) - P.key.isin(cached).sum()} not cached, {len(todo)} unique texts to embed", flush=True)
nxt = len(glob.glob(os.path.join(cache, "part_*.npz")))
t1, done_rows = time.time(), 0
for c0 in range(0, len(todo), a.chunk):
    part = todo.iloc[c0:c0 + a.chunk]
    e = embed_texts(tok, model, device, part.text.tolist(), P_LEN, a.batch).astype(np.float16)
    f = os.path.join(cache, f"part_{nxt:05d}.npz")
    np.savez(f + ".tmp.npz", keys=part.key.values.astype("U24"), emb=e)
    os.replace(f + ".tmp.npz", f)   # a file appears only when complete
    nxt += 1
    done_rows += len(e)
    print(f"  {done_rows}/{len(todo)} embedded, {done_rows / (time.time() - t1):.1f} passages/s", flush=True)

# assemble passages.npy in passage_id order from the cache
Pall = load("passages")[["passage_id", "text"]].sort_values("passage_id")
Pall = Pall.assign(key=[hashlib.md5(t.encode("utf-8")).hexdigest()[:24] for t in Pall.text])[["passage_id", "key"]]
emb = np.zeros((n, dim), dtype=np.float16)
have = np.zeros(n, bool)
for f in sorted(glob.glob(os.path.join(cache, "part_*.npz"))):
    z = np.load(f)
    m = Pall.merge(pd.DataFrame({"key": z["keys"], "row": np.arange(len(z["keys"]))}), on="key")
    if len(m):
        emb[m.passage_id.values] = z["emb"][m.row.values]
        have[m.passage_id.values] = True
np.save(os.path.join(out, "passages.npy"), emb)
np.save(os.path.join(out, "passages_have.npy"), have)
card = {}
if os.path.exists(os.path.join(DATA, "DATA_CARD.json")):
    card = json.load(open(os.path.join(DATA, "DATA_CARD.json")))
meta = {"encoder": a.encoder, "model_dir": os.path.basename(model_dir(a.encoder)), "dim": dim, "passages": int(have.sum()), "of": n,
        "queries": int(len(W)), "q_len": Q_LEN, "p_len": P_LEN, "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "limit_calls": a.limit_calls,
        "seconds": round(time.time() - t0), "passages_embedded_now": done_rows,
        "passages_per_s": round(done_rows / max(1e-9, time.time() - t1), 1) if done_rows else None,
        "torch": torch.__version__, "transformers": transformers.__version__, "data_built": card.get("built")}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
rd = os.path.join(RESULTS, a.encoder, "embed")
os.makedirs(rd, exist_ok=True)
shutil.copy(os.path.join(out, "queries.npy"), os.path.join(rd, "queries.npy"))
shutil.copy(os.path.join(out, "meta.json"), os.path.join(rd, "meta.json"))
print("done", a.encoder, int(have.sum()), "of", n, "passages embedded; total", round(time.time() - t0), "s")
