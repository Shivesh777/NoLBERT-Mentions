"""Load any of the encoders the same way and embed text with the NoLBERT-Calls recipe:
mean of the last hidden layer over non-padding tokens (special tokens included when the tokenizer adds them), then L2 norm.

The checkpoints were saved with transformers 5. To get identical tokenisation on 4.x and 5.x, the tokenizer is always
built from tokenizer.json. ChronoBERT is a ModernBERT model and needs transformers >= 4.48.
"""
import os, json
import numpy as np
import torch
import transformers
from transformers import AutoModel, PreTrainedTokenizerFast
from config import MODELS, ENCODERS


def _has_weights(d):
    return any(os.path.exists(os.path.join(d, f)) for f in ("model.safetensors", "model.safetensors.index.json",
                                                             "model.safetensors.part-00", "pytorch_model.bin"))


def model_dir(name):
    """The encoder folder: MODELS/<dir> (or <dir> with dashes, as Kaggle names datasets), searched up to 4 levels deep;
    if that folder has no weights, its model/ or best/ subfolder (the NoLBERT-Calls training layout)."""
    sub = ENCODERS[name]["dir"] if name in ENCODERS else name
    names = {sub, sub.replace("_", "-")}
    cands = [os.path.join(MODELS, n) for n in names]
    level = [MODELS]
    for _ in range(4):
        nxt = []
        for d in level:
            try:
                kids = [os.path.join(d, x) for x in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, x))]
            except OSError:
                kids = []
            cands += [k for k in kids if os.path.basename(k) in names]
            nxt += kids
        level = nxt
    for base in cands:
        for c in (base, os.path.join(base, "model"), os.path.join(base, "best")):
            if os.path.exists(os.path.join(c, "config.json")) and _has_weights(c):
                return c
    raise FileNotFoundError(f"no weights for {name} under {MODELS} (set NM_MODELS to the folder that holds the encoder folders)")


def load_encoder(name, device=None):
    d = model_dir(name)
    if os.path.exists(os.path.join(d, "model.safetensors.part-00")) and not os.path.exists(os.path.join(d, "model.safetensors")):
        with open(os.path.join(d, "model.safetensors"), "wb") as out:  # NoLBERT-Calls release: weights split in parts
            for i in range(100):
                part = os.path.join(d, f"model.safetensors.part-{i:02d}")
                if not os.path.exists(part):
                    break
                out.write(open(part, "rb").read())
    cfg = json.load(open(os.path.join(d, "tokenizer_config.json"))) if os.path.exists(os.path.join(d, "tokenizer_config.json")) else {}
    special = {k: cfg[k] for k in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
               if isinstance(cfg.get(k), str)}
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(d, "tokenizer.json"), model_max_length=512, **special)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype_kw = {"dtype": torch.float32} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": torch.float32}
    model, info = AutoModel.from_pretrained(d, output_loading_info=True, **dtype_kw)   # always fp32 (the release is stored in fp16)
    missing = [k for k in info.get("missing_keys", []) if "pooler" not in k]
    if missing:  # the encoder itself must load completely; only an unused pooler may be missing
        raise RuntimeError(f"{name}: {len(missing)} encoder weights missing, e.g. {missing[:3]} (wrong folder?)")
    return tok, model.to(device).eval(), device


@torch.inference_mode()
def embed_texts(tok, model, device, texts, max_len, batch=64):
    """Unit-length float32 embeddings, one row per text (length-sorted batches; order restored)."""
    ids = tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.empty((len(ids), model.config.hidden_size), dtype=np.float32)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for lo in range(0, len(order), batch):
        rows = order[lo:lo + batch]
        width = max(1, max(len(ids[i]) for i in rows))
        x = np.full((len(rows), width), pad, dtype=np.int64)
        m = np.zeros((len(rows), width), dtype=np.int64)
        for j, i in enumerate(rows):
            x[j, :len(ids[i])] = ids[i]
            m[j, :len(ids[i])] = 1
        x, m = torch.as_tensor(x, device=device), torch.as_tensor(m, device=device)
        h = model(input_ids=x, attention_mask=m).last_hidden_state.float()
        z = (h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        out[rows] = torch.nn.functional.normalize(z, dim=-1).cpu().numpy()
    return out
