"""Check that an encoder loads and embeds exactly as on the reference machine (run this first, before embed.py).

    python kit/tests/check_encoder.py nolbert_calls_2023            # compare with kit/tests/reference_embeddings.json
    python kit/tests/check_encoder.py --write nolbert_calls_2023    # (reference machine only) record the reference

Embeds a few made-up sentences (no data needed) and compares token ids exactly and embeddings by cosine similarity.
A wrong folder, tokenizer, transformers version problem or precision setting shows up here as a FAIL.
"""
import os, sys, json
import numpy as np
import torch
import transformers
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import P_LEN
from encoders import load_encoder, embed_texts, model_dir

SENTENCES = [
    "We expect tariffs to weigh on gross margin in the second half of the year.",
    "Demand for our AI data center products remained very strong this quarter.",
    "What can you tell us about inflation?",
    "Thank you, operator. Good morning, everyone, and thank you for joining our call.",
    "Free cash flow was 1.2 billion dollars, and we returned most of it to shareholders through buybacks.",
]
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_embeddings.json")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
write = "--write" in sys.argv
ref = json.load(open(REF)) if os.path.exists(REF) else {}
ok_all = True
for enc in args:
    tok, model, device = load_encoder(enc)
    ids = [tok(s, truncation=True, max_length=P_LEN)["input_ids"] for s in SENTENCES]
    e = embed_texts(tok, model, device, SENTENCES, P_LEN)
    if write:
        ref[enc] = {"folder": os.path.basename(model_dir(enc)), "dim": int(e.shape[1]), "token_ids": ids, "emb": np.round(e, 6).tolist(),
                    "transformers": transformers.__version__, "torch": torch.__version__, "device": device}
        print(f"{enc}: reference written (dim {e.shape[1]}, tokens per sentence {[len(x) for x in ids]})")
        continue
    if enc not in ref:
        print(f"{enc}: no reference recorded; dim {e.shape[1]}, tokens {[len(x) for x in ids]}")
        continue
    r = ref[enc]
    same_ids = ids == r["token_ids"]
    cos = (e * np.array(r["emb"], dtype=np.float32)).sum(1)
    ok = same_ids and e.shape[1] == r["dim"] and cos.min() > 0.9995
    ok_all &= ok
    print(f"{enc}: {'PASS' if ok else 'FAIL'}  token ids identical: {same_ids}  min cosine vs reference: {cos.min():.6f}  "
          f"(you: transformers {transformers.__version__}, torch {torch.__version__}, {device}; "
          f"reference: transformers {r['transformers']}, torch {r['torch']}, {r['device']})")
    del model
if write:
    json.dump(ref, open(REF, "w"))
sys.exit(0 if ok_all else 1)
