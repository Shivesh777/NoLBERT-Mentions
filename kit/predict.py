"""Forecast mention contracts with the released NoLBERT-Mentions heads, from the text of a firm's two previous calls.

    python kit/predict.py --demo            # invented passages; prints P(said) for a few Kalshi-style words

In Python (from the repository folder):

    import sys; sys.path.insert(0, "kit")
    from predict import MentionModel, split_passages
    m = MentionModel()                      # NoLBERT-Calls-2023 + the ten heads in heads/nolbert_mentions/main_full
    p = m.predict(["Tariff", "AI / Artificial Intelligence", "Recession (3+ times)"],
                  prev1=split_passages(last_call_turns), prev2=split_passages(call_before_turns),
                  history=None)             # or one dict of the nine word-history features per word
    m.with_price(p, price=[0.40, 0.85, 0.10], hours=168)   # combined with the Kalshi price a week before the call

A call is given as its executives' turns, [(section, text), ...] in transcript order, with section "pres" for the
prepared remarks and "qa" for answers in the Q&A (no analysts, no operator). split_passages() cuts it into passages
of 180 words, at most 64 per call, as build/build_dataset.py does. Words are Kalshi's titles: alternatives separated by
"/", and "(3+ times)" for a count threshold.

Word history (kit/config.py FEATS, defined in build/build_dataset.py) for this firm and word, over its earlier calls:
    said_last           said (at least the threshold) on the last call, 0/1
    log_count_last      log(1 + times said on the last call)
    share_last4/8       share of the last 4 / 8 calls on which it was said
    any_last8           said on any of the last 8 calls, 0/1
    analyst_said_last   an analyst said it on the last call, 0/1
    season_30d          share of all firms' calls in the 30 days before this one in which executives said it
    count_threshold     1 if the threshold is above one (set from the word)
    history_len         min(number of earlier calls, 8) / 8
Missing features are 0, except count_threshold (from the word) and history_len (1, i.e. eight or more earlier calls).
The text-only heads (heads/nolbert_mentions/main_text) ignore the history.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import ROOT, FEATS, P_LEN, Q_LEN, MAX_PASSAGES_PER_CALL  # noqa: E402
from encoders import load_encoder, embed_texts  # noqa: E402
from head import load_head, p_at_least  # noqa: E402

HEADS = os.path.join(ROOT, "heads", "nolbert_mentions")
WORDS_PER_PASSAGE = 180


def _clean(title):
    return title.replace(" ", " ").replace("\xa0", " ")


def threshold_of(title):
    """Kalshi's count threshold: 3 for "Recession (3+ times)", else 1."""
    m = re.search(r"\((\d+)\+\s*times\)", _clean(title))
    return int(m.group(1)) if m else 1


def query_text(title):
    """The question the head asks of the passages, as in build/build_dataset.py."""
    t = re.sub(r"\(\d+\+\s*times\)", "", _clean(title)).strip()
    alts = [a.strip() for a in t.split("/") if a.strip()]
    return "What can you tell us about " + " or ".join(alts) + "?"


def split_passages(turns, words_per_passage=WORDS_PER_PASSAGE, max_passages=MAX_PASSAGES_PER_CALL):
    """[(section, text), ...] executives' turns of one call -> [(section, passage), ...]: each section's words joined in
    order (sections in order of first appearance), cut every 180 words; above 64 passages, 64 evenly spaced ones."""
    order, by = [], {}
    for sec, text in turns:
        if sec not in by:
            order.append(sec)
            by[sec] = []
        if isinstance(text, str):
            by[sec].append(text)
    out = []
    for sec in order:
        w = " ".join(by[sec]).split()
        out += [(sec, " ".join(w[i:i + words_per_passage])) for i in range(0, len(w), words_per_passage)]
    if len(out) > max_passages:
        keep = sorted(set(np.linspace(0, len(out) - 1, max_passages).round().astype(int)))
        out = [out[i] for i in keep]
    return out


def _logit(x):
    x = np.clip(np.asarray(x, float), 0.01, 0.99)
    return np.log(x / (1 - x))


class MentionModel:
    def __init__(self, heads=os.path.join(HEADS, "main_full"), encoder="nolbert_calls_2023", device=None):
        self.tok, self.enc, self.device = load_encoder(encoder, device)
        files = sorted(glob.glob(os.path.join(heads, "head_seed*.pt")))
        if not files:
            raise FileNotFoundError(f"no head_seed<s>.pt in {heads}")
        self.heads = [load_head(f, self.device) for f in files]
        info = self.heads[0][1]
        if info["d"] != self.enc.config.hidden_size:
            raise ValueError(f"the heads expect {info['d']}-dimensional embeddings, {encoder} gives {self.enc.config.hidden_size}")
        if info["feats"] != FEATS:
            raise ValueError("the heads were trained with other word-history features")
        if info.get("encoder") != encoder:
            print(f"warning: the heads were trained on {info.get('encoder')} embeddings, not {encoder}", file=sys.stderr)
        self.combiner = json.load(open(os.path.join(HEADS, "price_combiner.json")))

    def _embed(self, texts, max_len):
        e = embed_texts(self.tok, self.enc, self.device, texts, max_len)
        return torch.as_tensor(e.astype(np.float16).astype(np.float32), device=self.device)  # stored as fp16 in training

    @torch.no_grad()
    def predict(self, words, prev1, prev2=(), history=None):
        """P(each word is said at least its threshold on the next call): the average over the heads."""
        words = list(words)
        thr = np.array([threshold_of(w) for w in words])
        L = 2 * MAX_PASSAGES_PER_CALL + 1
        pas, typ = [], []
        for k, call in enumerate((prev1, prev2)):
            call = list(call)[:MAX_PASSAGES_PER_CALL]
            pas += [t for _, t in call]
            typ += [2 * k + (s == "qa") for s, _ in call]
        n = len(pas)
        d = self.heads[0][1]["d"]
        ctx = torch.zeros(1, L, d, device=self.device)
        if n:
            ctx[0, :n] = self._embed(pas, P_LEN)
        ctx_type = torch.full((1, L), 4, dtype=torch.long, device=self.device)
        ctx_type[0, :n] = torch.as_tensor(typ, dtype=torch.long)
        ctx_mask = torch.zeros(1, L, dtype=torch.bool, device=self.device)
        ctx_mask[0, :n + 1] = True                               # the passages and the null slot
        q = self._embed([query_text(w) for w in words], Q_LEN)
        call_idx = torch.zeros(len(words), dtype=torch.long, device=self.device)
        lex = np.zeros((len(words), len(FEATS)), np.float32)
        lex[:, FEATS.index("count_threshold")] = thr > 1
        lex[:, FEATS.index("history_len")] = 1.0
        for i, h in enumerate(history or []):
            for f, v in (h or {}).items():
                lex[i, FEATS.index(f)] = v
        thr_t = torch.as_tensor(thr, device=self.device)
        ps = []
        for model, info in self.heads:
            z = ((torch.as_tensor(lex) - info["lex_mu"].float().cpu()) / info["lex_sd"].float().cpu()).to(self.device)
            log_mu, log_alpha, _, _ = model(q, ctx, ctx_type, ctx_mask, call_idx, z)
            ps.append(p_at_least(thr_t, log_mu, log_alpha).cpu().numpy())
        return np.mean(ps, 0)

    def with_price(self, p, price, hours):
        """Combine the model's probabilities with the Kalshi price `hours` before the call (168, 96, 72, 48, 24, 12, 6,
        3, 2 or 1), using the logistic fitted on the Kalshi train contracts (heads/nolbert_mentions/price_combiner.json)."""
        c = self.combiner["horizons"][str(int(hours))]
        z = c["intercept"] + c["w_price"] * _logit(price) + c["w_model"] * _logit(p)
        return 1 / (1 + np.exp(-z))


DEMO_LAST = [  # invented text, for the demo only
    ("pres", "Thank you, and good afternoon. Revenue grew twelve percent this quarter, led by our data center business, "
             "where demand for AI infrastructure remained very strong. We continue to invest in artificial intelligence "
             "across our product line. Gross margin was pressured by higher input costs and by tariffs on components we "
             "import, and we expect that pressure to continue into the second half."),
    ("qa", "On tariffs, we have moved part of our supply chain and we are passing some of the cost through to customers. "
           "We are not seeing signs of a recession in our order book, although consumers remain cautious."),
]
DEMO_BEFORE = [
    ("pres", "Good morning. It was a solid quarter. Our cloud segment grew faster than the market and we announced two new "
             "AI products. Free cash flow was strong and we returned most of it through buybacks."),
    ("qa", "We are watching interest rates and inflation closely, but our pipeline is healthy and pricing is holding up."),
]
# invented word histories (eight or more earlier calls) and Kalshi prices a week before the call
DEMO_WORDS = {
    "Tariff":                       ({"said_last": 1, "log_count_last": 1.10, "share_last4": 0.75, "share_last8": 0.50, "any_last8": 1,
                                      "analyst_said_last": 1, "season_30d": 0.40}, 0.80),
    "AI / Artificial Intelligence": ({"said_last": 1, "log_count_last": 1.10, "share_last4": 1.00, "share_last8": 1.00, "any_last8": 1,
                                      "analyst_said_last": 1, "season_30d": 0.60}, 0.93),
    "Recession":                    ({"said_last": 1, "log_count_last": 0.69, "share_last4": 0.50, "share_last8": 0.25, "any_last8": 1,
                                      "season_30d": 0.10}, 0.45),
    "Inflation (3+ times)":         ({"share_last4": 0.25, "share_last8": 0.25, "any_last8": 1, "season_30d": 0.25}, 0.20),
    "Buyback":                      ({"share_last4": 0.50, "share_last8": 0.50, "any_last8": 1, "season_30d": 0.20}, 0.55),
    "Bitcoin":                      ({"season_30d": 0.02}, 0.06),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run on invented passages, word histories and prices")
    a = ap.parse_args()
    if not a.demo:
        ap.print_help()
        sys.exit(0)
    words = list(DEMO_WORDS)
    history = [DEMO_WORDS[w][0] for w in words]
    price = np.array([DEMO_WORDS[w][1] for w in words])
    prev1, prev2 = split_passages(DEMO_LAST), split_passages(DEMO_BEFORE)
    text = MentionModel(os.path.join(HEADS, "main_text")).predict(words, prev1, prev2)
    m = MentionModel()
    full = m.predict(words, prev1, prev2, history)
    both = m.with_price(full, price, hours=168)
    print("Invented example: two short calls, word histories and prices (see DEMO_WORDS in kit/predict.py).")
    print(f"{'word':30s} {'text only':>9s} {'NoLBERT-Mentions':>17s} {'price':>6s} {'model + price':>14s}")
    for i, w in enumerate(words):
        print(f"{w:30s} {text[i]:9.3f} {full[i]:17.3f} {price[i]:6.2f} {both[i]:14.3f}")
