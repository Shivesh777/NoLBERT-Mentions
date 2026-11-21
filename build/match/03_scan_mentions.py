# Run inside work/ (see the README). Reads Capital IQ transcript text on your machine only.
# For every call in the component files of the given years, counts how often each Kalshi word is said,
# by speaker group, under Kalshi's rule: the exact word or phrase, or its plural or possessive form
# (alternatives separated by "/" all count; "(3+ times)" thresholds are applied later).
# Output: feasibility/out/scan/<year>_<part>.parquet with counts only (no text), and
#         feasibility/out/scan/<year>_<part>_calls.parquet with tokens per speaker group.
# Prints counts only. Usage: python ../NoLBERT-Mentions/build/match/03_scan_mentions.py 2000-2026 [seconds]
# (resumable: it stops after [seconds], default 140, and skips finished files when run again)
import sys, os, re, json, glob, time, unicodedata, collections
import pyarrow.parquet as pq
import pandas as pd

ROOT = "../"
def years_arg(s):
    """ "2000-2026" or "2022,2023,2024" (or both, comma-separated) -> list of years."""
    out = []
    for part in (p.strip() for p in s.split(",")):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


YEARS = years_arg(sys.argv[1]) if len(sys.argv) > 1 else [2025, 2026]
BUDGET = float(sys.argv[2]) if len(sys.argv) > 2 else 140
OUT = "feasibility/out/scan"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def norm_text(s):
    s = s.replace("’", "'").replace("‘", "'").replace(" ", " ").replace(" ", " ")
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace("+", " plus ")  # Alexa+ -> alexa plus
    return re.sub(r"(?<=[a-z0-9])&(?=[a-z0-9])", "", s)  # at&t -> att, m&a -> ma


def toks(s):
    return TOK.findall(norm_text(s))


# ---------------------------------------------------------------- Kalshi words -> variants
titles = set()
for l in open("data/kalshi/kalshi_earnings_mention_markets.jsonl"):
    titles.add(json.loads(l)["yes_sub_title"])
titles = sorted(titles)
words = []
for wid, title in enumerate(titles):
    t = title.replace(" ", " ").replace(" ", " ")
    m = re.search(r"\((\d+)\+\s*times\)", t)
    thr = int(m.group(1)) if m else 1
    t = re.sub(r"\(\d+\+\s*times\)", "", t)
    alts = [toks(a) for a in t.split("/")]
    words.append({"id": wid, "title": title, "threshold": thr, "alts": [" ".join(a) for a in alts if a]})


def plural_poss(w):
    out = {w, w + "s", w + "'s"}
    if re.search(r"(s|x|z|ch|sh)$", w):
        out.add(w + "es")
    if re.search(r"[^aeiou]y$", w):
        out.add(w[:-1] + "ies")
    return out


ROMAN = {"1": "i", "2": "ii", "3": "iii", "4": "iv", "5": "v", "6": "vi", "7": "vii", "8": "viii", "9": "ix", "10": "x"}
vmap = collections.defaultdict(set)
for w in words:
    for a in w["alts"]:
        parts = a.split()
        heads, last = parts[:-1], parts[-1]
        forms = {" ".join(heads + [x]) for x in plural_poss(last)}
        if len(parts) > 1:  # "shut down" also matches "shutdown"
            forms |= plural_poss("".join(parts))
        if a == "ai":
            forms.add("a i")
        if any(p in ROMAN for p in parts):  # Basel 3 -> Basel III
            forms |= {" ".join(heads2 + [x]) for heads2 in [[ROMAN.get(p, p) for p in parts[:-1]]]
                      for x in plural_poss(ROMAN.get(parts[-1], parts[-1]))}
        for f in forms:
            vmap[f].add(w["id"])
first = {v.split()[0] for v in vmap}
single = {v for v in vmap if " " not in v}  # "health care" or "multi-cloud" in a transcript also count for "Healthcare", "Multicloud"
maxn = max(len(v.split()) for v in vmap)
json.dump(words, open(f"{OUT}/words.json", "w"), indent=0)

GROUP = {"Executives": "exe", "Operator": "op", "Analysts": "ana"}


def count_tokens(tk, c):
    L = len(tk)
    for i in range(L - 1):
        j = tk[i] + tk[i + 1]
        if j in single and (tk[i] + " " + tk[i + 1]) not in vmap:  # skip if the two-word form already counts
            for w in vmap[j]:
                c[w] += 1
    for i, t in enumerate(tk):
        if t not in first:
            continue
        for n in range(1, min(maxn, L - i) + 1):
            key = t if n == 1 else " ".join(tk[i:i + n])
            ws = vmap.get(key)
            if ws:
                for w in ws:
                    c[w] += 1


files = sorted(f for y in YEARS for f in glob.glob(f"{ROOT}data/raw/ciq_components/{y}/part_*.parquet"))
done = 0
for f in files:
    tag = f"{os.path.basename(os.path.dirname(f))}_{os.path.basename(f).replace('.parquet', '')}"
    if os.path.exists(f"{OUT}/{tag}.parquet"):
        continue
    if time.time() - t0 > BUDGET:
        break
    df = pq.read_table(f, columns=["transcriptid", "componentorder", "speakertypename", "componenttext"]).to_pandas()
    df = df.sort_values(["transcriptid", "componentorder"])
    rows, calls = [], []
    for tid, g in df.groupby("transcriptid", sort=False):
        cnt = {k: collections.Counter() for k in ("exe", "op", "ana", "oth")}
        ntok = collections.Counter()
        for sp, txt in zip(g["speakertypename"].values, g["componenttext"].values):
            if not isinstance(txt, str):
                continue
            grp = GROUP.get(sp, "oth")
            tk = toks(txt)
            ntok[grp] += len(tk)
            count_tokens(tk, cnt[grp])
        ids = set().union(*[set(c) for c in cnt.values()])
        for w in ids:
            rows.append((int(tid), w, cnt["exe"][w], cnt["op"][w], cnt["ana"][w], cnt["oth"][w]))
        calls.append((int(tid), ntok["exe"], ntok["op"], ntok["ana"], ntok["oth"]))
    pd.DataFrame(rows, columns=["transcriptid", "word_id", "n_exe", "n_op", "n_ana", "n_oth"]).astype(
        {"word_id": "int32", "n_exe": "int32", "n_op": "int32", "n_ana": "int32", "n_oth": "int32"}).to_parquet(f"{OUT}/{tag}.parquet", index=False)
    pd.DataFrame(calls, columns=["transcriptid", "tok_exe", "tok_op", "tok_ana", "tok_oth"]).to_parquet(f"{OUT}/{tag}_calls.parquet", index=False)
    done += 1
    print(tag, "calls", len(calls), "nonzero word-call pairs", len(rows), "elapsed", round(time.time() - t0), flush=True)
left = sum(1 for f in files if not os.path.exists(f"{OUT}/{os.path.basename(os.path.dirname(f))}_{os.path.basename(f).replace('.parquet', '')}.parquet"))
print("files done this run", done, "| files left", left, "| words", len(words), "| variants", len(vmap))
