"""Settings for NoLBERT-Mentions. Every result in the paper was computed with these values.

Paths: by default data/, models/, emb/ and results/ at the top of the repository (all git-ignored). On Kaggle the data
and the encoder folders are found under /kaggle/input and outputs go to /kaggle/working. Any path can be overridden
with the environment variables NM_DATA, NM_MODELS, NM_EMB, NM_RESULTS.
"""
import os

KIT_VERSION = "1.2 (21 Nov 2026)"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ON_KAGGLE = os.path.exists("/kaggle/input")


def _find_dir(marker, roots=("/kaggle/input",), depth=5):
    """First folder under roots (breadth-first, up to `depth` levels) that contains `marker`."""
    level = [r for r in roots if os.path.isdir(r)]
    for _ in range(depth):
        nxt = []
        for d in sorted(level):
            if os.path.exists(os.path.join(d, marker)):
                return d
            try:
                nxt += [os.path.join(d, x) for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
            except OSError:
                pass
        level = nxt
    return None


def _default(sub, marker):
    here = os.path.join(ROOT, sub)
    if os.path.exists(os.path.join(here, marker)) or not ON_KAGGLE:
        return here
    return _find_dir(marker) or here


# On Kaggle the data and model datasets are found automatically under /kaggle/input; outputs go to /kaggle/working.
DATA = os.environ.get("NM_DATA") or _default("data", "contracts_synth.parquet")
MODELS = os.environ.get("NM_MODELS") or (os.path.join(ROOT, "models") if os.path.isdir(os.path.join(ROOT, "models")) or not ON_KAGGLE
                                         else "/kaggle/input")
EMB = os.environ.get("NM_EMB") or ("/kaggle/working/emb" if ON_KAGGLE else os.path.join(ROOT, "emb"))
RESULTS = os.environ.get("NM_RESULTS") or ("/kaggle/working/results" if ON_KAGGLE else os.path.join(ROOT, "results"))

# The four calls-adapted encoders of the NoLBERT-Calls paper, plus the 2012 vintages used for the hindsight test.
# "dir" is the folder under MODELS holding config.json, the weights and tokenizer.json.
# "protocols": what is run for it (main = train <2024, test 2025-26 + Kalshi; hindsight = train <2012, test 2013-23 and 2025-26).
# NoLBERT-Calls-2023 is public (https://github.com/Shivesh777/NoLBERT-Calls, folder model/nolbert_calls_2023); the
# others are the comparison encoders of the paper, adapted with the same recipe, and are not released.
ENCODERS = {
    "nolbert_calls_2023":    {"dir": "nolbert_calls_2023",    "cutoff": 2023, "protocols": ["main", "hindsight"],
                              "label": "NoLBERT-Calls-2023", "source": "released model (v4c): stage 1 + two stage-2 runs"},
    "nolbert_calls_2012":    {"dir": "nolbert_calls_2012",    "cutoff": 2012, "protocols": ["hindsight"],
                              "label": "NoLBERT-Calls-2012", "source": "stage 1 long run (calls up to 2012), the start of the released model"},
    "chronobert_calls_2023": {"dir": "chronobert_calls_2023", "cutoff": 2023, "protocols": ["main", "hindsight"],
                              "label": "ChronoBERT-Calls-2023", "source": "same recipe, calls up to 2023"},
    "chronobert_calls_2012": {"dir": "chronobert_calls_2012", "cutoff": 2012, "protocols": ["hindsight"],
                              "label": "ChronoBERT-Calls-2012", "source": "same recipe, calls up to 2012"},
    "finbert_calls_2023":    {"dir": "finbert_calls_2023",    "cutoff": 2023, "protocols": ["main"],
                              "label": "FinBERT-Calls-2023", "source": "same recipe, calls up to 2023"},
    "deberta_calls_2023":    {"dir": "deberta_calls_2023",    "cutoff": 2023, "protocols": ["main"],
                              "label": "DeBERTa-Calls-2023", "source": "same recipe, calls up to 2023"},
}
if os.environ.get("NM_TEST_ENCODER"):  # tests only (kit/tests/make_fake_encoder.py)
    ENCODERS[os.environ["NM_TEST_ENCODER"]] = {"dir": os.environ["NM_TEST_ENCODER"], "cutoff": 2023,
                                               "protocols": ["main", "hindsight"], "label": "Fake encoder", "source": "test"}

Q_LEN, P_LEN = 128, 256          # query and passage token limits (as in the NoLBERT-Calls paper)
MAX_PASSAGES_PER_CALL = 64       # set by the data build
CONTEXT_CALLS = ("prev1", "prev2")  # the head reads the two previous calls of the firm
HORIZONS = [168, 96, 72, 48, 24, 12, 6, 3, 2, 1]   # hours before the call starts (prices exist only where columns are non-empty)
MAIN_HORIZON = 1
SEEDS = [0, 1, 2]
LR_GRID = [1e-3, 3e-4]           # chosen on validation loss with seed 0, then used for all seeds
EPOCHS, PATIENCE = 8, 2
BATCH_CALLS = 32                 # calls per batch (all contracts of those calls go in the batch)
HIDDEN, PROJ = 256, 256
DROPOUT, WEIGHT_DECAY = 0.1, 0.01
COUNT_CAP = 50
FEE = 0.07                       # Kalshi taker fee: 0.07 * P * (1 - P) per contract
MARGINS = [0.02, 0.05, 0.10]
N_BOOT = int(os.environ.get("NM_N_BOOT", 1000))
FEATS = ["said_last", "log_count_last", "share_last4", "share_last8", "any_last8", "analyst_said_last",
         "season_30d", "count_threshold", "history_len"]
