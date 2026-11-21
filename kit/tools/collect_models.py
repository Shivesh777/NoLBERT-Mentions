"""Put the released NoLBERT-Calls-2023 encoder where the kit looks for it: models/nolbert_calls_2023.

    git clone https://github.com/Shivesh777/NoLBERT-Calls ../NoLBERT-Calls
    python kit/tools/collect_models.py ../NoLBERT-Calls

Joins the weight parts (GitHub keeps files under 100 MB), checks them against the release's SHA256SUMS and links the
folder into models/ (or copies it where links are not possible). Setting NM_MODELS=../NoLBERT-Calls/model works too.
Then check that the encoder tokenises and embeds exactly as ours did:

    python kit/tests/check_encoder.py nolbert_calls_2023
"""
import hashlib
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS  # noqa: E402

NAME = "nolbert_calls_2023"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


repo = Path(sys.argv[1] if len(sys.argv) > 1 else "../NoLBERT-Calls")
src = repo / "model" / NAME
if not (src / "SHA256SUMS").exists():
    sys.exit(f"{src / 'SHA256SUMS'} not found: pass the folder of your NoLBERT-Calls clone")
sums = dict(line.split()[::-1] for line in (src / "SHA256SUMS").read_text().splitlines() if line.strip())
full = src / "model.safetensors"
if not full.exists() or sha256(full) != sums["model.safetensors"]:
    parts = sorted(src.glob("model.safetensors.part-*"))
    if not parts:
        sys.exit(f"no weight parts in {src}: clone the repository again")
    for p in parts:
        if sha256(p) != sums.get(p.name):
            sys.exit(f"{p.name}: checksum mismatch, download it again")
    with open(full, "wb") as out:
        for p in parts:
            out.write(p.read_bytes())
    if sha256(full) != sums["model.safetensors"]:
        full.unlink()
        sys.exit("joined weights: checksum mismatch")
print(f"{full}: {full.stat().st_size / 1e6:.0f} MB, checksum ok")
for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
    if not (src / f).exists():
        sys.exit(f"{src / f} is missing")

dst = Path(MODELS) / NAME
dst.parent.mkdir(parents=True, exist_ok=True)
if dst.exists() or dst.is_symlink():
    print(f"{dst} already exists; left as it is")
else:
    try:
        os.symlink(src.resolve(), dst, target_is_directory=True)
        print(f"linked {dst} -> {src.resolve()}")
    except OSError:
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("model.safetensors.part-*"))
        print(f"copied {src} to {dst}")
