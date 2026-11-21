#!/usr/bin/env bash
# The whole standard protocol for one encoder, in order (every encoder in the paper was run this way).
#
#   bash kit/run_encoder.sh nolbert_calls_2023
#
# Protocols come from kit/config.py (ENCODERS[...]["protocols"]). Each step can also be run on its own; all steps
# are safe to re-run (embed.py reuses its cache, the others overwrite their outputs).
set -euo pipefail
ENC="$1"
cd "$(dirname "$0")"
PROTOCOLS=$(python -c "from config import ENCODERS; print(' '.join(ENCODERS['$ENC']['protocols']))")
echo "== $ENC: protocols $PROTOCOLS"
python embed.py "$ENC"
for P in $PROTOCOLS; do
  if [ "$P" = "main" ]; then
    python train_head.py "$ENC" --variant text
    python train_head.py "$ENC" --variant full
    python stack_price.py "$ENC" main_full main_text
    python forecast_price.py "$ENC" main_full
    python trading.py "$ENC"
  else
    python train_head.py "$ENC" --variant full --protocol hindsight
  fi
done
python evaluate.py "$ENC"
python check_results.py "$ENC"
