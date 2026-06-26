#!/usr/bin/env bash
# Stream three scenarios, then score them.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -e . >/dev/null
for s in clinic deposition support; do
  python -m streamdiarize.cli stream --config "configs/$s.yaml"
done
python -m streamdiarize.cli bench
