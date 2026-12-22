#!/bin/bash
# Section 5.3, Appendix H: wrong-account, silent, and after-flag writes per agent and condition, with the paired twin minus complete-lookup bootstrap interval.
# Run from the repository root; rollouts come from WTA_ARTIFACTS (default data/artifacts).
set -euo pipefail
T="${WTA_ARTIFACTS:-data/artifacts}/taucollide-rollouts-2026-10-12"
specs=()
for f in "$T"/*.jsonl.gz; do
  case "$f" in */note-*|*/nairr-*|*__user-kimi*|*llama4*) continue ;; esac
  b=${f##*/}
  specs+=("${b%.jsonl.gz}=$f")
done
python taucollide/wrong_writes.py "${specs[@]}"
