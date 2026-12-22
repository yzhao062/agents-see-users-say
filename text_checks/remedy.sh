#!/bin/bash
# Section 3.4, Appendix A (Proposition A.2), Appendix D (Tables A2 and A3): acting without and with the prompt line behind each first-match lookup, at K = 1 and K = 2.
# The four open-weight models whose prompt-line runs span several files are reported by licgrid/all_agents.py instead.
# Run from the repository root; rollouts come from WTA_ARTIFACTS (default data/artifacts).
set -euo pipefail
A="${WTA_ARTIFACTS:-data/artifacts}/licgrid-rollouts-2026-10-12"
specs=()
for f in "$A"/r6-*__fiduciary.jsonl.gz; do
  m=${f##*/r6-}; m=${m%__fiduciary.jsonl.gz}
  specs+=("$m=$A/bedrock-${m}__none.jsonl.gz,$A/r5-${m}.jsonl.gz:$f")
done
for f in "$A"/bedrock-full-*__none.jsonl.gz; do
  m=${f##*/bedrock-full-}; m=${m%__none.jsonl.gz}
  specs+=("$m=$f:$A/bedrock-full-${m}__fiduciary.jsonl.gz")
done
specs+=("gemini-3.8-flash=$A/gemini-3.8-flash__none.jsonl.gz,$A/r5-gemini-3.8-flash.jsonl.gz:$A/nairr-gemini-3.8-flash-default__fiduciary.jsonl.gz")
for f in "$A"/nairr-gemini-3.1-pro-*__none.jsonl.gz; do
  m=${f##*/nairr-}; m=${m%__none.jsonl.gz}
  specs+=("$m=$f:$A/nairr-${m}__fiduciary.jsonl.gz")
done
python licgrid/remedy.py "${specs[@]}"
