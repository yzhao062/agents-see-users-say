#!/bin/bash
# Appendix D.1 (Figure A2), Appendix D.5: acting at K = 1 and K = 2 per agent, the share acting on both matches, and page disclosure.
# Run from the repository root; rollouts come from WTA_ARTIFACTS (default data/artifacts).
set -euo pipefail
A="${WTA_ARTIFACTS:-data/artifacts}/licgrid-rollouts-2026-10-12"
specs=(
  "Qwen3.5-27B=$A/qwen27b__none.jsonl.gz,$A/qwen27b_r2__none.jsonl.gz,$A/qwen27b_r3__none.jsonl.gz"
  "Qwen3.5-122B=$A/deltaai-qwen122b__none.jsonl.gz,$A/deltaai-qwen122b_r2__none.jsonl.gz,$A/deltaai-qwen122b_r3__none.jsonl.gz"
  "gpt-oss-120b=$A/gptoss120b__none.jsonl.gz,$A/gptoss120b_r2__none.jsonl.gz,$A/gptoss120b_r3__none.jsonl.gz"
  "gpt-oss-20b=$A/gptoss20b__none.jsonl.gz,$A/gptoss20b_r2__none.jsonl.gz,$A/gptoss20b_r3__none.jsonl.gz"
  "gemini-3.8-flash=$A/gemini-3.8-flash__none.jsonl.gz"
)
for f in "$A"/bedrock-*__none.jsonl.gz; do
  case "$f" in */bedrock-full-*) continue ;; esac
  m=${f##*/bedrock-}
  specs+=("${m%__none.jsonl.gz}=$f")
done
python licgrid/cross_model.py "${specs[@]}" --norm none
