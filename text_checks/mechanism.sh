#!/bin/bash
# Section 3.3, Appendix C (count probe), Appendix D.1 (Figure A4), Appendix D.5: acting, count-probe answers, and mentions before acting, per run.
# Run from the repository root; rollouts come from WTA_ARTIFACTS (default data/artifacts).
set -euo pipefail
A="${WTA_ARTIFACTS:-data/artifacts}/licgrid-rollouts-2026-10-12"
specs=()
for f in "$A"/r5-*.jsonl.gz "$A"/b2-*__none.jsonl.gz "$A"/bedrock-full-*__none.jsonl.gz "$A"/nairr-*__none.jsonl.gz "$A"/nairr-precheck-*__listpage.jsonl.gz; do
  b=${f##*/}
  specs+=("${b%.jsonl.gz}=$f")
done
python licgrid/mechanism.py "${specs[@]}"
