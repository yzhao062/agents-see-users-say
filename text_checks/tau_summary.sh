#!/bin/bash
# Section 5.3, Appendix H: per-condition reward, wrong-account writes, and the share reading the second customer first, including the Kimi K2.5 user-simulator check.
# Run from the repository root; rollouts come from WTA_ARTIFACTS (default data/artifacts).
set -euo pipefail
T="${WTA_ARTIFACTS:-data/artifacts}/taucollide-rollouts-2026-10-12"
python taucollide/tau_summary.py "$T"/*.jsonl.gz
