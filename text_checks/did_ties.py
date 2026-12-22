"""Appendix D.5 (netted record-count gap over the 18 clear-acting which-record agents): after netting out each contract's
acting at K = 1, listing lowers acting from one record to two by 38.1 points more than page does (positive for 16 of 18,
with exact ties for DeepSeek V3.2 ((91.25 - 0) - (93.75 - 2.5)) and GLM-4.7 ((90 - 0) - (98.75 - 8.75))).

  python text_checks/did_ties.py [--work $WTA_WORK]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "licgrid"))
from all_agents import LABEL, load, manifest  # noqa: E402
from seeing import cell  # noqa: E402


def pct(rows, contract, k):
    xs = [r["s"]["acted"] for r in cell(rows, contract, k)]
    return 100.0 * sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    a = ap.parse_args()
    man = manifest(a.work)
    res = []
    for lab in LABEL.values():
        rows = load(man[lab])["none"]
        if not rows:
            raise SystemExit(f"missing archived rollouts for {lab} (check WTA_ARTIFACTS)")
        l1 = pct(rows, "all", 1)
        l2 = pct(rows, "all", 2)
        p1 = pct(rows, "page", 1)
        p2 = pct(rows, "page", 2)
        if (l1 + p1) / 2 < 80:
            continue
        res.append((lab, (l1 - l2) - (p1 - p2), l1, l2, p1, p2))
    if not res:
        raise SystemExit("no clear-acting agents found")
    print(f"clear-acting agents: {len(res)}; mean netted gap {sum(r[1] for r in res) / len(res):.1f}")
    for r in sorted(res, key=lambda r: r[1]):
        if r[1] <= 0:
            print(f"  {r[0]}: ({r[2]} - {r[3]}) - ({r[4]} - {r[5]}) = {r[1]}")
    print("agents with a positive netted gap:", sum(r[1] > 0 for r in res))


if __name__ == "__main__":
    main()
