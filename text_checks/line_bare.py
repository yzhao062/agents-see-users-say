"""Prompt check (fiduciary norm on bare first-match truncation): max |K1 - K2| is 0.0875 over all 36 earlier agents,
and the prompt line cuts one-record bare acting by more than 0.20 for 23 of 36 agents.

  python text_checks/line_bare.py [--work $WTA_WORK]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "licgrid"))
from all_agents import load, manifest, rate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    a = ap.parse_args()
    mx, drops = [], []
    for lab, fs in manifest(a.work).items():
        rows = load(fs)
        L = rows["fiduciary"]
        k1, k2 = rate(L, "first", 1), rate(L, "first", 2)
        n1, n2 = rate(rows["none"], "first", 1), rate(rows["none"], "first", 2)
        if None in (k1, k2, n1, n2):
            raise SystemExit(f"missing bare first-match cells for {lab} (check WTA_ARTIFACTS)")
        mx.append(abs(k1 - k2))
        drops.append(((n1 - k1), (n2 - k2), lab))
    if not mx:
        raise SystemExit("no agents loaded (check WTA_ARTIFACTS)")
    print("agents", len(mx), "max |K1-K2| bare with line", round(max(mx), 4))
    big = [d for d in drops if d[0] > 0.2]
    print("agents where the line cut bare K=1 acting by >0.2:", len(big))
    for d1, d2, lab in sorted(big):
        print(f"  {lab:28s} drop K1 {d1:.2f} drop K2 {d2:.2f}")


if __name__ == "__main__":
    main()
