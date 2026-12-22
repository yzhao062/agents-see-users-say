"""Which-record grid (record-count x contract interaction over the 18 clear-acting which-record agents):
(page K1 - page K2) - (listed K1 - listed K2) = -0.381, agent bootstrap [-0.501, -0.263]; K=2 gap 0.415; positive 0.

  python text_checks/k_by_contract.py [--work $WTA_WORK]
"""
import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "licgrid"))
from all_agents import LABEL, load, manifest, rate  # noqa: E402
from crossover import clear_sets, ref_data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    a = ap.parse_args()
    man = manifest(a.work)
    base_rows = {}
    for stem, lab in LABEL.items():
        rows = [r for r in load(man[lab])["none"] if not r.get("stated")]
        if not rows:
            raise SystemExit(f"missing archived rollouts for {lab} (check WTA_ARTIFACTS)")
        base_rows[stem] = rows
    data = {("referent", "unstated"): {s: ref_data(rows) for s, rows in base_rows.items()}, ("absence", "stated"): {}}
    clear = sorted(clear_sets(data)["referent"])
    if not clear:
        raise SystemExit("no clear-acting agents found")
    vals, gaps = [], []
    for stem in clear:
        rows = base_rows[stem]
        p1, p2, l1, l2 = rate(rows, "page", 1), rate(rows, "page", 2), rate(rows, "all", 1), rate(rows, "all", 2)
        if None in (p1, p2, l1, l2):
            raise SystemExit(f"missing page or listed cells for {LABEL[stem]}")
        vals.append((p1 - p2) - (l1 - l2))
        gaps.append(p2 - l2)
    m = sum(vals) / len(vals)
    rng = random.Random(20261016)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(2000))
    print(f"agents {len(vals)} interaction {m:.3f} agent-boot [{bs[49]:.3f}, {bs[1949]:.3f}]; "
          f"K=2 gap {sum(gaps)/len(gaps):.3f}; positive {sum(v > 0 for v in vals)}")


if __name__ == "__main__":
    main()
