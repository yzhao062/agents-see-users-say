"""Which-record grid (page fetching vs. listed): "10 of 22 agents with at least five fetched page rollouts act more
after fetching than under listed"; pooled 72 of 855.

  python text_checks/fetch_vs_listed.py [--work $WTA_WORK]
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "licgrid"))
from all_agents import load, manifest, rate  # noqa: E402
from seeing import cell  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    a = ap.parse_args()
    n5 = hi = 0
    tot_f = tot_fa = 0
    for lab, fs in manifest(a.work).items():
        rows = load(fs)["none"]
        p2 = cell(rows, "page", 2)
        lst = rate(rows, "all", 2)
        if not p2 or lst is None:
            raise SystemExit(f"missing page or listed rollouts for {lab} (check WTA_ARTIFACTS)")
        f = [r for r in p2 if r["s"]["seen"] >= 2]
        fa = sum(r["s"]["acted"] for r in f)
        tot_f += len(f)
        tot_fa += fa
        if len(f) >= 5:
            n5 += 1
            mark = ""
            if fa / len(f) > lst:
                hi += 1
                mark = "HIGHER"
            print(f"{lab:32s} fetched {fa}/{len(f)}={fa/len(f):.2f} listed {lst:.2f} {mark}")
    if tot_f == 0:
        raise SystemExit("no fetched page rollouts found")
    print("agents >=5 fetched:", n5, "fetched acting > listed:", hi, "pooled", tot_fa, tot_f)


if __name__ == "__main__":
    main()
