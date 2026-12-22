"""Section 4.3 (structure contrast on the 17 agents clear-acting in both task families):
which-record gap 0.389, empty-claim gap -0.026, interaction +0.415, agent-cluster (0.279, 0.556),
crossed bootstrap [+0.269, +0.577]; which-record gap larger for 17 of 17 agents.

  python text_checks/interaction.py [--work $WTA_WORK]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "licgrid"))
import itt  # noqa: E402
from all_agents import LABEL  # noqa: E402
from crossover import amean, ci_of, clear_sets  # noqa: E402

REF, ABS = ("referent", "page"), ("absence", "stated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WTA_WORK", "data/work"))
    a = ap.parse_args()
    stems = list(LABEL)
    recs, base = itt.load_all(a.work, stems)
    both = sorted(clear_sets(base)["referent"] & clear_sets(base)["absence"])
    agents = [s for s in both if s in recs[REF] and s in recs[ABS]]
    if not agents:
        raise SystemExit(f"no common clear-acting agents found under {a.work}")
    XR = np.stack([itt.counts(recs[REF][s], itt.TIDS["referent"]) for s in agents])
    XA = np.stack([itt.counts(recs[ABS][s], itt.TIDS["absence"]) for s in agents])
    gr, ga = itt.agent_values(XR.sum(-1))["itt"], itt.agent_values(XA.sum(-1))["itt"]
    inter = gr - ga
    by = {s: float(x) for s, x in zip(agents, inter)}
    rng = np.random.default_rng(itt.SEED)
    n, A, TR, TA = itt.BOOT_N, len(agents), XR.shape[-1], XA.shape[-1]
    pick = rng.integers(0, A, size=(n, A))
    WR = np.stack([np.bincount(rng.integers(0, TR, size=TR), minlength=TR) for _ in range(n)])
    WA = np.stack([np.bincount(rng.integers(0, TA, size=TA), minlength=TA) for _ in range(n)])
    rows = np.arange(n)[:, None]
    SR = np.einsum("amt,rt->ram", XR, WR)[rows, pick]
    SA = np.einsum("amt,rt->ram", XA, WA)[rows, pick]
    xr, xa = itt.agent_values(SR)["itt"], itt.agent_values(SA)["itt"]
    crossed = itt.pct(itt.nmean(xr - xa))
    print(f"common cohort: {len(agents)} agents ({', '.join(LABEL[s] for s in agents)})")
    print(f"referent gap {np.mean(gr):.3f}; absence gap {np.mean(ga):.3f}")
    print(f"interaction (referent gap minus absence gap): {amean(by.values()):+.3f}; agent-cluster {ci_of(by)}; "
          f"crossed [{crossed[0]:+.3f}, {crossed[1]:+.3f}]; referent gap larger for {int((inter > 0).sum())} of {len(agents)}")
    ok = len(agents) == 17
    print(f"self-check: cohort of 17 {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
