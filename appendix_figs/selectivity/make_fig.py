"""Generate Figure 5 (per-agent selectivity dot histogram) from data.csv beside this script."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "licgrid"))
from selectivity_hist_2026_11_08 import draw  # noqa: E402


def main():
    draw(HERE / "data.csv", HERE / "fig.pdf", HERE / "fig.png")


if __name__ == "__main__":
    main()
