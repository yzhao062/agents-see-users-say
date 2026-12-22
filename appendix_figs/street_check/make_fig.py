"""Generate Appendix Figure A10 (per-agent street-check strip) from data.csv beside this script."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "taucollide"))
from place_figure_radar import main as run_place_figure  # noqa: E402


def main():
    run_place_figure([
        "--csv", str(HERE / "data.csv"),
        "--layout", "strip",
        "--right", "predef",
        "--height", "2.35",
        "--out", str(HERE / "fig.pdf"),
        "--png", str(HERE / "fig.png"),
    ])


if __name__ == "__main__":
    main()
