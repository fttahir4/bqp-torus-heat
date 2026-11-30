"""The one script that regenerates every number, table and figure in the report.

Run from the repo folder:
    python src/make_all.py            (full run, about half an hour)
    python src/make_all.py --quick    (small settings, about a minute, to check it works)
    python src/make_all.py --plots    (only redraw figures and tables from results/)
"""

# this is for reading the command-line options
import argparse
# this is for file paths
from pathlib import Path

# this runs the experiments
from experiments import run_all
# this draws the figures and writes the tables
from figures import make_all_figures

# this is the repo folder (one level above src/)
REPO = Path(__file__).resolve().parent.parent


def main():
    """Reads the options and runs everything."""
    # this is the option reader
    parser = argparse.ArgumentParser(description="Regenerate every result, table and figure.")
    # this is the quick option
    parser.add_argument("--quick", action="store_true", help="small settings, writes to results_quick/")
    # this is the plots-only option
    parser.add_argument("--plots", action="store_true", help="only redraw figures and tables")
    # these are the options given
    args = parser.parse_args()
    # this picks the folders
    if args.quick:
        results_dir = REPO / "results_quick"
        figures_dir = REPO / "figures_quick"
    else:
        results_dir = REPO / "results"
        figures_dir = REPO / "figures"
    # this runs the experiments unless only plots were asked for
    if not args.plots:
        run_all(results_dir, quick=args.quick)
    # this draws the figures and writes the tables
    make_all_figures(results_dir, figures_dir)
    # this says where everything went
    print(f"done: tables in {results_dir}, figures in {figures_dir}")


# this runs main when the file is run as a script
if __name__ == "__main__":
    main()
