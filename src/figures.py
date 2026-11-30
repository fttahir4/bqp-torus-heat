"""Makes every figure and table from the CSV files in results/."""

# this is for reading CSV files
import csv
# this is for file paths
from pathlib import Path

# this is numpy, for math and arrays
import numpy as np
# this is matplotlib, set to save files without opening windows
import matplotlib
matplotlib.use("Agg")
# this is the plotting interface
import matplotlib.pyplot as plt
# this is the log color scale for the heatmaps
from matplotlib.colors import LogNorm

# this is the full page width in inches, the size the figures are drawn at
PAGE_WIDTH = 7.2
# these are the colors: one per time, reused everywhere
TIME_COLORS = {0.1: "#1b6ca8", 1.0: "#d1495b"}
# these are the colors: one per method, reused everywhere
METHOD_COLORS = {"main": "#7a7a7a", "alternative": "#2a9d8f"}
# these are the line styles: one per shape
BETA_STYLES = {0.0: "-", 0.2: "--"}
# this is the accuracy goal used in the experiments
TOLERANCE = 0.01


def apply_style():
    """Sets font sizes and a clean look for every figure."""
    # these are the style settings: base 9 pt, legends 8 pt, ticks 7 pt
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def read_csv(path):
    """Returns a CSV file as a list of dictionaries, with numbers turned into floats."""
    # this is the list of rows
    rows = []
    # this opens the file
    with open(path) as f:
        # this is the loop over rows
        for raw in csv.DictReader(f):
            # this is the converted row
            row = {}
            # this is the loop over columns
            for key, value in raw.items():
                # this tries to turn the value into a number
                try:
                    row[key] = float(value)
                # this keeps it as text if it isn't a number
                except ValueError:
                    row[key] = value
            # this adds the row
            rows.append(row)
    # these are the rows
    return rows


def pick(rows, **conditions):
    """Returns the rows where every given column equals the given value."""
    # this is the list of matching rows
    chosen = []
    # this is the loop over rows
    for row in rows:
        # this assumes the row matches until a column says otherwise
        match = True
        # this is the loop over conditions
        for key, value in conditions.items():
            # this checks one condition
            if row[key] != value:
                match = False
        # this keeps the row if it matched
        if match:
            chosen.append(row)
    # these are the matching rows
    return chosen


def column(rows, key):
    """Returns one column of a list of rows as a list."""
    # this is the list of values
    values = []
    # this is the loop over rows
    for row in rows:
        # this adds one value
        values.append(row[key])
    # these are the values
    return values


def panel_letter(ax, letter):
    """Writes a bold panel letter above the top-left corner of a panel."""
    # this writes the letter in axes coordinates
    ax.text(-0.22, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def worst_error(rows, beta, N, depth, variant):
    """Returns the larger of the two errors over both times for one setting."""
    # these are the matching rows (one per time)
    chosen = pick(rows, beta=beta, N=N, depth=depth, variant=variant)
    # this is the worst error so far
    worst = 0.0
    # this is the loop over the rows
    for row in chosen:
        # this keeps the larger error
        worst = max(worst, row["hf_err"], row["nr_err"])
    # this is the answer
    return worst


def figure_classical(results_dir, figures_dir):
    """Figure 1: the classical reference converges and stays cheap."""
    # these are the baseline rows
    rows = read_csv(Path(results_dir) / "classical_baseline.csv")
    # this is a figure with 3 panels in a row
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 2.5))
    # these are the columns for the first two panels
    columns = (("heat_fraction", "Heat within distance 1"), ("norm_retention", "Norm retention"))
    # this is the loop over the first two panels
    for ax, (col_name, label) in zip(axes[:2], columns):
        # this is the loop over shapes
        for beta in (0.0, 0.2):
            # this is the loop over times
            for s in (0.1, 1.0):
                # these are the rows for this line
                chosen = pick(rows, beta=beta, s=s)
                # these are the x and y values
                xs = column(chosen, "N")
                ys = column(chosen, col_name)
                # this draws the line
                ax.plot(xs, ys, BETA_STYLES[beta], marker="o", ms=3, color=TIME_COLORS[s],
                        label=f"s = {s}, β = {beta}")
        # this sets the log x axis
        ax.set_xscale("log")
        # these are the labels
        ax.set_xlabel("Mesh vertices N")
        ax.set_ylabel(label)
    # these are the titles
    axes[0].set_title("Heat fraction settles by N ≈ 8k")
    axes[1].set_title("Norm retention settles by N ≈ 2k")
    # this is the legend, in the first panel
    axes[0].legend(loc="center right", fontsize=7)
    # this is the third panel: solve time
    ax = axes[2]
    # this is the loop over times
    for s in (0.1, 1.0):
        # these are the rows for β = 0.2 (β = 0 is almost the same)
        chosen = pick(rows, beta=0.2, s=s)
        # this draws the line
        ax.plot(column(chosen, "N"), column(chosen, "solve_seconds"), "-o", ms=3,
                color=TIME_COLORS[s], label=f"s = {s}")
    # these are the log scales
    ax.set_xscale("log")
    ax.set_yscale("log")
    # these are the labels
    ax.set_xlabel("Mesh vertices N")
    ax.set_ylabel("Solve time (s)")
    ax.set_title("Solve time stays < 1 min")
    ax.legend(loc="upper left")
    # these are the panel letters
    for ax, letter in zip(axes, "abc"):
        panel_letter(ax, letter)
    # this spaces the panels
    fig.tight_layout()
    # this saves the figure
    fig.savefig(Path(figures_dir) / "fig1_classical_baseline.png")
    # this closes it
    plt.close(fig)


def figure_accuracy_map(results_dir, figures_dir):
    """Figure 2: worst error for every mesh and depth, both shapes, given method."""
    # these are the sweep rows
    rows = read_csv(Path(results_dir) / "varqite_sweep.csv")
    # these are the meshes and depths that were run
    sizes = sorted(set(column(rows, "N")))
    depths = sorted(set(column(rows, "depth")))
    # this is a figure with 2 heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.0), sharey=True)
    # this is the shared color scale, from 0.001 to 1
    norm = LogNorm(vmin=1e-3, vmax=1.0)
    # this is the loop over shapes
    for ax, beta in zip(axes, (0.0, 0.2)):
        # this is the grid of worst errors
        grid = np.zeros((len(sizes), len(depths)))
        # this is the loop over meshes
        for i, N in enumerate(sizes):
            # this is the loop over depths
            for j, depth in enumerate(depths):
                # this is the worst error for this cell
                grid[i, j] = worst_error(rows, beta, N, depth, "main")
        # this draws the heatmap, clipped to the color scale
        image = ax.imshow(np.clip(grid, 1e-3, 1.0), norm=norm, cmap="magma_r", aspect="auto", origin="lower")
        # this is the loop that writes each value in its cell
        for i in range(len(sizes)):
            for j in range(len(depths)):
                # this is the value, with 2 significant figures
                text = f"{grid[i, j]:.2g}"
                # this picks white text on dark cells and black on light ones
                if grid[i, j] > 0.1:
                    color = "white"
                else:
                    color = "black"
                # this bolds the cells that meet the goal
                if grid[i, j] < TOLERANCE:
                    weight = "bold"
                else:
                    weight = "normal"
                # this writes the value
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color, fontweight=weight)
        # these are the tick labels
        ax.set_xticks(range(len(depths)))
        # these are the depth labels
        depth_labels = []
        # this is the loop over depths
        for d in depths:
            # this adds one label
            depth_labels.append(str(int(d)))
        # this sets them
        ax.set_xticklabels(depth_labels)
        ax.set_yticks(range(len(sizes)))
        # these are the mesh labels
        size_labels = []
        # this is the loop over meshes
        for N in sizes:
            # this adds one label, with the qubit count
            size_labels.append(f"{int(N)} ({int(np.log2(N))}q)")
        # this sets them
        ax.set_yticklabels(size_labels)
        # these are the labels
        ax.set_xlabel("Ansatz depth L")
        ax.set_title(f"β = {beta}")
    # this is the shared y label
    axes[0].set_ylabel("Mesh vertices N (qubits)")
    # this is the color bar
    bar = fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    bar.set_label("Worst error, both quantities, s = 0.1 and 1\n(goal < 0.01, bold)", fontsize=8)
    # these are the panel letters
    for ax, letter in zip(axes, "ab"):
        panel_letter(ax, letter)
    # this saves the figure
    fig.savefig(Path(figures_dir) / "fig2_accuracy_map.png")
    # this closes it
    plt.close(fig)


def figure_why(results_dir, figures_dir):
    """Figure 3: the circuit can't follow the heat flow until it has about as many angles as N."""
    # these are the main-method rows at s = 1 (one per run)
    rows = pick(read_csv(Path(results_dir) / "varqite_sweep.csv"), variant="main", s=1.0)
    # this is a figure with 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.5))
    # these are the markers for the two shapes
    markers = {0.0: "o", 0.2: "^"}
    # this is the loop over shapes
    for beta in (0.0, 0.2):
        # these are this shape's rows
        chosen = pick(rows, beta=beta)
        # this is the ratio of angles to vertices
        ratio = np.array(column(chosen, "params")) / np.array(column(chosen, "N"))
        # this is the residual share
        residual = column(chosen, "worst_residual")
        # this is the initial infidelity, floored so it shows on a log axis
        infidelity = np.maximum(column(chosen, "initial_infidelity"), 1e-12)
        # this is open markers for the bumpy shape and filled ones for the smooth one
        if beta == 0.2:
            fill = "none"
        else:
            fill = "#444444"
        # this draws panel a
        axes[0].scatter(ratio, residual, marker=markers[beta], s=14, edgecolors="#444444",
                        facecolors=fill, label=f"β = {beta}")
        # this draws panel b
        axes[1].scatter(ratio, infidelity, marker=markers[beta], s=14, edgecolors="#444444",
                        facecolors=fill, label=f"β = {beta}")
    # these set up panel a
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Angles per mesh vertex (p / N)")
    axes[0].set_ylabel("Worst share of heat flow missed")
    axes[0].set_title("Circuit misses the heat flow when p ≪ N")
    axes[0].legend(loc="upper right")
    # these set up panel b
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Angles per mesh vertex (p / N)")
    axes[1].set_ylabel("Starting infidelity")
    axes[1].set_title("Loading ψ(0) fails when p / N < 0.1")
    # these are the panel letters
    for ax, letter in zip(axes, "ab"):
        panel_letter(ax, letter)
    # this spaces the panels
    fig.tight_layout()
    # this saves the figure
    fig.savefig(Path(figures_dir) / "fig3_why_it_fails.png")
    # this closes it
    plt.close(fig)


def figure_costs(results_dir, figures_dir):
    """Figure 4: how cost grows with mesh size."""
    # these are the cost rows
    costs = read_csv(Path(results_dir) / "costs.csv")
    # these are the sweep rows for the main method at s = 1
    sweep = pick(read_csv(Path(results_dir) / "varqite_sweep.csv"), variant="main", s=1.0)
    # this is a figure with 3 panels
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 2.4))
    # this is panel a: Pauli terms
    ax = axes[0]
    # this is the loop over shapes
    for beta in (0.0, 0.2):
        # these are the rows at depth 1 (Pauli terms don't depend on depth)
        chosen = pick(costs, beta=beta, depth=1.0)
        # this draws the line
        ax.plot(column(chosen, "N"), column(chosen, "pauli_terms"), BETA_STYLES[beta],
                marker="o", ms=3, color="#222222", label=f"Pauli terms, β = {beta}")
    # these are the nonzeros of S, for comparison
    chosen = pick(costs, beta=0.2, depth=1.0)
    ax.plot(column(chosen, "N"), column(chosen, "nonzeros_in_S"), ":", color="#999999",
            label="Nonzeros in sparse S")
    # these set up panel a
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Mesh vertices N")
    ax.set_ylabel("Count")
    ax.set_title("Bumps multiply Pauli terms")
    # this leaves room above the lines for the legend
    ax.set_ylim(top=1e7)
    ax.legend(loc="upper left", fontsize=7)
    # this is panel b: wall-clock time
    ax = axes[1]
    # this is the loop over depths shown
    for depth, style in ((4.0, "-"), (16.0, "--")):
        # these are the rows
        chosen = pick(sweep, beta=0.2, depth=depth)
        # this is the VarQITE simulation time (fit plus run)
        times = np.array(column(chosen, "fit_seconds")) + np.array(column(chosen, "run_seconds"))
        # this draws the line
        ax.plot(column(chosen, "N"), times, style, marker="o", ms=3, color=METHOD_COLORS["main"],
                label=f"VarQITE sim, L = {int(depth)}")
    # these are the classical times on the same meshes
    chosen = pick(sweep, beta=0.2, depth=4.0)
    ax.plot(column(chosen, "N"), column(chosen, "classical_seconds"), "-o", ms=3,
            color="#1b6ca8", label="Classical expm")
    # these set up panel b
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Mesh vertices N")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("Simulated VarQITE is far slower")
    # this leaves room above the lines for the legend
    ax.set_ylim(top=1e6)
    ax.legend(loc="upper left", fontsize=7)
    # this is panel c: estimated hardware measurements
    ax = axes[2]
    # this is the loop over depths shown
    for depth, style in ((4.0, "-"), (16.0, "--")):
        # these are the rows
        chosen = pick(costs, beta=0.2, depth=depth)
        # this draws the line
        ax.plot(column(chosen, "N"), column(chosen, "expectations_per_run"), style,
                marker="o", ms=3, color="#222222", label=f"L = {int(depth)}")
    # these set up panel c
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Mesh vertices N")
    ax.set_ylabel("Expectation values per run")
    ax.set_title("Hardware cost estimate, β = 0.2")
    # this leaves room above the lines for the legend
    ax.set_ylim(top=1e11)
    ax.legend(loc="upper left")
    # these are the panel letters
    for ax, letter in zip(axes, "abc"):
        panel_letter(ax, letter)
    # this spaces the panels
    fig.tight_layout()
    # this saves the figure
    fig.savefig(Path(figures_dir) / "fig4_cost_scaling.png")
    # this closes it
    plt.close(fig)


def figure_alternative(results_dir, figures_dir):
    """Figure 5: the alternative (RK4, 5x smaller step) against the given method (Euler)."""
    # these are the sweep rows
    rows = read_csv(Path(results_dir) / "varqite_sweep.csv")
    # this is a figure with 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.6))
    # this is panel a: every run, main error against alternative error
    ax = axes[0]
    # these are the main-method rows at s = 1 (one per run)
    mains = pick(rows, variant="main", s=1.0)
    # these are the points
    xs = []
    ys = []
    # this is the loop over runs
    for row in mains:
        # this is the worst main error
        xs.append(max(worst_error(rows, row["beta"], row["N"], row["depth"], "main"), 1e-4))
        # this is the worst alternative error
        ys.append(max(worst_error(rows, row["beta"], row["N"], row["depth"], "alternative"), 1e-4))
    # this draws the points
    ax.scatter(xs, ys, s=12, color=METHOD_COLORS["alternative"])
    # this is the line where both are equal
    ax.plot([1e-4, 10], [1e-4, 10], ":", color="#999999")
    # this is the goal line
    ax.axhline(TOLERANCE, color="#d1495b", lw=0.8)
    # these set up panel a
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Worst error, given method (Euler, Δs = 0.01)")
    ax.set_ylabel("Worst error, RK4, Δs = 0.002")
    ax.set_title("Smaller RK4 steps cut the error in most runs")
    ax.text(2e-4, 1.3e-2, "goal 0.01", fontsize=7, color="#d1495b")
    # this is panel b: one mesh, both methods, against depth
    ax = axes[1]
    # these are the meshes that were run
    sizes = sorted(set(column(rows, "N")))
    # this is the 256-vertex mesh, or the biggest one in a quick run
    if 256.0 in sizes:
        chosen_n = 256.0
    else:
        chosen_n = sizes[-1]
    # this is the loop over methods
    for variant, label in (("main", "Euler, Δs = 0.01"), ("alternative", "RK4, Δs = 0.002")):
        # this is the loop over shapes
        for beta in (0.0, 0.2):
            # these are the depths run on that mesh
            depths = sorted(set(column(pick(rows, N=chosen_n), "depth")))
            # these are the worst errors
            errors = []
            # this is the loop over depths
            for d in depths:
                # this adds the worst error, floored so it shows on a log axis
                errors.append(max(worst_error(rows, beta, chosen_n, d, variant), 1e-4))
            # this draws the line
            ax.plot(depths, errors, BETA_STYLES[beta], marker="o", ms=3, color=METHOD_COLORS[variant],
                    label=f"{label}, β = {beta}")
    # this is the goal line
    ax.axhline(TOLERANCE, color="#d1495b", lw=0.8)
    # these set up panel b
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Ansatz depth L")
    ax.set_ylabel("Worst error")
    ax.set_title(f"N = {int(chosen_n)} ({int(np.log2(chosen_n))} qubits)")
    # this leaves room above the lines for the legend
    ax.set_ylim(top=30)
    ax.legend(loc="upper left", fontsize=7)
    # these are the panel letters
    for ax, letter in zip(axes, "ab"):
        panel_letter(ax, letter)
    # this spaces the panels
    fig.tight_layout()
    # this saves the figure
    fig.savefig(Path(figures_dir) / "fig5_alternative.png")
    # this closes it
    plt.close(fig)


def write_tables(results_dir):
    """Writes the summary tables for the report as results/tables.md."""
    # these are the inputs
    classical = read_csv(Path(results_dir) / "classical_baseline.csv")
    sweep = read_csv(Path(results_dir) / "varqite_sweep.csv")
    costs = read_csv(Path(results_dir) / "costs.csv")
    # this is the list of output lines
    lines = []
    # this is table 1: classical baseline
    lines.append("## Table 1: classical baseline (expm_multiply)\n")
    lines.append("| β | N | s | heat fraction | norm retention | heat drift | solve time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    # this is the loop over rows
    for r in classical:
        # this adds one line
        lines.append(f"| {r['beta']} | {int(r['N'])} | {r['s']} | {r['heat_fraction']:.4f} | "
                     f"{r['norm_retention']:.4f} | {r['heat_drift']:.1e} | {r['solve_seconds']:.3f} |")
    # this is table 2: smallest accurate depth
    lines.append("\n## Table 2: smallest depth L that meets the goal (both errors < 0.01 at s = 0.1 and 1)\n")
    lines.append("| β | N | qubits | given method (Euler 0.01) | alternative (RK4 0.002) | best worst-error, given | best worst-error, alternative |")
    lines.append("|---|---|---|---|---|---|---|")
    # these are the meshes and depths that were run
    sizes = sorted(set(column(sweep, "N")))
    depths = sorted(set(column(sweep, "depth")))
    # this is the loop over shapes
    for beta in (0.0, 0.2):
        # this is the loop over meshes
        for N in sizes:
            # these are the cells for this row
            cells = []
            # these are the best errors for this row
            bests = []
            # this is the loop over the two methods
            for variant in ("main", "alternative"):
                # this is the answer if no depth works
                found = "none up to " + str(int(max(depths)))
                # this is the best error seen
                best = np.inf
                # this is the loop over depths, smallest first
                for depth in depths:
                    # this is the worst error at this depth
                    err = worst_error(sweep, beta, N, depth, variant)
                    # this keeps the best
                    best = min(best, err)
                    # this records the first depth that works
                    if err < TOLERANCE and found.startswith("none"):
                        found = str(int(depth))
                # these keep the results
                cells.append(found)
                bests.append(f"{best:.3f}")
            # this adds one line
            lines.append(f"| {beta} | {int(N)} | {int(np.log2(N))} | {cells[0]} | {cells[1]} | {bests[0]} | {bests[1]} |")
    # this is table 3: costs
    lines.append("\n## Table 3: parameter count and estimated hardware cost (β = 0.2)\n")
    lines.append("| N | qubits | Pauli terms in S | L | angles p | expectation values per step | per run (100 steps) |")
    lines.append("|---|---|---|---|---|---|---|")
    # this is the loop over rows
    for r in pick(costs, beta=0.2):
        # this adds one line
        lines.append(f"| {int(r['N'])} | {int(r['qubits'])} | {int(r['pauli_terms'])} | {int(r['depth'])} | "
                     f"{int(r['params'])} | {int(r['expectations_per_step']):,} | {int(r['expectations_per_run']):,} |")
    # this writes the file
    (Path(results_dir) / "tables.md").write_text("\n".join(lines) + "\n")


def make_all_figures(results_dir, figures_dir):
    """Makes every figure and table."""
    # this sets the style
    apply_style()
    # this makes sure the figure folder exists
    Path(figures_dir).mkdir(parents=True, exist_ok=True)
    # these are the five figures
    figure_classical(results_dir, figures_dir)
    figure_accuracy_map(results_dir, figures_dir)
    figure_why(results_dir, figures_dir)
    figure_costs(results_dir, figures_dir)
    figure_alternative(results_dir, figures_dir)
    # these are the tables
    write_tables(results_dir)
