"""Runs every experiment and saves the numbers as CSV files in results/."""

# this is for writing CSV files
import csv
# this is for timing
import time
# this is for file paths
from pathlib import Path

# this is numpy, for math and arrays
import numpy as np

# these are our own pieces
from mesh import torus_vertices, torus_triangles
from laplacian import build_operator
from classical import (
    initial_temperature,
    to_psi,
    exact_evolution,
    heat_fraction,
    norm_retention,
    total_heat,
)
from circuit import build_ansatz, count_cnots
from varqite import run_varqite, fit_initial_state, qubits_for
from costs import pauli_term_count, expectations_per_step

# these are the two shapes from the brief
BETAS = (0.0, 0.2)
# these are the two times from the brief
TIMES = (0.1, 1.0)
# this is the accuracy goal: both quantities within 0.01 of the reference
TOLERANCE = 0.01
# these are the meshes for the classical baseline (n_theta, with n_phi = 2 n_theta)
CLASSICAL_N_THETA = (8, 16, 32, 64, 128, 256)
# these are the power-of-2 meshes for VarQITE (n_theta, n_phi), 4 to 10 qubits
VARQITE_GRIDS = ((4, 4), (4, 8), (8, 8), (8, 16), (16, 16), (16, 32), (32, 32))
# these are the ansatz depths L
DEPTHS = (1, 2, 4, 8, 16)
# this is the given method: Euler with step 0.01
MAIN_METHOD = ("euler", 0.01)
# this is the alternative: RK4 with a 5 times smaller step
ALT_METHOD = ("rk4", 0.002)
# these are smaller settings for a quick check run
QUICK_CLASSICAL_N_THETA = (8, 16, 32)
QUICK_VARQITE_GRIDS = ((4, 4), (4, 8), (8, 8))
QUICK_DEPTHS = (1, 4)


def make_problem(n_theta, n_phi, beta):
    """Returns (points, m, S, psi0) for one mesh."""
    # these are the vertices and triangles
    points = torus_vertices(n_theta, n_phi, beta)
    triangles = torus_triangles(n_theta, n_phi)
    # these are the operators
    W, m, S = build_operator(points, triangles)
    # this is the starting state
    psi0 = to_psi(initial_temperature(points), m)
    # these are the pieces
    return points, m, S, psi0


def save_csv(rows, path):
    """Saves a list of dictionaries as a CSV file."""
    # this makes sure the folder exists
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # this opens the file for writing
    with open(path, "w", newline="") as f:
        # this is the CSV writer, with columns from the first row
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        # this writes the header line
        writer.writeheader()
        # this writes every row
        writer.writerows(rows)


def classical_baseline(n_thetas, out_dir):
    """Times the classical reference on growing meshes and records the two quantities."""
    # this is the list of result rows
    rows = []
    # this is the loop over shapes
    for beta in BETAS:
        # this is the loop over meshes
        for n_theta in n_thetas:
            # this is the ring count
            n_phi = 2 * n_theta
            # this starts the build timer
            start = time.perf_counter()
            # these are the pieces
            points, m, S, psi0 = make_problem(n_theta, n_phi, beta)
            # this is how long building took
            build_seconds = time.perf_counter() - start
            # this is the loop over times
            for s in TIMES:
                # this starts the solve timer
                start = time.perf_counter()
                # this is the exact answer
                psi = exact_evolution(S, psi0, s)
                # this is how long solving took
                solve_seconds = time.perf_counter() - start
                # this is one result row
                rows.append({
                    "beta": beta,
                    "n_theta": n_theta,
                    "n_phi": n_phi,
                    "N": len(psi0),
                    "s": s,
                    "heat_fraction": heat_fraction(psi, m, points),
                    "norm_retention": norm_retention(psi, psi0),
                    "heat_drift": total_heat(psi, m) / total_heat(psi0, m) - 1.0,
                    "build_seconds": build_seconds,
                    "solve_seconds": solve_seconds,
                })
                # this prints progress
                print(f"classical beta={beta} N={len(psi0)} s={s} solve={solve_seconds:.3f}s", flush=True)
    # this saves the table
    save_csv(rows, Path(out_dir) / "classical_baseline.csv")
    # these are the rows
    return rows


def score(psi_var, psi_ref, psi0, m, points):
    """Returns the error numbers for one VarQITE result against the reference."""
    # these are the heat fractions
    hf_var = heat_fraction(psi_var, m, points)
    hf_ref = heat_fraction(psi_ref, m, points)
    # these are the norm retentions
    nr_var = norm_retention(psi_var, psi0)
    nr_ref = norm_retention(psi_ref, psi0)
    # this is the dictionary of results
    result = {
        "hf_ref": hf_ref,
        "hf_var": hf_var,
        "hf_err": abs(hf_var - hf_ref),
        "nr_ref": nr_ref,
        "nr_var": nr_var,
        "nr_err": abs(nr_var - nr_ref),
        "state_err": np.linalg.norm(psi_var - psi_ref) / np.linalg.norm(psi_ref),
        "heat_drift": total_heat(psi_var, m) / total_heat(psi0, m) - 1.0,
    }
    # this is the answer
    return result


def varqite_sweep(grids, depths, out_dir):
    """Runs VarQITE over meshes, depths and both shapes, with the main method and the alternative."""
    # this is the list of result rows
    rows = []
    # this is the loop over shapes
    for beta in BETAS:
        # this is the loop over meshes
        for n_theta, n_phi in grids:
            # these are the pieces
            points, m, S, psi0 = make_problem(n_theta, n_phi, beta)
            # this is the number of qubits
            n_qubits = qubits_for(len(psi0))
            # this starts the classical timer
            start = time.perf_counter()
            # these are the exact answers at both times
            reference = {}
            # this is the loop over times
            for s in TIMES:
                # this is the exact answer at time s
                reference[s] = exact_evolution(S, psi0, s)
            # this is how long the classical answers took
            classical_seconds = time.perf_counter() - start
            # this is the loop over depths
            for depth in depths:
                # this is the circuit
                gates = build_ansatz(n_qubits, depth)
                # this is fewer random starts for big meshes, to save time
                if len(psi0) <= 256:
                    n_starts = 4
                else:
                    n_starts = 2
                # this starts the fit timer
                start = time.perf_counter()
                # this loads psi(0) into the circuit once, shared by both methods
                initial = fit_initial_state(gates, n_qubits, psi0, n_starts=n_starts, seed=0, max_iter=2000)
                # this is how long the fit took
                fit_seconds = time.perf_counter() - start
                # this is the loop over the main method and the alternative
                for label, (method, dt) in (("main", MAIN_METHOD), ("alternative", ALT_METHOD)):
                    # this starts the run timer
                    start = time.perf_counter()
                    # this runs VarQITE
                    results, info = run_varqite(S, psi0, depth, TIMES, dt=dt, method=method, initial=initial)
                    # this is how long the run took
                    run_seconds = time.perf_counter() - start
                    # this is the loop over times
                    for s in TIMES:
                        # these are the shared run details
                        row = {
                            "beta": beta,
                            "n_theta": n_theta,
                            "n_phi": n_phi,
                            "N": len(psi0),
                            "qubits": n_qubits,
                            "depth": depth,
                            "params": info["n_params"],
                            "cnots": count_cnots(n_qubits, depth),
                            "variant": label,
                            "method": method,
                            "dt": dt,
                            "s": s,
                        }
                        # these are the error numbers
                        row.update(score(results[s], reference[s], psi0, m, points))
                        # this is whether the heat fraction is within the goal
                        hf_ok = row["hf_err"] < TOLERANCE
                        # this is whether the norm retention is within the goal
                        nr_ok = row["nr_err"] < TOLERANCE
                        # these are the remaining details
                        row.update({
                            "accurate": int(hf_ok and nr_ok),
                            "initial_infidelity": info["initial_infidelity"],
                            "worst_residual": info["worst_residual"],
                            "steps": info["n_steps"],
                            "fit_seconds": fit_seconds,
                            "run_seconds": run_seconds,
                            "classical_seconds": classical_seconds,
                        })
                        # this adds the row
                        rows.append(row)
                    # this prints progress
                    print(f"varqite beta={beta} N={len(psi0)} L={depth} {label}: "
                          f"hf_err(s=1)={row['hf_err']:.3f} nr_err(s=1)={row['nr_err']:.3f} "
                          f"fit={fit_seconds:.1f}s run={run_seconds:.1f}s", flush=True)
                # this saves after every depth, so a long run keeps its progress
                save_csv(rows, Path(out_dir) / "varqite_sweep.csv")
    # these are the rows
    return rows


def cost_table(grids, depths, out_dir):
    """Counts Pauli terms of S and estimates hardware measurements per step and per run."""
    # this is the list of result rows
    rows = []
    # this is the loop over shapes
    for beta in BETAS:
        # this is the loop over meshes
        for n_theta, n_phi in grids:
            # these are the pieces
            points, m, S, psi0 = make_problem(n_theta, n_phi, beta)
            # this is the number of Pauli strings S needs
            n_pauli = pauli_term_count(S.toarray())
            # this is the loop over depths
            for depth in depths:
                # this is the number of qubits
                n_qubits = qubits_for(len(psi0))
                # this is the number of angles
                n_params = n_qubits * (depth + 1)
                # this is the measurement count for one step
                per_step = expectations_per_step(n_params, n_pauli)
                # this is the number of Euler steps to reach s = 1 with step 0.01
                n_steps = int(round(1.0 / MAIN_METHOD[1]))
                # this is the result row
                rows.append({
                    "beta": beta,
                    "N": len(psi0),
                    "qubits": n_qubits,
                    "nonzeros_in_S": S.nnz,
                    "pauli_terms": n_pauli,
                    "depth": depth,
                    "params": n_params,
                    "expectations_per_step": per_step,
                    "expectations_per_run": per_step * n_steps,
                })
    # this saves the table
    save_csv(rows, Path(out_dir) / "costs.csv")
    # these are the rows
    return rows


def run_all(out_dir, quick=False):
    """Runs every experiment. quick=True uses small settings, for checking that everything works."""
    # this picks the settings
    if quick:
        n_thetas = QUICK_CLASSICAL_N_THETA
        grids = QUICK_VARQITE_GRIDS
        depths = QUICK_DEPTHS
    else:
        n_thetas = CLASSICAL_N_THETA
        grids = VARQITE_GRIDS
        depths = DEPTHS
    # this is the classical baseline, first
    classical_baseline(n_thetas, out_dir)
    # these are the cost counts
    cost_table(grids, depths, out_dir)
    # this is the VarQITE sweep
    varqite_sweep(grids, depths, out_dir)
