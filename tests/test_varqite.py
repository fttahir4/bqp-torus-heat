"""Tests for VarQITE: it must match the exact answer whenever the circuit is expressive enough."""

# this is numpy for the math
import numpy as np
# these are the pieces we need
from circuit import build_ansatz, count_parameters, run_circuit
from classical import eigen_evolution
from varqite import fit_initial_state, run_varqite, mclachlan_rate


def random_psd_matrix(n, seed):
    """Returns a random symmetric matrix with eigenvalues between 0 and 5."""
    # this is a random number generator
    rng = np.random.default_rng(seed)
    # this is a random orthogonal matrix
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    # these are eigenvalues from 0 to 5
    eigenvalues = np.linspace(0.0, 5.0, n)
    # this is the matrix Q diag Q^T
    matrix = q @ np.diag(eigenvalues) @ q.T
    # this is the answer
    return matrix


def test_fit_recovers_circuit_state():
    """Checks the fit finds a state the circuit can make, to near zero infidelity."""
    # this is a 3 qubit, 2 layer circuit
    gates = build_ansatz(3, 2)
    # these are some angles
    angles = np.random.default_rng(4).uniform(-2, 2, count_parameters(3, 2))
    # this is the target, made by the circuit itself, scaled by 2.5
    target = 2.5 * run_circuit(gates, angles, 3)
    # this fits it
    fitted, infidelity = fit_initial_state(gates, 3, target)
    # this is the check that it's found
    assert infidelity < 1e-10


def test_matches_exact_when_expressive():
    """Checks VarQITE matches e^(-sS) psi(0), length included, on 2 qubits where the circuit reaches every real state."""
    # this is a random 4 by 4 operator
    S = random_psd_matrix(4, seed=5)
    # this is a random starting psi with length 3
    psi0 = np.random.default_rng(6).normal(size=4)
    psi0 = 3.0 * psi0 / np.linalg.norm(psi0)
    # this runs VarQITE with RK4 and small steps
    results, info = run_varqite(S, psi0, n_layers=3, record_times=[0.1, 1.0], dt=0.005, method="rk4")
    # this is the check that loading psi(0) worked
    assert info["initial_infidelity"] < 1e-10
    # this is the loop over both times
    for s in (0.1, 1.0):
        # this is the exact answer
        exact = eigen_evolution(S, psi0, s)
        # this is the relative error
        error = np.linalg.norm(results[s] - exact) / np.linalg.norm(exact)
        # this is the check
        assert error < 1e-4


def test_euler_error_shrinks_with_step():
    """Checks Euler's error drops about in half when the step is halved (first order)."""
    # this is a random 4 by 4 operator
    S = random_psd_matrix(4, seed=7)
    # this is a random starting psi
    psi0 = np.random.default_rng(8).normal(size=4)
    # this is the exact answer at s = 1
    exact = eigen_evolution(S, psi0, 1.0)
    # this is the list of errors
    errors = []
    # this is the loop over two step sizes
    for dt in (0.02, 0.01):
        # this runs VarQITE with Euler
        results, info = run_varqite(S, psi0, n_layers=3, record_times=[1.0], dt=dt, method="euler")
        # this is the relative error
        errors.append(np.linalg.norm(results[1.0] - exact) / np.linalg.norm(exact))
    # this is the ratio of the two errors
    ratio = errors[0] / errors[1]
    # this is the check that it's close to 2
    assert 1.6 < ratio < 2.4


def test_residual_zero_when_expressive():
    """Checks the circuit can follow the target change exactly on 2 qubits."""
    # this is a random operator
    S = random_psd_matrix(4, seed=9)
    # this is the circuit
    gates = build_ansatz(2, 3)
    # these are random angles
    angles = np.random.default_rng(10).uniform(-2, 2, count_parameters(2, 3))
    # this is the McLachlan result
    rate, energy, residual = mclachlan_rate(S, gates, angles, 2)
    # this is the check
    assert residual < 1e-10
