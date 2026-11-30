"""Variational imaginary-time evolution (McLachlan principle) for psi(s) = e^(-sS) psi(0).

The circuit holds only the direction of psi (length 1). The length is tracked on the side:
d/ds ln||psi|| = -<S>, where <S> = v^T S v is the energy of the circuit state v.
"""

# this is numpy, for math and arrays
import numpy as np
# this is scipy's optimizer, used to load psi(0) into the circuit
from scipy.optimize import minimize
# these are the circuit tools
from circuit import build_ansatz, count_parameters, run_circuit, state_and_jacobian

# this is the cutoff for tiny singular values when solving A x = C (relative to the largest)
RCOND = 1e-8


def qubits_for(n_vertices):
    """Returns log2(N), and checks N is a power of 2 so no padding is needed."""
    # this is log2 of the number of vertices
    n_qubits = int(round(np.log2(n_vertices)))
    # this is a check that N really is a power of 2
    assert 2 ** n_qubits == n_vertices, "use a mesh where n_theta * n_phi is a power of 2"
    # this is the answer
    return n_qubits


def fit_initial_state(gates, n_qubits, target, n_starts=4, seed=0, max_iter=3000):
    """Returns (angles, infidelity) for the circuit state closest to target / ||target||.

    It maximizes the overlap (v . t)^2 with L-BFGS from a few random starting points.
    """
    # this is the target with length 1
    t = target / np.linalg.norm(target)
    # this is the number of angles
    n_params = len(build_ansatz_params(gates))
    # this is a random number generator with a fixed seed, so runs repeat exactly
    rng = np.random.default_rng(seed)

    def loss_and_grad(angles):
        """Returns 1 - (v . t)^2 and its gradient."""
        # these are the state and its derivatives
        v, J = state_and_jacobian(gates, angles, n_qubits)
        # this is the overlap with the target
        overlap = v @ t
        # this is the infidelity
        loss = 1.0 - overlap ** 2
        # this is its gradient: -2 (v . t) J^T t
        grad = -2.0 * overlap * (J.T @ t)
        # these are both
        return loss, grad

    # this is the best result so far
    best = None
    # this is the loop over random starting points
    for start in range(n_starts):
        # these are small random starting angles
        x0 = rng.normal(0.0, 0.5, n_params)
        # this runs the optimizer
        result = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B",
                          options={"maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-10})
        # this keeps the best one
        if best is None or result.fun < best.fun:
            best = result
    # these are the best angles
    angles = best.x.copy()
    # this is the circuit state for them
    v = run_circuit(gates, angles, n_qubits)
    # this flips the overall sign if needed: RY(a + 2 pi) = -RY(a)
    if v @ t < 0:
        angles[0] = angles[0] + 2.0 * np.pi
    # this is the final infidelity
    infidelity = 1.0 - (run_circuit(gates, angles, n_qubits) @ t) ** 2
    # these are the angles and how far off they are
    return angles, float(infidelity)


def build_ansatz_params(gates):
    """Returns the list of angle numbers used by the gates, in order."""
    # this is the list
    numbers = []
    # this is the loop over gates
    for gate in gates:
        # this keeps the angle number of each RY
        if gate[0] == "ry":
            numbers.append(gate[2])
    # this is the list
    return numbers


def mclachlan_rate(S, gates, angles, n_qubits):
    """Returns (d angles / ds, energy, residual share) from McLachlan's principle.

    The target change of the normalized state is -(S - E) v. The best angle change solves
    A x = C with A = J^T J and C = -J^T (S - E) v. The residual share is how much of the target
    change the circuit can't follow: 0 means it follows exactly, 1 means not at all.
    """
    # these are the state and its derivatives
    v, J = state_and_jacobian(gates, angles, n_qubits)
    # this is S times v
    sv = S @ v
    # this is the energy <S>
    energy = v @ sv
    # this is the target change of the normalized state
    target = -(sv - energy * v)
    # this is the matrix A
    A = J.T @ J
    # this is the vector C
    C = J.T @ target
    # this solves A x = C, dropping directions with tiny singular values
    rate = np.linalg.lstsq(A, C, rcond=RCOND)[0]
    # this is how the circuit state actually changes with that rate
    achieved = J @ rate
    # this is the part of the target change that is missed
    missed = np.linalg.norm(achieved - target) ** 2
    # this is the size of the target change
    wanted = np.linalg.norm(target) ** 2
    # this is the missed share (0 if nothing is wanted)
    if wanted > 0:
        residual = missed / wanted
    else:
        residual = 0.0
    # these are the three results
    return rate, energy, residual


def euler_step(S, gates, angles, log_norm, dt, n_qubits):
    """Returns the angles and log length after one Euler step of size dt."""
    # these are the rate, energy and residual now
    rate, energy, residual = mclachlan_rate(S, gates, angles, n_qubits)
    # these are the new angles
    new_angles = angles + dt * rate
    # this is the new log length
    new_log_norm = log_norm - dt * energy
    # these are the results
    return new_angles, new_log_norm, residual


def rk4_step(S, gates, angles, log_norm, dt, n_qubits):
    """Returns the angles and log length after one RK4 step of size dt."""
    # this is slope 1, at the start
    r1, e1, residual = mclachlan_rate(S, gates, angles, n_qubits)
    # this is slope 2, at the half step using slope 1
    r2, e2, _ = mclachlan_rate(S, gates, angles + 0.5 * dt * r1, n_qubits)
    # this is slope 3, at the half step using slope 2
    r3, e3, _ = mclachlan_rate(S, gates, angles + 0.5 * dt * r2, n_qubits)
    # this is slope 4, at the full step using slope 3
    r4, e4, _ = mclachlan_rate(S, gates, angles + dt * r3, n_qubits)
    # these are the new angles from the weighted average of the slopes
    new_angles = angles + dt * (r1 + 2.0 * r2 + 2.0 * r3 + r4) / 6.0
    # this is the new log length the same way
    new_log_norm = log_norm - dt * (e1 + 2.0 * e2 + 2.0 * e3 + e4) / 6.0
    # these are the results
    return new_angles, new_log_norm, residual


def run_varqite(S, psi0, n_layers, record_times, dt=0.01, method="euler", n_starts=4, seed=0, initial=None):
    """Runs VarQITE and returns psi at each time in record_times, plus run details.

    psi(s) is estimated as exp(log_norm) * v(angles(s)).
    initial can be (angles, infidelity) from an earlier fit, so two methods can share one start.
    """
    # this is the number of qubits
    n_qubits = qubits_for(len(psi0))
    # this is the circuit
    gates = build_ansatz(n_qubits, n_layers)
    # this is the case with no earlier fit
    if initial is None:
        # this loads psi(0) into the circuit
        angles, infidelity = fit_initial_state(gates, n_qubits, psi0, n_starts=n_starts, seed=seed)
    # this is the case with an earlier fit
    else:
        # these are the earlier angles (copied so we don't change them) and their infidelity
        angles = initial[0].copy()
        infidelity = initial[1]
    # this is the starting log length
    log_norm = np.log(np.linalg.norm(psi0))
    # this picks the step function
    if method == "euler":
        step = euler_step
    else:
        step = rk4_step
    # this is the time now
    s_now = 0.0
    # this is the step counter
    n_steps = 0
    # this is the worst residual seen
    worst_residual = 0.0
    # this is where results go
    results = {}
    # this is the loop over the times we want, in order
    for s_target in sorted(record_times):
        # this is how many steps it takes to get there
        steps_needed = int(round((s_target - s_now) / dt))
        # this is the loop over those steps
        for _ in range(steps_needed):
            # this takes one step
            angles, log_norm, residual = step(S, gates, angles, log_norm, dt, n_qubits)
            # this updates the worst residual
            worst_residual = max(worst_residual, residual)
            # this counts the step
            n_steps = n_steps + 1
        # this moves the clock
        s_now = s_now + steps_needed * dt
        # this is the estimate of psi at this time
        results[s_target] = np.exp(log_norm) * run_circuit(gates, angles, n_qubits)
    # these are the run details
    info = {
        "n_qubits": n_qubits,
        "n_params": count_parameters(n_qubits, n_layers),
        "initial_infidelity": infidelity,
        "worst_residual": worst_residual,
        "n_steps": n_steps,
    }
    # these are the answers
    return results, info
