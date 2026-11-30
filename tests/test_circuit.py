"""Tests for the statevector simulator and the ansatz."""

# this is numpy for the math
import numpy as np
# these are the functions we're testing
from circuit import (
    ry_matrix,
    apply_one_qubit,
    apply_cnot,
    build_ansatz,
    count_parameters,
    run_circuit,
    state_and_jacobian,
)


def basis_state(index, n_qubits):
    """Returns the basis state |index> as a (2^n, 1) column."""
    # this is all zeros
    state = np.zeros((2 ** n_qubits, 1))
    # this sets one amplitude to 1
    state[index, 0] = 1.0
    # this is the answer
    return state


def test_ry_by_hand():
    """Checks RY(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>."""
    # this is the angle
    theta = 0.7
    # this is RY applied to |0> on one qubit
    out = apply_one_qubit(basis_state(0, 1), ry_matrix(theta), 0, 1)
    # this is the check
    assert np.allclose(out[:, 0], [np.cos(0.35), np.sin(0.35)])


def test_ry_pi_flips():
    """Checks RY(pi) turns |0> into |1>."""
    # this is RY(pi) on |0>
    out = apply_one_qubit(basis_state(0, 1), ry_matrix(np.pi), 0, 1)
    # this is the check
    assert np.allclose(out[:, 0], [0.0, 1.0])


def test_ry_acts_on_right_qubit():
    """Checks RY(pi) on qubit 1 of |00> gives |01>, which is index 1."""
    # this is RY(pi) on qubit 1 of two qubits
    out = apply_one_qubit(basis_state(0, 2), ry_matrix(np.pi), 1, 2)
    # this is the check
    assert np.allclose(out[:, 0], [0.0, 1.0, 0.0, 0.0])


def test_cnot_by_hand():
    """Checks CNOT(0 -> 1) maps |10> to |11> and leaves |01> alone."""
    # this is |10>, which is index 2
    out = apply_cnot(basis_state(2, 2), 0, 1, 2)
    # this is the check that it became |11>, index 3
    assert np.allclose(out[:, 0], [0.0, 0.0, 0.0, 1.0])
    # this is |01>, index 1, where the control is 0
    out = apply_cnot(basis_state(1, 2), 0, 1, 2)
    # this is the check that nothing changed
    assert np.allclose(out[:, 0], [0.0, 1.0, 0.0, 0.0])


def test_parameter_count():
    """Checks the ansatz has n_qubits * (n_layers + 1) angles."""
    # this is a 5 qubit, 3 layer ansatz
    gates = build_ansatz(5, 3)
    # this counts the RY gates
    n_ry = 0
    # this is the loop over gates
    for gate in gates:
        # this counts one RY
        if gate[0] == "ry":
            n_ry = n_ry + 1
    # this is the check
    assert n_ry == count_parameters(5, 3) == 20


def test_output_has_length_one():
    """Checks the output state always has norm 1."""
    # this is a random number generator with a fixed seed
    rng = np.random.default_rng(1)
    # this is the ansatz
    gates = build_ansatz(4, 3)
    # these are random angles
    angles = rng.uniform(-np.pi, np.pi, count_parameters(4, 3))
    # this is the output
    v = run_circuit(gates, angles, 4)
    # this is the check
    assert abs(np.linalg.norm(v) - 1.0) < 1e-12


def test_jacobian_matches_finite_differences():
    """Checks every derivative column against (v(a + h) - v(a - h)) / 2h."""
    # this is a random number generator with a fixed seed
    rng = np.random.default_rng(2)
    # this is the ansatz
    gates = build_ansatz(3, 2)
    # these are random angles
    angles = rng.uniform(-np.pi, np.pi, count_parameters(3, 2))
    # these are the state and the Jacobian
    v, J = state_and_jacobian(gates, angles, 3)
    # this is the check that the state matches the plain circuit
    assert np.allclose(v, run_circuit(gates, angles, 3))
    # this is the small step
    h = 1e-6
    # this is the loop over angles
    for k in range(len(angles)):
        # these are the angles nudged up and down
        up = angles.copy()
        up[k] = up[k] + h
        down = angles.copy()
        down[k] = down[k] - h
        # this is the finite difference
        fd = (run_circuit(gates, up, 3) - run_circuit(gates, down, 3)) / (2 * h)
        # this is the check
        assert np.allclose(J[:, k], fd, atol=1e-8)


def test_jacobian_orthogonal_to_state():
    """Checks J^T v = 0, which must hold because the length of v never changes."""
    # this is a random number generator with a fixed seed
    rng = np.random.default_rng(3)
    # this is the ansatz
    gates = build_ansatz(4, 2)
    # these are random angles
    angles = rng.uniform(-np.pi, np.pi, count_parameters(4, 2))
    # these are the state and Jacobian
    v, J = state_and_jacobian(gates, angles, 4)
    # this is the check
    assert np.allclose(J.T @ v, 0.0, atol=1e-12)
