"""Tests for the Pauli term counting."""

# this is numpy for the math
import numpy as np
# these are the functions we're testing
from costs import pauli_coefficients, pauli_term_count, expectations_per_step

# these are the single-qubit matrices
I2 = np.eye(2)
X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.array([[1.0, 0.0], [0.0, -1.0]])


def pauli_matrix(x, z, n_qubits):
    """Returns X^x Z^z as a full matrix; qubit 0 is the leftmost bit."""
    # this is the X part, built one qubit at a time
    x_part = np.array([[1.0]])
    # this is the Z part
    z_part = np.array([[1.0]])
    # this is the loop over qubits, leftmost first
    for qubit in range(n_qubits):
        # this is the bit for this qubit
        bit = n_qubits - 1 - qubit
        # this adds X or I
        if (x >> bit) & 1:
            x_part = np.kron(x_part, X)
        else:
            x_part = np.kron(x_part, I2)
        # this adds Z or I
        if (z >> bit) & 1:
            z_part = np.kron(z_part, Z)
        else:
            z_part = np.kron(z_part, I2)
    # this is the product
    return x_part @ z_part


def test_identity_is_one_term():
    """Checks the identity needs exactly one Pauli string."""
    # this is the check
    assert pauli_term_count(np.eye(8)) == 1


def test_single_z_is_one_term():
    """Checks Z on one qubit is one term with coefficient 1."""
    # these are the coefficients of Z
    c = pauli_coefficients(Z)
    # this is the check: x = 0, z = 1
    assert np.isclose(c[0, 1], 1.0)
    # this is the check that it's the only one
    assert pauli_term_count(Z) == 1


def test_reconstructs_random_symmetric_matrix():
    """Checks adding c[x, z] X^x Z^z back up gives the original matrix."""
    # this is a random symmetric 3 qubit matrix
    rng = np.random.default_rng(0)
    m = rng.normal(size=(8, 8))
    m = m + m.T
    # these are its coefficients
    c = pauli_coefficients(m)
    # this is the rebuilt matrix
    rebuilt = np.zeros((8, 8))
    # this is the loop over all x and z masks
    for x in range(8):
        for z in range(8):
            # this adds one term
            rebuilt = rebuilt + c[x, z] * pauli_matrix(x, z, 3)
    # this is the check
    assert np.allclose(rebuilt, m)


def test_expectation_count():
    """Checks the cost model by hand: p = 2, 3 Pauli terms gives 3 + 6 + 3 = 12."""
    # this is the check
    assert expectations_per_step(2, 3) == 12
