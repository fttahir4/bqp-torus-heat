"""Cost counting: how many Pauli terms S needs on qubits, and how many measurements one VarQITE step would take on hardware.

The hardware numbers are an estimate from a simple model (stated in each docstring), not a measurement.
"""

# this is numpy, for math and arrays
import numpy as np


def walsh_hadamard_rows(F):
    """Applies the Walsh-Hadamard transform to every row of F (row length 2^n), without the 1/2^n."""
    # this is a copy so the input isn't changed
    out = F.astype(float).copy()
    # this is the number of rows
    n_rows = out.shape[0]
    # this is the row length
    length = out.shape[1]
    # this is the block size, doubling each round
    h = 1
    # this is the loop over the bits
    while h < length:
        # this splits each row into pairs of blocks of size h
        t = out.reshape(n_rows, length // (2 * h), 2, h)
        # this is the first block of each pair
        a = t[:, :, 0, :].copy()
        # this is the second block of each pair
        b = t[:, :, 1, :].copy()
        # this is the sum, stored in the first block
        t[:, :, 0, :] = a + b
        # this is the difference, stored in the second block
        t[:, :, 1, :] = a - b
        # this puts the rows back
        out = t.reshape(n_rows, length)
        # this moves to the next bit
        h = h * 2
    # this is the transformed array
    return out


def pauli_coefficients(S_dense):
    """Returns c[x, z] so that S = sum over x, z of c[x, z] * X^x Z^z.

    x and z are bit masks: X^x puts an X on every qubit whose bit is set in x, and Z^z likewise.
    A qubit with both bits set holds XZ, which is Y up to a factor of i. The coefficient is
    Tr((X^x Z^z)^T S) / 2^n = sum over j of (-1)^popcount(j & z) S[j ^ x, j] / 2^n.
    """
    # this is the matrix size 2^n
    size = S_dense.shape[0]
    # these are all the indices j
    j = np.arange(size)
    # this is F[x, j] = S[j ^ x, j], one row per x mask
    F = np.zeros((size, size))
    # this is the loop over x masks
    for x in range(size):
        # this fills row x
        F[x, :] = S_dense[j ^ x, j]
    # this is the transform over j, which gives the sum with the (-1)^popcount signs for every z
    coefficients = walsh_hadamard_rows(F) / size
    # these are the coefficients
    return coefficients


def pauli_term_count(S_dense, tol=1e-12):
    """Returns how many Pauli strings S needs, ignoring coefficients below tol times the largest."""
    # these are all the coefficients
    c = pauli_coefficients(S_dense)
    # this is the largest one
    biggest = np.max(np.abs(c))
    # this counts the ones that matter
    count = int(np.sum(np.abs(c) > tol * biggest))
    # this is the answer
    return count


def expectations_per_step(n_params, n_pauli):
    """Returns the number of distinct expectation values one McLachlan step needs on hardware.

    Model: A has n_params (n_params + 1) / 2 entries, each one circuit; C has n_params entries,
    each a sum over n_pauli Pauli terms; the energy is n_pauli more. No grouping of Pauli terms.
    """
    # this is the A matrix part
    a_part = n_params * (n_params + 1) // 2
    # this is the C vector part
    c_part = n_params * n_pauli
    # this is the energy part
    e_part = n_pauli
    # this is the total
    total = a_part + c_part + e_part
    # this is the answer
    return total
