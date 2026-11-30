"""A small statevector simulator and the hardware-efficient layered ansatz.

Qubit 0 is the leftmost (most significant) bit, so basis state |q0 q1 ... > has index q0 q1 ... in binary.
The ansatz is: one RY on every qubit, then L layers of (CNOT ladder, then RY on every qubit).
It only uses RY and CNOT, so every amplitude stays real, which suits our real psi.
"""

# this is numpy, for math and arrays
import numpy as np


def ry_matrix(angle):
    """Returns the 2 by 2 RY rotation matrix."""
    # this is cos of half the angle
    c = np.cos(angle / 2.0)
    # this is sin of half the angle
    s = np.sin(angle / 2.0)
    # this is the matrix [[c, -s], [s, c]]
    matrix = np.array([[c, -s], [s, c]])
    # this is the answer
    return matrix


def apply_one_qubit(states, matrix, qubit, n_qubits):
    """Applies a 2 by 2 gate to one qubit of every column of states, shape (2^n, columns)."""
    # this is the number of columns (one state per column)
    n_cols = states.shape[1]
    # this splits each index into (bits before, this bit, bits after)
    t = states.reshape(2 ** qubit, 2, 2 ** (n_qubits - qubit - 1), n_cols)
    # this is the part where the qubit is 0
    zero_part = t[:, 0, :, :]
    # this is the part where the qubit is 1
    one_part = t[:, 1, :, :]
    # this is the new part where the qubit is 0
    new_zero = matrix[0, 0] * zero_part + matrix[0, 1] * one_part
    # this is the new part where the qubit is 1
    new_one = matrix[1, 0] * zero_part + matrix[1, 1] * one_part
    # this puts the two parts back together
    out = np.stack([new_zero, new_one], axis=1)
    # this flattens back to (2^n, columns)
    return out.reshape(2 ** n_qubits, n_cols)


def apply_cnot(states, control, target, n_qubits):
    """Applies CNOT (flip target when control is 1) to every column of states."""
    # this is the number of columns
    n_cols = states.shape[1]
    # this gives every qubit its own axis, plus one axis for the columns
    t = states.reshape((2,) * n_qubits + (n_cols,)).copy()
    # this is a selector that picks control = 1 and keeps everything else
    selector = [slice(None)] * (n_qubits + 1)
    selector[control] = 1
    selector = tuple(selector)
    # this is where the target axis sits once the control axis is gone
    if target < control:
        target_axis = target
    else:
        target_axis = target - 1
    # this flips the target bit, only where the control is 1
    t[selector] = np.flip(t[selector], axis=target_axis)
    # this flattens back to (2^n, columns)
    return t.reshape(2 ** n_qubits, n_cols)


def build_ansatz(n_qubits, n_layers):
    """Returns the gate list. Each gate is ("ry", qubit, parameter number) or ("cx", control, target)."""
    # this is the gate list
    gates = []
    # this counts the parameters as we go
    k = 0
    # this is the first RY layer
    for qubit in range(n_qubits):
        # this adds one RY with its own angle
        gates.append(("ry", qubit, k))
        k = k + 1
    # this is the loop over the L layers
    for layer in range(n_layers):
        # this is the CNOT ladder 0 -> 1 -> 2 -> ...
        for qubit in range(n_qubits - 1):
            # this adds one CNOT
            gates.append(("cx", qubit, qubit + 1))
        # this is the RY layer
        for qubit in range(n_qubits):
            # this adds one RY with its own angle
            gates.append(("ry", qubit, k))
            k = k + 1
    # this is the gate list
    return gates


def count_parameters(n_qubits, n_layers):
    """Returns the number of angles: n_qubits * (n_layers + 1)."""
    # this is the count
    count = n_qubits * (n_layers + 1)
    # this is the answer
    return count


def count_cnots(n_qubits, n_layers):
    """Returns the number of CNOT gates: (n_qubits - 1) * n_layers."""
    # this is the count
    count = (n_qubits - 1) * n_layers
    # this is the answer
    return count


def zero_state(n_qubits):
    """Returns |00...0> as a (2^n, 1) column."""
    # this is all zeros
    state = np.zeros((2 ** n_qubits, 1))
    # this sets the amplitude of |00...0> to 1
    state[0, 0] = 1.0
    # this is the answer
    return state


def run_circuit(gates, angles, n_qubits):
    """Returns the output state of the ansatz as a 1D array."""
    # this is the starting state
    state = zero_state(n_qubits)
    # this is the loop over gates in order
    for gate in gates:
        # this is an RY gate
        if gate[0] == "ry":
            # this is its rotation matrix
            matrix = ry_matrix(angles[gate[2]])
            # this applies it
            state = apply_one_qubit(state, matrix, gate[1], n_qubits)
        # this is a CNOT gate
        else:
            # this applies it
            state = apply_cnot(state, gate[1], gate[2], n_qubits)
    # this is the output as a flat array
    return state[:, 0]


def state_and_jacobian(gates, angles, n_qubits):
    """Returns the output state v and the Jacobian J, where column k is dv / d(angle k).

    The derivative of RY(a) is exactly 0.5 * RY(a + pi). So for each angle we start a new column
    at its gate, using the derivative gate, and then carry every column through the rest of the
    circuit together. This is one pass instead of one circuit per angle.
    """
    # this is the number of angles
    n_params = len(angles)
    # this is column 0 (the state); columns 1.. are the derivatives
    states = zero_state(n_qubits)
    # this is the loop over gates in order
    for gate in gates:
        # this is an RY gate
        if gate[0] == "ry":
            # these are the qubit and the angle number
            qubit = gate[1]
            k = gate[2]
            # this is the derivative gate 0.5 * RY(angle + pi)
            d_matrix = 0.5 * ry_matrix(angles[k] + np.pi)
            # this is the new derivative column, made from the current state
            new_column = apply_one_qubit(states[:, :1], d_matrix, qubit, n_qubits)
            # this is the normal gate
            matrix = ry_matrix(angles[k])
            # this applies the normal gate to the state and all earlier derivative columns
            states = apply_one_qubit(states, matrix, qubit, n_qubits)
            # this adds the new derivative column on the end
            states = np.concatenate([states, new_column], axis=1)
        # this is a CNOT gate
        else:
            # this applies it to every column
            states = apply_cnot(states, gate[1], gate[2], n_qubits)
    # this is the output state
    v = states[:, 0]
    # this is the Jacobian, one column per angle (angles are numbered in gate order)
    J = states[:, 1:]
    # this is a check that every angle got a column
    assert J.shape[1] == n_params
    # these are the state and the Jacobian
    return v, J
