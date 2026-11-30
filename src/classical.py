"""The classical side: the starting hot spot, the exact reference e^(-sS) psi(0), and the two quantities."""

# this is numpy, for math and arrays
import numpy as np
# this is scipy's tool for e^(A) times a vector, without ever building e^(A)
from scipy.sparse.linalg import expm_multiply
# this is the big radius, used to place the source
from mesh import R_BIG

# this is the hot spot center from the brief, (R + 1, 0, 0)
SOURCE = np.array([R_BIG + 1.0, 0.0, 0.0])
# this is the Gaussian width from the brief, read as the standard deviation
WIDTH = 0.3
# this is the radius around the source for the heat fraction
FRACTION_RADIUS = 1.0


def distance_to_source(points):
    """Returns the straight-line 3D distance from every vertex to the source."""
    # these are the differences from the source
    diff = points - SOURCE
    # these are the lengths of those differences
    dist = np.linalg.norm(diff, axis=1)
    # these are the distances
    return dist


def initial_temperature(points):
    """Returns u(0) = exp(-d^2 / (2 * 0.3^2)) at every vertex."""
    # these are the distances to the source
    d = distance_to_source(points)
    # this is the Gaussian
    u0 = np.exp(-(d ** 2) / (2.0 * WIDTH ** 2))
    # this is the starting temperature
    return u0


def to_psi(u, m):
    """Returns psi = M^(1/2) u."""
    # this is psi
    psi = np.sqrt(m) * u
    # this is the answer
    return psi


def to_u(psi, m):
    """Returns u = M^(-1/2) psi."""
    # this is u
    u = psi / np.sqrt(m)
    # this is the answer
    return u


def exact_evolution(S, psi0, s):
    """Returns the exact psi(s) = e^(-sS) psi(0), using scipy's expm_multiply."""
    # this is e^(-sS) applied to psi(0)
    psi = expm_multiply(-s * S, psi0)
    # this is the answer
    return psi


def eigen_evolution(S_dense, psi0, s):
    """Returns psi(s) using the eigen-directions of S. Only for small meshes, used as a cross-check."""
    # these are the eigenvalues and eigen-directions of S
    eigenvalues, vectors = np.linalg.eigh(S_dense)
    # this is how much of psi(0) points along each eigen-direction
    coefficients = vectors.T @ psi0
    # this shrinks each part by e^(-s lambda)
    shrunk = np.exp(-s * eigenvalues) * coefficients
    # this puts the parts back together
    psi = vectors @ shrunk
    # this is the answer
    return psi


def total_heat(psi, m):
    """Returns sum of m_i u_i, which the heat equation must keep constant."""
    # this is the temperature
    u = to_u(psi, m)
    # this is the total heat
    heat = np.sum(m * u)
    # this is the answer
    return heat


def heat_fraction(psi, m, points):
    """Returns the share of total heat sitting within distance 1 of the source."""
    # this is the temperature
    u = to_u(psi, m)
    # these are the vertices close to the source
    near = distance_to_source(points) <= FRACTION_RADIUS
    # this is the heat close to the source
    near_heat = np.sum(m[near] * u[near])
    # this is all the heat
    all_heat = np.sum(m * u)
    # this is the share
    fraction = near_heat / all_heat
    # this is the answer
    return fraction


def norm_retention(psi, psi0):
    """Returns ||psi(s)|| / ||psi(0)||."""
    # this is the ratio of the two lengths
    ratio = np.linalg.norm(psi) / np.linalg.norm(psi0)
    # this is the answer
    return ratio
