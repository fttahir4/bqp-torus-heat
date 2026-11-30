"""Tests for the classical reference and the two quantities."""

# this is numpy for the math
import numpy as np
# these are the pieces we need
from mesh import torus_vertices, torus_triangles
from laplacian import build_operator
from classical import (
    initial_temperature,
    to_psi,
    exact_evolution,
    eigen_evolution,
    total_heat,
    heat_fraction,
    norm_retention,
    distance_to_source,
)


def setup(beta):
    """Returns (points, m, S, psi0) for an 8 by 16 mesh."""
    # these are the vertices and triangles
    points = torus_vertices(8, 16, beta)
    triangles = torus_triangles(8, 16)
    # these are the operators
    W, m, S = build_operator(points, triangles)
    # this is the starting state
    psi0 = to_psi(initial_temperature(points), m)
    # these are the pieces
    return points, m, S, psi0


def test_expm_matches_eigen():
    """Checks scipy's expm_multiply against the eigen-direction method."""
    # this is the loop over both shapes
    for beta in (0.0, 0.2):
        # these are the pieces
        points, m, S, psi0 = setup(beta)
        # this is the loop over both times
        for s in (0.1, 1.0):
            # these are the two answers
            a = exact_evolution(S, psi0, s)
            b = eigen_evolution(S.toarray(), psi0, s)
            # this is the check
            assert np.allclose(a, b, atol=1e-10)


def test_total_heat_conserved():
    """Checks no heat is lost or created: sum of m_i u_i stays the same."""
    # these are the pieces
    points, m, S, psi0 = setup(0.2)
    # this is the starting heat
    start = total_heat(psi0, m)
    # this is the loop over several times
    for s in (0.1, 1.0, 10.0):
        # this is the heat at time s
        later = total_heat(exact_evolution(S, psi0, s), m)
        # this is the check
        assert abs(later - start) < 1e-10 * abs(start)


def test_norm_shrinks():
    """Checks the norm only goes down, and ends at the even-temperature part of psi(0)."""
    # these are the pieces
    points, m, S, psi0 = setup(0.0)
    # these are the norm ratios at growing times
    ratios = []
    # this is the loop over times
    for s in (0.0, 0.1, 1.0, 10.0, 1000.0):
        # this adds the norm ratio at time s
        ratios.append(norm_retention(exact_evolution(S, psi0, s), psi0))
    # this is the check that each ratio is at most the one before
    for k in range(len(ratios) - 1):
        assert ratios[k + 1] <= ratios[k] + 1e-12
    # this is the even-temperature direction, sqrt(m) with length 1
    zero_mode = np.sqrt(m) / np.linalg.norm(np.sqrt(m))
    # this is the part of psi(0) along it
    expected = abs(zero_mode @ psi0) / np.linalg.norm(psi0)
    # this is the check that the long-time answer matches
    assert abs(ratios[-1] - expected) < 1e-8


def test_heat_fraction_limits():
    """Checks the fraction is between 0 and 1, drops over time, and ends at the area share near the source."""
    # these are the pieces
    points, m, S, psi0 = setup(0.0)
    # this is the fraction at time 0
    f0 = heat_fraction(psi0, m, points)
    # this is the fraction at time 1
    f1 = heat_fraction(exact_evolution(S, psi0, 1.0), m, points)
    # this is the fraction after a very long time
    f_end = heat_fraction(exact_evolution(S, psi0, 1000.0), m, points)
    # these are the checks that it's a sensible share that drops
    assert 0.0 < f1 < f0 <= 1.0
    # these are the vertices near the source
    near = distance_to_source(points) <= 1.0
    # this is their share of the area: once the temperature is even, heat share equals area share
    area_share = m[near].sum() / m.sum()
    # this is the check
    assert abs(f_end - area_share) < 1e-8
