"""Tests for the cotangent Laplacian W, the masses m and the operator S."""

# this is numpy for the math
import numpy as np
# these are the functions we're testing
from mesh import torus_vertices, torus_triangles, grid_angles, R_BIG
from laplacian import build_operator


def small_operator(beta):
    """Returns (W, m, S) for a small 8 by 16 mesh."""
    # these are the vertices
    points = torus_vertices(8, 16, beta)
    # these are the triangles
    triangles = torus_triangles(8, 16)
    # these are the three operators
    return build_operator(points, triangles)


def test_rows_of_w_sum_to_zero():
    """Checks W times a constant is 0: heat that's already even doesn't move."""
    # this is the loop over both shapes
    for beta in (0.0, 0.2):
        # these are the operators
        W, m, S = small_operator(beta)
        # this is W times a vector of ones
        result = W @ np.ones(W.shape[0])
        # this is the check
        assert np.allclose(result, 0.0, atol=1e-12)


def test_w_and_s_symmetric():
    """Checks W and S equal their own transposes."""
    # this is the loop over both shapes
    for beta in (0.0, 0.2):
        # these are the operators as dense arrays
        W, m, S = small_operator(beta)
        dense_w = W.toarray()
        dense_s = S.toarray()
        # these are the checks
        assert np.allclose(dense_w, dense_w.T, atol=1e-12)
        assert np.allclose(dense_s, dense_s.T, atol=1e-12)


def test_masses_positive():
    """Checks every vertex owns a positive bit of area."""
    # these are the masses
    W, m, S = small_operator(0.2)
    # this is the check
    assert np.all(m > 0)


def test_s_eigenvalues():
    """Checks S has no negative eigenvalues and exactly one zero one."""
    # this is the loop over both shapes
    for beta in (0.0, 0.2):
        # this is S
        W, m, S = small_operator(beta)
        # these are the eigenvalues, smallest first
        eigenvalues = np.linalg.eigvalsh(S.toarray())
        # this is the check that nothing is negative (up to rounding)
        assert eigenvalues[0] > -1e-10
        # this is the check that the smallest one is zero
        assert abs(eigenvalues[0]) < 1e-10
        # this is the check that the next one is clearly not zero
        assert eigenvalues[1] > 1e-3


def test_zero_mode_is_sqrt_m():
    """Checks S times sqrt(m) is 0, which is the even temperature in psi form."""
    # this is S and m
    W, m, S = small_operator(0.2)
    # this is S times sqrt(m)
    result = S @ np.sqrt(m)
    # this is the check
    assert np.allclose(result, 0.0, atol=1e-10)


def test_area_converges():
    """Checks total area heads to 4 pi^2 R r = 118.44 for the smooth torus as the mesh gets finer."""
    # this is the exact area of the smooth torus with r = 1
    exact = 4.0 * np.pi ** 2 * R_BIG * 1.0
    # this is the list of errors
    errors = []
    # this is the loop over finer and finer meshes
    for n_theta in (8, 16, 32, 64):
        # these are the vertices and triangles
        points = torus_vertices(n_theta, 2 * n_theta, 0.0)
        triangles = torus_triangles(n_theta, 2 * n_theta)
        # these are the masses
        W, m, S = build_operator(points, triangles)
        # this is the relative error of the total area
        errors.append(abs(m.sum() - exact) / exact)
    # this is the check that each mesh is better than the one before
    for k in range(len(errors) - 1):
        assert errors[k + 1] < errors[k]
    # this is the check that the finest mesh is within 0.2 percent
    assert errors[-1] < 2e-3


def test_matches_smooth_laplacian():
    """Checks the discrete operator against the exact Laplacian of f = cos(phi).

    On the smooth torus, -Laplacian of cos(phi) is cos(phi) / (R + r cos(theta))^2.
    """
    # this is a fine mesh
    n_theta = 64
    n_phi = 128
    # these are the vertices and triangles
    points = torus_vertices(n_theta, n_phi, 0.0)
    triangles = torus_triangles(n_theta, n_phi)
    # these are the operators
    W, m, S = build_operator(points, triangles)
    # these are the angles
    theta, phi = grid_angles(n_theta, n_phi)
    # this is the test function
    f = np.cos(phi)
    # this is the discrete -Laplacian: M^(-1) W f
    discrete = (W @ f) / m
    # this is the exact -Laplacian
    exact = np.cos(phi) / (R_BIG + np.cos(theta)) ** 2
    # this is the relative error over the whole mesh
    error = np.linalg.norm(discrete - exact) / np.linalg.norm(exact)
    # this is the check that it's within 1 percent
    assert error < 1e-2
