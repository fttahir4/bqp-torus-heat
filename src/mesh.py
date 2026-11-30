"""Builds the torus mesh: the vertex positions and the triangles."""

# this is numpy, for math and arrays
import numpy as np

# this is the big radius R of the donut, in units of the tube radius
R_BIG = 3.0


def tube_radius(theta, phi, beta):
    """Returns the tube radius r = 1 + beta cos(3 phi) cos(2 theta)."""
    # this is the wobble factor from the brief
    wobble = np.cos(3 * phi) * np.cos(2 * theta)
    # this is the radius: 1 plus beta times the wobble
    r = 1.0 + beta * wobble
    # this is the answer
    return r


def grid_angles(n_theta, n_phi):
    """Returns the theta and phi angle of every vertex, in vertex order."""
    # these are the n_theta tube angles 2 pi a / n_theta
    theta_values = 2.0 * np.pi * np.arange(n_theta) / n_theta
    # these are the n_phi ring angles 2 pi b / n_phi
    phi_values = 2.0 * np.pi * np.arange(n_phi) / n_phi
    # these are 2D grids where row a and column b hold theta_a and phi_b
    theta_grid, phi_grid = np.meshgrid(theta_values, phi_values, indexing="ij")
    # this flattens row by row, so vertex (a, b) lands at index a * n_phi + b
    theta = theta_grid.reshape(-1)
    # this flattens the ring angles the same way
    phi = phi_grid.reshape(-1)
    # these are the two angle lists
    return theta, phi


def torus_vertices(n_theta, n_phi, beta):
    """Returns an (N, 3) array of vertex positions, with vertex (a, b) at row a * n_phi + b."""
    # these are the angles of every vertex
    theta, phi = grid_angles(n_theta, n_phi)
    # this is the tube radius at every vertex
    r = tube_radius(theta, phi, beta)
    # this is the distance of every vertex from the z axis
    dist = R_BIG + r * np.cos(theta)
    # this is the empty (N, 3) array we fill in
    points = np.zeros((theta.size, 3))
    # this is the x coordinate
    points[:, 0] = dist * np.cos(phi)
    # this is the y coordinate
    points[:, 1] = dist * np.sin(phi)
    # this is the z coordinate
    points[:, 2] = r * np.sin(theta)
    # these are all the vertices
    return points


def vertex_index(a, b, n_theta, n_phi):
    """Returns the vertex number for grid spot (a, b), wrapping around the donut."""
    # this wraps a back to 0 when it goes past the last row
    a_wrapped = a % n_theta
    # this wraps b back to 0 when it goes past the last column
    b_wrapped = b % n_phi
    # this is the same numbering rule as torus_vertices
    index = a_wrapped * n_phi + b_wrapped
    # this is the answer
    return index


def torus_triangles(n_theta, n_phi):
    """Returns a (2N, 3) array where each row holds the 3 vertex numbers of one triangle.

    Each grid square (a, b) is cut along the same diagonal, from (a, b) to (a+1, b+1).
    """
    # this is the list we add triangles to
    triangles = []
    # this is the loop around the tube
    for a in range(n_theta):
        # this is the loop around the big ring
        for b in range(n_phi):
            # this is the bottom-left corner
            v00 = vertex_index(a, b, n_theta, n_phi)
            # this is the bottom-right corner
            v10 = vertex_index(a + 1, b, n_theta, n_phi)
            # this is the top-right corner
            v11 = vertex_index(a + 1, b + 1, n_theta, n_phi)
            # this is the top-left corner
            v01 = vertex_index(a, b + 1, n_theta, n_phi)
            # this is the first triangle
            triangles.append([v00, v10, v11])
            # this is the second triangle
            triangles.append([v00, v11, v01])
    # this turns the list into an integer array
    return np.array(triangles, dtype=np.int64)
