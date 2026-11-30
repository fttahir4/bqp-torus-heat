"""Tests for the torus mesh."""

# this is numpy for the math
import numpy as np
# these are the functions we're testing
from mesh import torus_vertices, torus_triangles, grid_angles, tube_radius, R_BIG


def test_shape():
    """Checks that a 4 by 8 grid gives 32 vertices with 3 coordinates each."""
    # these are the vertices for a small grid
    points = torus_vertices(4, 8, 0.0)
    # this is the check that the shape is right
    assert points.shape == (32, 3)


def test_hand_points():
    """Checks three points worked out by hand for beta = 0."""
    # these are the vertices for a 4 by 8 grid
    points = torus_vertices(4, 8, 0.0)
    # this is vertex (0, 0): outer edge, theta = 0, phi = 0
    assert np.allclose(points[0], [4.0, 0.0, 0.0])
    # this is vertex (2, 0): inner edge, theta = pi, phi = 0
    assert np.allclose(points[16], [2.0, 0.0, 0.0])
    # this is vertex (1, 0): top of the tube, theta = pi / 2, phi = 0
    assert np.allclose(points[8], [3.0, 0.0, 1.0])


def test_points_sit_on_tube():
    """Checks every vertex is exactly r away from the tube's center circle."""
    # this is the loop over both shapes from the brief
    for beta in (0.0, 0.2):
        # these are the vertices
        points = torus_vertices(8, 16, beta)
        # these are the angles of every vertex
        theta, phi = grid_angles(8, 16)
        # this is the distance of each point from the z axis
        rho = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
        # this is the distance of each point from the tube's center circle
        dist_to_center = np.sqrt((rho - R_BIG) ** 2 + points[:, 2] ** 2)
        # this is the check against the tube radius formula
        assert np.allclose(dist_to_center, tube_radius(theta, phi, beta))


def test_bumpy_hot_spot():
    """Checks that with beta = 0.2 vertex 0 moves out to (4.2, 0, 0)."""
    # these are the bumpy vertices
    points = torus_vertices(4, 8, 0.2)
    # this is the check
    assert np.allclose(points[0], [4.2, 0.0, 0.0])


def test_triangle_count():
    """Checks there are 2 triangles per grid square."""
    # these are the triangles of a 4 by 8 grid
    triangles = torus_triangles(4, 8)
    # this is the check
    assert triangles.shape == (64, 3)


def count_edges(triangles):
    """Returns a dictionary from each edge (i, j) with i < j to how many triangles use it."""
    # this is the dictionary of edge counts
    counts = {}
    # this is the loop over triangles
    for tri in triangles:
        # this is the loop over the 3 edges of the triangle
        for k in range(3):
            # these are the two ends of edge k
            i = int(tri[k])
            j = int(tri[(k + 1) % 3])
            # this is the edge with the smaller number first
            edge = (min(i, j), max(i, j))
            # this adds one to the count
            counts[edge] = counts.get(edge, 0) + 1
    # these are the counts
    return counts


def test_every_edge_shared_by_two():
    """Checks the surface is closed: every edge belongs to exactly 2 triangles."""
    # this is the edge count dictionary
    counts = count_edges(torus_triangles(4, 8))
    # this is the loop over every edge's count
    for count in counts.values():
        # this is the check for this edge
        assert count == 2


def test_euler_characteristic():
    """Checks V - E + F = 0, which must hold for any mesh of a torus."""
    # this is the number of vertices
    n_vertices = 4 * 8
    # these are the triangles
    triangles = torus_triangles(4, 8)
    # this is the number of unique edges
    n_edges = len(count_edges(triangles))
    # this is the number of faces
    n_faces = len(triangles)
    # this is the check
    assert n_vertices - n_edges + n_faces == 0
