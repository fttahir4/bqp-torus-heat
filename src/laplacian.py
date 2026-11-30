"""Builds the cotangent Laplacian W, the lumped masses m, and the symmetric operator S."""

# this is numpy, for math and arrays
import numpy as np
# these are scipy's sparse matrix tools (most entries of W are zero)
from scipy import sparse


def triangle_areas(points, triangles):
    """Returns the area of every triangle."""
    # these are the first corners of all triangles
    p0 = points[triangles[:, 0]]
    # these are the second corners
    p1 = points[triangles[:, 1]]
    # these are the third corners
    p2 = points[triangles[:, 2]]
    # these are the cross products of two edges, one per triangle
    cross = np.cross(p1 - p0, p2 - p0)
    # this is half the length of each cross product, which is the area
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    # these are the areas
    return areas


def lumped_masses(points, triangles):
    """Returns m_i: one third of the area of every triangle touching vertex i."""
    # these are the triangle areas
    areas = triangle_areas(points, triangles)
    # this is an empty mass for every vertex
    m = np.zeros(len(points))
    # this is the loop over the 3 corners of each triangle
    for k in range(3):
        # this adds a third of each triangle's area to its corner k
        np.add.at(m, triangles[:, k], areas / 3.0)
    # these are the masses
    return m


def cotangent_weights(points, triangles):
    """Returns the edge list (i, j) and weights w_ij = (cot alpha + cot beta) / 2.

    Each triangle adds half the cotangent of its angle at corner k to the edge opposite corner k.
    Edges come back once per triangle side; scipy adds the duplicates together later.
    """
    # these are lists we fill for the 3 corners
    rows = []
    cols = []
    weights = []
    # this is the loop over the 3 corners of each triangle
    for k in range(3):
        # these are the vertex numbers at corner k
        corner = triangles[:, k]
        # these are the vertex numbers at the two other corners (the opposite edge)
        i = triangles[:, (k + 1) % 3]
        j = triangles[:, (k + 2) % 3]
        # this is the edge from corner k to i
        edge_a = points[i] - points[corner]
        # this is the edge from corner k to j
        edge_b = points[j] - points[corner]
        # this is cos(angle) times both lengths
        dot = np.sum(edge_a * edge_b, axis=1)
        # this is sin(angle) times both lengths
        cross_len = np.linalg.norm(np.cross(edge_a, edge_b), axis=1)
        # this is the cotangent: the lengths cancel
        cot = dot / cross_len
        # these are the edge ends and half the cotangent
        rows.append(i)
        cols.append(j)
        weights.append(0.5 * cot)
    # these join the 3 corner lists into one long list each
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    weights = np.concatenate(weights)
    # these are the edges and their weights
    return rows, cols, weights


def stiffness_matrix(points, triangles):
    """Returns W with W_ij = -w_ij off the diagonal and W_ii = sum of w_ij."""
    # this is the number of vertices
    n = len(points)
    # these are the edges and weights
    rows, cols, weights = cotangent_weights(points, triangles)
    # these are the row numbers for both (i, j) and (j, i), so W comes out symmetric
    all_rows = np.concatenate([rows, cols])
    # these are the matching column numbers
    all_cols = np.concatenate([cols, rows])
    # these are the values -w, once for each of the two spots
    all_values = np.concatenate([-weights, -weights])
    # this is the off-diagonal part (scipy adds up repeated edges)
    off = sparse.coo_matrix((all_values, (all_rows, all_cols)), shape=(n, n))
    # this is the off-diagonal part in a fast row format
    off = off.tocsr()
    # this is the diagonal: each row's weights added up, so every row of W sums to 0
    diagonal = -np.asarray(off.sum(axis=1)).reshape(-1)
    # this is W
    W = off + sparse.diags(diagonal)
    # this is W in a fast row format
    return W.tocsr()


def build_operator(points, triangles):
    """Returns (W, m, S) with S = M^(-1/2) W M^(-1/2)."""
    # this is the stiffness matrix
    W = stiffness_matrix(points, triangles)
    # these are the lumped masses
    m = lumped_masses(points, triangles)
    # this is M^(-1/2) as a sparse diagonal matrix
    inv_sqrt_m = sparse.diags(1.0 / np.sqrt(m))
    # this is the symmetric operator S
    S = inv_sqrt_m @ W @ inv_sqrt_m
    # these are the three pieces
    return W, m, S.tocsr()
