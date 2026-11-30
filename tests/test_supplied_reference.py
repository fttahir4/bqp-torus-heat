"""Compare the classical implementation with the supplied BQP package."""
import csv
import os
from pathlib import Path

import numpy as np
import pytest

from mesh import torus_vertices, torus_triangles
from laplacian import build_operator
from classical import initial_temperature, to_psi, exact_evolution, heat_fraction, norm_retention


@pytest.fixture
def reference(monkeypatch):
    # Load the original package locally without adding it to the public repo.
    folder = Path(os.environ.get('BQP_REFERENCE_DIR', 'reference/bqp_supplied')).resolve()
    if not (folder / 'shell_mesh.py').is_file():
        pytest.skip('Set BQP_REFERENCE_DIR to the supplied candidate folder')
    monkeypatch.syspath_prepend(str(folder))
    return folder


def test_supplied_mesh_and_operator(reference):
    from shell_mesh import build_mesh
    from shell_operator import build_operators, initial_state

    for beta in (0.0, 0.2):
        for n_theta, n_phi in ((8, 16), (16, 32)):
            points = torus_vertices(n_theta, n_phi, beta)
            triangles = torus_triangles(n_theta, n_phi)
            ref_points, ref_triangles = build_mesh(beta, n_theta, n_phi)

            # Compare triangles without depending on their order or orientation.
            np.testing.assert_allclose(points, ref_points, rtol=0, atol=1e-12)
            assert sorted(map(tuple, np.sort(triangles, axis=1))) == sorted(map(tuple, np.sort(ref_triangles, axis=1)))

            # Compare the operators and initial state.
            W, m, S = build_operator(points, triangles)
            ref_W, ref_m, ref_S = build_operators(ref_points, ref_triangles)
            u0, psi0 = initial_state(ref_points, ref_m)
            np.testing.assert_allclose(W.toarray(), ref_W.toarray(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(m, ref_m, rtol=0, atol=1e-12)
            np.testing.assert_allclose(S.toarray(), ref_S.toarray(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(initial_temperature(points), u0, rtol=0, atol=1e-12)
            np.testing.assert_allclose(to_psi(initial_temperature(points), m), psi0, rtol=0, atol=1e-12)


def test_supplied_reference_values(reference):
    # Read the original reference table and check every case.
    with (reference / 'reference_values.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    for row in rows:
        n_theta = int(row['n_theta'])
        n_phi = int(row['n_phi'])
        points = torus_vertices(n_theta, n_phi, float(row['beta']))
        triangles = torus_triangles(n_theta, n_phi)
        W, m, S = build_operator(points, triangles)
        psi0 = to_psi(initial_temperature(points), m)
        psi = exact_evolution(S, psi0, float(row['s']))

        # Both quantities must match the supplied values.
        np.testing.assert_allclose(heat_fraction(psi, m, points), float(row['heat_fraction']), rtol=0, atol=1e-10)
        np.testing.assert_allclose(norm_retention(psi, psi0), float(row['norm_retention']), rtol=0, atol=1e-10)
