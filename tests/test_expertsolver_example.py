"""Exercise the runnable scattered-data example with common NumPy layouts."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from conftest import poly2d_order2


@pytest.mark.parametrize("layout", ["c", "fortran", "column_slice", "reversed_coordinates"])
def test_grid_projection_accepts_point_cloud_layouts(rng, layout):
    project = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples" / "expertsolver_example.py")
    )["project_onto_regular_grid_2D"]
    points = rng.uniform(-1.0, 1.0, size=(80, 2))
    if layout == "fortran":
        points = np.asfortranarray(points)
    elif layout == "column_slice":
        storage = np.empty((len(points), 4))
        storage[:, ::2] = points
        points = storage[:, ::2]
    elif layout == "reversed_coordinates":
        points = points[:, ::-1]

    original = points.copy()
    f, _ = poly2d_order2()
    values = f(points)
    original_values = values.copy()
    X, Y, Z = project(points, values, nvis=9, fit_order=2, nk=30)

    assert X.shape == Y.shape == Z.shape == (9, 9)
    np.testing.assert_allclose(X[0], np.linspace(points[:, 0].min(), points[:, 0].max(), 9))
    np.testing.assert_allclose(Y[:, 0], np.linspace(points[:, 1].min(), points[:, 1].max(), 9))
    np.testing.assert_allclose(Z, f(np.stack((X, Y), axis=-1)), rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(points, original)
    np.testing.assert_array_equal(values, original_values)
