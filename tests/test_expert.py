"""ExpertSolver tests — prepare/solve separation and multi-case fits.

ExpertSolver is the API for the case where many fits share the same
geometry but have different function-value data, so that `prepare()` can
generate and LU-factor the problem matrices once while `solve()` is
called many times with different `fk`. This file verifies that:

  1. prepare/solve recovers the same fi that a single-shot fit_2D/fit_3D
     would.
  2. Running solve() twice on different data updates fi correctly.
  3. ALGO_ITERATIVE does not regress against ALGO_BASIC on an exact
     polynomial fit (both should give the same answer).
"""

import numpy as np
import pytest

import wlsqm

from conftest import poly2d_order2, poly3d_order2


def _make_expert_2d(ncases, nk_per_case, order=2, algorithm=None, ntasks=1):
    if algorithm is None:
        algorithm = wlsqm.ALGO_BASIC
    nk = np.full(ncases, nk_per_case, dtype=np.int32)
    order_arr = np.full(ncases, order, dtype=np.int32)
    knowns = np.zeros(ncases, dtype=np.int64)
    wm = np.full(ncases, wlsqm.WEIGHT_UNIFORM, dtype=np.int32)
    return wlsqm.ExpertSolver(
        dimension=2, nk=nk, order=order_arr, knowns=knowns, weighting_method=wm,
        algorithm=algorithm, do_sens=False, ntasks=ntasks, debug=False,
    )


def test_expert_2d_single_case_matches_fit_2d(rng):
    f, fi_expected = poly2d_order2()
    xk = rng.uniform(-1.0, 1.0, size=(30, 2))
    fk = f(xk)
    xi = np.array([0.0, 0.0])

    # Reference via fit_2D.
    fi_ref = np.zeros(wlsqm.number_of_dofs(2, 2))
    wlsqm.fit_2D(
        xk=xk, fk=fk, xi=xi, fi=fi_ref,
        sens=None, do_sens=False,
        order=2, knowns=0,
        weighting_method=wlsqm.WEIGHT_UNIFORM,
        debug=False,
    )

    # ExpertSolver with a single case.
    es = _make_expert_2d(ncases=1, nk_per_case=30)
    xi_arr = xi.reshape(1, 2)
    xk_arr = xk.reshape(1, 30, 2)
    fk_arr = fk.reshape(1, 30)
    fi_arr = np.zeros((1, wlsqm.number_of_dofs(2, 2)))
    es.prepare(xi=xi_arr, xk=xk_arr)
    es.solve(fk=fk_arr, fi=fi_arr)

    assert np.allclose(fi_arr[0], fi_ref, atol=1e-14)
    assert np.allclose(fi_arr[0], fi_expected, atol=1e-10)


def test_expert_2d_multiple_cases_share_geometry(rng):
    """Same geometry across cases, different fk per case. This is the
    prepare-once, solve-many sweet spot for the expert API.
    """
    f, fi_expected = poly2d_order2()
    ncases = 5
    npts = 25

    # One xi per case (all at the origin), same xk cloud reused for each.
    xi_arr = np.zeros((ncases, 2))
    xk_shared = rng.uniform(-1.0, 1.0, size=(npts, 2))
    xk_arr = np.broadcast_to(xk_shared, (ncases, npts, 2)).copy()

    # Each case fits the same function, so fk is also the same — just a
    # sanity check that the multi-case pipeline doesn't get them mixed up.
    fk_shared = f(xk_shared)
    fk_arr = np.broadcast_to(fk_shared, (ncases, npts)).copy()

    fi_arr = np.zeros((ncases, wlsqm.number_of_dofs(2, 2)))

    es = _make_expert_2d(ncases=ncases, nk_per_case=npts)
    es.prepare(xi=xi_arr, xk=xk_arr)
    es.solve(fk=fk_arr, fi=fi_arr)

    for j in range(ncases):
        assert np.allclose(fi_arr[j], fi_expected, atol=1e-10)


def test_expert_prepare_once_solve_twice(rng):
    """The expert API's raison d'être — factor A once, reuse for many solves."""
    f1, fi1_expected = poly2d_order2()
    # Second case: just use f1 shifted by a constant
    f2 = lambda xy: f1(xy) + 7.5  # noqa: E731
    fi2_expected = fi1_expected.copy()
    fi2_expected[wlsqm.i2_F] += 7.5

    npts = 30
    xi_arr = np.zeros((1, 2))
    xk = rng.uniform(-1.0, 1.0, size=(1, npts, 2))

    es = _make_expert_2d(ncases=1, nk_per_case=npts)
    es.prepare(xi=xi_arr, xk=xk)

    fi_out = np.zeros((1, wlsqm.number_of_dofs(2, 2)))

    # First solve with the original data.
    fk1 = f1(xk[0]).reshape(1, npts)
    es.solve(fk=fk1, fi=fi_out)
    assert np.allclose(fi_out[0], fi1_expected, atol=1e-10)

    # Second solve with the shifted data — without calling prepare() again.
    fk2 = f2(xk[0]).reshape(1, npts)
    es.solve(fk=fk2, fi=fi_out)
    assert np.allclose(fi_out[0], fi2_expected, atol=1e-10)


def test_expert_algo_iterative_matches_algo_basic_on_exact_poly(rng):
    """For an exact polynomial fit, iterative refinement has no work to do —
    the basic solve already gives the right answer. Both algorithms must
    agree to machine precision on this input."""
    f, fi_expected = poly2d_order2()
    npts = 30
    xk = rng.uniform(-1.0, 1.0, size=(1, npts, 2))
    fk = f(xk[0]).reshape(1, npts)
    xi = np.zeros((1, 2))

    es_basic = _make_expert_2d(ncases=1, nk_per_case=npts,
                               algorithm=wlsqm.ALGO_BASIC)
    es_basic.prepare(xi=xi, xk=xk)
    fi_basic = np.zeros((1, wlsqm.number_of_dofs(2, 2)))
    es_basic.solve(fk=fk, fi=fi_basic)

    es_iter = _make_expert_2d(ncases=1, nk_per_case=npts,
                              algorithm=wlsqm.ALGO_ITERATIVE)
    es_iter.prepare(xi=xi, xk=xk)
    fi_iter = np.zeros((1, wlsqm.number_of_dofs(2, 2)))
    es_iter.solve(fk=fk, fi=fi_iter)

    assert np.allclose(fi_basic, fi_iter, atol=1e-12)
    assert np.allclose(fi_basic[0], fi_expected, atol=1e-10)


def test_expert_3d_single_case(rng):
    f, fi_expected = poly3d_order2()
    npts = 40
    xk = rng.uniform(-1.0, 1.0, size=(1, npts, 3))
    fk = f(xk[0]).reshape(1, npts)
    xi = np.zeros((1, 3))

    nk = np.array([npts], dtype=np.int32)
    order = np.array([2], dtype=np.int32)
    knowns = np.zeros(1, dtype=np.int64)
    wm = np.array([wlsqm.WEIGHT_UNIFORM], dtype=np.int32)
    es = wlsqm.ExpertSolver(
        dimension=3, nk=nk, order=order, knowns=knowns, weighting_method=wm,
        algorithm=wlsqm.ALGO_BASIC, do_sens=False, ntasks=1, debug=False,
    )
    es.prepare(xi=xi, xk=xk)
    fi = np.zeros((1, wlsqm.number_of_dofs(3, 2)))
    es.solve(fk=fk, fi=fi)
    assert np.allclose(fi[0], fi_expected, atol=1e-10)


def test_expert_interpolate_nearest_returns_and_accepts_model_indices(rng):
    """`interpolate(mode='nearest')` picks the nearest local model for each point, reports which one in
    `I_out`, and accepts that array back as `I` to skip the search on a re-interpolation.

    The index arrays are what `scipy.spatial.cKDTree.query` returns, `np.intp`. On Windows that is wider
    than C `long`, so an index view declared `long` refuses the very array the search hands it.
    """
    f, _fi_expected = poly2d_order2()
    npts = 30
    # Two local models, one either side of the y axis, each fitted to the same exact polynomial.
    xi_arr = np.array([[-0.5, 0.0], [0.5, 0.0]])
    xk_arr = np.stack([xi + rng.uniform(-0.3, 0.3, size=(npts, 2)) for xi in xi_arr])
    fk_arr = np.stack([f(xk) for xk in xk_arr])
    fi_arr = np.zeros((2, wlsqm.number_of_dofs(2, 2)))

    es = _make_expert_2d(ncases=2, nk_per_case=npts)
    es.prepare(xi=xi_arr, xk=xk_arr)
    es.solve(fk=fk_arr, fi=fi_arr)
    es.prep_interpolate()

    x = np.array([[-0.6, 0.1], [-0.4, -0.1], [0.4, 0.05], [0.6, -0.05]])
    out, I_out = es.interpolate(x, mode="nearest", diff=wlsqm.i2_F)
    assert I_out.dtype == np.intp
    assert list(I_out) == [0, 0, 1, 1]
    assert np.allclose(out, f(x), atol=1e-10)

    out_again, I_again = es.interpolate(x, mode="nearest", diff=wlsqm.i2_F, I=I_out)
    assert np.array_equal(out_again, out)
    assert np.array_equal(I_again, I_out)


def _relayout(a, layout):
    """Return an array equal to `a` whose coordinate (last) axis is strided, laid out as `layout` says."""
    if layout == "fortran":
        b = np.asfortranarray(a)
    elif layout == "column_slice":
        storage = np.zeros(a.shape[:-1] + (2 * a.shape[-1],))
        storage[..., ::2] = a
        b = storage[..., ::2]
    else:  # "reversed_coordinates": a view running backwards along the coordinate axis
        b = np.ascontiguousarray(a[..., ::-1])[..., ::-1]
    assert np.array_equal(b, a)
    assert b.strides[-1] != b.itemsize, f"the {layout!r} fixture has a contiguous last axis, so it tests nothing"
    return b


def _expert_case_2d(rng):
    f, _fi_expected = poly2d_order2()
    ncases, npts = 3, 25
    xi = rng.uniform(-0.5, 0.5, size=(ncases, 2))
    xk = xi[:, None, :] + rng.uniform(-0.4, 0.4, size=(ncases, npts, 2))
    return f, xi, xk, f(xk)


@pytest.mark.parametrize("algorithm", [wlsqm.ALGO_BASIC, wlsqm.ALGO_ITERATIVE])
@pytest.mark.parametrize("layout", ["fortran", "column_slice", "reversed_coordinates"])
def test_expert_prepare_accepts_any_coordinate_layout(rng, layout, algorithm):
    """`prepare` copies `xi` and `xk` whose coordinate axis is strided, and the fit is unchanged (#5).

    ALGO_ITERATIVE reads the stored `xk` again at the solve step, so it checks that the copy is what is kept.
    """
    _f, xi, xk, fk = _expert_case_2d(rng)
    ndofs = wlsqm.number_of_dofs(2, 2)

    reference = np.zeros((len(xi), ndofs))
    es = _make_expert_2d(ncases=len(xi), nk_per_case=xk.shape[1], algorithm=algorithm)
    es.prepare(xi=xi, xk=xk)
    es.solve(fk=fk, fi=reference)

    xi_strided, xk_strided = _relayout(xi, layout), _relayout(xk, layout)
    xi_before, xk_before = xi_strided.copy(), xk_strided.copy()
    fi = np.zeros((len(xi), ndofs))
    es = _make_expert_2d(ncases=len(xi), nk_per_case=xk.shape[1], algorithm=algorithm)
    es.prepare(xi=xi_strided, xk=xk_strided)
    es.solve(fk=fk, fi=fi)

    np.testing.assert_array_equal(fi, reference)
    np.testing.assert_array_equal(xi_strided, xi_before)
    np.testing.assert_array_equal(xk_strided, xk_before)


@pytest.mark.parametrize("layout", ["fortran", "column_slice", "reversed_coordinates"])
def test_expert_interpolate_accepts_any_coordinate_layout(rng, layout):
    """`interpolate` copies points `x` whose coordinate axis is strided, and the result is unchanged."""
    _f, xi, xk, fk = _expert_case_2d(rng)
    fi = np.zeros((len(xi), wlsqm.number_of_dofs(2, 2)))
    es = _make_expert_2d(ncases=len(xi), nk_per_case=xk.shape[1])
    es.prepare(xi=xi, xk=xk)
    es.solve(fk=fk, fi=fi)
    es.prep_interpolate()

    x = rng.uniform(-0.5, 0.5, size=(10, 2))
    out, I_out = es.interpolate(x, mode="nearest", diff=wlsqm.i2_F)
    out_strided, I_strided = es.interpolate(_relayout(x, layout), mode="nearest", diff=wlsqm.i2_F)
    np.testing.assert_array_equal(out_strided, out)
    np.testing.assert_array_equal(I_strided, I_out)


def test_expert_solve_refuses_strided_output_arrays_by_name(rng):
    """`fi` and `sens` are written in place, so a strided one is an error naming it, not a silent copy."""
    _f, xi, xk, fk = _expert_case_2d(rng)
    ndofs = wlsqm.number_of_dofs(2, 2)
    es = _make_expert_2d(ncases=len(xi), nk_per_case=xk.shape[1])
    es.prepare(xi=xi, xk=xk)

    fi_strided = _relayout(np.zeros((len(xi), ndofs)), "fortran")
    with pytest.raises(ValueError, match=r"^fi must have a contiguous last axis"):
        es.solve(fk=fk, fi=fi_strided)

    sens_strided = _relayout(np.zeros((len(xi), xk.shape[1], ndofs)), "column_slice")
    with pytest.raises(ValueError, match=r"^sens must have a contiguous last axis"):
        es.solve(fk=fk, fi=np.zeros((len(xi), ndofs)), sens=sens_strided)
