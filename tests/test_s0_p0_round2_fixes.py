"""Regression tests for Round 2 S0/P0 audit fixes in sextantIVIM."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from sextant_ivim.fitting import fit_segmented_voxel
from sextant_ivim.volume import read_nifti, write_nifti


def test_fit_segmented_voxel_clamped_d_hat_recomputes_bounded_intercept() -> None:
    bvals = np.array([20.0, 50.0, 800.0, 810.0], dtype=np.float64)
    sig = np.array([1.0, 0.9, 0.5, 1e-6], dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d_hat, ds_hat, f_hat = fit_segmented_voxel(bvals, sig)

    assert np.isfinite(d_hat) and np.isfinite(ds_hat) and np.isfinite(f_hat)
    assert not any("overflow" in str(w.message).lower() for w in caught)

    # Steep high-b slope clamped to D upper bound with b_min = 0 must not collapse f -> 0
    bvals_zero = np.array([0.0, 20.0, 50.0, 800.0, 810.0], dtype=np.float64)
    sig_zero = np.array([1.0, 0.72, 0.62, 0.25, 1e-5], dtype=np.float64)
    d2, ds2, f2 = fit_segmented_voxel(bvals_zero, sig_zero)
    assert np.isfinite(d2) and np.isfinite(ds2) and np.isfinite(f2)
    assert 0.0 < f2 < 1.0


@pytest.mark.parametrize("arr_dtype", [np.uint32, np.int64, np.uint64])
def test_nifti_roundtrip_uint32_int64_uint64(tmp_path: Path, arr_dtype: type[np.integer]) -> None:
    arr = np.array(
        [[[0, 1, 42], [123456, 789012, 999999]]],
        dtype=arr_dtype,
    )
    if arr_dtype == np.int64:
        arr[0, 0, 0] = -123456789012
        arr[0, 1, 2] = 123456789012
    elif arr_dtype == np.uint64:
        arr[0, 1, 2] = np.uint64(2**53 + 7)
    elif arr_dtype == np.uint32:
        arr[0, 1, 2] = np.uint32(2**31 + 19)

    p_auto = tmp_path / f"auto_{arr_dtype.__name__}.nii.gz"
    write_nifti(arr, p_auto, dtype=None)
    vol_auto = read_nifti(p_auto)
    np.testing.assert_array_equal(vol_auto.data, arr)

    p_explicit = tmp_path / f"explicit_{arr_dtype.__name__}.nii.gz"
    write_nifti(arr, p_explicit, dtype=arr_dtype)
    vol_explicit = read_nifti(p_explicit)
    np.testing.assert_array_equal(vol_explicit.data, arr)


def test_fit_segmented_voxel_multinex_single_high_b_fallback() -> None:
    """Verify issue #4: multi-NEX repeated single high-b does not collapse f -> 0."""
    from sextant_ivim.phantom import ivim_forward_model

    for bvals in (
        np.array([0.0, 10.0, 20.0, 50.0, 100.0, 400.0, 400.0], dtype=np.float64),
        np.array([0.0, 10.0, 50.0, 100.0, 100.0, 400.0, 400.0], dtype=np.float64),
    ):
        sig = ivim_forward_model(bvals, D=0.001, D_star=0.02, f=0.25, S0=1.0)
        d_hat, ds_hat, f_hat = fit_segmented_voxel(bvals, sig, b_thresh=200.0)
        assert 0.0005 < d_hat < 0.0015
        assert 0.15 < f_hat < 0.35
        assert ds_hat > d_hat

