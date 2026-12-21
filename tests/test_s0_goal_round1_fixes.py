"""Regression tests for Round 1 S0/P0 audit fixes in sextantIVIM."""
from __future__ import annotations

import numpy as np
import pytest

from sextant_ivim.acquisition_design import evaluate_calibration_aware_scheme
from sextant_ivim.calibration import bootstrap_fraction
from sextant_ivim.fitting import compute_crlb, fit_segmented_voxel
from sextant_ivim.phantom import generate_synthetic_phantom


def test_sx_01_bootstrap_fraction_rejects_zero_chunk() -> None:
    with pytest.raises(ValueError, match="chunk"):
        bootstrap_fraction(np.array([True, False, True]), n_boot=10, chunk=0)


def test_sx_02_fit_segmented_voxel_narrow_bounds() -> None:
    bvals = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    sig = 0.2 * np.exp(-bvals * 0.015) + 0.8 * np.exp(-bvals * 0.001)
    d_hat, ds_hat, f_hat = fit_segmented_voxel(
        bvals,
        sig,
        bounds_D=(0.0005, 0.002),
        bounds_D_star=(0.010, 0.01001),
        bounds_f=(0.0, 0.9),
    )
    assert np.isfinite(d_hat) and np.isfinite(ds_hat) and np.isfinite(f_hat)
    assert 0.010 <= ds_hat <= 0.01001


def test_sx_03_compute_crlb_singular_fim_no_crash() -> None:
    bvals = np.array([0.0, 50.0, 200.0, 800.0])
    res = compute_crlb(bvals, D=0.001, D_star=0.001, f=0.0, S0=1.0, snr=50.0, reg=0.0)
    assert res["cov"].shape == (3, 3)
    assert np.all(np.isfinite(res["std"]))


def test_sx_05_phantom_snr_and_nex_weights_validation() -> None:
    with pytest.raises(ValueError, match="snr"):
        generate_synthetic_phantom(shape=(4,), snr=float("nan"))
    with pytest.raises(ValueError, match="snr"):
        generate_synthetic_phantom(shape=(4,), snr=float("-inf"))

    bvals = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    with pytest.raises(ValueError, match="nex_weights"):
        evaluate_calibration_aware_scheme(
            bvalues=bvals,
            nex_weights=np.array([1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0]),
            n_cal=10,
            n_test=10,
        )
    with pytest.raises(ValueError, match="nex_weights"):
        evaluate_calibration_aware_scheme(
            bvalues=bvals,
            nex_weights=np.array([1.0, np.inf, 1.0, 1.0, 1.0, 1.0, 1.0]),
            n_cal=10,
            n_test=10,
        )
