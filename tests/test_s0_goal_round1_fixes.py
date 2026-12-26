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
    assert np.isfinite(res["std"][0]) and res["std"][0] > 0.0
    assert np.isinf(res["std"][1]) and np.isinf(res["std"][2])
    assert np.isinf(res["cv_D_star"])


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


def test_sx_10_crlb_singular_and_domain_validation() -> None:
    from sextant_ivim.t2_ivim import compute_t2_ivim_crlb

    bvals = np.array([0.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    te_vals = np.array([60.0, 80.0, 100.0])

    res_f0 = compute_crlb(bvals, D=0.001, D_star=0.02, f=0.0, snr=50.0, reg=0.0)
    assert np.isfinite(res_f0["std"][0]) and res_f0["std"][0] > 0.0
    assert np.isinf(res_f0["std"][1])
    assert np.isfinite(res_f0["std"][2]) and res_f0["std"][2] > 0.0

    res_coll = compute_crlb(bvals, D=0.001, D_star=0.001, f=0.2, snr=50.0, reg=0.0)
    assert np.all(np.isinf(res_coll["std"]))

    res_2d_f0 = compute_t2_ivim_crlb(
        bvals, te_vals, D=0.001, D_star=0.025, f=0.0, T2_p=42.0, T2_t=95.0, snr=50.0, reg=0.0
    )
    assert np.isinf(res_2d_f0["crlb_std"]["D_star"])
    assert np.isinf(res_2d_f0["crlb_std"]["T2_p"])
    assert np.isfinite(res_2d_f0["crlb_std"]["D"])
    assert np.isfinite(res_2d_f0["crlb_std"]["f"])
    assert np.isfinite(res_2d_f0["crlb_std"]["T2_t"])

    for bad_s0 in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="S0"):
            compute_crlb(bvals, D=0.001, D_star=0.02, f=0.15, S0=bad_s0, snr=50.0)
        with pytest.raises(ValueError, match="S0"):
            compute_t2_ivim_crlb(bvals, te_vals, S0=bad_s0, snr=50.0)

    for bad_reg in (-1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="reg"):
            compute_crlb(bvals, D=0.001, D_star=0.02, f=0.15, snr=50.0, reg=bad_reg)
        with pytest.raises(ValueError, match="reg"):
            compute_t2_ivim_crlb(bvals, te_vals, snr=50.0, reg=bad_reg)

