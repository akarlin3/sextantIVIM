"""Automated pytest suite for sextant_ivim fitting and synthetic phantom recovery."""
from __future__ import annotations

import numpy as np
import pytest

from sextant_ivim import (
    IVIMFitResult,
    SyntheticPhantom,
    classify_railing,
    fit_ivim,
    generate_synthetic_phantom,
)


def test_fit_ivim_recovers_clean_1d_ground_truth():
    """Verify fit_ivim() recovers (D=0.001, D_star=0.02, f=0.15) on a noise-free 1D curve."""
    d_true = 0.001
    d_star_true = 0.02
    f_true = 0.15

    phantom = generate_synthetic_phantom(
        D=d_true,
        D_star=d_star_true,
        f=f_true,
        S0=1.0,
        snr=None,
        noise_type="none",
    )

    for method in ("segmented", "nlls"):
        res = fit_ivim(phantom.bvals, phantom.signal, method=method, b_thresh=200.0)
        assert isinstance(res, IVIMFitResult)
        assert np.isclose(res.D, d_true, rtol=0.02, atol=5e-5)
        assert np.isclose(res.D_star, d_star_true, rtol=0.05, atol=1e-3)
        assert np.isclose(res.f, f_true, rtol=0.05, atol=1e-2)
        assert res.railed_mask is False


@pytest.mark.parametrize("noise_type", ["rician", "gaussian"])
def test_fit_ivim_recovers_noisy_1d_and_2d_phantom(noise_type: str):
    """Verify fit_ivim() recovers (D=0.001, D_star=0.02, f=0.15) under Rician & Gaussian noise."""
    d_true = 0.001
    d_star_true = 0.02
    f_true = 0.15

    phantom = generate_synthetic_phantom(
        D=d_true,
        D_star=d_star_true,
        f=f_true,
        S0=100.0,
        snr=60.0,
        noise_type=noise_type,
        shape=(8, 8),
        seed=20260613,
    )
    assert isinstance(phantom, SyntheticPhantom)
    assert phantom.signal.shape == (8, 8, phantom.bvals.size)

    res = fit_ivim(phantom.bvals, phantom.signal, method="segmented", b_thresh=200.0)
    assert res.D.shape == (8, 8)
    assert res.D_star.shape == (8, 8)
    assert res.f.shape == (8, 8)

    # Median across the 2D phantom recovers the ground-truth parameters within tolerance
    assert np.isclose(float(np.median(res.D)), d_true, rtol=0.08, atol=1e-4)
    assert np.isclose(float(np.median(res.D_star)), d_star_true, rtol=0.20, atol=4e-3)
    assert np.isclose(float(np.median(res.f)), f_true, rtol=0.15, atol=2.5e-2)


def test_fit_ivim_result_interfaces_and_unpacking():
    """Verify attribute access, dict lookup, tuple unpacking, and NIfTI-like image inputs."""
    phantom = generate_synthetic_phantom(
        D=0.001,
        D_star=0.02,
        f=0.15,
        snr=80.0,
        noise_type="gaussian",
        seed=7,
    )
    res = fit_ivim(phantom)
    d_hat, ds_hat, f_hat = res

    assert np.isclose(d_hat, res["D"])
    assert np.isclose(ds_hat, res["D_star"])
    assert np.isclose(f_hat, res["f"])
    assert np.isclose(d_hat, 0.001, rtol=0.08, atol=1e-4)
    assert np.isclose(ds_hat, 0.02, rtol=0.20, atol=4e-3)
    assert np.isclose(f_hat, 0.15, rtol=0.15, atol=2.5e-2)


def test_fit_ivim_nifti_like_and_mask_support():
    """Verify fit_ivim() accepts NIfTI-like image objects and spatial ROI masks."""
    class DummyNifti:
        def __init__(self, data: np.ndarray, affine: np.ndarray):
            self._data = data
            self.affine = affine

        def get_fdata(self) -> np.ndarray:
            return self._data

    phantom = generate_synthetic_phantom(
        D=0.001,
        D_star=0.02,
        f=0.15,
        snr=None,
        shape=(4, 4),
    )
    vol_4d = phantom.signal[:, :, None, :]  # (4, 4, 1, N_b)
    mask_3d = np.zeros((4, 4, 1), dtype=bool)
    mask_3d[1:3, 1:3, 0] = True

    nifti_obj = DummyNifti(vol_4d, np.eye(4))
    res = fit_ivim(phantom.bvals, nifti_obj, mask=mask_3d)

    assert res.D.shape == (4, 4, 1)
    assert np.isnan(res.D[0, 0, 0])
    assert np.isclose(res.D[1, 1, 0], 0.001, rtol=0.02, atol=5e-5)
    assert np.isclose(res.D_star[1, 1, 0], 0.02, rtol=0.05, atol=1e-3)
    assert np.isclose(res.f[1, 1, 0], 0.15, rtol=0.05, atol=1e-2)


def test_classify_railing_flags_bound_hits():
    """Verify boundary-railing classification flags lower and upper D* bound hits."""
    dstar = np.array([3e-3, 0.02, 0.15], dtype=float)
    rail = classify_railing(dstar, bounds_D_star=(3e-3, 0.15), rel_tol=1e-2)
    assert list(rail["lower_mask"]) == [True, False, False]
    assert list(rail["upper_mask"]) == [False, False, True]
    assert list(rail["railed_mask"]) == [True, False, True]


def test_keyword_aliases_on_fit_ivim_and_classify_railing():
    """Verify ergonomic keyword aliases b_values/signals and bounds work cleanly."""
    ph = generate_synthetic_phantom(D=0.001, D_star=0.02, f=0.15, snr=None)
    res = fit_ivim(b_values=ph.bvals, signals=ph.signal, method="nlls")
    assert np.isclose(res.D, 0.001, rtol=0.05)
    rail = classify_railing(np.array([0.003, 0.02, 0.15]), bounds=(0.003, 0.15))
    assert list(rail["railed_mask"]) == [True, False, True]


@pytest.mark.parametrize("method", ["nlls", "segmented"])
def test_fit_ivim_and_volume_recover_s0_when_bmin_positive(method: str):
    """Verify issue #3: S0 is extrapolated/fitted back to b=0 when b_min > 0."""
    from sextant_ivim import fit_volume, ivim_forward_model

    b = np.array([20.0, 50.0, 100.0, 200.0, 400.0, 600.0, 800.0], dtype=np.float64)
    sig = ivim_forward_model(b, D=0.001, D_star=0.05, f=0.25, S0=1000.0)
    assert sig[0] < 850.0

    res_1d = fit_ivim(b, sig, method=method, b_thresh=200.0)
    assert np.isclose(res_1d.S0, 1000.0, rtol=0.02)

    sig_2d = np.tile(sig, (2, 2, 1))
    res_2d = fit_ivim(b, sig_2d, method=method, b_thresh=200.0)
    assert np.allclose(res_2d.S0, 1000.0, rtol=0.02)

    vol_4d = np.tile(sig, (2, 2, 1, 1))
    res_vol = fit_volume(vol_4d, b, mode="1d", method=method, b_thresh=200.0, n_jobs=1)
    assert np.allclose(res_vol.S0, 1000.0, rtol=0.02)


def test_nlls_enforces_d_star_ge_d_on_overlapping_bounds():
    """Verify issue #2: 1D NLLS never returns compartment label-switched D > D_star."""
    from sextant_ivim import ivim_forward_model
    from sextant_ivim.fitting import _bounded_lm_3d, fit_nlls_voxel

    b = np.array([0.0, 10.0, 20.0, 40.0, 80.0, 150.0, 250.0, 400.0, 600.0, 800.0], dtype=np.float64)
    lo = np.array([1e-4, 3e-3, 0.0], dtype=np.float64)
    hi = np.array([5e-3, 0.15, 0.99], dtype=np.float64)
    sig_inv = ivim_forward_model(b, D=0.0045, D_star=0.0032, f=0.45, S0=1.0)
    est = _bounded_lm_3d(b, sig_inv, x0=np.array([0.0045, 0.0032, 0.45]), lo=lo, hi=hi, s0=1.0)
    assert est[1] >= est[0]
    assert np.allclose(ivim_forward_model(b, est[0], est[1], est[2], 1.0), sig_inv, atol=1e-4)

    rng = np.random.default_rng(42)
    clean = ivim_forward_model(b, D=0.0042, D_star=0.005, f=0.35, S0=1.0)
    for _ in range(50):
        noisy = np.clip(clean + rng.normal(0.0, 0.02, size=b.size), 1e-6, None)
        d_hat, ds_hat, _ = fit_nlls_voxel(b, noisy)
        assert ds_hat >= d_hat

    # Also verify b_min > 0 4D TRF path
    b_pos = b[1:]
    clean_pos = ivim_forward_model(b_pos, D=0.0045, D_star=0.005, f=0.35, S0=500.0)
    for _ in range(25):
        noisy_pos = np.clip(clean_pos + rng.normal(0.0, 10.0, size=b_pos.size), 1e-6, None)
        d_hat, ds_hat, _ = fit_nlls_voxel(b_pos, noisy_pos)
        assert ds_hat >= d_hat


def test_result_containers_mapping_items_and_values():
    """Verify issue #11: IVIMFitResult and SyntheticPhantom .items()/.values() use string keys."""
    phantom = generate_synthetic_phantom(n_voxels=3, seed=7)
    p_items = dict(phantom.items())
    assert list(p_items.keys()) == phantom.keys()
    assert len(phantom.values()) == len(phantom.keys())
    for k, v in zip(phantom.keys(), phantom.values()):
        assert np.array_equal(v, phantom[k]) if isinstance(v, np.ndarray) else v == phantom[k]
    bvals, sig = phantom
    assert np.array_equal(bvals, phantom.bvals)
    assert np.array_equal(sig, phantom.signal)

    fit_res = fit_ivim(phantom.bvals, phantom.signal[0])
    f_items = dict(fit_res.items())
    assert list(f_items.keys()) == fit_res.keys()
    assert len(fit_res.values()) == len(fit_res.keys())
    for k, v in zip(fit_res.keys(), fit_res.values()):
        assert np.array_equal(v, fit_res[k]) if isinstance(v, np.ndarray) else v == fit_res[k]
    d_val, ds_val, f_val = fit_res
    assert (d_val, ds_val, f_val) == (fit_res.D, fit_res.D_star, fit_res.f)
