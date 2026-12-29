"""Deterministic tests for sextant-ivim v1.2.0: AuditAttestation, acquisition scheme, misspecification probe, and canonical DRO bridge."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib.util
import json

import numpy as np
import pytest

from sextant_ivim import (
    AcquisitionSchemeReport,
    AuditAttestation,
    MisspecificationProbeReport,
    compute_report_sha256,
    evaluate_calibration_aware_scheme,
    generate_synthetic_phantom,
    probe_d_misspecification_aliasing,
    run_audit,
)
from sextant_ivim.cli import main as cli_main
import sextant_ivim.phantoms as phantoms_alias


def test_audit_attestation_provenance_and_determinism():
    """Verify AuditAttestation embeds SHA-256 input/report digests and platform fingerprint."""
    rep1 = run_audit(seed=42)
    rep2 = run_audit(seed=42)
    assert rep1.attestation is not None
    assert isinstance(rep1.attestation, AuditAttestation)
    assert rep1.attestation == rep2.attestation

    att = rep1.attestation
    assert len(att.input_sha256) == 64
    assert len(att.report_sha256) == 64
    assert att.report_sha256 == compute_report_sha256(rep1.core_dict())
    assert {"python", "numpy", "scipy"}.issubset(att.platform_fingerprint.keys())

    with pytest.raises(FrozenInstanceError):
        att.input_sha256 = "0" * 64  # type: ignore[misc]

    rep_seed99 = run_audit(seed=99)
    assert rep_seed99.attestation is not None
    assert rep_seed99.attestation.input_sha256 != att.input_sha256
    assert rep_seed99.attestation.report_sha256 != att.report_sha256


def test_canonical_dro_bridge_and_standalone_fallback(monkeypatch: pytest.MonkeyPatch):
    """Verify sextant_ivim.phantoms supports 5 synthetic signal families & clinical schedules with/without ivimbench."""
    for sched_name, expected_len in (("osipi", 12), ("tcga_lihc", 4), ("acrin_6698", 4)):
        ph_opt = phantoms_alias.generate_synthetic_phantom(
            sched_name,
            n_voxels=16,
            snr=35.0,
            seed=42,
            use_canonical_dro=True,
            family="dispersion_gamma",
            organ="liver",
        )
        assert ph_opt.bvals.shape == (expected_len,)
        assert ph_opt.signal.shape == (16, expected_len)

    # Simulate environment without ivimbench installed
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert phantoms_alias.has_ivimbench_phantoms() is False
    for fam in ("biexp", "dispersion_gamma", "dispersion_lognormal", "stretched", "triexp"):
        ph_fb = generate_synthetic_phantom(
            "osipi",
            n_voxels=12,
            snr=40.0,
            seed=42,
            use_canonical_dro=True,
            family=fam,
            organ="liver",
        )
        assert ph_fb.signal.shape == (12, 12)
        assert np.all(np.isfinite(ph_fb.signal))


def test_calibration_aware_scheme_sharpness_and_conditional_gain():
    """Verify calibration-aware NEX scheme achieves post-conformal sharpness gain and high-D* conditional recovery."""
    rep_a = evaluate_calibration_aware_scheme("osipi", nex_weights=None, snr=30.0, seed=42)
    rep_b = evaluate_calibration_aware_scheme("osipi", nex_weights=None, snr=30.0, seed=42)
    assert isinstance(rep_a, AcquisitionSchemeReport)
    assert rep_a == rep_b
    assert np.isclose(sum(rep_a.nex_baseline), sum(rep_a.nex_optimized), atol=1e-9)
    assert rep_a.delta_sharp > 0.0
    assert rep_a.delta_cond > 0.0
    assert rep_a.high_dstar_cov_optimized > rep_a.high_dstar_cov_baseline
    assert rep_a.crlb_wall_invariance_gap <= 0.25


def test_misspecification_marginal_vs_conditional_aliasing(
    capsys: pytest.CaptureFixture[str],
):
    """Verify bi-exponential misspecification preserves marginal D coverage while aliasing conditional strata."""
    rep = probe_d_misspecification_aliasing("osipi", family="dispersion_gamma", snr=40.0, seed=42)
    assert isinstance(rep, MisspecificationProbeReport)
    assert rep.marginal_preserved is True
    assert 0.84 <= rep.marginal_d_coverage <= 0.96
    assert rep.conditional_aliasing_detected is True
    assert abs(rep.high_f_d_bias) > abs(rep.low_f_d_bias)
    assert rep.conditional_coverage_spread > rep.well_specified_conditional_spread

    # CLI subcommands smoke check
    assert cli_main(["scheme-check", "--snr", "30", "--seed", "42", "--json"]) == 0
    v_json = json.loads(capsys.readouterr().out)
    assert v_json["delta_sharp"] == pytest.approx(
        evaluate_calibration_aware_scheme(snr=30.0, seed=42).delta_sharp
    )
    assert v_json["seed"] == 42

    assert cli_main(["misspec-check", "--family", "dispersion_gamma", "--snr", "40", "--seed", "42", "--json"]) == 0
    p_json = json.loads(capsys.readouterr().out)
    assert p_json["marginal_preserved"] is True
    assert p_json["conditional_aliasing_detected"] is True


def test_acquisition_and_misspec_issue7_invariants():
    """Verify issue #7: inf quantiles for rank > n, unsorted b-value strata, and n_cal/n_test checks."""
    from sextant_ivim.acquisition_design import (
        _conformal_quantile_1d,
        _observable_curvature_strata,
    )
    from sextant_ivim.fitting import DEFAULT_BVALS
    from sextant_ivim.phantom import ivim_forward_model
    from sextant_ivim.misspecification_probe import (
        _conformal_quantile,
        _evaluate_conditional_d_coverage,
    )

    scores = np.arange(1.0, 9.0)
    assert np.isinf(_conformal_quantile_1d(scores, 0.10))
    assert np.isinf(_conformal_quantile(scores, 0.10))
    assert np.isinf(_conformal_quantile_1d(np.array([], dtype=np.float64), 0.10))
    assert np.isinf(_conformal_quantile(np.array([], dtype=np.float64), 0.10))
    assert _conformal_quantile_1d(np.arange(1.0, 10.0), 0.10) == pytest.approx(9.0)
    assert _conformal_quantile(np.arange(1.0, 10.0), 0.10) == pytest.approx(9.0)

    b_sorted = np.asarray(DEFAULT_BVALS, dtype=np.float64)
    sig_sorted = ivim_forward_model(b_sorted, np.array([1.0e-3]), np.array([30.0e-3]), np.array([0.2]))
    rev_strata = _observable_curvature_strata(sig_sorted[:, ::-1], b_sorted[::-1])
    sort_strata = _observable_curvature_strata(sig_sorted, b_sorted)
    np.testing.assert_allclose(rev_strata, sort_strata, atol=1e-12)

    with pytest.raises(ValueError, match="n_cal"):
        evaluate_calibration_aware_scheme("osipi", n_cal=0, n_test=10)
    with pytest.raises(ValueError, match="n_test"):
        evaluate_calibration_aware_scheme("osipi", n_cal=10, n_test=2)
    with pytest.raises(ValueError, match="n_cal"):
        probe_d_misspecification_aliasing("osipi", n_cal=0, n_test=10)
    with pytest.raises(ValueError, match="n_test"):
        probe_d_misspecification_aliasing("osipi", n_cal=10, n_test=2)

    # Small valid n_cal/n_test and tied f_te must stay finite rather than emitting NaN
    rep_small = probe_d_misspecification_aliasing("osipi", n_cal=4, n_test=3, seed=7)
    assert np.isfinite(rep_small.marginal_d_coverage)
    assert np.isfinite(rep_small.mid_f_d_coverage)
    sig_tied = np.repeat(sig_sorted, 4, axis=0)
    vals = _evaluate_conditional_d_coverage(
        b_sorted,
        sig_tied,
        sig_tied,
        np.full(4, 1.0e-3),
        np.full(4, 1.0e-3),
        np.full(4, 0.2),
        alpha=0.10,
    )
    assert all(np.isfinite(v) for v in vals)
