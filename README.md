# `sextantIVIM` (`sextant-ivim`)

**Assumption-free IVIM $D^*$ boundary-railing diagnostics, 2D `(b, TE)` relaxation-compensated fitting, analytical Fisher CRLBs, and NIfTI-1 volumetric estimation (`v1.2.0`).**

[![PyPI version](https://img.shields.io/pypi/v/sextant-ivim.svg)](https://pypi.org/project/sextant-ivim/)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/akarlin3/sextantIVIM/actions/workflows/ci.yml/badge.svg)](https://github.com/akarlin3/sextantIVIM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-PEP%20561-informational.svg)](src/sextant_ivim/py.typed)
[![Docs](https://img.shields.io/badge/docs-IVIMBench%20Hub-indigo.svg)](https://akarlin3.github.io/IVIMBench/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-demo.averynik.org-amber.svg)](https://demo.averynik.org/?mod=ivim)

> **Documentation & Live Sandbox:** [Unified IVIM Documentation (`akarlin3.github.io/IVIMBench`)](https://akarlin3.github.io/IVIMBench/) · [Interactive IVIM Explorer (`demo.averynik.org/?mod=ivim`)](https://demo.averynik.org/?mod=ivim)  
> **Interactive Scenario Presets:** [Healthy Liver](https://demo.averynik.org/?mod=ivim&scenario=healthy_liver) · [High-$D^*$ Wall (Sparse $b$)](https://demo.averynik.org/?mod=ivim&scenario=high_dstar_wall) · [2D Multi-Echo Rescue](https://demo.averynik.org/?mod=ivim&scenario=multi_echo_rescue)

`sextant-ivim` (`v1.2.0`) is an open-source, MIT-licensed Python package (`numpy` + `scipy` core) for quantitative Intravoxel Incoherent Motion (IVIM) and 2D `(b, TE)` diffusion–relaxation MRI analysis:

1. **Assumption-Free Boundary-Railing Diagnostics (`classify_railing`, `bootstrap_railing_ci`)**: Detects per-voxel pseudo-diffusion ($D^*$) collisions against optimizer box constraints without ground-truth parameters or parametric noise assumptions.
2. **Segmented & Simultaneous Bounded NLLS Fitting (`fit_ivim`, `fit_segmented_voxel`, `fit_nlls_voxel`, `IVIMFitResult`)**: Consensus two-step segmented fitting and simultaneous bounded Trust-Region Reflective NLLS across spectra, 2D slices, and 3D/4D volumes.
3. **2D `(b, TE)` Relaxation-Compensated IVIM (`t2_ivim_forward_model`, `fit_t2_ivim`, `compute_t2_ivim_crlb`, `compare_1d_vs_2d_railing`)**: Joint modeling of $(D, D^*, f, T_{2,p}, T_{2,t})$, analytical $5 \times 5$ Fisher Information Matrices, and matched-budget 1D vs. 2D railing comparisons.
4. **Pure-NumPy / `nibabel` NIfTI-1 I/O & Multi-Core CLI (`read_nifti`, `write_nifti`, `fit_volume`, `fit_volume_files`, `sextant-ivim`)**: Built-in 348-byte NIfTI-1 reader/writer (accelerating with `nibabel` when installed) and chunked parallel volumetric processing.

---

## Ecosystem Context (`Diagnose -> Calibrate -> Benchmark`)

- **Stage 1 — [`sextantIVIM` (`sextant-ivim`)](https://github.com/akarlin3/sextantIVIM):** Bounded NLLS fitting, analytical CRLBs, and $D^*$ boundary-railing diagnostics.
- **Stage 2 — [`conformalIVIM` (`conformal-ivim`)](https://github.com/akarlin3/conformalIVIM):** Finite-sample Split, CQR, Mondrian, and online adaptive conformal prediction intervals plus label-free shift monitoring.
- **Stage 3 — [`IVIMBench` (`ivimbench`)](https://github.com/akarlin3/IVIMBench):** OSIPI/DRO phantoms, estimator benchmarking, acquisition design, and clinical decision utility.

---

## 60-Second Installation & Quickstart

```bash
pip install sextant-ivim
```

Optional extras (`nifti` for `nibabel`, `vis` for `matplotlib`, `all`, and `dev`):

```bash
pip install "sextant-ivim[nifti,vis]"
```

Run 1D bounded NLLS fitting, boundary-railing diagnosis, and 2D `(b, TE)` estimation directly in Python:

```python
import numpy as np
from sextant_ivim import (
    GLOBAL_SEED,
    bootstrap_railing_ci,
    classify_railing,
    compute_crlb,
    fit_ivim,
    fit_t2_ivim,
    generate_synthetic_phantom,
    t2_ivim_forward_model,
)

# 1. Generate a synthetic Rician-noisy IVIM slice and diagnose NLLS boundary railing
phantom = generate_synthetic_phantom(
    D=0.001, D_star=0.035, f=0.18, S0=100.0, snr=45.0, noise_type="rician", shape=(8, 8), seed=GLOBAL_SEED
)
fit = fit_ivim(phantom.bvals, phantom.signal, method="nlls", bounds_D_star=(3e-3, 0.10))
rail = classify_railing(fit.D_star, bounds=(3e-3, 0.10), rel_tol=1e-2)
pct, ci_lo, ci_hi = bootstrap_railing_ci(rail["railed_mask"].ravel(), n_boot=2000, seed=GLOBAL_SEED)
print(f"Median D: {np.median(fit.D):.5f} mm^2/s | Railed: {pct:.1f}% (95% CI [{ci_lo:.1f}%, {ci_hi:.1f}%])")

# 2. Check exact analytical CRLB relative uncertainty
crlb = compute_crlb(phantom.bvals, D=0.001, D_star=0.035, f=0.18, snr=45.0)
print(f"Analytical CRLB CV(D*): {crlb['cv_D_star']:.3f}")

# 3. 2D (b, TE) relaxation-compensated IVIM fit
bvals = np.array([0.0, 20.0, 50.0, 120.0, 300.0, 800.0])
te_vals = np.array([50.0, 80.0, 110.0])
sig_2d = t2_ivim_forward_model(bvals, te_vals, D=1.1e-3, D_star=85.0e-3, f=0.16, T2_p=150.0, T2_t=45.0)
fit_2d = fit_t2_ivim(sig_2d, b_values=bvals, te_values=te_vals)
print(f"2D fit -> D*={fit_2d.D_star:.4f}, T2_p={fit_2d.T2_p:.1f} ms, T2_t={fit_2d.T2_t:.1f} ms")
```

### Command-Line Interface (`sextant-ivim`)

```bash
# Deterministic Stage 1 audit report
sextant-ivim audit --seed 42 --snr 65.0 --n-voxels 48

# 1D vs. 2D (b, TE) boundary-railing & 5x5 CRLB demo
sextant-ivim demo --n-trials 64 --snr 65.0 --seed 20260613

# Volumetric 1D or 2D NIfTI parameter mapping
sextant-ivim fit-volume --dwi dwi_4d.nii.gz --bval dwi.bval --te dwi.te --n-jobs 4 --out ivim_maps/
```

---

## Mathematical Formulation

### 1. Bi-Exponential 1D IVIM & 2D `(b, TE)` Diffusion–Relaxation Models

In 1D single-echo IVIM diffusion MRI, signal attenuation at diffusion weighting $b \ge 0$ ($\text{s/mm}^2$) separates parenchymal tissue diffusion ($D$) from microvascular pseudo-diffusion ($D^* > D$):

$$
S(b) = S_0 \left[ f \exp(-b D^*) + (1 - f) \exp(-b D) \right]
$$

When microvascular blood and parenchymal tissue differ in transverse relaxation times ($T_{2,p} \ne T_{2,t}$, in $\text{ms}$), acquiring multi-echo $(b, \text{TE})$ schedules enables joint relaxation-compensated estimation:

$$
S(b, \text{TE}) = S_0 \left[ f \exp(-b D^*) \exp(-\text{TE}/T_{2,p}) + (1 - f) \exp(-b D) \exp(-\text{TE}/T_{2,t}) \right]
$$

At a single echo time $\text{TE}$, 1D IVIM conflates $f$ with differential $T_2$ decay:

$$
f_{\text{app}}(\text{TE}) = \frac{f \exp(-\text{TE}/T_{2,p})}{f \exp(-\text{TE}/T_{2,p}) + (1 - f) \exp(-\text{TE}/T_{2,t})}
$$

Joint 2D $(b, \text{TE})$ fitting resolves $(T_{2,p}, T_{2,t})$, eliminates echo-time bias in $f$, and stabilizes $D^*$ estimation in sparse or high-$D^*$ regimes.

### 2. Boundary-Railing Diagnostic

In 2D $(b, \text{TE})$ IVIM, the analytical $5 \times 5$ Fisher Information Matrix over $\theta = (D, D^*, f, T_{2,p}, T_{2,t})$ is $\mathcal{I}(\theta) = \sigma^{-2} J^\top J$. Where $\partial S / \partial D^* \to 0$, bounded optimizers slide until reaching a box constraint:

$$
\min\!\left( |\hat{D}^* - D^*_{\min}|, \; |\hat{D}^* - D^*_{\max}| \right) \le \varepsilon_{\text{rel}} \left( D^*_{\max} - D^*_{\min} \right)
$$

---

## Deterministic Numerical Benchmarks

Reproduce the 7-task benchmark suite (seed `20260613`):

```bash
python benchmarks/run_benchmarks.py
```

| Benchmark Task | Input Scale | Error Metric | Tolerance | Status |
| :--- | :--- | :--- | ---: | :---: |
| Segmented IVIM Fit (1D noise-free) | `1 voxel x 12 b` | Rel. Error (`D`) | `<= 2.0e-02` | **PASS** |
| Simultaneous Bounded NLLS (1D noise-free) | `1 voxel x 12 b` | Max Rel. Error (`D, D*, f`) | `<= 1.0e-04` | **PASS** |
| Segmented IVIM Batch (Rician SNR=60) | `256 voxels x 12 b` | Median Rel. Error (`D`) | `<= 5.0e-02` | **PASS** |
| Simultaneous NLLS Batch (Rician SNR=60) | `128 voxels x 12 b` | Median Abs. Error (`f`) | `<= 2.5e-02` | **PASS** |
| 2D Multi-Zone Spatial Phantom (SNR=80) | `16x16 slice x 12 b` | Median Voxel Rel. Error (`D`) | `<= 6.0e-02` | **PASS** |
| Analytical Jacobian & CRLB Fisher Matrix | `1,000 evaluations` | Scaling Invariant `|ratio - 2|` | `<= 1.0e-12` | **PASS** |
| Calibration Ruler + 5,000-Bootstrap CI | `5,000 vox / 5,000 boot` | Expected Calibration Error | `<= 1.5e-02` | **PASS** |

---

## Citation

If you use `sextant-ivim` in your research, please cite the companion publication and software metadata ([`CITATION.cff`](CITATION.cff)):

```bibtex
@article{karlin2026sextantivim,
  author  = {Karlin, Avery},
  title   = {Boundary-railing of conventional NLLS fits as an assumption-free pseudo-diffusion identifiability diagnostic in IVIM MRI},
  journal = {NMR in Biomedicine},
  year    = {2026},
  doi     = {10.1002/nbm.70467}
}
```

- **Author:** Avery Karlin ([ORCID: 0000-0003-3848-6782](https://orcid.org/0000-0003-3848-6782))
- **DOI:** [`10.1002/nbm.70467`](https://doi.org/10.1002/nbm.70467)

## License

Released under the [MIT License](LICENSE).
