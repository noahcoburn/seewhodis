---
trigger: always_on
---

# Testing & Verification Rules

- **Deterministic, Self-Contained Unit Tests**: Every test in `tests/` must run offline without network access, external datasets, or local checkpoint paths. Use synthetic PyTorch modules, temporary directories (`tmp_path`), and fixed random seeds.
- **Headless Rendering**: Tests and rendering code must use `matplotlib` non-interactive `Agg` (`matplotlib.figure.Figure` + `FigureCanvasAgg`) and never depend on a GUI display or `pyplot` global state.
- **Required Mathematical Invariants**:
  - `test_jlens.py` must verify exact Jacobian recovery ($\|\bar{J}_l - W\|_\infty < 10^{-5}$) and 100% zero-continuation cosine agreement on a synthetic linear-projection network.
  - `test_layercam.py` must verify single-backward-pass extraction and contrastive confuser suppression (`FinerDiffObjective` with $\alpha > 0$ vs. $\alpha = 0$).
  - `test_contracts.py` must verify both valid bundles and explicit `BundleValidationError` failures on malformed manifests or missing files.
- **Post-Change Verification**: After any code edit, run `pytest -v` (and `ruff check src tests` when `ruff` is installed) and confirm all checks pass before reporting completion.
