# Fluid Research — Module Verification & Fix Board

Coordination board for mathematical audits and fixes across `index.html` and `research-scripts/`.
See also `REMAINING.md` for longer-term script/asset backlog items.

| Module | File / Source Script | Status | Owner / Branch | Notes |
|---|---|---|---|---|
| **Module 16** — Parabola Stream Function | `index.html` (`id: 'm16'`), `research-scripts/streamfunction_parabola_comparison.py`, `assets/data/m16.json` | **In Review (PR open — do not merge)** | Grok Bot (`fix/module-16-fx-streamfunction`) | Fix `f(x)` chart (replace fabricated even-symmetric `evalFx` with exact `streamfunction_parabola_comparison.py` / `m16.json` forcing profile, align x-axis `[-1.05, 1.05]`) and fix streamfunction cells (enforce `eq: true` 1:1 aspect ratio, remove unphysical vertical `x = 0` & miscalculated `(0,0)` cell dividers, use exact Maas & Lam 1995 `τ = 0.9` closed-form attractor and critical-slope separatrices). |
| **Module 23** — Caustic 4-Panel Suite | `index.html` (`id: 'm23'`), `research-scripts/attractor_caustic_4panel.py`, `assets/data/m23.json`, `assets/data/m23_bench.json` | **Queued (next)** | Unclaimed | Audit custom `drawBenchFx` / live analytical 4-panel caustic solver in `index.html` against `attractor_caustic_4panel.py` and `m23.json` / `m23_bench.json`. |
