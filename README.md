# Fluid dynamics, wave attractors and quantum computation: open research code

Computational research by Waqas Rasul (MSc Applied Mathematics, Leeds; BSc Mathematics, Nottingham Trent).
Live site: https://waqasrasul.github.io/fluid-research/

13 modules (Module 09 now has a GPU-class run; Module 07 has a custom pebble option; Module 10 has selectable colour schemes) in six sections. Each module has its real Python source in `research-scripts/` (also viewable and downloadable on the site with "Inspect .py" / "Download").

| Section | Contents |
|---|---|
| Wave attractors | parabola suite, Fig. 10 limit cycle, Fig. 11 bifurcation scan and Lyapunov exponents, Fig. 9 fractal zoom, trapezoidal convergence landscape (Fig. 2), half-trapezoid and trapezoid stream functions, lensing grids, caustic 4-panel |
| Water waves | wave dispersion, two-wave interference, single/twin-pebble 3D, 2x2 / 2x4 scenario matrices, extended settle |
| Double diffusion | salt fingers: one pseudo-spectral solver (`salt_finger_solver.py`, also developed at github.com/waqasrasul/salt-finger-sim-test) with salinity, temperature and vorticity views; earlier versions are kept in `research-scripts/archive/` |
| Black holes | orbiting haze and event-horizon ring |
| Quantum computation | Shor's algorithm |
| Speech and AI | live speech-to-text tool (runs in the browser) and the faster-whisper transcription script |

### How it works: 
A static page. Interactive modules compute in the browser. Heavy simulations were rendered once from the real scripts and stored as image frames in `assets/`, so visitors never need Python, a GPU or Colab. **The `assets/` folder must be deployed next to `index.html`.**

AI & LLM assistance: Large language models assisted with drafting, testing, and documenting parts of the scientific Python solvers and interactive web components in this repository. All mathematical formulations, numerical simulations, and final verification were conducted and reviewed by the author.

Run any script locally: `pip install numpy matplotlib` (plus `ffmpeg` for video scripts), then `python research-scripts/<file>.py`.

Licence: MIT.
