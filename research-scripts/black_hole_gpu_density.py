# Author: Waqas Rasul
# High-density companion run for Module 09 (Hyper-Dense Orbiting Haze & Event Horizon Ring).
# Same Keplerian orbit + elastic shear + inward drift as black_hole_dot_plot.py, but with ~400,000 particles
# accumulated into a density image instead of drawn as scatter dots. The array maths uses `xp`, which is CuPy on a
# GPU (Colab T4/L4/A100: set N_PARTICLES to 2_000_000 or more) and NumPy otherwise, so the identical file runs on both.
import argparse, os, sys, time
import numpy as np
try:
    import cupy as xp
    ON_GPU = True
except Exception:
    xp = np
    ON_GPU = False
import matplotlib
matplotlib.use('Agg')
from matplotlib import cm
from scipy.ndimage import gaussian_filter
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--particles', type=int, default=400_000)
ap.add_argument('--steps', type=int, default=320)
ap.add_argument('--every', type=int, default=5, help='save every n-th step')
ap.add_argument('--px', type=int, default=700, help='image size in pixels')
ap.add_argument('--out', default='generated_media/black_hole_gpu_frames')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

RH, SPAWN, ZOOM = 0.75, 8.5, 4.5
N0 = args.particles
inflow = int(round(45 * N0 / 12000))          # same relative inflow as the 12,000-particle script
rng = np.random.default_rng(2026)
x = rng.uniform(-SPAWN, SPAWN, N0); y = rng.uniform(-SPAWN, SPAWN, N0)
keep = np.hypot(x, y) > RH + 0.04
x, y = xp.asarray(x[keep]), xp.asarray(y[keep])
print(f"[INFO] backend = {'CuPy (GPU)' if ON_GPU else 'NumPy (CPU)'}  particles = {len(x):,}", flush=True)

cmap = matplotlib.colormaps['inferno']
def render(x, y, k):
    r = xp.hypot(x, y)
    prox = 0.2 + 0.8 * xp.clip((SPAWN - r) / (SPAWN - RH), 0, 1)
    m = (xp.abs(x) < ZOOM) & (xp.abs(y) < ZOOM)
    xi = ((x[m] + ZOOM) / (2 * ZOOM) * args.px).astype(xp.int32)
    yi = ((ZOOM - y[m]) / (2 * ZOOM) * args.px).astype(xp.int32)
    xi = xp.clip(xi, 0, args.px - 1); yi = xp.clip(yi, 0, args.px - 1)
    idx = yi * args.px + xi
    dens = xp.bincount(idx, minlength=args.px * args.px).reshape(args.px, args.px)
    heat = xp.bincount(idx, weights=prox[m], minlength=args.px * args.px).reshape(args.px, args.px)
    if ON_GPU: dens, heat = dens.get(), heat.get()
    dens = dens.astype(np.float32); heat = heat.astype(np.float32)
    glow = gaussian_filter(dens, 2.0) + 0.6 * gaussian_filter(dens, 7.0)
    v = np.log1p(glow * (400_000 / N0) * 5.5) / np.log1p(14.0)
    v = np.clip(v, 0, 1) ** 1.1
    mean_prox = np.where(dens > 0, heat / np.maximum(dens, 1), 0.3)
    mean_prox = gaussian_filter(mean_prox, 1.5)
    rgb = cmap(np.clip(v * (0.75 + 0.45 * mean_prox), 0, 1))[:, :, :3]
    rgb = rgb * np.clip(v * 2.2, 0, 1)[:, :, None]
    # black event horizon and thin photon-ring glow
    yy, xx = np.mgrid[0:args.px, 0:args.px]
    rr = np.hypot((xx + 0.5) / args.px * 2 * ZOOM - ZOOM, ZOOM - (yy + 0.5) / args.px * 2 * ZOOM)
    ring = np.exp(-((rr - RH * 1.04) / 0.07) ** 2) * 0.55
    rgb = np.clip(rgb + ring[:, :, None] * np.array([1.0, 0.62, 0.25]), 0, 1)
    rgb[rr < RH] = 0
    bg = np.array([2, 2, 5]) / 255.0
    rgb = np.maximum(rgb, bg)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(os.path.join(args.out, f'f{k:02d}.jpg'), quality=84)

t0 = time.time(); k = 0
for step in range(args.steps):
    wall = rng.integers(0, 4, inflow)
    nx = np.where(wall == 0, -SPAWN, np.where(wall == 1, SPAWN, rng.uniform(-SPAWN, SPAWN, inflow)))
    ny = np.where(wall == 2, -SPAWN, np.where(wall == 3, SPAWN, rng.uniform(-SPAWN, SPAWN, inflow)))
    x = xp.concatenate([x, xp.asarray(nx)]); y = xp.concatenate([y, xp.asarray(ny)])
    r = xp.hypot(x, y); a = xp.arctan2(y, x)
    a += (1.2 / r ** 1.5 + 0.14 / xp.maximum(r - RH, 0.025)) * 0.04
    r -= 0.010 * (1.2 / r ** 0.75) * xp.clip((r - RH) / 0.3, 0.15, 1.0)
    ok = r >= RH
    x, y = (r * xp.cos(a))[ok], (r * xp.sin(a))[ok]
    if step % args.every == 0:
        render(x, y, k); k += 1
    if (step + 1) % 40 == 0:
        print(f"step {step + 1}/{args.steps}  particles {len(x):,}  {time.time() - t0:.1f}s", flush=True)
print(f"[SUCCESS] {k} frames written to {args.out}", flush=True)
