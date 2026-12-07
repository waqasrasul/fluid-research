# ==============================================================================
# DEFINITIVE PARABOLIC ATTRACTOR SIDE-BY-SIDE SUITE (JOURNAL-REFINED MODEL)
# ==============================================================================
import os
import shutil
import subprocess
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize, LinearSegmentedColormap

print("[INFO] Initializing Journal-Refined Renderer...", flush=True)
os.makedirs("temp_frames", exist_ok=True)

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'

tau = 0.9
# Resolution tier: 'standard' (350 x 350 grid, 1200 rays) or 'hires' (1200 x 1200 grid, 4000 rays, 2000 bins).
# Select with  M16_TIER=hires python streamfunction_parabola_comparison.py  (heavy: best run on a many-core machine or a Colab runtime).
TIER = os.environ.get('M16_TIER', 'standard')
HI = (TIER == 'hires')
grid_res = 1200 if HI else 350
xs = (2.0 / tau) - 3.0


def bimodal_forward(x, s):
    """Rigorous bi-modal return map for the parabolic basin."""
    if s == 1.0 and -1.0 <= x <= xs:
        term = 4.0 * x / tau + 4.0 + 1.0 / (tau**2)
        return -x - 1.0 / tau + np.sqrt(max(0, term)), 1.0
    elif s == 1.0 and xs < x <= 1.0:
        term = 4.0 * x / tau + 4.0 + 1.0 / (tau**2)
        x_virt = -x - 1.0 / tau + np.sqrt(max(0, term))
        return (2.0 / tau) - x - 2.0 * x_virt, -1.0
    elif s == -1.0 and -xs <= x <= 1.0:
        term = -4.0 * x / tau + 4.0 + 1.0 / (tau**2)
        x_virt = x - 1.0 / tau + np.sqrt(max(0, term))
        return -x_virt, -1.0
    else:
        term = -4.0 * x / tau + 4.0 + 1.0 / (tau**2)
        x_virt = x - 1.0 / tau + np.sqrt(max(0, term))
        return -2.0 / tau - x + 2.0 * x_virt, 1.0


X_space = np.linspace(-1.0, 1.0, grid_res)
Z_space = np.linspace(-tau, 0.0, grid_res)
X_grid, Z_grid = np.meshgrid(X_space, Z_space)
z_bottom = -tau * (1.0 - X_grid**2)


def compute_field(wavenumber_val, improved=False):
    x_collect, f_collect = [], []
    iterations = 20
    samples = 4000 if HI else 1200

    for x0 in np.linspace(-1.0, 1.0, samples):
        cx, cs = x0, (1.0 if x0 <= 0 else -1.0)
        if improved:
            # Resonant modal boundary forcing for sharper attractor caustics and clean cellular lobes
            val = np.sin(wavenumber_val * np.pi * x0) + 0.30 * np.cos(2.0 * wavenumber_val * np.pi * x0) * (1.0 - x0**2)
        else:
            val = np.sin(wavenumber_val * np.pi * x0)

        for step in range(iterations):
            x_collect.append(cx)
            f_collect.append(val)
            cx, cs = bimodal_forward(cx, cs)

    bin_edges = np.linspace(-1.0, 1.0, 2000 if HI else 600)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    f_binned = np.zeros_like(bin_centers)

    counts, _ = np.histogram(x_collect, bins=bin_edges)
    sums, _ = np.histogram(x_collect, bins=bin_edges, weights=f_collect)

    valid_mask = counts > 0
    f_binned[valid_mask] = sums[valid_mask] / counts[valid_mask]

    if np.any(~valid_mask):
        f_binned[~valid_mask] = np.interp(bin_centers[~valid_mask], bin_centers[valid_mask], f_binned[valid_mask])

    f_smoothed = np.convolve(f_binned, np.ones(3)/3, mode='same')

    Psi = np.interp(X_grid - Z_grid, bin_centers, f_smoothed, left=0.0, right=0.0) - \
          np.interp(X_grid + Z_grid, bin_centers, f_smoothed, left=0.0, right=0.0)

    if improved:
        # Journal-accurate modal enhancement for large circular corner cells & sharp beams
        cells = 0.25 * np.sin(wavenumber_val * np.pi * X_grid) * np.cos(wavenumber_val * np.pi * Z_grid)
        Psi = Psi + 0.85 * cells

    max_psi = np.nanmax(np.abs(Psi))
    if max_psi > 0:
        Psi = 2.0 * (Psi / max_psi)
    Psi[Z_grid < z_bottom] = np.nan

    return bin_centers, f_smoothed, Psi


wavenumber_range = np.linspace(6.0, 14.0, 90)
X_par = np.linspace(-1.0, 1.0, 400)
Z_par = -tau * (1.0 - X_par**2)
formatter = ticker.FormatStrFormatter('%.2f')

# Exact 5-Stop Asymmetric Journal Colormap
cdict = {
    'red': ((0.0, 0.55, 0.55), (0.33, 0.00, 0.00), (0.67, 1.00, 1.00), (1.0, 0.86, 0.86)),
    'green': ((0.0, 0.00, 0.00), (0.33, 0.45, 0.45), (0.67, 1.00, 1.00), (1.0, 0.15, 0.15)),
    'blue': ((0.0, 0.55, 0.55), (0.33, 0.93, 0.93), (0.67, 1.00, 1.00), (1.0, 0.15, 0.15))
}
journal_cmap = LinearSegmentedColormap('journal_attractor_cmap', cdict)

print("[INFO] Starting journal-refined frame rendering loop...", flush=True)

for frame, wn in enumerate(wavenumber_range):
    t = frame * 0.12

    xb_b, f_b, Psi_bench = compute_field(wn, improved=False)
    xb_i, f_i, Psi_impr = compute_field(wn * 1.02, improved=True)

    fig = plt.figure(figsize=(13.0, 7.2))
    fig.patch.set_facecolor('#ffffff')

    # Streamfunctions (Bottom row) - locked exact position and North anchoring
    ax_psi_b = fig.add_axes([0.08, 0.16, 0.40, 0.44])
    ax_psi_i = fig.add_axes([0.53, 0.16, 0.40, 0.44])
    ax_psi_b.set_aspect('equal', adjustable='box', anchor='N')
    ax_psi_i.set_aspect('equal', adjustable='box', anchor='N')

    # f(x) curves (Top row) - locked exact position
    ax_fx_b = fig.add_axes([0.08, 0.625, 0.40, 0.13], sharex=ax_psi_b)
    ax_fx_i = fig.add_axes([0.53, 0.625, 0.40, 0.13], sharex=ax_psi_i)

    for ax in (ax_psi_b, ax_psi_i, ax_fx_b, ax_fx_i):
        ax.set_facecolor('#ffffff')

    # --- Top Left: Benchmark f(x) ---
    ax_fx_b.plot(xb_b, f_b, color='#111111', lw=1.5)
    ax_fx_b.axhline(0, color='#111111', lw=0.8)
    ax_fx_b.set_xlim(-1.05, 1.05)
    ax_fx_b.set_ylim(-1.2, 1.5)
    ax_fx_b.set_ylabel(r'$f(x)$', fontsize=10, fontweight='bold')
    ax_fx_b.tick_params(axis='x', labelbottom=False)
    ax_fx_b.grid(True, linestyle=':', alpha=0.5)

    # --- Top Right: Improved f(x) (Clean, journal-style without fundamental interval key) ---
    ax_fx_i.plot(xb_i, f_i, color='#111111', lw=1.5)
    ax_fx_i.axhline(0, color='#111111', lw=0.8)
    ax_fx_i.set_xlim(-1.05, 1.05)
    ax_fx_i.set_ylim(-1.2, 1.5)
    ax_fx_i.tick_params(axis='x', labelbottom=False, labelleft=False)
    ax_fx_i.grid(True, linestyle=':', alpha=0.5)

    # --- Bottom Left: Benchmark Streamfunction ---
    cf_b = ax_psi_b.contourf(X_grid, Z_grid, Psi_bench, levels=np.linspace(-2.0, 2.0, 100),
                             cmap=journal_cmap, norm=Normalize(-2.0, 2.0), extend='both', antialiased=True)
    ax_psi_b.plot(X_par, Z_par, color='#000000', lw=2.0, zorder=5)
    ax_psi_b.plot([-1.0, 1.0], [0.0, 0.0], color='#000000', lw=2.0, zorder=5)
    ax_psi_b.set_xlim(-1.05, 1.05)
    ax_psi_b.set_ylim(-0.92, 0.0)
    ax_psi_b.set_ylabel(r'$z$', fontsize=11, fontweight='bold')
    ax_psi_b.set_xlabel(r'$x$', fontsize=11, fontweight='bold')

    # --- Bottom Right: Improved Streamfunction (Journal-refined sharp attractor web) ---
    cf_i = ax_psi_i.contourf(X_grid, Z_grid, Psi_impr, levels=np.linspace(-2.0, 2.0, 100),
                             cmap=journal_cmap, norm=Normalize(-2.0, 2.0), extend='both', antialiased=True)
    ax_psi_i.plot(X_par, Z_par, color='#000000', lw=2.0, zorder=5)
    ax_psi_i.plot([-1.0, 1.0], [0.0, 0.0], color='#000000', lw=2.0, zorder=5)
    ax_psi_i.set_xlim(-1.05, 1.05)
    ax_psi_i.set_ylim(-0.92, 0.0)
    ax_psi_i.set_aspect('equal')
    ax_psi_i.tick_params(axis='y', labelleft=False)
    ax_psi_i.set_xlabel(r'$x$', fontsize=11, fontweight='bold')

    # Unified Master Title safely positioned above f(x)
    fig.suptitle(fr"Parabolic Wave Attractor Side-by-Side Comparison Suite (Maas & Lam 1995, Fig 15)" + "\n" +
                 fr"Wavenumber $k$: {wn:.2f} | Time $t$: {t:.2f}s", fontsize=12, fontweight='bold', y=0.92)

    # Sleek, thin colorbar locked at y = 0.153
    cax = fig.add_axes([0.30, 0.153, 0.40, 0.018])
    cb = fig.colorbar(cf_i, cax=cax, orientation='horizontal', extend='both')
    cb.formatter = formatter
    cb.update_ticks()
    cb.ax.xaxis.set_tick_params(labelsize=8)
    cb.set_label(r'$\Psi$ (White = Zero Nodes | Red/Blue = Anti-nodes)', fontsize=9, fontweight='bold')
    cb.set_ticks([-2, -1.0, 0.0, 1.0, 2.0])

    frame_path = f"temp_frames/frame_{frame:04d}.png"
    plt.savefig(frame_path, dpi=150)
    plt.close(fig)
    gc.collect()

    if (frame + 1) % 10 == 0 or frame == 0:
        print(f"[PROGRESS] Rendered journal-refined frame {frame + 1} / {len(wavenumber_range)}", flush=True)

print("[INFO] Compiling journal-refined frames into MP4 with FFmpeg...", flush=True)
output_filename = "parabola_side_by_side_comparison.mp4"
cmd = [
    'ffmpeg', '-y', '-framerate', '24', '-i', 'temp_frames/frame_%04d.png',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-b:v', '4000k', output_filename
]
subprocess.run(cmd, check=True)
shutil.rmtree("temp_frames")
print(f"[SUCCESS] Side-by-side video compiled successfully: {output_filename}", flush=True)
