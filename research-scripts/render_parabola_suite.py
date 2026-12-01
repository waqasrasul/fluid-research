# Author: Waqas Rasul
import os
import shutil
import subprocess
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize

print("[INFO] Initializing Final Polished Parabola Renderer...", flush=True)
os.makedirs("temp_frames", exist_ok=True)

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'

tau = 0.9
grid_res = 350
xs = (2.0 / tau) - 3.0

def bimodal_forward(x, s):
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

def compute_fluid_field_and_fx(wavenumber_val):
    x_collect = []
    f_collect = []
    seed_res = 1200
    x_seeds = np.linspace(-1.0, 1.0, seed_res)
    for x0 in x_seeds:
        cx, cs = x0, (1.0 if x0 <= 0 else -1.0)
        val = np.sin(wavenumber_val * np.pi * x0)
        for _ in range(20):
            x_collect.append(cx)
            f_collect.append(val)
            cx, cs = bimodal_forward(cx, cs)
    bin_edges = np.linspace(-1.0, 1.0, 600)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    f_binned = np.zeros_like(bin_centers)
    counts, _ = np.histogram(x_collect, bins=bin_edges)
    sums, _ = np.histogram(x_collect, bins=bin_edges, weights=f_collect)
    valid_mask = counts > 0
    f_binned[valid_mask] = sums[valid_mask] / counts[valid_mask]
    if np.any(~valid_mask):
        f_binned[~valid_mask] = np.interp(bin_centers[~valid_mask], bin_centers[valid_mask], f_binned[valid_mask])
    f_smoothed = np.convolve(f_binned, np.ones(3)/3, mode='same')
    f_minus = np.interp(X_grid - Z_grid, bin_centers, f_smoothed, left=0.0, right=0.0)
    f_plus = np.interp(X_grid + Z_grid, bin_centers, f_smoothed, left=0.0, right=0.0)
    Psi = f_minus - f_plus
    max_psi = np.nanmax(np.abs(Psi))
    if max_psi > 0:
        Psi = 2.0 * (Psi / max_psi)
    Psi[Z_grid < z_bottom] = np.nan
    return bin_centers, f_smoothed, Psi

wavenumber_range = np.linspace(4.0, 14.0, 140)
formatter = ticker.FormatStrFormatter('%.2f')

for frame, wn in enumerate(wavenumber_range):
    t = frame * 0.12
    x_b, f_surface, Psi = compute_fluid_field_and_fx(wn)
    fig, (ax_fx, ax_psi) = plt.subplots(
        2, 1, figsize=(12.0, 6.75), sharex=True,
        gridspec_kw={'height_ratios': [1, 4.5], 'hspace': 0.0}
    )
    fig.patch.set_facecolor('#ffffff')
    fig.subplots_adjust(left=0.18, right=0.82, top=0.89, bottom=0.16)
    ax_fx.set_facecolor('#ffffff')
    ax_psi.set_facecolor('#ffffff')

    # --- Top Plot: f(x) graph ---
    ax_fx.plot(x_b, f_surface, color='#111111', lw=1.8)
    ax_fx.axhline(0, color='gray', linestyle='--', lw=0.8, alpha=0.7)
    ax_fx.plot([-0.85, -0.65], [1.30, 1.30], color='red', lw=3.0, label='Fundamental Intervals')
    ax_fx.plot([0.15, 0.35], [1.30, 1.30], color='red', lw=3.0)
    ax_fx.set_xlim(-1.05, 1.05)
    ax_fx.set_ylim(-1.3, 1.6)
    ax_fx.set_ylabel(r'$f(x)$', fontsize=11, fontweight='bold')
    ax_fx.tick_params(axis='x', labelbottom=False)
    ax_fx.grid(True, linestyle=':', alpha=0.5)
    ax_fx.legend(loc='upper right', fontsize=8)

    # --- Bottom Plot: Parabolic Streamfunction ---
    cf = ax_psi.contourf(X_grid, Z_grid, Psi, levels=np.linspace(-2.0, 2.0, 80), cmap='bwr',
                         norm=Normalize(-2.0, 2.0), extend='both', antialiased=True)
    cs = ax_psi.contour(X_grid, Z_grid, Psi, levels=[-1.4, -0.7, 0.7, 1.4],
                        colors='black', linewidths=0.3, alpha=0.5)
    X_par = np.linspace(-1.0, 1.0, 400)
    Z_par = -tau * (1.0 - X_par**2)
    ax_psi.plot(X_par, Z_par, color='#000000', lw=2.2, zorder=5)
    ax_psi.plot([-1.0, 1.0], [0.0, 0.0], color='#000000', lw=2.2, zorder=5)
    ax_psi.set_xlim(-1.05, 1.05)
    ax_psi.set_ylim(-0.95, 0.0)
    ax_psi.set_aspect('equal')
    ax_psi.set_xlabel(r'$x$', fontsize=11, fontweight='bold')
    ax_psi.set_ylabel(r'$z$', fontsize=11, fontweight='bold')
    ax_psi.tick_params(axis='both', labelsize=9)

    # Title moved slightly higher (y=0.97) for optimal clearance
    fig.suptitle(fr"Parabolic Basin Internal Wave Attractor Suite" + "\n"
                 fr"Wavenumber $k$: {wn:.2f} | Time $t$: {t:.2f} s",
                 fontsize=12, fontweight='bold', y=0.97)

    # Colorbar moved higher up from the bottom screen edge (y=0.095)
    cax = fig.add_axes([0.32, 0.095, 0.36, 0.02])
    cb = fig.colorbar(cf, cax=cax, orientation='horizontal', extend='both')
    cb.formatter = formatter
    cb.update_ticks()
    cb.ax.xaxis.set_tick_params(labelsize=8)
    cb.set_label(r'$\Psi$ (White = Zero Nodes | Red/Blue = Anti-nodes)', fontsize=9, fontweight='bold')
    cb.set_ticks([-2, -1, 0, 1, 2])

    frame_path = f"temp_frames/frame_{frame:04d}.png"
    plt.savefig(frame_path, dpi=150)
    plt.close(fig)
    gc.collect()
    if (frame + 1) % 10 == 0 or frame == 0:
        print(f"[PROGRESS] Rendered frame {frame + 1} / {len(wavenumber_range)}", flush=True)

print("[INFO] Compiling frames into MP4 with FFmpeg...", flush=True)
output_filename = "parabola_wave_attractor.mp4"
cmd = [
    'ffmpeg', '-y', '-framerate', '24', '-i', 'temp_frames/frame_%04d.png',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p', '-b:v', '4000k', output_filename
]
subprocess.run(cmd, check=True)
shutil.rmtree("temp_frames")
print(f"[SUCCESS] Video compiled successfully: {output_filename}", flush=True)
