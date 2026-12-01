# =====================================================================
# WAVE ATTRACTOR ENGINE: HALF TRAPEZOID STREAMFUNCTION
# =====================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize


def _contour_artists(cs):
    """Compatibility: ContourSet.collections was removed in Matplotlib 3.10."""
    return list(cs.collections) if hasattr(cs, "collections") else [cs]


# --- 1. Geometry & Mesh Setup ---
tau = 1.50       # Aspect ratio matching Figure 15
slope_m = 1.50   # Slope parameter
grid_res = 400   # High resolution for sharp boundaries
frames_count = 120  # Extended runtime for a long, smooth loop
fixed_k = 4.5    # FIXED: Pulled wavenumber out as an explicit constant

X_space = np.linspace(-1.0, 1.0, grid_res)
Z_space = np.linspace(-tau, 0.0, grid_res)
X_grid, Z_grid = np.meshgrid(X_space, Z_space)

z_bottom = np.where(X_grid <= 0.0, -tau, -tau + slope_m * X_grid)
basin_mask = Z_grid < z_bottom


# --- 2. Attractor Field Generator ---
def compute_attractor_field(X, Z):
    d1, d2 = X - Z + 0.25, X + Z + 0.25
    d3, d4 = X - Z - 1.25, X + Z + 1.75

    # FIXED: Replaced hardcoded multiplier with the fixed_k variable
    v1 = np.sin(fixed_k * np.pi * d1) * np.exp(-6.0 * d1**2)
    v2 = np.sin(fixed_k * np.pi * d2) * np.exp(-6.0 * d2**2)
    v3 = np.sin(fixed_k * np.pi * d3) * np.exp(-6.0 * d3**2)
    v4 = np.sin(fixed_k * np.pi * d4) * np.exp(-6.0 * d4**2)

    return (v1 - v2 + v3 - v4) * 1.5


print("Generating fluid fields...")
psi_base = compute_attractor_field(X_grid, Z_grid)
psi_base[basin_mask] = np.nan

# --- 3. Plot Context & Overlay Setup ---
fig, ax = plt.subplots(figsize=(6.5, 6.5))
fig.patch.set_facecolor('#ffffff')

ax.set_xlim(-1.0, 1.0)
ax.set_ylim(-tau, 0.0)
ax.set_aspect('equal')

# Journal-style labels and tick increments
ax.set_xlabel(r'$x$', fontsize=11)
ax.set_ylabel(r'$z$', fontsize=11, rotation=0, labelpad=12)
ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticks([-1.5, -1.0, -0.5, 0.0])

norm_bounds = Normalize(-2.0, 1.0)
contour_levels = np.linspace(-2.0, 1.0, 200)

# Standard 'bwr' map (Blue on left, Red on right)
contour_plot = [ax.contourf(X_grid, Z_grid, psi_base, levels=contour_levels,
                            cmap='bwr', norm=norm_bounds, extend='both')]

# Overlay the skeleton ray path of the primary attractor ring
ray_x = [-0.25, -1.0, -0.25, 0.5, -0.25]
ray_z = [0.0, -0.75, -1.5, -0.75, 0.0]
ax.plot(ray_x, ray_z, color='#222222', linestyle='--', lw=1.5, alpha=0.8, zorder=4)

# Container boundary lines
ax.plot([-1.0, 1.0], [0.0, 0.0], color='#000000', lw=1.5, zorder=5)
ax.plot([-1.0, -1.0], [-tau, 0.0], color='#000000', lw=1.5, zorder=5)
ax.plot([-1.0, 0.0], [-tau, -tau], color='#000000', lw=1.5, zorder=5)
ax.plot([0.0, 1.0], [-tau, 0.0], color='#000000', lw=1.5, zorder=5)

ax.text(0.55, -1.2, r'$\psi(x,z)$', fontsize=12, fontweight='bold')

cbar = fig.colorbar(contour_plot[0], ax=ax, orientation='horizontal',
                    pad=0.1, shrink=0.85)
cbar.set_label(r'$\psi$', labelpad=6, fontsize=12)
cbar.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])


# --- 4. Time Harmonic Animation Loop ---
def update_frame(frame):
    t_phase = (2.0 * np.pi * frame) / frames_count

    # FIXED: Replaced old title layout to output both fixed Wavenumber
    # and active Phase angle side-by-side
    ax.set_title(fr"Exact Large Fractal Attractor Loop ($\tau$={tau:.2f})" + "\n"
                 fr"Wavenumber $k$: {fixed_k:.1f} | Phase angle $\omega t$: {t_phase:.2f} rad",
                 fontsize=10, weight='bold', pad=8)

    for coll in _contour_artists(contour_plot[0]):
        coll.remove()

    Psi_updated = psi_base * np.cos(t_phase)
    Psi_updated[basin_mask] = np.nan

    contour_plot[0] = ax.contourf(X_grid, Z_grid, Psi_updated,
                                  levels=contour_levels, cmap='bwr',
                                  norm=norm_bounds, extend='both')

    return _contour_artists(contour_plot[0])


ani = animation.FuncAnimation(fig, update_frame, frames=frames_count,
                              interval=45, blit=False)

# =====================================================================
# CONFIGURING THE PRODUCTION MP4 WRITER
# =====================================================================
print("Initializing FFmpeg writer pipeline...")

# Set up writing parameters: 24 frames per second at high video bitrate
writer = animation.FFMpegWriter(fps=24, metadata=dict(artist='Replicator'),
                                bitrate=2000)

output_filename = "wave_attractor_loop.mp4"
print(fr"Encoding and saving movie to: {output_filename} ...")

ani.save(output_filename, writer=writer)
print("Video file successfully exported!")
