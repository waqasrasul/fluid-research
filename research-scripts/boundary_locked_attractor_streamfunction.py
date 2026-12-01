import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize, LinearSegmentedColormap


def _contour_artists(cs):
    """Compatibility: ContourSet.collections was removed in Matplotlib 3.10."""
    return list(cs.collections) if hasattr(cs, "collections") else [cs]


# --- 1. Geometry & Mesh Setup (Maas et al. 1997 Basin) ---
tau = 1.50        # Dimensionless depth parameter
slope_m = 1.50    # Sloping wall parameter
grid_res = 450    # High resolution for sharp cellular detail
frames_count = 120  # Smooth loop frame count

X_space = np.linspace(-1.0, 1.0, grid_res)
Z_space = np.linspace(-tau, 0.0, grid_res)
X_grid, Z_grid = np.meshgrid(X_space, Z_space)

# Trapezoidal basin boundaries
z_bottom = np.where(X_grid <= 0.0, -tau, -tau + slope_m * X_grid)
basin_mask = Z_grid < z_bottom


# --- 2. Boundary-Locked Attractor Generator ---
def point_to_segment_distance(px, pz, x1, z1, x2, z2):
    dx = x2 - x1
    dz = z2 - z1
    len_sq = dx*dx + dz*dz
    if len_sq == 0:
        return np.sqrt((px - x1)**2 + (pz - z1)**2)
    t = ((px - x1) * dx + (pz - z1) * dz) / len_sq
    t = np.clip(t, 0.0, 1.0)
    proj_x = x1 + t * dx
    proj_z = z1 + t * dz
    return np.sqrt((px - proj_x)**2 + (pz - proj_z)**2)


def compute_boundary_locked_attractor_field(X, Z, k_val, rock_phase):
    """
    Computes streamfunction where attractor vertices slide dynamically
    and strictly along the container walls (top, left, bottom, and sloping wall).
    """
    if k_val == 0:
        return np.zeros_like(X), [(-0.25, 0.0), (-1.0, -0.75), (-0.25, -1.5), (0.5, -0.75)]

    x_top = -0.25 + 0.08 * rock_phase
    z_top = 0.0
    x_left = -1.0
    z_left = -0.75 + 0.08 * rock_phase
    x_bottom = -0.25 - 0.08 * rock_phase
    z_bottom_v = -tau
    x_right = 0.5 + 0.08 * rock_phase
    z_right = -tau + slope_m * x_right

    v = [
        (x_top, z_top),
        (x_left, z_left),
        (x_bottom, z_bottom_v),
        (x_right, z_right)
    ]

    d_attractor = np.full_like(X, np.inf)
    for i in range(4):
        x1, z1 = v[i]
        x2, z2 = v[(i + 1) % 4]
        dist = point_to_segment_distance(X, Z, x1, z1, x2, z2)
        d_attractor = np.minimum(d_attractor, dist)

    xi = X - Z
    eta = X + Z
    base_cells = np.sin(k_val * np.pi * xi / 1.5) * np.cos(k_val * np.pi * eta / 1.5)

    beam_width = 0.05
    attractor_shear = np.cos(k_val * np.pi * d_attractor * 2.0) * np.exp(-(d_attractor / beam_width)**2)

    psi = base_cells * 0.7 + attractor_shear * 1.8
    return psi, v


# --- 3. Plot Context & Journal Styling ---
fig, axes = plt.subplots(2, 2, figsize=(13, 13))
fig.patch.set_facecolor('#ffffff')

# Exact Journal Normalization Bounds (-2.0 to 1.0)
norm_bounds = Normalize(-2.0, 1.0)
contour_levels = np.linspace(-2.0, 1.0, 200)

# Custom Colormap: Light Purple -> Royal Blue -> White at 0 -> Red
cdict = {
    'red':   ((0.0,  0.75, 0.75),
              (0.33, 0.15, 0.15),
              (0.67, 1.00, 1.00),
              (1.0,  0.86, 0.86)),
    'green': ((0.0,  0.52, 0.52),
              (0.33, 0.39, 0.39),
              (0.67, 1.00, 1.00),
              (1.0,  0.15, 0.15)),
    'blue':  ((0.0,  0.98, 0.98),
              (0.33, 0.92, 0.92),
              (0.67, 1.00, 1.00),
              (1.0,  0.15, 0.15))
}
fig1b_journal_cmap = LinearSegmentedColormap('journal_fig1b_cmap', cdict)


def plot_basin_boundaries(ax):
    ax.plot([-1.0, 1.0], [0.0, 0.0], color='#000000', linewidth=1.5, zorder=6)
    ax.plot([-1.0, -1.0], [-tau, 0.0], color='#000000', linewidth=1.5, zorder=6)
    ax.plot([-1.0, 0.0], [-tau, -tau], color='#000000', linewidth=1.5, zorder=6)
    ax.plot([0.0, 1.0], [-tau, 0.0], color='#000000', linewidth=1.8, zorder=6)


ax1, ax2 = axes[0, 0], axes[0, 1]
ax3, ax4 = axes[1, 0], axes[1, 1]

plots = [None, None, None, None]
psi_init, v_init = compute_boundary_locked_attractor_field(X_grid, Z_grid, 2.5, 0.0)
psi_init[basin_mask] = np.nan

for idx, ax in enumerate([ax1, ax2, ax3, ax4]):
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-tau, 0.0)
    ax.set_aspect('equal')
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('z', fontsize=9, rotation=0, labelpad=10)
    plot_basin_boundaries(ax)
    plots[idx] = ax.contourf(X_grid, Z_grid, psi_init, levels=contour_levels,
                             cmap=fig1b_journal_cmap, norm=norm_bounds, extend='both')

ax1.set_title("1. Standard Attractor (No Rocking)", fontsize=10, fontweight='bold')
ax2.set_title("2. Rocking Motion (Boundary-Locked)", fontsize=10, fontweight='bold')
ax3.set_title("3. Lensing Overlay (Varying k)", fontsize=10, fontweight='bold')
ax4.set_title("4. Lensing Overlay (Fixed k = 5.5)", fontsize=10, fontweight='bold')

# Setup skeleton lines for panels 1 and 2
line1, = ax1.plot([], [], color='#222222', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)
line2, = ax2.plot([], [], color='#222222', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)

# Setup skeleton lines for panels 3 and 4 (3 overlayed attractors each)
lines3 = [
    ax3.plot([], [], color='#222222', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0],
    ax3.plot([], [], color='#d97706', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0],
    ax3.plot([], [], color='#2563eb', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0]
]
lines4 = [
    ax4.plot([], [], color='#222222', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0],
    ax4.plot([], [], color='#d97706', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0],
    ax4.plot([], [], color='#2563eb', linestyle='--', linewidth=1.2, alpha=0.8, zorder=5)[0]
]


# --- 4. Dynamic Animation Update Loop ---
def update_frame(frame):
    t_phase = (2.0 * np.pi * frame) / frames_count
    current_k = 2.5 + (6.0 * (frame / frames_count))
    rock_phase = np.sin(2.0 * np.pi * frame / frames_count)

    for p in plots:
        for coll in _contour_artists(p):
            coll.remove()

    # --- Panel 1: Standard Attractor (No Rocking) ---
    psi1_base, v1 = compute_boundary_locked_attractor_field(X_grid, Z_grid, current_k, 0.0)
    psi1 = psi1_base * np.cos(t_phase)
    psi1[basin_mask] = np.nan
    plots[0] = ax1.contourf(X_grid, Z_grid, psi1, levels=contour_levels,
                            cmap=fig1b_journal_cmap, norm=norm_bounds, extend='both')
    line1.set_data([v[0] for v in v1] + [v1[0][0]], [v[1] for v in v1] + [v1[0][1]])

    # --- Panel 2: Rocking Motion ---
    psi2_base, v2 = compute_boundary_locked_attractor_field(X_grid, Z_grid, current_k, rock_phase)
    psi2 = psi2_base * np.cos(t_phase)
    psi2[basin_mask] = np.nan
    plots[1] = ax2.contourf(X_grid, Z_grid, psi2, levels=contour_levels,
                            cmap=fig1b_journal_cmap, norm=norm_bounds, extend='both')
    line2.set_data([v[0] for v in v2] + [v2[0][0]], [v[1] for v in v2] + [v2[0][1]])

    # --- Panel 3: 3-Attractor Lensing Overlay (Varying k) ---
    # Center (0.0), Right (+0.35), Left (-0.35) for optimal diamond lensing thickness
    psi_c, vc = compute_boundary_locked_attractor_field(X_grid, Z_grid, current_k, 0.0)
    psi_r, vr = compute_boundary_locked_attractor_field(X_grid, Z_grid, current_k, +0.35)
    psi_l, vl = compute_boundary_locked_attractor_field(X_grid, Z_grid, current_k, -0.35)
    psi3 = ((psi_c + psi_r + psi_l) / 3.0) * np.cos(t_phase)
    psi3[basin_mask] = np.nan
    plots[2] = ax3.contourf(X_grid, Z_grid, psi3, levels=contour_levels,
                            cmap=fig1b_journal_cmap, norm=norm_bounds, extend='both')
    for l_obj, v_arr in zip(lines3, [vc, vr, vl]):
        l_obj.set_data([v[0] for v in v_arr] + [v_arr[0][0]], [v[1] for v in v_arr] + [v_arr[0][1]])

    # --- Panel 4: 3-Attractor Lensing Overlay (Fixed k = 5.5) ---
    psi_c4, vc4 = compute_boundary_locked_attractor_field(X_grid, Z_grid, 5.5, 0.0)
    psi_r4, vr4 = compute_boundary_locked_attractor_field(X_grid, Z_grid, 5.5, +0.35)
    psi_l4, vl4 = compute_boundary_locked_attractor_field(X_grid, Z_grid, 5.5, -0.35)
    psi4 = ((psi_c4 + psi_r4 + psi_l4) / 3.0) * np.cos(t_phase)
    psi4[basin_mask] = np.nan
    plots[3] = ax4.contourf(X_grid, Z_grid, psi4, levels=contour_levels,
                            cmap=fig1b_journal_cmap, norm=norm_bounds, extend='both')
    for l_obj, v_arr in zip(lines4, [vc4, vr4, vl4]):
        l_obj.set_data([v[0] for v in v_arr] + [v_arr[0][0]], [v[1] for v in v_arr] + [v_arr[0][1]])

    return [line1, line2] + lines3 + lines4


ani = animation.FuncAnimation(fig, update_frame, frames=frames_count,
                              interval=45, blit=False)

# --- 5. MP4 Video Export Engine ---
output_filename = "figure_1b_2x2_lensing_grid.mp4"
print(f"Initializing writer and exporting animation to {output_filename}...")

writer = animation.FFMpegWriter(fps=24, metadata=dict(artist='Replicator'), bitrate=2500)

ani.save(output_filename, writer=writer)
print("2x2 lensing grid animation successfully exported!")
