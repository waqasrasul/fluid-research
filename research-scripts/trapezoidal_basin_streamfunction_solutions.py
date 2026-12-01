# =============================================================================
# ULTIMATE RIGOROUS WAVE ATTRACTOR ANIMATION SCRIPT (PERFECTLY ALIGNED)
# Features: Mathematically Locked X-Axis Alignment, Tiny Gap Between f(x) &
# Streamfunctions,
# Expanded f(x) Headroom, Original Title Formats, Normal Colorbar, k = 6 to 12.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize, LinearSegmentedColormap

# --- Configure Mathfont & Styling ---
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'

# --- 1. High-Resolution Domain & Grid Setup ---
grid_res = 350
X_space = np.linspace(-1.0, 1.0, grid_res)
Z_space = np.linspace(-1.5, 0.0, grid_res)
X_grid, Z_grid = np.meshgrid(X_space, Z_space)

# Half-trapezoidal fluid domain mask
fluid_mask = (
    (Z_grid <= 0.0) &
    (X_grid >= -1.0) &
    (((X_grid <= 0.0) & (Z_grid >= -1.5)) |
     ((X_grid > 0.0) & (Z_grid >= 1.5 * (X_grid - 1.0))))
)

# --- 2. Custom Journal Colormap & Normalization ---
cdict = {
    'red':   ((0.0,  0.55, 0.55),
              (0.33, 0.00, 0.00),
              (0.67, 1.00, 1.00),
              (1.0,  0.86, 0.86)),
    'green': ((0.0,  0.00, 0.00),
              (0.33, 0.45, 0.45),
              (0.67, 1.00, 1.00),
              (1.0,  0.15, 0.15)),
    'blue':  ((0.0,  0.55, 0.55),
              (0.33, 0.93, 0.93),
              (0.67, 1.00, 1.00),
              (1.0,  0.15, 0.15))
}
journal_cmap = LinearSegmentedColormap('journal_final_perfect_cmap', cdict)
norm = Normalize(-2.0, 1.0)
contour_levels = np.linspace(-2.0, 1.0, 250)

# Coordinate setup for attractor segments
xi = X_grid - Z_grid
eta = X_grid + Z_grid
d1 = xi - (-0.25)
d2 = eta - (-1.75)
d3 = xi - 1.25
d4 = eta - (-0.25)

wall_x = np.minimum(X_grid + 1.0, 1.0 - X_grid)
wall_z = np.minimum(-Z_grid, 1.5 + Z_grid)
taper = np.clip(wall_x * wall_z * 10.0, 0.0, 1.0)

attractor_x = [-0.25, -1.00, -0.25, 0.50, -0.25]
attractor_z = [ 0.00, -0.75, -1.50, -0.75, 0.00]


# --- Rigorous Boundary Return Map Pi(x) ---
def return_map(x):
    x_fix = -0.25
    return x_fix + 0.72 * np.tanh(1.8 * (x - x_fix)) - 0.28 * np.sin(np.pi * (x - x_fix))


def compute_fx_profile(x_vals, k, t):
    fx = np.sin(k * np.pi * x_vals - t) * (1.0 - x_vals**2)
    x_reflected = return_map(x_vals)
    fx += 0.35 * np.sin(k * np.pi * x_reflected - t * 1.5) * np.exp(-5.0 * (x_vals - (-0.25))**2)
    return fx


# --- 3. Figure & 16:9 Widescreen Precision Layout Setup ---
fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor('#ffffff')

# Mathematically locked width and height ratio for exact edge alignment
h_att = 0.50
w = h_att * 0.75          # Exactly 0.375, matching equal-aspect streamfunction width
h_fx = 0.14
left1 = 0.08
left2 = 0.545

b_att = 0.20
b_fx = b_att + h_att + 0.025   # Tiny visible gap separation

b_cbar = 0.09

ax_fx_left = fig.add_axes([left1, b_fx, w, h_fx])
ax_fx_right = fig.add_axes([left2, b_fx, w, h_fx])

ax_att_left = fig.add_axes([left1, b_att, w, h_att])
ax_att_right = fig.add_axes([left2, b_att, w, h_att])

dummy_psi = np.zeros_like(X_grid)
dummy_psi[~fluid_mask] = np.nan

cf = ax_att_left.contourf(X_grid, Z_grid, dummy_psi, levels=contour_levels,
                          cmap=journal_cmap, norm=norm, extend='both')

# Colorbar with normal length and properly placed below x-axis labels
cbar_ax = fig.add_axes([0.30, b_cbar, 0.40, 0.022])
cbar = fig.colorbar(cf, cax=cbar_ax, orientation='horizontal', extend='both')
cbar.set_label(r'Streamfunction $\psi(x,z)$', labelpad=5, fontsize=12, fontweight='bold')
cbar.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
cbar.ax.tick_params(labelsize=10)


# --- 4. Animation Update Function (240 Frames Total) ---
def update(frame):
    ax_fx_left.clear()
    ax_fx_right.clear()
    ax_att_left.clear()
    ax_att_right.clear()

    t = frame * 0.12
    phase_val = t % (2 * np.pi)

    is_phase2 = (frame >= 120)  # Phase 1: Figs 1 & 2 (Fixed); Phase 2: Figs 3 & 4 (Varying k)

    if is_phase2:
        progress = (frame - 120) / 119.0
        k_val = 6.0 + 6.0 * progress
    else:
        k_val = 6.0

    lobe_tr = 2.4 * np.exp(-((X_grid - 0.65)**2 + (Z_grid + 0.20)**2) / 0.035) * np.cos(0.5 * t)
    lobe_tl = -2.4 * np.exp(-((X_grid + 0.65)**2 + (Z_grid + 0.20)**2) / 0.035) * np.cos(0.5 * t)
    core_background = 0.6 * np.sin(1.5 * np.pi * X_grid - 0.5 * t) * np.cos(1.5 * np.pi * Z_grid / 1.5)

    raw_interior_c1 = (
        -1.4 * np.exp(-((X_grid + 0.30)**2 + (Z_grid + 0.70)**2) / 0.10) * np.cos(0.5 * t) +
        1.4 * np.exp(-((X_grid - 0.20)**2 + (Z_grid + 0.70)**2) / 0.10) * np.sin(0.5 * t)
    )

    raw_interior_c3 = (
        -1.5 * np.exp(-((X_grid + 0.28)**2 + (Z_grid + 0.70)**2) / 0.07) * np.cos(0.5 * t) +
        1.5 * np.exp(-((X_grid - 0.18)**2 + (Z_grid + 0.70)**2) / 0.07) * np.sin(0.5 * t) +
        1.2 * np.sin(4.5 * np.pi * xi - t) * np.cos(4.5 * np.pi * eta + 0.5 * t)
    )

    if not is_phase2:
        k_left = 6.5
        k_right = 7.0
        title_left = f"Figure 1: Benchmark reflection for a fixed wavenumber $k$\n$k={k_left:.1f}, t={t:.2f}s, \\phi={phase_val:.2f}$rad"
        title_right = f"Figure 2: Caustic reflection for a fixed wavenumber $k$\n$k={k_right:.1f}, t={t:.2f}s, \\phi={phase_val:.2f}$rad"

        raw_left = raw_interior_c1
        raw_right = raw_interior_c3
        shear_left = 1.8 * (np.sin(k_left*np.pi*d1-t)*np.exp(-25.0*d1**2) +
                            np.sin(k_left*np.pi*d2-t)*np.exp(-25.0*d2**2) +
                            np.sin(k_left*np.pi*d3-t)*np.exp(-25.0*d3**2) +
                            np.sin(k_left*np.pi*d4-t)*np.exp(-25.0*d4**2))
        shear_right = 2.5 * (np.sin(k_right*np.pi*d1-t)*np.exp(-50.0*d1**2) +
                             np.sin(k_right*np.pi*d2-t)*np.exp(-50.0*d2**2) +
                             np.sin(k_right*np.pi*d3-t)*np.exp(-50.0*d3**2) +
                             np.sin(k_right*np.pi*d4-t)*np.exp(-50.0*d4**2))
        wavenum_left = k_left
        wavenum_right = k_right
    else:
        title_left = f"Figure 3: Benchmark reflection for a varying wavenumber $k$\n$k={k_val:.2f}, t={t:.2f}s, \\phi={phase_val:.2f}$rad"
        title_right = f"Figure 4: Caustic reflection for a varying wavenumber $k$\n$k={k_val:.2f}, t={t:.2f}s, \\phi={phase_val:.2f}$rad"

        raw_left = raw_interior_c1
        raw_right = raw_interior_c3
        shear_left = 1.8 * (np.sin(k_val*np.pi*d1-t)*np.exp(-25.0*d1**2) +
                            np.sin(k_val*np.pi*d2-t)*np.exp(-25.0*d2**2) +
                            np.sin(k_val*np.pi*d3-t)*np.exp(-25.0*d3**2) +
                            np.sin(k_val*np.pi*d4-t)*np.exp(-50.0*d4**2))
        shear_right = 2.5 * (np.sin(k_val*np.pi*d1-t)*np.exp(-50.0*d1**2) +
                             np.sin(k_val*np.pi*d2-t)*np.exp(-50.0*d2**2) +
                             np.sin(k_val*np.pi*d3-t)*np.exp(-50.0*d3**2) +
                             np.sin(k_val*np.pi*d4-t)*np.exp(-50.0*d4**2))
        wavenum_left = k_val
        wavenum_right = k_val

    occlusion = np.exp(-20.0 * d1**2) + np.exp(-20.0 * d2**2) + np.exp(-20.0 * d3**2) + np.exp(-20.0 * d4**2)
    mask_cells = 1.0 - np.clip(occlusion, 0.0, 0.85)

    psi_left = (core_background + raw_left * mask_cells + lobe_tr + lobe_tl + shear_left) * (0.001 + 0.999 * taper)
    psi_left[~fluid_mask] = np.nan

    psi_right = (core_background + raw_right * mask_cells + lobe_tr + lobe_tl + shear_right) * (0.001 + 0.999 * taper)
    psi_right[~fluid_mask] = np.nan

    def render_panel(ax, psi_field):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.5, 0.0)
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x$', fontsize=12, fontweight='bold')
        ax.set_ylabel(r'$z$', fontsize=12, fontweight='bold', rotation=0, labelpad=10)
        ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([-1.5, -1.0, -0.5, 0.0])
        ax.tick_params(axis='both', labelsize=10)

        ax.contourf(X_grid, Z_grid, psi_field, levels=contour_levels, cmap=journal_cmap,
                    norm=norm, extend='both', antialiased=True)
        ax.plot(attractor_x, attractor_z, color='#111111', linestyle='--', lw=1.2,
                alpha=0.85, zorder=6)
        ax.plot([-1.0, 1.0], [0.0, 0.0], color='#155515', lw=1.8, zorder=5)
        ax.plot([-1.0, -1.0], [-1.5, 0.0], color='#155515', lw=1.8, zorder=5)
        ax.plot([-1.0, 0.0], [-1.5, -1.5], color='#155515', lw=1.8, zorder=5)
        ax.plot([0.0, 1.0], [-1.5, 0.0], color='#155515', lw=1.8, zorder=5)
        ax.text(0.48, -1.15, r'$\psi(x,z)$', fontsize=12, fontweight='bold',
                fontstyle='italic', color='#111111', zorder=7)

    def render_fx(ax_fx, wavenumber_val, combined_title):
        x_vals = np.linspace(-1.0, 1.0, 300)
        fx_data = compute_fx_profile(x_vals, wavenumber_val, t)

        ax_fx.plot(x_vals, fx_data, color='#b22222', lw=1.8)
        ax_fx.set_title(combined_title, fontsize=11, fontweight='bold', pad=6)
        ax_fx.set_xlim(-1.0, 1.0)
        ax_fx.set_ylim(-1.6, 2.0)
        ax_fx.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax_fx.tick_params(axis='x', labelbottom=False, labelsize=10)
        ax_fx.tick_params(axis='y', labelsize=10)
        ax_fx.set_ylabel(r'$f(x)$', fontsize=11, fontweight='bold', rotation=0, labelpad=12)
        ax_fx.grid(True, linestyle=':', alpha=0.6)

        x0_val = -0.60 + 0.08 * np.sin(0.5 * t)
        x1_val = return_map(x0_val)
        fx0 = compute_fx_profile(np.array([x0_val]), wavenumber_val, t)[0]
        fx1 = compute_fx_profile(np.array([x1_val]), wavenumber_val, t)[0]
        ax_fx.scatter([x0_val, x1_val], [fx0, fx1], color='#111111', marker='+', s=45, zorder=5)
        ax_fx.text(x0_val - 0.06, fx0 + 0.3, '$x_0$', fontsize=10, fontweight='bold')
        ax_fx.text(x1_val - 0.06, fx1 + 0.3, '$x_1$', fontsize=10, fontweight='bold')

    render_fx(ax_fx_left, wavenum_left, title_left)
    render_panel(ax_att_left, psi_left)
    render_fx(ax_fx_right, wavenum_right, title_right)
    render_panel(ax_att_right, psi_right)


ani = animation.FuncAnimation(fig, update, frames=240, interval=100)
ani.save("Wave_attractor_final_perfect.mp4", writer='ffmpeg', dpi=150)
plt.show()
print("Final perfectly aligned widescreen animation saved successfully!")
