# Author: Waqas Rasul
# All surface views and wave dispersions: sequential 2x2 (Set 1 baseline, Set 2 altered physics)
import numpy as np

import matplotlib.pyplot as plt

import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
# ==============================================================================

# 1. Unified Physics & Spatial Parameters
# ==============================================================================

g = 9.81         # Acceleration due to gravity (m/s**2)

N_modes=200 # Spectral components
x_max, y_max = 40.0, 40.0

Nx, Ny = 130,130 # Unified grid resolution
sigma = 1.0       # Splash width

A0 = 1.7        # Base amplitude

x_offset = 8.0 # Spatial separation from origin

damping =0.14 #Smooth energy decay friction

# Shared Spatial Coordinate Mesh Matrix
x = np.linspace(-x_max, x_max, Nx)

y = np.linspace(-y_max, y_max, Ny)

X, Y = np.meshgrid(x, y)

# Radius matrices for wave center profiles
R_center = np.sqrt(X**2 + Y**2)

R1 = np.sqrt((X + x_offset)**2 + Y**2)

R2 = np.sqrt((X - x_offset)**2 + Y**2)

k = np.linspace(0.1, 10.0, N_modes)

dk = k[1] - k[0]

omega = np.sqrt(g * k)

center_y_idx = Ny // 2

# ==============================================================================

# 2. Case Tracking Configurations (Release & Fall Physics)
# ==============================================================================

h_base = 6.0

t_fall_base = np.sqrt(2 * h_base / g)

# --- BLOCK 1 TIMINGS (0.0s - 15.0s) ---
t_hit_b1_col1 = t_fall_base

t_hit_b1_col2 = t_fall_base

# --- BLOCK 2 TIMINGS (15.0s - 30.0s) ---
t_rel_b2_c1_p1 = 0.0

t_rel_b2_c1_p2=1.5

t_hit_b2_col1_p1 = t_rel_b2_c1_p1 + t_fall_base

t_hit_b2_col1_p2 = t_rel_b2_c1_p2 + t_fall_base

h_b2_c2_p1, h_b2_c2_p2 = 8.0, 3.0
t_fall_b2_c2_p1 = np.sqrt(2 * h_b2_c2_p1/g)
t_fall_b2_c2_p2 = np.sqrt(2 * h_b2_c2_p2 / g)
t_hit_b2_col2_p1 = t_fall_b2_c2_p1
t_hit_b2_col2_p2 = t_fall_b2_c2_p2
# ==============================================================================
# 3. Spectral Windowing Setup
# ==============================================================================
F_k_base = (sigma**2) * np.exp(- (k**2 * sigma**2) / 2)
alpha = 0.2
window = np.ones_like(k)
taper_len = int(alpha * N_modes)
if taper_len > 0:
    window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed_base = F_k_base * window
# ==============================================================================
# 4. 2x2 Subplot Grid Configuration
# ==============================================================================
fig, axs = plt.subplots(2, 2, figsize=(14, 11),
                        gridspec_kw={'height_ratios': [3.6, 1.0]})
fig.subplots_adjust(left=0.05, right=0.95, bottom=0.08, top=0.88, wspace=0.16,
                    hspace=0.48)
fig.delaxes(axs[0, 0])
fig.delaxes(axs[0, 1])
ax3d_1 = fig.add_subplot(2, 2, 1, projection='3d', computed_zorder=False)
ax3d_2 = fig.add_subplot(2, 2, 2, projection='3d', computed_zorder=False)
# Position adjustments to prevent clipping text
for ax3d in [ax3d_1, ax3d_2]:
    ax3d.set_zlim(-1.0, 8.5)
    ax3d.axis('off')
    pos = ax3d.get_position()
    ax3d.set_position([pos.x0, pos.y0 - 0.04, pos.width, pos.height * 1.15])
    ax3d.dist = 3.6
    ax3d.view_init(elev=32, azim=-45)
ax2d_1, ax2d_2 = axs[1, 0], axs[1, 1]
for ax2d in [ax2d_1, ax2d_2]:
    ax2d.set_xlim(-x_max, x_max)
    ax2d.set_ylim(-0.9, 1.9)
    ax2d.grid(True, linestyle=':', alpha=0.5)
    ax2d.set_xlabel(r'Spatial Distance, $x$ ($\mathrm{m}$)', fontsize=9)
ax2d_1.set_ylabel(r'Wave Amplitude, $\eta$', fontsize=11)
# Persistent line track references
line1, = ax2d_1.plot(x, np.zeros_like(x), color='#004c6d', linewidth=2.5)
line2, = ax2d_2.plot(x, np.zeros_like(x), color='#990000', linewidth=2.5)
# Text canvas tracking objects
time_text = fig.text(0.5, 0.94, "", ha='center', fontsize=13, fontweight='bold', color='black')
set_banner = fig.text(0.5, 0.91, "", ha='center', fontsize=12, color='#495057')
# ==============================================================================
# 5. Physics Calculation Kernel
# ==============================================================================
def compute_wave_profile(R, t_wave):
    if t_wave <= 0:
        return np.zeros_like(R)
    eta_accum = np.zeros_like(R)
    eps = 0.12
    decay = np.exp(-damping * t_wave)
    F_k_windowed = A0 * F_k_windowed_base
    for i in range(N_modes):
        kw = k[i]
        om = omega[i]
        amp = F_k_windowed[i] * dk
        j0 = np.cos(kw * R - om * t_wave) / np.sqrt(eps + kw * R)
        eta_accum += amp * j0
    return eta_accum * 0.48 * decay
# ==============================================================================
# 6. Core Sequential Animation Loop
# ==============================================================================
def update(frame):
    t_sim = frame * 0.045
    # Wipe temporary surface elements cleanly
    for ax3d in [ax3d_1, ax3d_2]:
        for art in list(ax3d.collections):
            art.remove()
    eta1 = np.zeros_like(X)
    eta2 = np.zeros_like(X)
    # -------------------------------------------------------
    # PHASE 1 ACTIVE DISPLAY: Original Scenarios (t < 15.0s)
    # -------------------------------------------------------
    if t_sim < 15.0:
        set_banner.set_text(r'$\mathrm{\mathbf{SET\ 1:\ Baseline\ Benchmark\ Dropping\ Sequences}}$')
        ax3d_1.set_title(r'$\mathrm{Single\ Pebble\ Drop\ -\ [Origin]}$', fontsize=11,
                         pad=4)
        ax3d_2.set_title(r'$\mathrm{Twin\ Pebble\ Interaction\ -\ [Symmetrical]}$',
                         fontsize=11, pad=4)
        ax2d_1.set_title(r'$\mathrm{Single\ Benchmark:\ }\eta(x, Y=0)$', fontsize=10,
                         pad=10)
        ax2d_2.set_title(r'$\mathrm{Twin\ Benchmark:\ }\eta(x, Y=0)$', fontsize=10,
                         pad=10)
        # Left Axis: Single Center Pebble
        if t_sim < t_hit_b1_col1:
            z1 = max(0.0, h_base - 0.5 * g * t_sim**2)
            ax3d_1.scatter([0], [0], [z1], color='black', edgecolor='black', s=160,
                           depthshade=False, zorder=10)
        else:
            eta1 += compute_wave_profile(R_center, t_sim - t_hit_b1_col1)
            if abs(t_sim - t_hit_b1_col1) < 0.025:
                eta1 += A0 * np.exp(-0.5 * (R_center / sigma)**2)
        # Right Axis: Simultaneous Twin Pebbles
        if t_sim < t_hit_b1_col2:
            z2 = max(0.0, h_base - 0.5 * g * t_sim**2)
            ax3d_2.scatter([-x_offset, x_offset], [0, 0], [z2, z2], color='black', edgecolor='black',
                           s=160, depthshade=False, zorder=10)
        else:
            t_w = t_sim - t_hit_b1_col2
            eta2 += compute_wave_profile(R1, t_w) + compute_wave_profile(R2, t_w)
            if abs(t_sim - t_hit_b1_col2) < 0.025:
                eta2 += A0 * np.exp(-0.5 * (R1 / sigma)**2) + A0 * np.exp(-0.5 * (R2 / sigma)**2)
        time_clock = t_sim
    # ---------------------------------------------------------
    # PHASE 2 ACTIVE DISPLAY: Advanced Scenarios (15.0s <= t < 30.0s)
    # ---------------------------------------------------------
    else:
        t_phase2 = t_sim - 15.0
        set_banner.set_text(r'$\mathrm{\mathbf{SET\ 2:\ Altered\ Physics\ Parameter\ Variations}}$')
        ax3d_1.set_title(r'$\mathrm{Delayed\ Release\ -\ [1.5s\ Offset]}$', fontsize=11,
                         pad=4)
        ax3d_2.set_title(r'$\mathrm{Different\ Launch\ Heights\ -\ [8m\ vs\ 3m]}$',
                         fontsize=11, pad=4)
        ax2d_1.set_title(r'$\mathrm{Delayed\ Variant:\ }\eta(x, Y=0)$', fontsize=10, pad=10)
        ax2d_2.set_title(r'$\mathrm{Variable\ Heights:\ }\eta(x, Y=0)$', fontsize=10, pad=10)

        # Left Axis: Delayed Drop Variant
        if t_phase2 < t_hit_b2_col1_p1:
            z1_b2 = max(0.0, h_base - 0.5 * g * t_phase2**2)
            ax3d_1.scatter([-x_offset], [0], [z1_b2], color='black', edgecolor='black', s=160,
                           depthshade=False, zorder=10)
        else:
            eta1 += compute_wave_profile(R1, t_phase2 - t_hit_b2_col1_p1)
            if abs(t_phase2 - t_hit_b2_col1_p1) < 0.025:
                eta1 += A0 * np.exp(-0.5 * (R1 / sigma)**2)
        if t_phase2 < t_hit_b2_col1_p2:
            if t_phase2 >= t_rel_b2_c1_p2:
                z2_b2 = max(0.0, h_base - 0.5 * g * (t_phase2 - t_rel_b2_c1_p2)**2)
                ax3d_1.scatter([x_offset], [0], [z2_b2], color='black', edgecolor='black', s=160,
                               depthshade=False, zorder=10)
        else:
            eta1 += compute_wave_profile(R2, t_phase2 - t_hit_b2_col1_p2)
            if abs(t_phase2 - t_hit_b2_col1_p2) < 0.025:
                eta1 += A0 * np.exp(-0.5 * (R2 / sigma)**2)
        # Right Axis: Variable Launch Heights Variant
        if t_phase2 < t_hit_b2_col2_p1:
            z4_1 = max(0.0, h_b2_c2_p1 - 0.5 * g * t_phase2**2)
            ax3d_2.scatter([-x_offset], [0], [z4_1], color='black', edgecolor='black', s=160,
                           depthshade=False, zorder=10)
        else:
            eta2 += compute_wave_profile(R1, t_phase2 - t_hit_b2_col2_p1)
            if abs(t_phase2 - t_hit_b2_col2_p1) < 0.025:
                eta2 += A0 * np.exp(-0.5 * (R1 / sigma)**2)
        if t_phase2 < t_hit_b2_col2_p2:
            z4_2 = max(0.0, h_b2_c2_p2 - 0.5 * g * t_phase2**2)
            ax3d_2.scatter([x_offset], [0], [z4_2], color='black', edgecolor='black', s=160,
                           depthshade=False, zorder=10)
        else:
            eta2 += compute_wave_profile(R2, t_phase2 - t_hit_b2_col2_p2)
            if abs(t_phase2 - t_hit_b2_col2_p2) < 0.025:
                eta2 += A0 * np.exp(-0.5 * (R2 / sigma)**2)
        time_clock = t_phase2

    # Clean small floating-point structures & project geometries

    eta1[np.abs(eta1) < 1e-3] = 0.0

    eta2[np.abs(eta2) < 1e-3] = 0.0

    ax3d_1.plot_surface(X, Y, eta1, cmap='YlGnBu_r', edgecolor='none',
                        vmin=-0.5, vmax=1.2, zorder=1)

    ax3d_2.plot_surface(X, Y, eta2, cmap='YlGnBu_r', edgecolor='none',
                        vmin=-0.5, vmax=1.2, zorder=1)

    line1.set_ydata(eta1[center_y_idx, :])

    line2.set_ydata(eta2[center_y_idx, :])
    time_text.set_text(r"$\mathrm{{Current\ Phase\ Elapsed\ Timer,}}\ t = {:.2f}\,\mathrm{{s}}$".format(time_clock))

    return line1, line2
# ==============================================================================
# 7. Compilation Pipeline
# ==============================================================================
total_duration = 30.0 # Combined sequence timeline metrics (15s per block)
total_frames = int(total_duration / 0.045)
print(f"Compiling a 2-stage sequential 2x2 fluid animation layout ({total_frames} frames)...")
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=40, blit=False)
try:
    writer = animation.FFmpegWriter(fps=25, metadata=dict(artist='AI Wave Lab'),
                                    bitrate=3000)
    ani.save('wave_sequential_matrix_2x2.mp4', writer=writer)

    print("SUCCESS: 30-second sequenced 2x2 simulation video compiled safely.")

except Exception as e:
    ani.save('wave_sequential_matrix_2x2.html', writer=animation.HTMLWriter(fps=25))
    print("SUCCESS: Sequential settled HTML interactive canvas generated.")
