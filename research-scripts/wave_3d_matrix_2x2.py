# Author: Waqas Rasul
# 2x2 3D wave matrix: single pebble vs. two pebble interaction (3D surface + 1D profile)
import numpy as np

import matplotlib.pyplot as plt

import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

# ==============================================================================
# 1. Unified Physics & Spatial Parameters
# ==============================================================================

g = 9.81          # Acceleration due to gravity (m/s**2)

N_modes = 200      # Spectral components
x_max, y_max = 40.0, 40.0 # Spatial boundaries to prevent border clipping

Nx, Ny = 130,130 # Unified grid resolution for clean color mapping

# Water Wave Physics Attributes

sigma = 1.0        # Splash width
A0 = 1.7         # Increased amplitude to make the initial impact waves larger
x_offset = 8.0      # Symmetric distance placement from origin

damping = 0.14      # Smooth energy decay friction

# Shared Spatial Coordinate Mesh Matrix

x = np.linspace(-x_max, x_max, Nx)

y = np.linspace(-y_max, y_max, Ny)

X, Y = np.meshgrid(x, y)

# Radius definitions for 3D generation & direct 1D center-row slicing

R_single = np.sqrt(X**2 + Y**2)

R_double1 = np.sqrt((X + x_offset)**2 + Y**2)
R_double2 = np.sqrt((X - x_offset)**2 + Y**2)
k = np.linspace(0.1, 10.0, N_modes)

dk = k[1]-k[0] # Uniform step size calculation width
# ==============================================================================
# 2. Spectral Initial Profiles & Windowing
# ==============================================================================
F_k_base = (sigma**2) * np.exp(- (k**2 * sigma**2) / 2)
alpha = 0.2
window = np.ones_like(k)
taper_len = int(alpha * N_modes)
if taper_len > 0:
    window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed_base = F_k_base * window
omega = np.sqrt(g * k)
# Falling object speed variables
h_drop = 6.0
t_fall = np.sqrt(2 * h_drop / g)
# Index calculation to isolate the exact center slice (Y = 0)

center_y_idx = Ny // 2

# ==============================================================================
# 3. 2x2 Subplot Grid Configuration
# ==============================================================================

# height_ratios assigns more screen space allocation to row 0

fig, axs = plt.subplots(2, 2, figsize=(14, 11),
                        gridspec_kw={'height_ratios': [3.6, 1.0]})

# Large hspace margin layout to keep titles and lower axes perfectly unclipped
fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.92, wspace=0.14,
                    hspace=0.50)
# Manually generate true 3D projection axes on top row
fig.delaxes(axs[0, 0])
fig.delaxes(axs[0, 1])
ax3d_1 = fig.add_subplot(2, 2, 1, projection='3d', computed_zorder=False)
ax3d_2 = fig.add_subplot(2, 2, 2, projection='3d', computed_zorder=False)
# Format top 3D layout bounds with a massive sizing profile
for ax3d, title in zip([ax3d_1, ax3d_2], ['Single Pebble Drop - 3D Surface View', 'Two Pebble Interaction - 3D Surface View']):
    ax3d.set_zlim(-1.0, h_drop + 0.5)
    ax3d.axis('off')
    # Reposition vertical frames lower to utilize full canvas allocation
    pos = ax3d.get_position()
    ax3d.set_position([pos.x0, pos.y0 - 0.04, pos.width, pos.height * 1.15])
    # Extreme camera zoom to blow up 3D plots by double their previous size
    ax3d.dist = 3.6
    ax3d.view_init(elev=32, azim=-45)
    ax3d.set_title(title, fontsize=12, fontweight='bold', pad=4)
# Format bottom 1D cross-section layout bounds
ax2d_1, ax2d_2 = axs[1, 0], axs[1, 1]
for ax2d, title in zip([ax2d_1, ax2d_2], ['Single Pebble Drop - 1D Profile ($\\mathit{Y}=0$)', 'Two Pebble Interaction - 1D Profile ($\\mathit{Y}=0$)']):
    ax2d.set_xlim(-x_max, x_max)
    ax2d.set_ylim(-0.9, 1.9)
    ax2d.grid(True, linestyle=':', alpha=0.5)
    ax2d.set_xlabel('Distance Across Surface ($\\mathit{m}$)', fontsize=10)
    ax2d.set_ylabel('Wave Amplitude ($\\eta$)', fontsize=11)
    ax2d.set_title(title, fontsize=11, fontweight='bold', pad=12)
    # Narrowed the width footprint of the 1D graphs so they sit elegantly on screen
    pos_2d = ax2d.get_position()
    ax2d.set_position([pos_2d.x0 + pos_2d.width * 0.08, pos_2d.y0, pos_2d.width * 0.84, pos_2d.height])
# Initialize flat reference planes for 3D viewports
Z_flat = np.zeros_like(X)
surf1 = [ax3d_1.plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)]
surf2 = [ax3d_2.plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)]
# Initialize synchronized 1D track lines
line1, = ax2d_1.plot(x, np.zeros_like(x), color='#004c6d', linewidth=2.5)
line2, = ax2d_2.plot(x, np.zeros_like(x), color='#990000', linewidth=2.5)
# Centralized framework timeline text label
time_text = fig.text(0.5, 0.95, '', ha='center', fontsize=14, fontweight='bold', color='black')
# ==============================================================================
# 4. Core Animation Loop
# ==============================================================================
def update(frame):
    t_sim = (frame * 0.045) - t_fall
    # Clean previous canvas artists explicitly
    surf1[0].remove()
    surf2[0].remove()
    for ax3d in [ax3d_1, ax3d_2]:
        for art in list(ax3d.collections):
            art.remove()
    eta_total_single = np.zeros_like(X)
    eta_total_double = np.zeros_like(X)
    # --- PHASE 1: MID-AIR FREE FALL ---
    if t_sim < 0:
        z_pebble = h_drop - 0.5 * g * (t_sim + t_fall)**2
        z_pebble = max(0.0, z_pebble)
        # Single stone drops over center coordinates (0,0)
        ax3d_1.scatter([0], [0], [z_pebble], color='black', edgecolor='black', s=160,
                       depthshade=False, zorder=10)
        # Symmetrical stones drop over coordinates (-8,0) and (+8,0)
        ax3d_2.scatter([-x_offset, x_offset], [0, 0], [z_pebble, z_pebble], color='black',
                       edgecolor='black', s=160, depthshade=False, zorder=10)
        # Proximity-based position constraint window.
        # Surface remains absolutely flat until the stone physically passes beneath 1.0
        # meter.
        if z_pebble <= 1.0:
            growth_factor = np.exp(-8.0 * (z_pebble**2))
            current_A0 = A0 * growth_factor
            eta_total_single = current_A0 * np.exp(-0.5 * (R_single / sigma)**2)
            eta_total_double = current_A0 * (np.exp(-0.5 * (R_double1 / sigma)**2) + np.exp(-0.5 * (R_double2 / sigma)**2))
        surf1[0] = ax3d_1.plot_surface(X, Y, eta_total_single, cmap='YlGnBu_r',
                                       edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        surf2[0] = ax3d_2.plot_surface(X, Y, eta_total_double, cmap='YlGnBu_r',
                                       edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)

        line1.set_ydata(eta_total_single[center_y_idx, :])

        line2.set_ydata(eta_total_double[center_y_idx, :])
        time_text.set_text(f'Pebbles Released... Time to Surface: {abs(t_sim):.2f} s')
    # --- PHASE 2: ACTIVE PROPAGATION & INTERFERENCE ---
    else:
        t_wave = t_sim
        eps = 0.12
        decay = np.exp(-damping * t_wave)
        eta_s_accum = np.zeros_like(R_single)
        eta_d1_accum = np.zeros_like(R_double1)
        eta_d2_accum = np.zeros_like(R_double2)

        F_k_windowed = A0 * F_k_windowed_base

        for i in range(N_modes):
            kw = k[i]
            om = omega[i]
            amp = F_k_windowed[i] * dk

            # Integrated Bessel wave transformations
            j0_s = np.cos(kw * R_single) if t_wave == 0 else np.cos(kw * R_single - om * t_wave) / np.sqrt(eps + kw * R_single)
            j0_d1 = np.cos(kw * R_double1) if t_wave == 0 else np.cos(kw * R_double1 - om * t_wave) / np.sqrt(eps + kw * R_double1)
            j0_d2 = np.cos(kw * R_double2) if t_wave == 0 else np.cos(kw * R_double2 - om * t_wave) / np.sqrt(eps + kw * R_double2)

            eta_s_accum += amp * j0_s
            eta_d1_accum += amp * j0_d1
            eta_d2_accum += amp * j0_d2

        eta_total_single = eta_s_accum * 0.48 * decay
        eta_total_double = (eta_d1_accum + eta_d2_accum) * 0.48 * decay

        # Enforce clean analytical boundary states directly on the point of contact
        if frame == int(t_fall / 0.045):
            eta_total_single = A0 * np.exp(-0.5 * (R_single / sigma)**2)
            eta_total_double = A0 * np.exp(-0.5 * (R_double1 / sigma)**2) + A0 * np.exp(-0.5 * (R_double2 / sigma)**2)

        # Clear floating point micro rounding error lines to force perfect absolute settling mirror
        eta_total_single[np.abs(eta_total_single) < 1e-3] = 0.0

        eta_total_double[np.abs(eta_total_double) < 1e-3] = 0.0

        # Redraw 3D Surface meshes on layer 1
        surf1[0] = ax3d_1.plot_surface(X, Y, eta_total_single, cmap='YlGnBu_r',
                                       edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        surf2[0] = ax3d_2.plot_surface(X, Y, eta_total_double, cmap='YlGnBu_r',
                                       edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)

        # Slices the 3D grid row where Y=0 to guarantee 100% synchronized profiles
        line1.set_ydata(eta_total_single[center_y_idx, :])

        line2.set_ydata(eta_total_double[center_y_idx, :])

        time_text.set_text(f'Fluid Simulation Processing... Elapsed Time: {t_wave:.2f} s')

    return surf1[0], surf2[0], line1, line2

# ==============================================================================
# 5. Compilation Pipeline
# ==============================================================================
# FIXED: Total active wave fluid simulation clock hard-limited to exactly 15 seconds
total_frames = int(15.0 / 0.045) + int(t_fall / 0.045)
print(f"Compiling a synchronized 15-second fluid matrix layout ({total_frames} frames)...")
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=40, blit=False)
try:
    writer = animation.FFmpegWriter(fps=25, metadata=dict(artist='AI Wave Lab'),
                                    bitrate=3000)
    ani.save('wave_synchronized_matrix_2x2.mp4', writer=writer)

    print("SUCCESS: Synced 2x2 layout video compiled safely.")
except Exception as e:
    ani.save('wave_synchronized_matrix_2x2.html', writer=animation.HTMLWriter(fps=25))

    print("SUCCESS: 15-second settled HTML interactive window compiled safely.")
