# ==============================================================================
# WAVE ATTRACTOR SIMULATION ENGINE: Figure 10
# ==============================================================================
# Author: Waqas Rasul
# Date: October 2026
# Project: 10-Year Decadal Hydrodynamics Synthesis Study
# Reference: Maas, L.R.M. (2005) "Wave Attractors: Linear Yet Nonlinear"
#            International Journal of Bifurcation and Chaos, 15(9), 2757-2782.
# Description: Generates a high-definition monochrome MP4 video file
#              modeling geometric wave-focusing and critical slope
#              reflection properties in a parabolic stratified channel.
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Clean, Minimalist Layout Setup ---
plt.rcParams.update({
    "text.usetex": False,         # Avoids external system LaTeX dependencies
    "font.family": "sans-serif",  # Uses standard system fonts to prevent crashes
    "mathtext.fontset": "stix",   # High-quality academic math symbols style
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10
})

# --- Core Simulation Configuration ---
tau = 0.9          # Virtual depth parameter from Figure 10
total_steps = 260  # Total step count to let the dense web fully unfold

# Initial conditions (Launch from the surface, shooting down-left)
x_start, z_start = 0.23, 0.0
x, z = x_start, z_start
dx, dz = -1.0, -1.0
x_coords = [x]
z_coords = [z]

# --- Pre-calculate Ray Vectors ---
for _ in range(total_steps):
    t_surface = float('inf')
    t_parabola = float('inf')
    if dz > 0:
        t_s = -z / dz
        if t_s > 1e-5:
            x_s = x + dx * t_s
            if -1.0 <= x_s <= 1.0:
                t_surface = t_s
    a_q = tau
    b_q = 2.0 * tau * x * dx - dz
    c_q = tau * (x**2) - tau - z
    discriminant = b_q**2 - 4 * a_q * c_q
    if discriminant >= 0:
        r1 = (-b_q + np.sqrt(discriminant)) / (2 * a_q)
        r2 = (-b_q - np.sqrt(discriminant)) / (2 * a_q)
        valid_roots = [r for r in [r1, r2] if r > 1e-5]
        if valid_roots:
            t_parabola = min(valid_roots)
    if t_surface == float('inf') and t_parabola == float('inf'):
        break
    if t_surface < t_parabola:
        x = x + dx * t_surface
        z = 0.0
        dz = -1.0
    else:
        x = x + dx * t_parabola
        z = -tau * (1.0 - x**2)
        local_slope = 2.0 * tau * x
        if abs(local_slope) > 1.0:
            dx = -dx
        else:
            dz = -dz
    x_coords.append(x)
    z_coords.append(z)

# --- Monochrome Animation Engine Setup ---
fig, ax = plt.subplots(figsize=(8, 5.5))
X_p = np.linspace(-1, 1, 500)
Z_p = -tau * (1 - X_p**2)

# Bold solid black boundaries
ax.plot(X_p, Z_p, color='#000000', lw=2.5, zorder=4, label='_nolegend_')
ax.plot([-1, 1], [0, 0], color='#000000', lw=2.5, zorder=4, label='_nolegend_')

# High-contrast line styling with LaTeX formatted labels
transient_line, = ax.plot([], [], color='#999999', lw=0.7, linestyle='--', alpha=0.6,
                          label=r'Transient rays web')
attractor_line, = ax.plot([], [], color='#000000', lw=1.8,
                          label=r'Converged attractor limit cycle ($X_\infty$)')
lead_dot, = ax.plot([], [], 'o', color='#000000', markersize=6, zorder=5)

# Visual marker at the exact injection origin point
start_marker, = ax.plot([], [], 's', color='#000000', markersize=7,
                        fillstyle='none', markeredgewidth=1.5, zorder=6,
                        label=r'Wave source ($X_0$)')

# Academic Text Elements for Counter (Using explicit serif tracking)
counter_text = ax.text(-1.0, 0.05, '', fontsize=11, fontfamily='serif',
                       fontweight='bold', va='bottom', ha='left')

# Padded window limits to prevent curves from clipping the labels
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.05, 0.15)
ax.set_title(r"Wave Attractor Limit Cycle in a Parabolic Channel ($\tau = 0.9$)", pad=15)
ax.set_xlabel(r"Stretched Horizontal Axis ($x$)")
ax.set_ylabel(r"Stretched Vertical Axis ($Z$)")

# Minimalist grid
ax.grid(True, linestyle=':', color='#cccccc', alpha=0.5)

# Position legend safely outside/below the box
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), frameon=True,
          edgecolor='#cccccc', ncol=3)
plt.tight_layout()

split_idx = 160

# Pad the beginning with 15 frames of a completely empty basin
total_frames = len(x_coords) + 15

def update(frame):
    if frame < 15:
        transient_line.set_data([], [])
        attractor_line.set_data([], [])
        lead_dot.set_data([], [])
        start_marker.set_data([], [])
        counter_text.set_text("Bounces: 0")
        return transient_line, attractor_line, lead_dot, start_marker, counter_text

    ray_frame = frame - 15
    start_marker.set_data([x_start], [z_start])

    if ray_frame == 0:
        lead_dot.set_data([x_start], [z_start])
        counter_text.set_text("Bounces: 0")
        return transient_line, attractor_line, lead_dot, start_marker, counter_text

    current_split = min(split_idx, ray_frame)
    transient_line.set_data(x_coords[:current_split + 1], z_coords[:current_split + 1])

    if ray_frame > split_idx:
        attractor_line.set_data(x_coords[split_idx:ray_frame + 1], z_coords[split_idx:ray_frame + 1])
    else:
        attractor_line.set_data([], [])

    lead_dot.set_data([x_coords[ray_frame]], [z_coords[ray_frame]])
    counter_text.set_text(f"Bounces: {ray_frame}")
    return transient_line, attractor_line, lead_dot, start_marker, counter_text

# Setup animation properties (Cinematic 24 FPS)
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=40, blit=True)

# --- Save to MP4 Video Format ---
print("Compiling frames into a professional monochrome video file...")
ani.save('wave_attractor_professional.mp4', writer='ffmpeg', fps=24, dpi=200)
print("Video file saved successfully as wave_attractor_professional.mp4!")
