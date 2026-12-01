# Author: Waqas Rasul
import sys

print("[INFO] Initializing Hyper-Dense Orbiting Haze & Glowing Dust Ring...", flush=True)
import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import os

WIDTH, HEIGHT = 1000, 1000

fig = plt.figure(figsize=(10, 10), facecolor='#020205')
ax = fig.add_axes([0.05, 0.05, 0.90, 0.90], facecolor='#020205')

r_event_horizon = 0.75

spawn_limit = 8.5
zoom_limit = 4.5

# HYPER-DENSE POPULATION (12,000 particles): Massive surge in dust & orbiting haze for zero gaps near the core
NUM_INITIAL = 12000
np.random.seed(2026)

x_coords = np.random.uniform(-spawn_limit, spawn_limit, NUM_INITIAL)
y_coords = np.random.uniform(-spawn_limit, spawn_limit, NUM_INITIAL)

distances = np.sqrt(x_coords**2 + y_coords**2)

valid = distances > (r_event_horizon + 0.04)
x_coords = x_coords[valid]
y_coords = y_coords[valid]

TOTAL_FRAMES = 320
fps = 30.0

os.makedirs("generated_media", exist_ok=True)
output_filename = "generated_media/black_hole_dot_plot.mp4"

ax.set_xlim(-zoom_limit, zoom_limit)
ax.set_ylim(-zoom_limit, zoom_limit)
ax.set_aspect('equal')

ax.axhline(0, color='#151522', linestyle='--', linewidth=0.8, alpha=0.4)
ax.axvline(0, color='#151522', linestyle='--', linewidth=0.8, alpha=0.4)
ax.tick_params(colors='#777799', labelsize=10)
for spine in ax.spines.values():
    spine.set_color('#252535')

ax.set_title(r"Hyper-Dense Orbiting Haze & Glowing Event Horizon Ring  $r \in [r_h, r_{\text{zoom}}]$",
             color='#eeeeff', fontsize=12, fontweight='bold', pad=12)
ax.set_xlabel(r"$x / r_g$", color='#aaaaaa', fontsize=11, fontweight='bold')
ax.set_ylabel(r"$z / r_g$", color='#aaaaaa', fontsize=11, fontweight='bold', rotation=0, labelpad=15)

# Unified scatter plot for orbiting haze, streaming matter, and glowing core dust
scatter = ax.scatter([], [], s=[], c=[], cmap='inferno', alpha=0.92, edgecolors='none', zorder=3)

# Clean, text-free black event horizon core
event_horizon = plt.Circle((0, 0), r_event_horizon, color='#000000', zorder=5)
ax.add_patch(event_horizon)

def init():
    scatter.set_offsets(np.empty((0, 2)))
    return scatter,

def update(frame):
    global x_coords, y_coords

    # Continuous heavy outer inflow from all directions streaming into the system
    new_count = 45
    wall = np.random.choice(4, new_count)
    new_x = np.where(wall == 0, -spawn_limit,
            np.where(wall == 1, spawn_limit,
            np.random.uniform(-spawn_limit, spawn_limit, new_count)))
    new_y = np.where(wall == 2, -spawn_limit,
            np.where(wall == 3, spawn_limit,
            np.random.uniform(-spawn_limit, spawn_limit, new_count)))

    x_coords = np.concatenate([x_coords, new_x])
    y_coords = np.concatenate([y_coords, new_y])

    radii = np.sqrt(x_coords**2 + y_coords**2)
    angles = np.arctan2(y_coords, x_coords)

    # Keplerian rotation + strong collective elastic shear near core for fluid orbiting haze
    angular_speeds = 1.2 / (radii ** 1.5)
    elastic_shear = 0.14 * (1.0 / np.maximum(radii - r_event_horizon, 0.025))

    angles += (angular_speeds + elastic_shear) * 0.04

    # Inward radial drift: compresses matter into an ultra-dense, glowing reservoir at the event horizon
    radial_vel = 0.010 * (1.2 / (radii ** 0.75)) * np.clip((radii - r_event_horizon) / 0.3, 0.15, 1.0)
    radii -= radial_vel

    x_coords = radii * np.cos(angles)
    y_coords = radii * np.sin(angles)

    # Remove particles crossing the event horizon
    active = radii >= r_event_horizon
    x_coords = x_coords[active]
    y_coords = y_coords[active]

    curr_radii = np.sqrt(x_coords**2 + y_coords**2)
    coords = np.column_stack((x_coords, y_coords))

    # DENSITY & SIZING RULE:
    # - Outer matter: chunky, bold dots streaming in from afar.
    # - Near event horizon: sizes drop to microscopic micro-dust packed tightly with near-zero gaps,
    #   forming a continuous fluid glowing ring and orbiting haze.
    normalized_dist = np.clip((curr_radii - r_event_horizon) / (spawn_limit - r_event_horizon), 0.0, 1.0)
    sizes = 0.35 + 55.0 * (normalized_dist ** 2.2)

    # Thermal color mapping: high-intensity self-glow right at the inner ring
    proximity = 0.2 + 0.8 * np.clip((spawn_limit - curr_radii) / (spawn_limit - r_event_horizon), 0.0, 1.0)

    scatter.set_offsets(coords)
    scatter.set_array(proximity)
    scatter.set_sizes(sizes)

    if (frame + 1) % 30 == 0:
        print(f"Rendered hyper-dense haze frame {frame + 1}/{TOTAL_FRAMES} (Active particles: {len(x_coords)})...", flush=True)

    return scatter,

ani = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES, init_func=init, interval=33, blit=False)

print("Rendering hyper-dense haze & glowing ring video file...", flush=True)

writer = animation.FFMpegWriter(fps=fps, bitrate=3500, codec='libx264', extra_args=['-pix_fmt', 'yuv420p'])
ani.save(output_filename, writer=writer)
print(f"[SUCCESS] Hyper-dense haze & glowing ring simulation saved to {output_filename}!")
