# Author: Waqas Rasul
# 2x4 3D wave interaction and dispersions: four scenarios side by side (3D surface + 1D profile)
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

# Reference Heights

h_base = 6.0

t_fall_base = np.sqrt(2 * h_base / g)

# --- COL 1: Original Scenario (Single Pebble, Centre) ---

t_hit_c1 = t_fall_base

# --- COL 2: Original Scenario (Two Pebbles, Symmetrical) ---

t_hit_c2 = t_fall_base

# --- COL 3: Delayed Drop Scenario (Same Height, Delay Shifted) ---

t_rel_c3_p1 = 0.0

t_rel_c3_p2 =1.5

t_hit_c3_p1 = t_rel_c3_p1 + t_fall_base
t_hit_c3_p2 = t_rel_c3_p2 + t_fall_base
# --- COL 4: Different Heights Scenario (Simultaneous Release) ---
h_c4_p1, h_c4_p2 = 8.0, 3.0
t_fall_c4_p1 = np.sqrt(2 * h_c4_p1 /g)
t_fall_c4_p2 = np.sqrt(2 * h_c4_p2 / g)
t_hit_c4_p1 = t_fall_c4_p1
t_hit_c4_p2 = t_fall_c4_p2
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
# 4. 2x4 Subplot Architecture Configuration
# ==============================================================================
# Sized dynamically with structural margins to accommodate text positioning
fig, axs = plt.subplots(2, 4, figsize=(22, 11),
                        gridspec_kw={'height_ratios': [3.6, 1.0]})
fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.88, wspace=0.22,
                    hspace=0.45)
# Setup the 3D rows cleanly
ax3d = []
titles_3d = [
    r'$\mathbf{Scenario\ 1:\ Single\ Pebble}$\n3D Surface View ($x=0$)',
    r'$\mathbf{Scenario\ 2:\ Twin\ Pebbles}$\n3D Surface View ($x=\pm 8$)',
    r'$\mathbf{Scenario\ 3:\ Delayed\ Drop}$\n3D Surface View ($\Delta t = 1.5\,\mathrm{s}$)',
    r'$\mathbf{Scenario\ 4:\ Varied\ Heights}$\n3D Surface View ($h_1=8\,\mathrm{m},\ h_2=3\,\mathrm{m}$)'
]
for i in range(4):
    fig.delaxes(axs[0, i])
    ax = fig.add_subplot(2, 4, i + 1, projection='3d', computed_zorder=False)
    ax.set_zlim(-1.0, 8.5)
    ax.axis('off')
    pos = ax.get_position()
    # Boost dimensions vertically to take advantage of dead space
    ax.set_position([pos.x0, pos.y0 - 0.03, pos.width, pos.height * 1.12])
    ax.dist = 3.8
    ax.view_init(elev=32, azim=-45)
    ax.set_title(titles_3d[i], fontsize=11, pad=10)
    ax3d.append(ax)
# Setup the matching 2D bottom layout
ax2d = [axs[1, i] for i in range(4)]
titles_2d = [
    r'Single Drop Profile: $\eta(x, Y=0)$',
    r' Twin Symmetrical Profile: $\eta(x, Y=0)$',
    r'Delayed Drop Profile: $\eta(x, Y=0)$',
    r'Variable Heights Profile: $\eta(x, Y=0)$'
]
for i, (ax, title) in enumerate(zip(ax2d, titles_2d)):
    ax.set_xlim(-x_max, x_max)
    ax.set_ylim(-0.9, 1.9)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_xlabel(r'Spatial Coordinate, $x$ ($\mathrm{m}$)', fontsize=9)
    if i == 0:
        ax.set_ylabel(r'Wave Amplitude, $\eta$',
                      fontsize=11)

    ax.set_title(title, fontsize=10, pad=10)
# Initialize Artist Storage Pipelines
surfs = [None] * 4
lines = [None] * 4
line_colors = ['#004c6d', '#257d9d', '#990000', '#c45a11']
Z_flat = np.zeros_like(X)
for i in range(4):
    surfs[i] = ax3d[i].plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none',
                                    vmin=-0.5, vmax=1.2, zorder=1)
    lines[i], = ax2d[i].plot(x, np.zeros_like(x), color=line_colors[i], linewidth=2.5)
time_text = fig.text(0.5, 0.94, "", ha='center', fontsize=14, fontweight='bold', color='black')
# ==============================================================================
# 5. Physics Helper Kernel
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
# 6. Unified Core Animation Pipeline
# ==============================================================================
def update(frame):
    t_sim = frame * 0.045
    # Wipe canvas structures safely
    for i in range(4):
        for art in list(ax3d[i].collections):
            art.remove()
    eta = [np.zeros_like(X) for _ in range(4)]
    # -------------------------------------------------------
    # COLUMN 1: Original Single Pebble Drop
    # -------------------------------------------------------
    if t_sim < t_hit_c1:
        z_c1 = max(0.0, h_base - 0.5 * g * t_sim**2)
        ax3d[0].scatter([0], [0], [z_c1], color='black', edgecolor='black', s=160,
                        depthshade=False, zorder=10)
    else:
        eta[0] += compute_wave_profile(R_center, t_sim - t_hit_c1)
    # -------------------------------------------------------
    # COLUMN 2: Original Symmetrical Twin Pebble Drop
    # -------------------------------------------------------
    if t_sim < t_hit_c2:
        z_c2 = max(0.0, h_base - 0.5 * g * t_sim**2)
        ax3d[1].scatter([-x_offset, x_offset], [0, 0], [z_c2, z_c2], color='black', edgecolor='black',
                        s=160, depthshade=False, zorder=10)
    else:
        eta[1] += compute_wave_profile(R1, t_sim - t_hit_c2) + compute_wave_profile(R2, t_sim - t_hit_c2)
    # -------------------------------------------------------
    # COLUMN 3: Delayed Symmetrical Drop
    # -------------------------------------------------------
    if t_sim < t_hit_c3_p1:
        z3_1 = max(0.0, h_base - 0.5 * g * t_sim**2)
        ax3d[2].scatter([-x_offset], [0], [z3_1], color='black', edgecolor='black', s=160,
                        depthshade=False, zorder=10)
    else:
        eta[2] += compute_wave_profile(R1, t_sim - t_hit_c3_p1)

    if t_sim < t_hit_c3_p2:
        if t_sim >= t_rel_c3_p2:
            z3_2 = max(0.0, h_base - 0.5 * g * (t_sim - t_rel_c3_p2)**2)
            ax3d[2].scatter([x_offset], [0], [z3_2], color='black', edgecolor='black', s=160,
                            depthshade=False, zorder=10)
    else:
        eta[2] += compute_wave_profile(R2, t_sim - t_hit_c3_p2)
    # -------------------------------------------------------
    # COLUMN 4: Varied Target Heights Drop
    # -------------------------------------------------------
    if t_sim < t_hit_c4_p1:
        z4_1 = max(0.0, h_c4_p1 - 0.5 * g * t_sim**2)
        ax3d[3].scatter([-x_offset], [0], [z4_1], color='black', edgecolor='black', s=160,
                        depthshade=False, zorder=10)
    else:
        eta[3] += compute_wave_profile(R1, t_sim - t_hit_c4_p1)

    if t_sim < t_hit_c4_p2:
        z4_2 = max(0.0, h_c4_p2 - 0.5 * g * t_sim**2)
        ax3d[3].scatter([x_offset], [0], [z4_2], color='black', edgecolor='black', s=160,
                        depthshade=False, zorder=10)
    else:
        eta[3] += compute_wave_profile(R2, t_sim - t_hit_c4_p2)
    # Handle explicit boundary states right on frames of contact
    contact_checks = [
        (t_hit_c1, [R_center], 0), (t_hit_c2, [R1, R2], 1),
        (t_hit_c3_p1, [R1], 2), (t_hit_c3_p2, [R2], 2),
        (t_hit_c4_p1, [R1], 3), (t_hit_c4_p2, [R2], 3)
    ]
    for t_hit, r_mats, idx in contact_checks:
        if abs(t_sim - t_hit) < 0.025:
            for r_mat in r_mats:
                eta[idx] += A0 * np.exp(-0.5 * (r_mat / sigma)**2)
    # Render surface mappings and cross-sections
    for i in range(4):
        eta[i][np.abs(eta[i]) < 1e-3] = 0.0
        ax3d[i].plot_surface(X, Y, eta[i], cmap='YlGnBu_r', edgecolor='none',
                             vmin=-0.5, vmax=1.2, zorder=1)
        lines[i].set_ydata(eta[i][center_y_idx, :])

    # Centred runtime configuration using standard raw math text strings
    time_text.set_text(r"$\mathrm{{Unified\ Simulation\ System\ Runtime,}}\ t = {:.2f}\,\mathrm{{s}}$".format(t_sim))
    return lines
# ==============================================================================
# 7. Computation Pipeline
# ==============================================================================
total_duration = 15.0
total_frames = int(total_duration / 0.045)
print(f"Compiling a unified 2x4 layout visual matrix ({total_frames} frames)...")
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=40, blit=False)

try:
    writer = animation.FFmpegWriter(fps=25, metadata=dict(artist='AI Wave Lab'),
                                    bitrate=3000)

    ani.save('wave_synchronized_matrix_2x4.mp4', writer=writer)
    print("SUCCESS: Unified 2x4 layout video compiled safely.")
except Exception as e:
    # NOTE: the source PDF ends at "except Exception as e:" (truncated); the lines
    # below follow the HTML fallback used in the sibling scripts.
    ani.save('wave_synchronized_matrix_2x4.html', writer=animation.HTMLWriter(fps=25))
    print("SUCCESS: Unified 2x4 layout HTML interactive window compiled safely.")
