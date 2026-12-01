# ==============================================================================
# WAVE ATTRACTOR SIMULATION ENGINE: HIGH-RESOLUTION FRACTAL ZOOM (FIGURE 9)
# ==============================================================================
# Author: Waqas Rasul
# Date:      October 2026
# Description: Corrected side-by-side simulation matching Figure 9 specifications.
#          Progressively reveals fractal sub-branches using distinct ink
#          and dynamic leading red laser dots, with telemetry positioned
#          cleanly above the channel boundary structure.
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Set Universally Available, Professional Academic Style ---
plt.rcParams.update({
    "text.usetex": False,         # Avoids external system LaTeX dependencies
    "font.family": "sans-serif",  # Bulletproof system fonts to prevent crashes
    "mathtext.fontset": "stix",   # High-quality academic math symbols style
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9
})

# --- Step 1: Pre-calculate the Figure 9 Fractal Dataset ---
tau_min = 2.0 / 3.0
tau_max = np.sqrt(5.0) - 1.5
print(f"Pre-calculating high-precision dataset across [{tau_min:.4f}, {tau_max:.4f}]...")
tau_axis = np.linspace(tau_min, tau_max, 300)
bif_x = []
bif_y = []

def get_stable_reflections(t_val):
    # Exact initial parameters from the paper: X0 = 0.123456789, directed rightward
    x, z = 0.123456789, 0.0
    dx, dz = 1.0, -1.0
    surface_hits = []
    # Increased to 800 total steps to guarantee absolute convergence in low-amplitude zones
    for step in range(800):
        t_surface = float('inf')
        t_parabola = float('inf')
        if dz > 0:
            t_s = -z / dz
            if t_s > 1e-5:
                x_s = x + dx * t_s
                if -1.0 <= x_s <= 1.0:
                    t_surface = t_s
        a_q = t_val
        b_q = 2.0 * t_val * x * dx - dz
        c_q = t_val * (x**2) - t_val - z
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
            # Discard the first 600 transient bounces; plot only the stable remainder
            if step > 600:
                surface_hits.append(x)
        else:
            x = x + dx * t_parabola
            z = -t_val * (1.0 - x**2)
            local_slope = 2.0 * t_val * x
            if abs(local_slope) > 1.0:
                dx = -dx
            else:
                dz = -dz
    return list(set(np.round(surface_hits, 4))) if surface_hits else []

for t in tau_axis:
    hits = get_stable_reflections(t)
    for h in hits:
        bif_x.append(t)
        bif_y.append(h)

# Convert to numpy arrays for fast logical masking updates
bif_x = np.array(bif_x)
bif_y = np.array(bif_y)

# --- Step 2: Establish Layout Scaffolding ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))

# Panel 1: The Dynamic Zoomed Bifurcation Diagram (Initialized Empty for Time Reveal)
# Matched to the exact high-definition dark academic ink formatting (s=2.5, marker='o')
bif_scatter = ax1.scatter([], [], s=2.5, color='#333333', alpha=0.7, marker='o',
                          label='_nolegend_')
# Red laser dots tracker initialized empty (clip_on=False prevents dots from shearing at edges)
laser_dots, = ax1.plot([], [], color='#FF3B30', marker='o', markersize=4, linestyle='',
                       zorder=5, clip_on=False,
                       label=r'Fractal sweep ($\tau$)')

ax1.set_xlim(tau_min - 0.002, tau_max + 0.002)
ax1.set_ylim(-1.02, 1.02)
ax1.set_title(r'Fractal Space Expansion Zoom (Figure 9)')
ax1.set_xlabel(r'Virtual Basin Depth ($\tau$)')
ax1.set_ylabel(r'Asymptotic Surface Reflections ($X_\infty$)')
ax1.grid(True, linestyle=':', color='#e0e0e0')
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), frameon=True)

# Panel 2: The Physical Fluid Channel
X_parabola = np.linspace(-1, 1, 300)
basin_curve, = ax2.plot(X_parabola, -tau_min * (1 - X_parabola**2), color='#000000', lw=2.5,
                        zorder=4)
ax2.plot([-1, 1], [0, 0], color='#000000', lw=2.5, zorder=4)
ray_line, = ax2.plot([], [], color='#000000', lw=1.2, alpha=0.9)

ax2.set_xlim(-1.1, 1.1)
ax2.set_ylim(-1.05, 0.15)
ax2.set_title(r'Physical Domain Fine Structure')
ax2.set_xlabel(r'Stretched Axis ($X$)')
ax2.set_ylabel(r'Stretched Axis ($Z$)')
ax2.grid(True, linestyle=':', color='#e0e0e0')

# Telemetry Text: Repositioned cleanly in the upper white space above the parabolic channel boundaries
param_text = ax2.text(0.05, 0.90, '', transform=ax2.transAxes,
                      fontfamily='serif', fontsize=10, fontweight='bold', zorder=6)

plt.tight_layout()

# --- Step 3: Run Full Trajectory Calculations for Individual Animation Frames ---
def get_full_trajectory(t_val):
    x, z = 0.123456789, 0.0
    dx, dz = 1.0, -1.0
    coords = [(x, z)]
    # Generates extra buffer steps to ensure a completely stabilized loop trace
    for _ in range(260):
        t_surface = float('inf')
        t_parabola = float('inf')
        if dz > 0:
            t_s = -z / dz
            if t_s > 1e-5:
                x_s = x + dx * t_s
                if -1.0 <= x_s <= 1.0:
                    t_surface = t_s
        a_q = t_val
        b_q = 2.0 * t_val * x * dx - dz
        c_q = t_val * (x**2) - t_val - z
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
            z = -t_val * (1.0 - x**2)
            if abs(2.0 * t_val * x) > 1.0:
                dx = -dx
            else:
                dz = -dz
        coords.append((x, z))
    return np.array(coords)

# --- Step 4: Frame Update Animation Loop ---
def update(frame):
    current_tau = tau_axis[frame]

    # 1. Progressively reveal the bifurcation solution markers up to the current scan position
    visible_mask = bif_x <= current_tau
    x_visible = bif_x[visible_mask]
    y_visible = bif_y[visible_mask]
    bif_scatter.set_offsets(np.c_[x_visible, y_visible])

    # 2. Identify points exactly matching current_tau to dynamically seed the target red laser dots
    current_mask = bif_x == current_tau
    x_dots = bif_x[current_mask]
    y_dots = bif_y[current_mask]
    laser_dots.set_data(x_dots, y_dots)

    # 3. Re-calculate physical boundary parabola for the changing tau
    Y_new = -current_tau * (1.0 - X_parabola**2)
    basin_curve.set_ydata(Y_new)

    # 4. Calculate and draw the corresponding wave attractor geometry
    traj = get_full_trajectory(current_tau)
    # Pull and display only the tail end (last 80 steps) to keep the attractor crisp
    ray_line.set_data(traj[180:, 0], traj[180:, 1])

    # 5. Telemetry updates matching the upper white space alignment formatting
    param_text.set_text(f"Fractal Scan:\n$\\tau$ = {current_tau:.4f}")

    return laser_dots, bif_scatter, basin_curve, ray_line, param_text

# Compile video timeline (300 scan stops running at 24 frames per second)
ani = animation.FuncAnimation(fig, update, frames=len(tau_axis), interval=40, blit=True)

# --- Save to MP4 Video Format ---
print("Compiling Figure 9 fractal video clip...")
ani.save('wave_attractor_figure9_zoom.mp4', writer='ffmpeg', fps=24, dpi=200)
print("Video file saved successfully as wave_attractor_figure9_zoom.mp4!")

# --- Automated Colab Trigger Download ---
try:
    from google.colab import files
    files.download('wave_attractor_figure9_zoom.mp4')
except ImportError:
    pass
