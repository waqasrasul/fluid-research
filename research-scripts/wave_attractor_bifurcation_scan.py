# ==============================================================================
# WAVE ATTRACTOR SIMULATION ENGINE: FIGURE 11 BIFURCATION SCANNER
# ==============================================================================
# Author: Waqas Rasul
# Date:      October 2026
# Description: Generates a professional side-by-side video clip. The left
#          panel sweeps dynamic red tracking laser dots across the Figure 11
#          bifurcation diagram, progressively revealing the data points,
#          while the right panel dynamically renders the locked attractor loop.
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

# --- Step 1: Pre-calculate the Figure 11 Bifurcation Dataset ---
print("Pre-calculating parameter space bifurcation data (this takes a moment)...")
tau_axis = np.linspace(0.5, 1.0, 300)  # Resolution of the horizontal scan
bifurcation_data = []

# Helper logic to run a quick 150-bounce trajectory and extract final stable surface hits
def get_stable_reflections(t_val):
    x, z = 0.23, 0.0
    dx, dz = -1.0, -1.0
    surface_hits = []
    for step in range(150):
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
            if step > 100:  # Only record hits after the trajectory stabilizes
                surface_hits.append(x)
        else:
            x = x + dx * t_parabola
            z = -t_val * (1.0 - x**2)
            if abs(2.0 * t_val * x) > 1.0:
                dx = -dx
            else:
                dz = -dz
    return list(set(np.round(surface_hits, 4))) if surface_hits else []

# Compile the plot points array
bif_x = []
bif_y = []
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

# Panel 1: The Dynamic Bifurcation Diagram (Initialized Empty for Time Reveal)
bif_scatter = ax1.scatter([], [], s=2.5, color='#333333', alpha=0.7, marker='o',
                          label='_nolegend_')
# Red laser dots tracker initialized empty (clip_on=False prevents dots from shearing at edges)
laser_dots, = ax1.plot([], [], color='#FF3B30', marker='o', markersize=4, linestyle='',
                       zorder=5, clip_on=False,
                       label=r'Active scan coordinate ($\tau$)')

ax1.set_xlim(0.48, 1.02)
ax1.set_ylim(-1.05, 1.05)
ax1.set_title(r'Parameter Space Diagram (Figure 11)')
ax1.set_xlabel(r'Virtual Basin Depth ($\tau$)')
ax1.set_ylabel(r'Asymptotic Surface Reflections ($X_\infty$)')
ax1.grid(True, linestyle=':', color='#e0e0e0')
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), frameon=True)

# Panel 2: The Physical Fluid Channel
X_parabola = np.linspace(-1, 1, 300)
basin_curve, = ax2.plot(X_parabola, -0.5 * (1 - X_parabola**2), color='#000000', lw=2.5,
                        zorder=4)
ax2.plot([-1, 1], [0, 0], color='#000000', lw=2.5, zorder=4)
ray_line, = ax2.plot([], [], color='#000000', lw=1.3, alpha=0.9)

ax2.set_xlim(-1.1, 1.1)
ax2.set_ylim(-1.05, 0.15)
ax2.set_title(r'Physical Channel Domain Structure')
ax2.set_xlabel(r'Stretched Axis ($X$)')
ax2.set_ylabel(r'Stretched Axis ($Z$)')
ax2.grid(True, linestyle=':', color='#e0e0e0')

# NEW: Positioned telemetry text in the clean upper white space (above Z = 0 line) using transform=ax2.transAxes
param_text = ax2.text(0.05, 0.90, '', transform=ax2.transAxes,
                      fontfamily='serif', fontsize=10, fontweight='bold', zorder=6)

plt.tight_layout()

# --- Step 3: Run Ray Vectors specifically for the animated loop frames ---
def get_full_trajectory(t_val):
    x, z = 0.23, 0.0
    dx, dz = -1.0, -1.0
    coords = [(x, z)]
    for _ in range(160):  # 160 steps ensures it locks fully onto the final shape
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
    # Only draw the final stabilized loop (last 60 segments) to keep the frame crisp
    ray_line.set_data(traj[100:, 0], traj[100:, 1])

    # 5. NEW: Renamed telemetry tracking string header to "Fractal Scan"
    param_text.set_text(f"Fractal Scan:\n$\\tau$ = {current_tau:.3f}")

    return laser_dots, bif_scatter, basin_curve, ray_line, param_text

# Compile video timeline (300 scan stops running at 25 frames per second)
ani = animation.FuncAnimation(fig, update, frames=len(tau_axis), interval=40, blit=True)

# --- Save to MP4 Video Format ---
print("Compiling frames into an educational split-screen video...")
ani.save('wave_attractor_bifurcation_scan.mp4', writer='ffmpeg', fps=25, dpi=200)
print("Video file saved successfully as wave_attractor_bifurcation_scan.mp4!")

# --- Automated Colab Trigger Download ---
try:
    from google.colab import files
    print("Initiating automatic browser file download...")
    files.download('wave_attractor_bifurcation_scan.mp4')
except ImportError:
    print("Not running in Google Colab environment. File is saved to local folder.")
