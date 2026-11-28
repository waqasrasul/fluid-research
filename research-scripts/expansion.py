# =============================================================
# WAVE ATTRACTOR SIMULATION ENGINE: HIGH-RESOLUTION FRACTAL ZOOM (FIGURE 9)
# =============================================================
# Author: Waqas Rasul
# Date: October 2026
# Description: Side-by-side simulation matching Figure 9: progressively reveals fractal sub-branches with leading red laser dots.
# =============================================================
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation

plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9
})

# --- Step 1: Pre-calculate the bifurcation dataset ---
tau_min = 2.0 / 3.0
tau_max = np.sqrt(5.0) - 1.5
tau_axis = np.linspace(tau_min, tau_max, 300)
bif_x = []
bif_y = []


def trace(t_val, steps, x0, dx0, on_hit=None):
    """Ray-trace one trajectory in the parabolic basin z = -tau (1 - x^2)."""
    x, z = x0, 0.0
    dx, dz = dx0, -1.0
    coords = [(x, z)]
    for step in range(steps):
        t_surface = float('inf')
        t_parabola = float('inf')
        if dz > 0:
            t_s = -z / dz
            if t_s > 1e-5:
                x_s = x + t_s * dx
                if -1.0 <= x_s <= 1.0:
                    t_surface = t_s
        a_q = t_val
        b_q = 2.0 * t_val * x * dx - dz
        c_q = t_val * (x ** 2) - t_val - z
        disc = b_q ** 2 - 4 * a_q * c_q
        if disc >= 0:
            r1 = (-b_q + np.sqrt(disc)) / (2 * a_q)
            r2 = (-b_q - np.sqrt(disc)) / (2 * a_q)
            roots = [r for r in (r1, r2) if r > 1e-5]
            if roots:
                t_parabola = min(roots)
        if t_surface == float('inf') and t_parabola == float('inf'):
            break
        if t_surface < t_parabola:
            x = x + dx * t_surface
            z = 0.0
            dz = -1.0
            if on_hit is not None and step > 600:
                on_hit(x)
        else:
            x = x + dx * t_parabola
            z = -t_val * (1.0 - x ** 2)
            if abs(2.0 * t_val * x) > 1.0:
                dx = -dx
            else:
                dz = -dz
        coords.append((x, z))
    return np.array(coords)


def get_stable_reflections(t_val):
    hits = []
    trace(t_val, 800, 0.123456789, 1.0, on_hit=hits.append)
    return list(set(np.round(hits, 4))) if hits else []


print("Pre-calculating dataset (this takes a moment)...")
for t in tau_axis:
    for h in get_stable_reflections(t):
        bif_x.append(t)
        bif_y.append(h)
bif_x = np.array(bif_x)
bif_y = np.array(bif_y)

# --- Step 2: Layout ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
bif_scatter = ax1.scatter([], [], s=2.5, color='#333333', alpha=0.7,
                          marker='o', label='_nolegend_')
laser_dots, = ax1.plot([], [], color='#FF3B30', marker='o', markersize=4,
                       linestyle='', zorder=5, clip_on=False,
                       label=r'Fractal sweep ($\\tau$)')
ax1.set_xlim(tau_min - 0.002, tau_max + 0.002)
ax1.set_ylim(-1.05, 1.05)
ax1.set_title(r"Fractal Space Expansion Zoom (Figure 9)")
ax1.set_xlabel(r'Virtual Basin Depth ($\tau$)')
ax1.set_ylabel(r'Asymptotic Surface Reflections ($X_\infty$)')
ax1.grid(True, linestyle=':', color='#e0e0e0')
ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.22), frameon=True)

X_parabola = np.linspace(-1, 1, 300)
basin_curve, = ax2.plot(X_parabola, -tau_min * (1 - X_parabola ** 2),
                        color='#000000', lw=2.5, zorder=4)
ax2.plot([-1, 1], [0, 0], color='#000000', lw=2.5, zorder=4)
ray_line, = ax2.plot([], [], color='#000000', lw=1.3, alpha=0.9)
ax2.set_xlim(-1.1, 1.1)
ax2.set_ylim(-1.05, 0.15)
ax2.set_title(r"Physical Domain Fine Structure")
ax2.set_xlabel(r"Stretched Axis ($X$)")
ax2.set_ylabel(r"Stretched Axis ($Z$)")
ax2.grid(True, linestyle=':', color='#e0e0e0')
param_text = ax2.text(0.05, 0.90, "", transform=ax2.transAxes,
                      fontfamily='serif', fontsize=10, fontweight='bold',
                      zorder=6)
plt.tight_layout()


# --- Step 3: Frame update ---
def update(frame):
    current_tau = tau_axis[frame]
    mask = bif_x <= current_tau
    bif_scatter.set_offsets(np.c_[bif_x[mask], bif_y[mask]])
    cur = bif_x == current_tau
    laser_dots.set_data(bif_x[cur], bif_y[cur])
    basin_curve.set_ydata(-current_tau * (1.0 - X_parabola ** 2))
    traj = trace(current_tau, 260, 0.123456789, 1.0)
    ray_line.set_data(traj[180:, 0], traj[180:, 1])
    param_text.set_text(f"Fractal Scan:\n$\\tau$ = {current_tau:.4f}")
    return laser_dots, bif_scatter, basin_curve, ray_line, param_text


ani = animation.FuncAnimation(fig, update, frames=len(tau_axis),
                              interval=40, blit=True)

print("Compiling video...")
ani.save('wave_attractor_figure9_zoom.mp4', writer='ffmpeg', fps=24, dpi=200)
print("Video file saved successfully as wave_attractor_figure9_zoom.mp4!")
