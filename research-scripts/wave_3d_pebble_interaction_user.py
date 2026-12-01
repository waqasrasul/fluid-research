# Author: Waqas Rasul
# 3D wave interaction simulation (two pebbles, extended settle)
import numpy as np

import matplotlib.pyplot as plt

import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
# ==============================================================================

# 1. Physics & Spatial Grid Parameters

# ==============================================================================

g = 9.81          # Acceleration due to gravity (m/s**2)

N_modes = 220      # Balanced spectral components

x_max, y_max = 20.0, 20.0

# FLUIDITY BOOSTER: Smooth grid density
Nx, Ny = 150, 150

# WATER WAVE CHARACTERISTICS
sigma = 0.65       # Broad splash radius
A0 = 1.3         # Deep impact peak height
x_offset = 5.0

damping = 0.12     # Natural fluid damping profile

x = np.linspace(-x_max, x_max, Nx)

y = np.linspace(-y_max, y_max, Ny)

X, Y = np.meshgrid(x, y)

R1 = np.sqrt((X + x_offset)**2 + Y**2)

R2 = np.sqrt((X - x_offset)**2 + Y**2)

k = np.linspace(0.1, 9.0, N_modes)

dk = k[1]-k[0] # Full mathematical integration width

# ==============================================================================

# 2. Spectral Initial Conditions & Tapering
# ==============================================================================
F_k = A0 * (sigma**2) * np.exp(- (k**2 * sigma**2) / 2)
alpha = 0.2
window = np.ones_like(k)
taper_len = int(alpha * N_modes)
if taper_len > 0:
    window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed = F_k * window
omega = np.sqrt(g * k)
# Falling kinematics parameters
h_drop = 5.0
t_fall = np.sqrt(2 * h_drop / g)
# ==============================================================================
# 3. 3D Plot Setup & Screen Optimization
# ==============================================================================
fig = plt.figure(figsize=(10, 7))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)

# PERSPECTIVE FIX: Lock visual rendering order

ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
ax.set_position([0.0, -0.05, 1.0, 1.1])

ax.dist = 6.2

# Assign baseline flat water surface to layer 1
Z_flat = np.zeros_like(X)

plot_holder = [ax.plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none', vmin=-0.4, vmax=0.8, zorder=1)]
ax.set_zlim(-0.6, h_drop + 0.5)

ax.axis('off')
time_text = ax.text2D(0.02, 0.94, '', transform=ax.transAxes,
                      fontsize=12, fontweight='bold',
                      color='black')
# ==============================================================================
# 4. Core Animation Loop
# ==============================================================================
def update(frame, plot_holder, time_text):
    t_sim = (frame * 0.045) - t_fall
    # Clean up artist buffers
    plot_holder[0].remove()
    for art in list(ax.collections):
        art.remove()
    eta_total = np.zeros_like(X)
    # --- PHASE 1: MID-AIR FALLING ---
    if t_sim < 0:
        z_pebble = h_drop - 0.5 * g * (t_sim + t_fall)**2
        z_pebble = max(0.0, z_pebble)
        # Keep pebbles cleanly visible on top layer 10
        ax.scatter([-x_offset, x_offset], [0, 0], [z_pebble, z_pebble],
                   color='black', edgecolor='black',
                   s=160, alpha=1.0, depthshade=False,
                   zorder=10)
        time_text.set_text(f'Approaching Impact... t = {t_sim:.2f} s')
    # --- PHASE 2: FLUID RIPPLE INTERACTION
    else:
        t_wave = t_sim
        eta1 = np.zeros_like(R1)
        eta2 = np.zeros_like(R2)
        eps = 0.12
        decay = np.exp(-damping * t_wave)
        for i in range(N_modes):
            kw = k[i]
            om = omega[i]
            amp = F_k_windowed[i] * dk
            j0_approx1 = np.cos(kw * R1) if t_wave == 0 else np.cos(kw * R1 - om * t_wave) / np.sqrt(eps + kw * R1)
            j0_approx2 = np.cos(kw * R2) if t_wave == 0 else np.cos(kw * R2 - om * t_wave) / np.sqrt(eps + kw * R2)
            eta1 += amp * j0_approx1
            eta2 += amp * j0_approx2
        eta_total = (eta1 + eta2) * 0.48 * decay
        if frame == int(t_fall / 0.045):
            eta_total = A0 * np.exp(-0.5 * (R1 / sigma)**2) + A0 * np.exp(-0.5 * (R2 / sigma)**2)

        # Clear micro-fluctuations to force flat-line stability
        eta_total[np.abs(eta_total) < 1e-3] = 0.0
        time_text.set_text(f'Fluid Wave Interference... t = {t_wave:.2f} s')

    # Re-draw organic fluid layer on baseline zorder 1
    plot_holder[0] = ax.plot_surface(X, Y, eta_total, cmap='YlGnBu_r', edgecolor='none',
                                     vmin=-0.35, vmax=0.75, zorder=1)
    ax.view_init(elev=34, azim=-45)

    return plot_holder[0], time_text

# ==============================================================================
# 5. Compilation Pipeline
# ==============================================================================
# EXTENDED: Frames bumped to 700 to track wave activity until perfect stability
print("Compiling full duration fluid settling loop (700 frames)...")
ani = animation.FuncAnimation(fig, update, frames=700, fargs=(plot_holder, time_text),
                              interval=40, blit=False)

try:
    writer = animation.FFmpegWriter(fps=25, metadata=dict(artist='AI Fluid Sim'),
                                    bitrate=2500)
    ani.save('extended_fluid_settle.mp4', writer=writer)
    print("SUCCESS: 700-frame video compiled as 'extended_fluid_settle.mp4'")
except Exception as e:
    ani.save('extended_fluid_settle.html', writer=animation.HTMLWriter(fps=25))
    print("SUCCESS: 700-frame interactive HTML file saved as 'extended_fluid_settle.html'")
