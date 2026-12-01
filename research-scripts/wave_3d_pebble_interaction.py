import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

# ==============================================================================
# 1. Unified Physics & Spatial Parameters
# ==============================================================================
g = 9.81
N_modes = 200
x_max, y_max = 40.0, 40.0
Nx, Ny = 130, 130

sigma = 1.0
A0 = 1.7
x_offset = 8.0
damping = 0.14

x = np.linspace(-x_max, x_max, Nx)
y = np.linspace(-y_max, y_max, Ny)
X, Y = np.meshgrid(x, y)

R_single = np.sqrt(X**2 + Y**2)
R_double1 = np.sqrt((X + x_offset)**2 + Y**2)
R_double2 = np.sqrt((X - x_offset)**2 + Y**2)

k = np.linspace(0.1, 10.0, N_modes)
dk = k[1] - k[0]

# ==============================================================================
# 2. Spectral Initial Profiles & Windowing
# ==============================================================================
F_k_base = (sigma**2) * np.exp(-(k**2 * sigma**2) / 2)
alpha = 0.2
window = np.ones_like(k)
taper_len = int(alpha * N_modes)
if taper_len > 0:
    window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed_base = F_k_base * window
omega = np.sqrt(g * k)

h_drop = 6.0
t_fall = np.sqrt(2 * h_drop / g)
center_y_idx = Ny // 2

# ==============================================================================
# 3. 2x2 Subplot Grid Configuration
# ==============================================================================
fig, axs = plt.subplots(2, 2, figsize=(14, 11), gridspec_kw={'height_ratios': [3.6, 1.0]})
fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.92, wspace=0.14, hspace=0.50)
fig.delaxes(axs[0, 0])
fig.delaxes(axs[0, 1])
ax3d_1 = fig.add_subplot(2, 2, 1, projection='3d', computed_zorder=False)
ax3d_2 = fig.add_subplot(2, 2, 2, projection='3d', computed_zorder=False)

for ax3d, title in zip([ax3d_1, ax3d_2], ['Single Pebble Drop - 3D Surface View', 'Two Pebble Interaction - 3D Surface View']):
    ax3d.set_zlim(-1.0, h_drop + 0.5)
    ax3d.axis('off')
    ax3d.dist = 3.6
    ax3d.view_init(elev=32, azim=-45)
    ax3d.set_title(title, fontsize=12, fontweight='bold', pad=4)

ax2d_1, ax2d_2 = axs[1, 0], axs[1, 1]
for ax2d, title in zip([ax2d_1, ax2d_2], ['Single Pebble Drop - 1D Profile ($\mathit{Y}=0$)', 'Two Pebble Interaction - 1D Profile ($\mathit{Y}=0$)']):
    ax2d.set_xlim(-x_max, x_max)
    ax2d.set_ylim(-0.9, 1.9)
    ax2d.grid(True, linestyle=':', alpha=0.5)
    ax2d.set_xlabel('Distance Across Surface ($\mathit{m}$)', fontsize=10)
    ax2d.set_ylabel('Wave Amplitude ($\eta$)', fontsize=11)
    ax2d.set_title(title, fontsize=11, fontweight='bold', pad=12)

Z_flat = np.zeros_like(X)
surf1 = [ax3d_1.plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)]
surf2 = [ax3d_2.plot_surface(X, Y, Z_flat, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)]
line1, = ax2d_1.plot(x, np.zeros_like(x), color='#004c6d', linewidth=2.5)
line2, = ax2d_2.plot(x, np.zeros_like(x), color='#990000', linewidth=2.5)
time_text = fig.text(0.5, 0.95, "", ha='center', fontsize=14, fontweight='bold', color='black')

def update(frame):
    t_sim = (frame * 0.045) - t_fall
    surf1[0].remove()
    surf2[0].remove()
    for ax3d in [ax3d_1, ax3d_2]:
        for art in list(ax3d.collections):
            art.remove()
    eta_total_single = np.zeros_like(X)
    eta_total_double = np.zeros_like(X)

    if t_sim < 0:
        z_pebble = max(0.0, h_drop - 0.5 * g * (t_sim + t_fall)**2)
        ax3d_1.scatter([0], [0], [z_pebble], color='black', edgecolor='black', s=160, depthshade=False, zorder=10)
        ax3d_2.scatter([-x_offset, x_offset], [0, 0], [z_pebble, z_pebble], color='black', edgecolor='black', s=160, depthshade=False, zorder=10)
        if z_pebble <= 1.0:
            growth_factor = np.exp(-8.0 * (z_pebble**2))
            current_A0 = A0 * growth_factor
            eta_total_single = current_A0 * np.exp(-0.5 * (R_single / sigma)**2)
            eta_total_double = current_A0 * (np.exp(-0.5 * (R_double1 / sigma)**2) + np.exp(-0.5 * (R_double2 / sigma)**2))
        surf1[0] = ax3d_1.plot_surface(X, Y, eta_total_single, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        surf2[0] = ax3d_2.plot_surface(X, Y, eta_total_double, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        line1.set_ydata(eta_total_single[center_y_idx, :])
        line2.set_ydata(eta_total_double[center_y_idx, :])
        time_text.set_text(f'Pebbles Released... Time to Surface: {abs(t_sim):.2f} s')
    else:
        t_wave = t_sim
        eps = 0.12
        decay = np.exp(-damping * t_wave)
        eta_s_accum = np.zeros_like(R_single)
        eta_d1_accum = np.zeros_like(R_double1)
        eta_d2_accum = np.zeros_like(R_double2)
        F_k_windowed = A0 * F_k_windowed_base
        for i in range(N_modes):
            kw, om, amp = k[i], omega[i], F_k_windowed[i] * dk
            j0_s = np.cos(kw * R_single) if t_wave == 0 else np.cos(kw * R_single - om * t_wave) / np.sqrt(eps + kw * R_single)
            j0_d1 = np.cos(kw * R_double1) if t_wave == 0 else np.cos(kw * R_double1 - om * t_wave) / np.sqrt(eps + kw * R_double1)
            j0_d2 = np.cos(kw * R_double2) if t_wave == 0 else np.cos(kw * R_double2 - om * t_wave) / np.sqrt(eps + kw * R_double2)
            eta_s_accum += amp * j0_s
            eta_d1_accum += amp * j0_d1
            eta_d2_accum += amp * j0_d2
        eta_total_single = eta_s_accum * 0.48 * decay
        eta_total_double = (eta_d1_accum + eta_d2_accum) * 0.48 * decay
        if frame == int(t_fall / 0.045):
            eta_total_single = A0 * np.exp(-0.5 * (R_single / sigma)**2)
            eta_total_double = A0 * np.exp(-0.5 * (R_double1 / sigma)**2) + A0 * np.exp(-0.5 * (R_double2 / sigma)**2)
        eta_total_single[np.abs(eta_total_single) < 1e-3] = 0.0
        eta_total_double[np.abs(eta_total_double) < 1e-3] = 0.0
        surf1[0] = ax3d_1.plot_surface(X, Y, eta_total_single, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        surf2[0] = ax3d_2.plot_surface(X, Y, eta_total_double, cmap='YlGnBu_r', edgecolor='none', vmin=-0.5, vmax=1.2, zorder=1)
        line1.set_ydata(eta_total_single[center_y_idx, :])
        line2.set_ydata(eta_total_double[center_y_idx, :])
        time_text.set_text(f'Fluid Simulation Processing... Elapsed Time: {t_wave:.2f} s')
    return surf1[0], surf2[0], line1, line2

total_frames = int(15.0 / 0.045) + int(t_fall / 0.045)
ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=40, blit=False)
plt.show()
