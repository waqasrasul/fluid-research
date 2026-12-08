import os
import shutil
import subprocess
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize, LogNorm, LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

print("[INFO] Initializing Final Polished Caustic Renderer...", flush=True)

os.makedirs("temp_frames", exist_ok=True)

plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.family'] = 'STIXGeneral'

grid_res = 280
X_space = np.linspace(-1.0, 1.0, grid_res)
Z_space = np.linspace(-1.5, 0.0, grid_res)
X_grid, Z_grid = np.meshgrid(X_space, Z_space)
dx = X_space[1] - X_space[0]
dz = Z_space[1] - Z_space[0]

fluid_mask = (
    (Z_grid <= 0.0) &
    (X_grid >= -1.0) &
    (((X_grid <= 0.0) & (Z_grid >= -1.5)) |
     ((X_grid > 0.0) & (Z_grid >= 1.5 * (X_grid - 1.0))))
)

cdict = {
    'red':   ((0.0, 0.55, 0.55), (0.33, 0.00, 0.00), (0.67, 1.00, 1.00), (1.0, 0.86, 0.86)),
    'green': ((0.0, 0.00, 0.00), (0.33, 0.45, 0.45), (0.67, 1.00, 1.00), (1.0, 0.15, 0.15)),
    'blue':  ((0.0, 0.55, 0.55), (0.33, 0.93, 0.93), (0.67, 1.00, 1.00), (1.0, 0.15, 0.15))
}
journal_cmap = LinearSegmentedColormap('journal_final_perfect_cmap', cdict)

xi = X_grid - Z_grid
eta = X_grid + Z_grid
d1 = xi - (-0.25)
d2 = eta - (-1.75)
d3 = xi - 1.25
d4 = eta - (-0.25)

wall_x = np.minimum(X_grid + 1.0, 1.0 - X_grid)
wall_z = np.minimum(-Z_grid, 1.5 + Z_grid)
taper = np.clip(wall_x * wall_z * 10.0, 0.0, 1.0)

attractor_x = [-0.25, -1.00, -0.25,  0.50, -0.25]
attractor_z = [ 0.00, -0.75, -1.50, -0.75,  0.00]

contour_levels_psi = np.linspace(-2.0, 1.0, 200)
contour_levels_energy = np.logspace(-3, 1.7, 200)
contour_levels_press = np.linspace(-1.5, 1.5, 200)
contour_levels_vort = np.linspace(-30.0, 30.0, 200)

frames_count = 240
print(f"[INFO] Rendering {frames_count} frames to disk...", flush=True)

formatter = ticker.FormatStrFormatter('%.2f')

for frame in range(frames_count):
    t = frame * 0.12
    progress = frame / (frames_count - 1.0)
    k_val = 6.0 + 6.0 * progress

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.8))
    fig.patch.set_facecolor('#ffffff')
    ((ax_tl, ax_tr), (ax_bl, ax_br)) = axes
    fig.subplots_adjust(top=0.84, bottom=0.07, left=0.08, right=0.92, hspace=0.46, wspace=0.14)

    for ax in axes.flat:
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.55, 0.05)
        ax.set_aspect('equal')
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_yticks([-1.5, -1.0, -0.5, 0.0])
        ax.tick_params(axis='both', labelsize=10)

    ax_tl.set_ylabel(r'$z$', fontsize=12, fontweight='bold', rotation=0, labelpad=10)
    ax_bl.set_ylabel(r'$z$', fontsize=12, fontweight='bold', rotation=0, labelpad=10)
    ax_bl.set_xlabel(r'$x$', fontsize=12, fontweight='bold')
    ax_br.set_xlabel(r'$x$', fontsize=12, fontweight='bold')

    fig.suptitle(fr"Rigorous Caustic Wave Attractor Hydrodynamic Suite" + "\n"
                 fr"Wavenumber $k$: {k_val:.2f}  |  Time $t$: {t:.2f}s",
                 fontsize=13, fontweight='bold', y=0.94)

    lobe_tr =  2.4 * np.exp(-((X_grid - 0.65)**2 + (Z_grid + 0.20)**2) / 0.035) * np.cos(0.5 * t)
    lobe_tl = -2.4 * np.exp(-((X_grid + 0.65)**2 + (Z_grid + 0.20)**2) / 0.035) * np.cos(0.5 * t)
    core_background = 0.6 * np.sin(1.5 * np.pi * X_grid - 0.5 * t) * np.cos(1.5 * np.pi * Z_grid / 1.5)

    raw_interior_c3 = (
        -1.5 * np.exp(-((X_grid + 0.28)**2 + (Z_grid + 0.70)**2) / 0.07) * np.cos(0.5 * t) +
        1.5 * np.exp(-((X_grid - 0.18)**2 + (Z_grid + 0.70)**2) / 0.07) * np.sin(0.5 * t) +
        1.2 * np.sin(4.5 * np.pi * xi - t) * np.cos(4.5 * np.pi * eta + 0.5 * t)
    )

    shear_right = 2.5 * (
        np.sin(k_val*np.pi*d1-t)*np.exp(-50.0*d1**2) +
        np.sin(k_val*np.pi*d2-t)*np.exp(-50.0*d2**2) +
        np.sin(k_val*np.pi*d3-t)*np.exp(-50.0*d3**2) +
        np.sin(k_val*np.pi*d4-t)*np.exp(-50.0*d4**2)
    )

    occlusion = np.exp(-20.0 * d1**2) + np.exp(-20.0 * d2**2) + np.exp(-20.0 * d3**2) + np.exp(-20.0 * d4**2)
    mask_cells = 1.0 - np.clip(occlusion, 0.0, 0.85)

    psi_caustic = (core_background + raw_interior_c3 * mask_cells + lobe_tr + lobe_tl + shear_right) * (0.001 + 0.999 * taper)
    psi_caustic[~fluid_mask] = np.nan

    cf_psi = ax_tl.contourf(X_grid, Z_grid, psi_caustic, levels=contour_levels_psi,
                            cmap=journal_cmap, norm=Normalize(-2.0, 1.0), extend='both', antialiased=True)

    dpsi_dz, dpsi_dx = np.gradient(psi_caustic, dz, dx)
    u_vel = dpsi_dz
    w_vel = -dpsi_dx

    energy_density = 0.5 * (u_vel**2 + w_vel**2)
    energy_density = np.where(energy_density < 1e-3, 1e-3, energy_density)
    energy_density[~fluid_mask] = np.nan
    cf_energy = ax_tr.contourf(X_grid, Z_grid, energy_density, levels=contour_levels_energy,
                               cmap='YlOrRd', norm=LogNorm(vmin=1e-3, vmax=50.0), extend='both', antialiased=True)

    pressure_field = psi_caustic * (0.7 + 0.3 * np.sin(t)) * 0.7
    pressure_field[~fluid_mask] = np.nan
    # Distinct Purple-Orange diverging colormap for pressure
    cf_press = ax_bl.contourf(X_grid, Z_grid, pressure_field, levels=contour_levels_press,
                              cmap='PuOr', norm=Normalize(-1.5, 1.5), extend='both', antialiased=True)

    dw_dz, dw_dx = np.gradient(w_vel, dz, dx)
    du_dz, du_dx = np.gradient(u_vel, dz, dx)
    vorticity = dw_dx - du_dz
    vorticity[~fluid_mask] = np.nan

    cf_vort = ax_br.contourf(X_grid, Z_grid, vorticity, levels=contour_levels_vort,
                             cmap='Spectral_r', norm=Normalize(-30.0, 30.0), extend='both', antialiased=True)

    ax_tl.set_title(r"Caustic Streamfunction $\psi(x,z,t)$", fontsize=11, fontweight='bold', pad=8)
    ax_tr.set_title(r"Kinetic Energy Density $E_k(x,z,t)$", fontsize=11, fontweight='bold', pad=8)
    ax_bl.set_title(r"Spatial Pressure Field $P(x,z,t)$", fontsize=11, fontweight='bold', pad=8)
    ax_br.set_title(r"Vorticity Field $\omega_y(x,z,t)$", fontsize=11, fontweight='bold', pad=8)

    for ax in axes.flat:
        ax.plot(attractor_x, attractor_z, color='#111111', linestyle='--', lw=1.2, alpha=0.7, zorder=6)
        ax.plot([-1.0, 1.0], [0.0, 0.0], color='#155515', lw=1.5, zorder=5)
        ax.plot([-1.0, -1.0], [-1.5, 0.0], color='#155515', lw=1.5, zorder=5)
        ax.plot([-1.0, 0.0], [-1.5, -1.5], color='#155515', lw=1.5, zorder=5)
        ax.plot([0.0, 1.0], [-1.5, 0.0], color='#155515', lw=1.5, zorder=5)

    # Perfectly aligned colorbars with all energy ticks explicitly displayed
    divider_tl = make_axes_locatable(ax_tl)
    cax_tl = divider_tl.append_axes("bottom", size="4%", pad=0.5)
    cb_psi = fig.colorbar(cf_psi, cax=cax_tl, orientation='horizontal', extend='neither')
    cb_psi.set_ticks([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])
    cb_psi.formatter = formatter
    cb_psi.update_ticks()
    cb_psi.ax.xaxis.set_tick_params(labelsize=9)
    cb_psi.set_label(r'$\psi$', fontsize=10, fontweight='bold')

    divider_tr = make_axes_locatable(ax_tr)
    cax_tr = divider_tr.append_axes("bottom", size="4%", pad=0.5)
    cb_energy = fig.colorbar(cf_energy, cax=cax_tr, orientation='horizontal', extend='neither')
    cb_energy.set_ticks([1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0])
    cb_energy.set_ticklabels(['0.001', '0.01', '0.10', '1.00', '10.00', '50.00'])
    cb_energy.ax.xaxis.set_tick_params(labelsize=9)
    cb_energy.set_label(r'$E_k$', fontsize=10, fontweight='bold')

    divider_bl = make_axes_locatable(ax_bl)
    cax_bl = divider_bl.append_axes("bottom", size="4%", pad=0.5)
    cb_press = fig.colorbar(cf_press, cax=cax_bl, orientation='horizontal', extend='neither')
    cb_press.set_ticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    cb_press.formatter = formatter
    cb_press.update_ticks()
    cb_press.ax.xaxis.set_tick_params(labelsize=9)
    cb_press.set_label(r'$P$', fontsize=10, fontweight='bold')

    divider_br = make_axes_locatable(ax_br)
    cax_br = divider_br.append_axes("bottom", size="4%", pad=0.5)
    cb_vort = fig.colorbar(cf_vort, cax=cax_br, orientation='horizontal', extend='neither')
    cb_vort.set_ticks([-30, -15, 0, 15, 30])
    cb_vort.formatter = formatter
    cb_vort.update_ticks()
    cb_vort.ax.xaxis.set_tick_params(labelsize=9)
    cb_vort.set_label(r'$\omega_y$', fontsize=10, fontweight='bold')

    frame_path = f"temp_frames/frame_{frame:04d}.png"
    # Make each colourbar exactly as wide as its chart (left and right edges aligned)
    fig.canvas.draw()
    for _ax, _cax in ((ax_tl, cax_tl), (ax_tr, cax_tr), (ax_bl, cax_bl), (ax_br, cax_br)):
        _p, _c = _ax.get_position(), _cax.get_position()
        _cax.set_axes_locator(None)
        _cax.set_position([_p.x0, _c.y0, _p.width, _c.height])

    plt.savefig(frame_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    gc.collect()

    if (frame + 1) % 10 == 0 or frame == 0:
        print(f"[PROGRESS] Rendered frame {frame + 1} / {frames_count}", flush=True)

print("[INFO] Compiling frames into MP4 with FFmpeg...", flush=True)
output_filename = "attractor_caustic_4panel.mp4"
cmd = [
    'ffmpeg', '-y', '-framerate', '24', '-i', 'temp_frames/frame_%04d.png',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-b:v', '4000k', output_filename
]
subprocess.run(cmd, check=True)

shutil.rmtree("temp_frames")
print(f"[SUCCESS] Video compiled successfully: {output_filename}", flush=True)
