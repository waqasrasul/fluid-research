# NOTE: two small fixes versus the pasted original: colorbar(..., ax=ax1) and ray_lines use plot(...)[0], so the script runs on current Matplotlib.
# Author: Waqas Rasul
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def run_perfect_nature_replication_simulation():
    print("Pre-calculating ultra-dense 750x750 convergence matrix for maximum detail accuracy...")

    # 1. Ultra-Dense Sampling Grid (Captures the fine fractal micro-rays below (1,2))
    res_d, res_tau = 750, 750
    d_axis = np.linspace(-1.0, 1.0, res_d)
    tau_axis = np.linspace(0.05, 6.0, res_tau)
    D, T = np.meshgrid(d_axis, tau_axis)

    # Vectorized Core Solver to pre-calculate the complete Lyapunov landscape
    X = np.zeros_like(D)
    Z = np.zeros_like(D)
    DX = np.ones_like(D)
    DZ = -np.ones_like(D)
    log_derivatives = np.zeros_like(D)
    s_w = T / (1.0 - D + 1e-9)

    for _ in range(50):
        t_s = np.where(DZ > 0, -Z / DZ, np.inf)
        t_b = np.where(DZ < 0, (-T - Z) / DZ, np.inf)
        t_l = np.where(DX < 0, (-1.0 - X) / DX, np.inf)
        denom = DZ - s_w * DX
        t_sl = np.where(np.abs(denom) > 1e-5, (s_w * (X - 1.0) - Z) / denom, np.inf)
        t_sl = np.where(t_sl > 1e-4, t_sl, np.inf)

        t_hit = np.minimum(np.minimum(t_s, t_b), np.minimum(t_l, t_sl))
        X = X + DX * t_hit
        Z = Z + DZ * t_hit

        hit_s = (t_hit == t_s) & (t_s < np.inf)
        hit_b = (t_hit == t_b) & (t_b < np.inf)
        hit_l = (t_hit == t_l) & (t_l < np.inf)
        hit_sl = (t_hit == t_sl) & (t_sl < np.inf)

        DZ = np.where(hit_s | hit_b, -DZ, DZ)
        DX = np.where(hit_l, -DX, DX)

        s_in = DZ / DX
        gamma = np.abs((s_w - s_in) / (s_w + s_in + 1e-9))
        log_derivatives += np.where(hit_sl, np.log(gamma + 1e-12), 0.0)
        DX = np.where(hit_sl, -DX, DX)

    lyapunov_grid = np.log10(np.abs(log_derivatives / 50.0) + 1e-10)
    lyapunov_grid = np.clip(lyapunov_grid, -10.0, 0.0)

    subcritical_mask = T < (1.0 - D)
    masked_lyapunov = np.ma.masked_where(subcritical_mask, lyapunov_grid)

    # Initialize dynamic display matrix (starts fully hidden)
    live_display_grid = np.full_like(masked_lyapunov, np.nan)

    # 2. Fluid Solver Definition (Right Panel)
    def trace_ray_bundle(tau_val, x_start_points):
        bundle_paths = []
        d_fixed = 0.0
        slope_k = tau_val / (1.0 - d_fixed) if tau_val > 0 else 0.0

        for x0 in x_start_points:
            x, z = x0, 0.0
            dx, dz = 1.0, -1.0
            path = [(x, z)]

            for _ in range(120):
                t_opts = {}
                if dz > 0:
                    t_s = -z / dz
                    if t_s > 1e-4:
                        x_s = x + dx * t_s
                        if -1.0 <= x_s <= 1.0: t_opts[t_s] = ('s', x_s, 0.0)
                if dx < 0:
                    t_l = (-1.0 - x) / dx
                    if t_l > 1e-4:
                        z_l = z + dz * t_l
                        if -tau_val <= z_l <= 0.0: t_opts[t_l] = ('l', -1.0, z_l)
                if dz < 0:
                    t_b = (-tau_val - z) / dz
                    if t_b > 1e-4:
                        x_b = x + dx * t_b
                        if -1.0 <= x_b <= d_fixed: t_opts[t_b] = ('b', x_b, -tau_val)

                denom = (dz - slope_k * dx)
                if abs(denom) > 1e-5:
                    t_sl = (slope_k * (x - 1.0) - z) / denom
                    if t_sl > 1e-4:
                        x_sl = x + dx * t_sl
                        z_sl = z + dz * t_sl
                        if d_fixed <= x_sl <= 1.0 and -tau_val <= z_sl <= 0.0:
                            t_opts[t_sl] = ('sl', x_sl, z_sl)

                if not t_opts: break
                t_hit = min(t_opts.keys())
                b_hit, x, z = t_opts[t_hit]
                path.append((x, z))

                if b_hit in ['s', 'b']: dz = -dz
                elif b_hit == 'l': dx = -dx
                elif b_hit == 'sl': dx, dz = -dx, -dz
            bundle_paths.append(np.array(path))
        return bundle_paths

    # 3. Canvas Configuration Setup
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=150)

    # Bilinear filtering ensures ultra-smooth color transitions over 750 grid subdivisions
    img_plot = ax1.imshow(live_display_grid, extent=[-1.0, 1.0, 0.0, 6.0],
                          origin='lower', cmap='bone',
                          vmin=-10, vmax=0, aspect='auto',
                          interpolation='bilinear')

    cbar = fig.colorbar(img_plot, ax=ax1, orientation='vertical', pad=0.05, shrink=0.85)
    cbar.set_label(r'$\log_{10}(-\lambda)$', fontsize=11, labelpad=10)
    cbar.set_ticks(list(range(-10, 1)))

    ax1.plot(d_axis, 1.0 - d_axis, 'k--', lw=1.3, alpha=0.6, label=r'$\tau = 1 - d$')
    laser_dot, = ax1.plot([], [], color='#FF3B30', marker='o', markersize=8, zorder=10)

    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(0.0, 6.0)
    ax1.set_xlabel(r'$d$', fontsize=13)
    ax1.set_ylabel(r'$\tau$', fontsize=13, rotation=0, labelpad=12)
    ax1.set_title("1. Physical Convergence Landscape [Figure 2]", fontsize=11, weight='bold')

    label_configs = {
        'corner': {'pos': (-0.5, 0.3),  'tau_trigger': 0.4, 'text': 'corner', 'ha': 'center'},
        '(3,1)':  {'pos': (0.58, 0.54), 'tau_trigger': 0.6, 'text': '(3,1)',  'ha': 'center'},
        '(2,1)':  {'pos': (0.29, 0.85), 'tau_trigger': 0.9, 'text': '(2,1)',  'ha': 'center'},
        '(1,1)':  {'pos': (0.0, 1.5),   'tau_trigger': 1.6, 'text': '(1,1)',  'ha': 'center'},
        '(2,3)':  {'pos': (-0.35, 2.15), 'tau_trigger': 2.2, 'text': '(2,3)', 'ha': 'center'},
        '(1,3)':  {'pos': (-0.45, 3.55), 'tau_trigger': 3.6, 'text': '(1,3)', 'ha': 'center'},
        '(1,2)':  {'pos': (0.98, 4.06), 'tau_trigger': 4.1, 'text': '(1,2)',  'ha': 'right'}
    }

    # Generate sweeping scan trajectory mapping values side-to-side
    laser_path_d = []
    laser_path_tau = []
    sweep_tau_axis = np.linspace(0.05, 6.0, 220)
    sweep_d_axis = np.linspace(-1.0, 1.0, 220)

    for t_idx, tau_val in enumerate(sweep_tau_axis):
        valid_d = sweep_d_axis[sweep_d_axis >= (1.0 - tau_val)]
        if len(valid_d) == 0: continue
        d_sweep = valid_d if t_idx % 2 == 0 else valid_d[::-1]
        for d_val in d_sweep:
            laser_path_d.append(d_val)
            laser_path_tau.append(tau_val)

    text_handles = {}
    for name, config in label_configs.items():
        text_handles[name] = ax1.text(config['pos'][0], config['pos'][1], config['text'],
                                      fontsize=9,
                                      weight='bold', ha=config['ha'], va='center',
                                      alpha=0.0, clip_on=False)
    text_handles['corner'].set_alpha(1.0)

    # Right Plot Setup
    ax2.plot([-1.0, 1.0], [0.0, 0.0], 'k-', lw=2.5, zorder=5)
    bot_line,   = ax2.plot([], [], 'k-', lw=2.5, zorder=5)
    slope_line, = ax2.plot([], [], 'k-', lw=2.5, zorder=5)
    left_line,  = ax2.plot([], [], 'k-', lw=2.5, zorder=5)

    ray_colors = ['#FF3B30', '#007AFF', '#34C759']
    ray_lines = [ax2.plot([], [], color=c, lw=1.5, alpha=0.9, zorder=4)[0] for c in ray_colors]

    ax2.set_xlim(-1.1, 1.1)
    ax2.set_xlabel(r'$x$ Coordinate Space', fontsize=11)
    ax2.set_ylabel(r'$z$ Coordinate Space', fontsize=11)
    ax2.set_title("2. Synchronized Physical Fluid Ray Solver", fontsize=11, weight='bold')
    ax2.grid(True, linestyle=':', alpha=0.3)

    plt.tight_layout()

    total_frames = len(laser_path_d)

    # SPEED OPTIMIZATION: Stride set to 165 to finish the 750x750 animation loop in ~14.5 seconds
    frame_stride = 165
    frames_range = range(0, total_frames, frame_stride)

    # 4. Continuous Sweeping Animation Loop
    def update(f_idx):
        frame = frames_range[f_idx]
        p_d = laser_path_d[frame]
        p_tau = laser_path_tau[frame]

        laser_dot.set_data([p_d], [p_tau])

        # Cumulative row-unmasking logic
        reveal_mask = (T <= p_tau)
        live_display_grid[reveal_mask] = masked_lyapunov[reveal_mask]
        img_plot.set_data(live_display_grid)

        for name, config in label_configs.items():
            if p_tau >= config['tau_trigger']:
                text_handles[name].set_alpha(1.0)

        ax2.set_ylim(-p_tau - 0.2, 0.2)
        left_line.set_data([-1.0, -1.0], [-p_tau, 0.0])
        bot_line.set_data([-1.0, 0.0], [-p_tau, -p_tau])
        slope_line.set_data([0.0, 1.0], [-p_tau, 0.0])

        x_origins = [-0.35, -0.40, -0.45]
        paths = trace_ray_bundle(p_tau, x_origins)
        for line, path in zip(ray_lines, paths):
            line.set_data(path[:, 0], path[:, 1])

        return [img_plot, laser_dot, left_line, bot_line, slope_line] + ray_lines + list(text_handles.values())

    print("Compiling split-screen video matrix timeline...")
    ani = animation.FuncAnimation(fig, update, frames=len(frames_range), interval=20, blit=False)
    ani.save('wave_attractor_coupled_reveal.mp4', writer='ffmpeg', fps=30, dpi=150)
    print("Video loop successfully exported as 'wave_attractor_coupled_reveal.mp4'!")

if __name__ == "__main__":
    run_perfect_nature_replication_simulation()
