import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

plt.rcParams['text.usetex'] = False
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'stix'

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor='white')

# Static mathematical parameters
N = 11          # number to factor
a = 2           # coprime base
Q_reg = 64
Q_diss = 512    # state-space dimension
r = 5           # period of 2^x mod 11
A = Q_diss // r

# Pre-calculated data arrays
x_states = np.arange(Q_reg)
y_periodic = np.array([pow(int(a), int(x), int(N)) for x in x_states])

c_discrete = np.arange(Q_diss)
eps = 1e-9
numerator = np.sin(np.pi * c_discrete * A * r / Q_diss)
denominator = np.sin(np.pi * c_discrete * r / Q_diss) + eps
g_c = (1.0 / np.sqrt(Q_diss * A)) * (numerator / denominator)
abs_g_c = np.abs(g_c)

target_value = 75.0 / 67.0
convergents = np.array([1 / 1, 9 / 8, 19 / 17, 28 / 25, 75 / 67])
steps = np.arange(1, len(convergents) + 1)
raw_errors = np.abs(convergents - target_value)
# Floor the exact zero so the line stays visible on a log scale
errors = np.where(raw_errors == 0, 1e-6, raw_errors)

# Panel 1: quantum register periodicity
scatter_reg = axes[0].scatter([], [], color='black', s=12, zorder=3)
scatter_reg.set_offsets(np.empty((0, 2)))
line_reg, = axes[0].plot([], [], color='black', linestyle=':', linewidth=0.8, alpha=0.5, zorder=2)
axes[0].set_title(r'$\mathrm{Quantum\ Register\ Periodicity}$', fontsize=11, pad=15)
axes[0].set_xlabel(r'$x$', fontsize=11)
axes[0].set_ylabel(r'$a^x \ \mathrm{mod}\ N$', fontsize=11)
axes[0].set_xlim(-2, Q_reg + 2)
axes[0].set_ylim(-1, N + 1)
tracker_reg = axes[0].scatter([], [], zorder=5, clip_on=False)

# Panel 2: |g(c)|
scatter_g = axes[1].scatter([], [], color='black', s=5, marker='o', zorder=3)
scatter_g.set_offsets(np.empty((0, 2)))
axes[1].set_title(r'$\mathrm{Absolute\ value\ of\ } g(c)$', fontsize=11, pad=15)
axes[1].set_xlabel(r'$c$', fontsize=11)
axes[1].set_ylabel(r'$|g(c)|$', fontsize=11)
axes[1].set_xlim(1, Q_diss + 10)
axes[1].set_ylim(-0.002, 0.08)
tracker_g = axes[1].scatter([], [], zorder=5, clip_on=False)

# Panel 3: continued fraction convergence (log scale)
scatter_converge = axes[2].scatter([], [], color='black', s=30, zorder=3)
scatter_converge.set_offsets(np.empty((0, 2)))
line_converge, = axes[2].plot([], [], color='black', linestyle='-', linewidth=1.5, zorder=2)
axes[2].set_yscale('log')
axes[2].set_title(r'$\mathrm{Continued\ Fractions\ Convergence}$', fontsize=11, pad=15)
axes[2].set_xlabel(r'$n$', fontsize=11)
axes[2].set_ylabel(r'$|x - p_n/q_n|$', fontsize=11)
axes[2].set_xticks(steps)
axes[2].set_xticklabels([r'$\mathrm{Step\ ' + str(s) + r'}$' for s in steps])
axes[2].set_xlim(0.4, len(steps) + 0.6)
axes[2].set_ylim(2e-7, 2e0)
tracker_converge = axes[2].scatter([], [], zorder=5, clip_on=False)

for ax in axes:
    ax.set_facecolor('white')
    ax.grid(False)
    ax.spines['left'].set_linewidth(2.5)
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', colors='black', width=1.5, length=6)
plt.tight_layout()

total_frames = 120


def fade_tail(tracker, x, y, size_lo, size_hi):
    """Leading red laser dot with a fading trail."""
    tracker.set_offsets(np.c_[x, y])
    n_p = len(x)
    colors = np.zeros((n_p, 4))
    colors[:, 0] = 1.0
    colors[:, 3] = np.linspace(0.15, 1.0, n_p)
    tracker.set_facecolors(colors)
    tracker.set_edgecolors(colors)
    tracker.set_sizes(np.linspace(size_lo, size_hi, n_p))


def update_frame(frame):
    progress = frame / (total_frames - 1)

    limit_reg = int(progress * Q_reg)
    if limit_reg > 0:
        scatter_reg.set_offsets(np.c_[x_states[:limit_reg], y_periodic[:limit_reg]])
        line_reg.set_data(x_states[:limit_reg], y_periodic[:limit_reg])
        s = max(0, limit_reg - 5)
        fade_tail(tracker_reg, x_states[s:limit_reg], y_periodic[s:limit_reg], 8, 35)

    limit_g = int(progress * Q_diss)
    if limit_g > 0:
        scatter_g.set_offsets(np.c_[c_discrete[:limit_g], abs_g_c[:limit_g]])
        s = max(0, limit_g - 8)
        fade_tail(tracker_g, c_discrete[s:limit_g], abs_g_c[s:limit_g], 5, 25)

    limit_steps = int(progress * len(steps)) + 1
    if limit_steps > 0:
        scatter_converge.set_offsets(np.c_[steps[:limit_steps], errors[:limit_steps]])
        line_converge.set_data(steps[:limit_steps], errors[:limit_steps])
        s = max(0, limit_steps - 3)
        fade_tail(tracker_converge, steps[s:limit_steps], errors[s:limit_steps], 15, 60)

    return scatter_reg, line_reg, scatter_g, tracker_g, scatter_converge, line_converge, tracker_reg, tracker_converge


anim = animation.FuncAnimation(fig, update_frame, frames=total_frames, interval=50, blit=False)

output_filename = "shors_algorithm_validated_evolution.mp4"
print(f"Compiling frames into video file: {output_filename}...")
writer = animation.FFMpegWriter(fps=24, metadata=dict(artist='Shor Verification Engine'), bitrate=2000)
anim.save(output_filename, writer=writer)
print("Video generation successfully completed.")
