# ==============================================================================
# WAVE ATTRACTOR SIMULATION ENGINE: PIXEL-LOCKED CHRONO REVEAL (FIGURE 11)
# ==============================================================================
# Author: Waqas Rasul
# Date:      October 2026
# Description: Fully corrected 3-tier progressive reveal animation file.
#          Locks subplots to rigid pixel anchors for perfect vertical
#          alignment and handles frame updates via a direct index mapping
#          engine to guarantee seamless curve rendering without stalls.
#          Replaces scanning vertical lines with clean leading red laser dots.
#          Permanently resolves the initial value gap and vertical drop-line
#          glitch by pre-seeding line origins at exact boundary coordinates.
# ==============================================================================
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Set Universally Available, Professional Academic Style ---
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "sans-serif",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8
})

# --- Window Bounds Definition (UPDATED ORIGINS) ---
tau_min_a, tau_max_a = 0.50, 1.00
b_min, b_max = 0.668, 0.736  # Figure B starts at 0.668
c_min, c_max = 0.695, 0.7012  # Figure C starts at 0.695

# Every single figure takes exactly 300 frames to completely cross the screen
frames_to_cross_screen = 300
iterations = 600

# High-resolution plot grids (Exactly 1000 steps for clean index mapping)
tau_plot_a = np.linspace(tau_min_a, tau_max_a, 1000)
tau_plot_b = np.linspace(b_min, b_max, 1000)
tau_plot_c = np.linspace(c_min, c_max, 1000)

screen_progress = np.linspace(0.0, 1.0, frames_to_cross_screen)


def compute_single_lyapunov(tau):
    x_s = (2.0 / tau) - 3.0
    x, s = 0.123456789, 1.0
    log_deriv_sum = 0.0

    for _ in range(iterations):
        if s == 1.0:
            if -1.0 <= x <= x_s:
                term = 4.0 * x / tau + 4.0 + 1.0 / (tau**2)
                if term <= 1e-12: term = 1e-12
                dx_dx = -1.0 + 2.0 / (tau * np.sqrt(term))
                deriv = dx_dx
                x = -x - 1.0 / tau + np.sqrt(term)
            else:
                term = 4.0 * x / tau + 4.0 + 1.0 / (tau**2)
                if term <= 1e-12: term = 1e-12
                dx_dx = -1.0 + 2.0 / (tau * np.sqrt(term))
                dy_dot = -1.0 - 2.0 * dx_dx
                deriv = dy_dot
                x_next = -x - 1.0 / tau + np.sqrt(term)
                x = (2.0 / tau) - x - 2.0 * x_next
                s = -1.0
        else:
            if -x_s <= x <= 1.0:
                term = -4.0 * x / tau + 4.0 + 1.0 / (tau**2)
                if term <= 1e-12: term = 1e-12
                dx_dx_sym = -1.0 + 2.0 / (tau * np.sqrt(term))
                deriv = dx_dx_sym
                x_next_sym = x - 1.0 / tau + np.sqrt(term)
                x = -x_next_sym
            else:
                term = -4.0 * x / tau + 4.0 + 1.0 / (tau**2)
                if term <= 1e-12: term = 1e-12
                dx_dx_sym = -1.0 + 2.0 / (tau * np.sqrt(term))
                dy_dx_sym = -1.0 - 2.0 * dx_dx_sym
                deriv = dy_dx_sym
                x_next_sym = x - 1.0 / tau + np.sqrt(term)
                x = -2.0 / tau - x + 2.0 * x_next_sym
                s = 1.0

        abs_d = abs(deriv)
        if abs_d < 1e-10: abs_d = 1e-10
        log_deriv_sum += np.log(abs_d)

    return log_deriv_sum / iterations


print("Pre-calculating high-resolution smooth baseline curves (this takes a moment)...")
spec_plot_a = np.array([compute_single_lyapunov(t) for t in tau_plot_a])
spec_plot_b = np.array([compute_single_lyapunov(t) for t in tau_plot_b])
spec_plot_c = np.array([compute_single_lyapunov(t) for t in tau_plot_c])

# --- Step 2: Establish Layout Grid with Hard Pixel Constraints ---
fig = plt.figure(figsize=(7.5, 9.5))

# Balanced spatial gaps separating all three timeline layers distinctly
ax1 = fig.add_axes([0.12, 0.70, 0.83, 0.23])
ax2 = fig.add_axes([0.12, 0.39, 0.83, 0.23])
ax3 = fig.add_axes([0.12, 0.08, 0.83, 0.23])

# Pre-seed line structures empty to ensure they only appear when triggered
line_a, = ax1.plot([], [], color='#000000', lw=1.2)
line_b, = ax2.plot([], [], color='#000000', lw=1.2)
line_c, = ax3.plot([], [], color='#000000', lw=1.2)

# Custom tracking laser indicators (clip_on=False ensures dot isn't cut off at strict boundaries)
dot_a, = ax1.plot([], [], color='#FF3B30', marker='o', markersize=5, zorder=5, clip_on=False)
dot_b, = ax2.plot([], [], color='#FF3B30', marker='o', markersize=5, zorder=5, clip_on=False)
dot_c, = ax3.plot([], [], color='#FF3B30', marker='o', markersize=5, zorder=5, clip_on=False)

dot_b.set_visible(False)
dot_c.set_visible(False)

# Red laser pointer: a fading red trail behind each tracking dot
from matplotlib.collections import LineCollection
def make_tail(ax):
    lc = LineCollection([], linewidths=2.6, zorder=4, capstyle='round')
    lc.set_clip_on(False)
    ax.add_collection(lc)
    return lc

def set_tail(lc, xs, ys, idx, n=45):
    i0 = max(0, idx - n)
    pts = np.column_stack([xs[i0:idx + 1], ys[i0:idx + 1]])
    if len(pts) < 2:
        lc.set_segments([])
        return
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    m = len(segs)
    lc.set_segments(segs)
    lc.set_color([(1.0, 0.231, 0.188, 0.9 * (k + 1) / m) for k in range(m)])

tail_a, tail_b, tail_c = make_tail(ax1), make_tail(ax2), make_tail(ax3)


# --- AXIS ADJUSTMENT FUNCTION TO FORCE ABSOLUTE MEET POINTS ---
def make_axis_flush(ax, x_min, x_max, y_min, y_max):
    # 1. Clear any latent margin settings
    ax.set_xmargin(0)
    ax.set_ymargin(0)

    # 2. Hard-lock visual limits to parameters
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # 3. Explicitly snap container spines right to the numerical edges
    ax.spines['left'].set_position(('data', x_min))
    ax.spines['bottom'].set_position(('data', y_min))

    # 4. Force specific, clean boundary labels to clear matplotlib auto-rounded ticks
    ax.set_xticks(np.linspace(x_min, x_max, 5))


# Apply the absolute flush updates to all subplots
make_axis_flush(ax1, tau_min_a, tau_max_a, -1.3, 0.05)
ax1.set_title(r"(a) Macro Parameter Band Landscape", pad=8)
ax1.set_ylabel(r"Exponent ($\lambda_+$)")
ax1.axhline(y=0.0, color='#666666', lw=0.6, linestyle='--')
ax1.grid(True, linestyle=':', color='#cccccc', alpha=0.5)

make_axis_flush(ax2, b_min, b_max, -0.6, 0.02)
ax2.set_title(r"(b) First Structural Extension Window Zoom", pad=8)
ax2.set_ylabel(r"Exponent ($\lambda_+$)")
ax2.axhline(y=0.0, color='#666666', lw=0.6, linestyle='--')
ax2.grid(True, linestyle=':', color='#cccccc', alpha=0.5)

make_axis_flush(ax3, c_min, c_max, -0.25, 0.01)
ax3.set_title(r"(c) Micro-Scale Nested Sub-Branch Fine Zoom", pad=8)
ax3.set_xlabel(r"Virtual Basin Depth Parameter ($\tau$)")
ax3.set_ylabel(r"Exponent ($\lambda_+$)")
ax3.axhline(y=0.0, color='#666666', lw=0.6, linestyle='--')
ax3.grid(True, linestyle=':', color='#cccccc', alpha=0.5)

# --- GEOMETRIC SCREEN-PIXEL TRIGGER CALCULATIONS ---
frame_trigger_b = int(((b_min - tau_min_a) / (tau_max_a - tau_min_a)) * frames_to_cross_screen)
frame_trigger_c = frame_trigger_b + int(((c_min - b_min) / (b_max - b_min)) * frames_to_cross_screen)
total_frames = frame_trigger_c + frames_to_cross_screen


# State tracker keeps rendering queues isolated to prevent starting offset delays
class RevealManager:
    def __init__(self):
        self.frame_b_counter = 0
        self.frame_c_counter = 0


manager = RevealManager()


# --- Step 3: Progressive Uniform Screen-Velocity Reveal Engine ---
def update(frame):
    # 1. Handle Figure A Reveal
    if frame < frames_to_cross_screen:
        pct_a = screen_progress[frame]
        idx = int(pct_a * 999)
        line_a.set_data(tau_plot_a[:max(2, idx+1)], spec_plot_a[:max(2, idx+1)])
        dot_a.set_data([tau_plot_a[idx]], [spec_plot_a[idx]])
        set_tail(tail_a, tau_plot_a, spec_plot_a, idx)
    else:
        line_a.set_data(tau_plot_a, spec_plot_a)
        dot_a.set_data([tau_plot_a[-1]], [spec_plot_a[-1]])
        set_tail(tail_a, tau_plot_a, spec_plot_a, 999)

    # 2. Handle Figure B Reveal (Zero initialization gap mapping)
    if frame >= frame_trigger_b:
        dot_b.set_visible(True)
        manager.frame_b_counter = frame - frame_trigger_b
        if manager.frame_b_counter < frames_to_cross_screen:
            pct_b = screen_progress[manager.frame_b_counter]
            idx = int(pct_b * 999)
            line_b.set_data(tau_plot_b[:max(2, idx+1)], spec_plot_b[:max(2, idx+1)])
            dot_b.set_data([tau_plot_b[idx]], [spec_plot_b[idx]])
            set_tail(tail_b, tau_plot_b, spec_plot_b, idx)
            manager.frame_b_counter += 1
        else:
            line_b.set_data(tau_plot_b, spec_plot_b)
            dot_b.set_data([tau_plot_b[-1]], [spec_plot_b[-1]])
            set_tail(tail_b, tau_plot_b, spec_plot_b, 999)

    # 3. Handle Figure C Reveal (Zero initialization gap mapping)
    if frame >= frame_trigger_c:
        dot_c.set_visible(True)
        manager.frame_c_counter = frame - frame_trigger_c
        if manager.frame_c_counter < frames_to_cross_screen:
            pct_c = screen_progress[manager.frame_c_counter]
            idx = int(pct_c * 999)
            line_c.set_data(tau_plot_c[:max(2, idx+1)], spec_plot_c[:max(2, idx+1)])
            dot_c.set_data([tau_plot_c[idx]], [spec_plot_c[idx]])
            set_tail(tail_c, tau_plot_c, spec_plot_c, idx)
            manager.frame_c_counter += 1
        else:
            line_c.set_data(tau_plot_c, spec_plot_c)
            dot_c.set_data([tau_plot_c[-1]], [spec_plot_c[-1]])
            set_tail(tail_c, tau_plot_c, spec_plot_c, 999)

    return line_a, line_b, line_c, dot_a, dot_b, dot_c, tail_a, tail_b, tail_c


# --- Step 4: Run the Animation System ---
ani = animation.FuncAnimation(
    fig,
    update,
    frames=total_frames,
    interval=20,
    blit=True
)

plt.show()
