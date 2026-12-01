import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time

# =====================================================================
# 1. Physics & Grid Parameters
# =====================================================================
g = 9.81         # Acceleration due to gravity (m/s^2)
N = 2048         # High spectral density for smooth curves
x_max = 50.0     # Expanded spatial domain to give waves room to interact
Nx = 1500        # Spatial grid points
sigma = 1.0      # Width of each Gaussian splash
A0 = 1.0         # Amplitude of each splash

# Spacing between the two splashes (-x_offset and +x_offset)
x_offset = 8.0

# Symmetric spatial domain centered at 0
x = np.linspace(-x_max, x_max, Nx)

# Wavenumber spectrum (k)
k_max = 12.0
k = np.linspace(-k_max, k_max, N)
dk = k[1] - k[0]  # Step size for numerical Riemann integration

# =====================================================================
# 2. Spectral Setup & Windowing (Zero Jitter)
# =====================================================================
F_k = A0 * sigma * np.exp(- (k**2 * sigma**2) / 2)

# Tapered Cosine (Tukey) Window to eliminate trailing center jitter
alpha = 0.2
window = np.ones_like(k)
taper_len = int(alpha * N / 2)
window[:taper_len] = 0.5 * (1 + np.cos(np.linspace(np.pi, 0, taper_len)))
window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed = F_k * window

# Meshgrids for vectorized computation across space and frequency
K, X = np.meshgrid(k, x)
F_K = np.tile(F_k_windowed, (Nx, 1))
OMEGA = np.sqrt(g * np.abs(K))

# =====================================================================
# 3. Animation Setup
# =====================================================================
fig, ax = plt.subplots(figsize=(12, 6))
line, = ax.plot(x, np.zeros_like(x), color='black', lw=2)
ax.set_xlim(-x_max, x_max)
ax.set_ylim(-1.1, 1.6)
ax.axhline(0, color='black', linestyle='-', alpha=0.15, lw=1)
ax.set_title('Interaction and Interference of Two Dispersive Waves', fontsize=14, fontweight='bold')
ax.set_xlabel('Distance (m)', fontsize=12)
ax.set_ylabel('Wave Amplitude (η)', fontsize=12)
ax.grid(False)

time_text = ax.text(0.02, 0.92, '', transform=ax.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.8"))

def update(frame):
    t = frame * 0.045

    X1 = X + x_offset
    integrand1 = F_K * np.cos(K * X1 - OMEGA * t)
    eta1 = (1.0 / np.sqrt(2 * np.pi)) * np.sum(integrand1, axis=1) * dk

    X2 = X - x_offset
    integrand2 = F_K * np.cos(K * X2 - OMEGA * t)
    eta2 = (1.0 / np.sqrt(2 * np.pi)) * np.sum(integrand2, axis=1) * dk

    eta_total = eta1 + eta2
    line.set_ydata(eta_total)
    time_text.set_text(f'Time: {t:.2f} s')
    return line, time_text

# =====================================================================
# 4. Save video animation as MP4 (Requires ffmpeg on local system)
# =====================================================================
ani = animation.FuncAnimation(fig, update, frames=400, interval=30, blit=True)

print("Compiling and saving video layout out to 'wave_interaction_video.mp4'...")
try:
    # Requires FFmpeg installed locally
    writer = animation.FFMpegWriter(fps=30, bitrate=2000)
    ani.save('wave_interaction_video.mp4', writer=writer)
    print("Video output file saved successfully!")
except Exception as e:
    print(f"Error compiling directly: {e}")
    print("Falling back to saving as an interactive HTML5 video window ('wave_video.html')...")
    with open("wave_video.html", "w") as f:
        f.write(ani.to_jshtml())
