import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import time

# =============================================================
# 1. Physics & Grid Parameters
# =============================================================
g = 9.81           # Acceleration due to gravity (m/s^2)
N = 2048           # High spectral density for smooth curves
x_max = 40.0       # Spatial domain from -x_max to x_max (meters)
Nx = 1200          # Spatial grid points
sigma = 1.0        # Width of the initial Gaussian splash (meters)
A0 = 1.0           # Amplitude of the initial splash

# Define symmetric spatial domain centered at 0
x = np.linspace(-x_max, x_max, Nx)

# Define wavenumber spectrum (k)
k_max = 12.0
k = np.linspace(-k_max, k_max, N)
dk = k[1] - k[0]   # Uniform step size for Riemann integration

# =============================================================
# 2. Spectral Initial Conditions & Windowing
# =============================================================
# Continuous Fourier Transform of the initial Gaussian splash profile
F_k = A0 * sigma * np.exp(-(k**2 * sigma**2) / 2)

# FIX: Apply a Tapered Cosine (Tukey) Window to the spectrum.
# This smoothly brings the high-frequency boundaries down to absolute 0,
# completely eliminating the tiny residual center jitter.
alpha = 0.2        # Taper width fraction
window = np.ones_like(k)
taper_len = int(alpha * N / 2)

# Taper the left and right edges smoothly
window[:taper_len] = 0.5 * (1 + np.cos(np.linspace(np.pi, 0, taper_len)))
window[-taper_len:] = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper_len)))
F_k_windowed = F_k * window

# Vectorised meshgrid generation across space and frequencies
K, X = np.meshgrid(k, x)
F_K = np.tile(F_k_windowed, (Nx, 1))
OMEGA = np.sqrt(g * np.abs(K))

# =============================================================
# 3. Animation Setup
# =============================================================
fig, ax = plt.subplots(figsize=(10, 5))

# Thick black line
line, = ax.plot(x, np.zeros_like(x), color='black', lw=2)
ax.set_xlim(-x_max, x_max)
ax.set_ylim(-0.6, 1.1)

# Subtle horizontal baseline at y=0
ax.axhline(0, color='black', linestyle='-', alpha=0.15, lw=1)
ax.set_title('Symmetric Deep Water Wave Dispersion (Zero Jitter)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Distance (m)', fontsize=12)
ax.set_ylabel('Wave Amplitude (m)', fontsize=12)

# Gridlines explicitly removed
ax.grid(False)

# Time display overlay
time_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, fontsize=12,
                    bbox=dict(boxstyle="round", facecolor="white",
                              edgecolor="0.8"))

# Track real-world execution time for safety timeout
start_real_time = time.time()


def update(frame):
    """Calculates fluid wave profiles directly using the windowed inverse
    Fourier transform."""
    # Safety Timeout: Automatically close window if running longer than 60 s
    if time.time() - start_real_time > 60.0:
        plt.close(fig)
        return line, time_text

    # Slower time steps to watch the graceful decay and flattening
    t = frame * 0.045

    # Fundamental water-wave dispersion integration
    integrand = F_K * np.cos(K * X - OMEGA * t)
    eta = (1.0 / np.sqrt(2 * np.pi)) * np.sum(integrand, axis=1) * dk

    line.set_ydata(eta)
    time_text.set_text(f'Time: {t:.2f} s')
    return line, time_text


# =============================================================
# 4. Run Animation (Runs smoothly for an extended duration)
# =============================================================
ani = animation.FuncAnimation(fig, update, frames=800, interval=30, blit=True)
plt.show()
