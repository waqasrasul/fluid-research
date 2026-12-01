# Author: Waqas Rasul
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

print("=== DEPLOYING ACCELERATED SALT FINGER SOLVER (V5) ===")

#1. PHYSICAL COEFFICIENTS & EXTENDED MESH GRIDS
Nx, Nz = 1280, 1024
Lx, Lz = 20.0 * np.pi, 10.0 * np.pi # 2:1 Cinematic Wide Domain
CFL_target = 0.20
Pr, tau = 7.0, 0.01
Ra, Rs = 120000.0, 240000.0      # Boosted driving buoyancy for rapid plume descent
dx, dz = Lx / Nx, Lz / Nz

x = np.linspace(0, Lx, Nx, endpoint=False)
z = np.linspace(0, Lz, Nz, endpoint=False)
X, Z = np.meshgrid(x, z, indexing='ij')
kx = np.fft.fftfreq(Nx, d=dx) * (2.0 * np.pi)
kz = np.fft.fftfreq(Nz, d=dz) * (2.0 * np.pi)
KX, KZ = np.meshgrid(kx, kz, indexing='ij')
Lap = -(KX**2 + KZ**2)
InvLap = np.zeros_like(Lap)
InvLap[Lap != 0] = 1.0 / Lap[Lap != 0]
kx_max, kz_max = np.max(np.abs(kx)), np.max(np.abs(kz))
DealiasMask = (np.abs(KX) < (2.0/3.0) * kx_max) & (np.abs(KZ) < (2.0/3.0) * kz_max)
# 2. ADVECTION & SPECTRAL SOLVERS
def compute_velocities(zeta_hat):
    psi_hat = zeta_hat * InvLap
    u = np.real(np.fft.ifft2(-1j * KZ * psi_hat))
    w = np.real(np.fft.ifft2(1j * KX * psi_hat))
    return psi_hat, u, w
def compute_jacobian(f, u, w):
    f_hat = np.fft.fft2(f)
    dfdx = np.real(np.fft.ifft2(1j * KX * f_hat))
    dfdz = np.real(np.fft.ifft2(1j * KZ * f_hat))
    return u * dfdx + w * dfdz
def get_derivatives(state_hat):
    zeta_hat = state_hat[:, :, 0]
    theta_hat = state_hat[:, :, 1]
    sigma_hat = state_hat[:, :, 2]
    psi_hat, u, w = compute_velocities(zeta_hat)
    zeta = np.real(np.fft.ifft2(zeta_hat))
    theta = np.real(np.fft.ifft2(theta_hat))
    sigma = np.real(np.fft.ifft2(sigma_hat))
    J_zeta = np.fft.fft2(compute_jacobian(zeta, u, w))
    J_theta = np.fft.fft2(compute_jacobian(theta, u, w))
    J_sigma = np.fft.fft2(compute_jacobian(sigma, u, w))
    d_zeta = -J_zeta + Pr * Lap * zeta_hat + Pr * Ra * 1j * KX * theta_hat + Pr * Rs * 1j * KX * sigma_hat
    d_theta = -J_theta + Lap * theta_hat + 1j * KX * psi_hat
    d_sigma = -J_sigma + tau * Lap * sigma_hat + 1j * KX * psi_hat
    return np.stack([d_zeta, d_theta, d_sigma], axis=-1) * np.expand_dims(DealiasMask, axis=-1)

# 3. SHARP INTERFACE & ENHANCED FINGER SEEDING
state = np.zeros((Nx, Nz, 3))
for j in range(Nz):
    state[:, j, 1] = -0.5 * np.tanh((z[j] - Lz / 2.0) / 0.05) # Sharper temperature interface
    state[:, j, 2] =  0.5 * np.tanh((z[j] - Lz / 2.0) / 0.05) # Sharper salinity interface
np.random.seed(42)
noise = np.zeros((Nx, Nz))
for mode in range(20, 80, 2):
    noise += 0.008 * np.sin(mode * X * (2.0 * np.pi / Lx)) * np.cos(mode * Z * (2.0 * np.pi / Lz))
noise += 0.02 * np.random.randn(Nx, Nz)  # Stronger initial perturbation seed
interface_zone = (Z > (Lz / 2.0 - 0.6)) & (Z < (Lz / 2.0 + 0.6))
state[:, :, 1] += np.where(interface_zone, noise, 0.0)
state[:, :, 2] += np.where(interface_zone, noise, 0.0)
state_hat = np.fft.fft2(state, axes=(0, 1))

# 4. CINEMATIC DISPLAY MAPPING
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
fig.patch.set_facecolor('#020203')
ax.set_facecolor('#020203')

initial_salinity = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))[:, :, 2]
vmin, vmax = np.min(initial_salinity), np.max(initial_salinity)

im = ax.imshow(initial_salinity.T, cmap='inferno', origin='lower',
               extent=[0, Lx, 0, Lz], aspect='equal', vmin=vmin, vmax=vmax)
ax.axis('off')
plt.tight_layout()

os.makedirs('generated_media', exist_ok=True)
output_path = "generated_media/crisp_salt_fingers_v5.mp4"

# 5. ACCELERATED STREAM PIPELINE (More substeps per frame)
writer = animation.FFMpegWriter(fps=30, codec='libx264', extra_args=['-pix_fmt', 'yuv420p'], bitrate=8000)
video_frames = 250

print("Baking accelerated cascading salt fingers directly to disk...")
with writer.saving(fig, output_path, dpi=100):
    for frame in range(video_frames):
        if frame % 15 == 0:
            print(f" -> Rendering Frame Loop: {frame} / {video_frames}")

        for _ in range(35):  # Increased substeps per frame so plumes rapidly grow and cascade
            _, u, w = compute_velocities(state_hat[:, :, 0])
            max_vel = np.max(np.sqrt(u**2 + w**2))
            dt = np.min([0.0003, (CFL_target * dx) / (max_vel + 1e-6), (CFL_target * dz) / (max_vel + 1e-6)]) if max_vel > 1e-6 else 0.0002

            k1 = get_derivatives(state_hat)
            k2 = get_derivatives(state_hat + 0.5 * dt * k1)
            k3 = get_derivatives(state_hat + 0.5 * dt * k2)
            k4 = get_derivatives(state_hat + dt * k3)

            state_hat += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        salinity_field = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))[:, :, 2]
        im.set_array(salinity_field.T)
        im.set_clim(vmin=np.percentile(salinity_field, 1.0), vmax=np.percentile(salinity_field, 99.0))
        writer.grab_frame()
plt.close()
print(f"[SUCCESS] Accelerated salt finger simulation complete: {output_path}")
