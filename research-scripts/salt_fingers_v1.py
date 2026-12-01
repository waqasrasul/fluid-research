# Author: Waqas Rasul
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
#
#1. PHYSICAL & GEOMETRIC PARAMETERS (Uncompromised High-Fidelity Setup)
#
Nx = 384        # Full horizontal resolution preserves crisp micro-scale walls
Nz = 256        # Full vertical resolution ensures sharp plume cap structures
Lx =12.0*np.pi # Wide tank accommodates your massive finger pack
Lz=6.0*np.pi # Vertical depth slot matching your exact proportions
fps = 24        # Standard smooth video frame rate
video_length_secs = 10
total_frames = fps * video_length_secs # Exactly 240 frames for a 10-second run
steps_per_frame = 12 # Full temporal steps captured between prints for rolling motion
CFL_target =0.12 # Strict high-precision stability constraint

# YOUR EXACT PROVEN PHYSICAL CONSTANTS
Pr=7.0         # Prandtl number (seawater)
tau = 0.03       # Low Salt diffusion coefficient (yields sharp boundaries)
Ra = 7000.0      # Powerful thermal driving force
Rs = 5500.0      # Saline counterbalancing stabilization layer (Ra > Rs)

#
# 2. SPECTRAL OPERATORS SETUP
#
dx = Lx / Nx
dz=Lz/Nz
x = np.linspace(0, Lx, Nx, endpoint=False)
z = np.linspace(0, Lz, Nz, endpoint=False)
X, Z = np.meshgrid(x, z, indexing='ij')
kx = np.fft.fftfreq(Nx, d=dx) * (2.0 * np.pi)
kz = np.fft.fftfreq(Nz, d=dz) * (2.0 * np.pi)
KX, KZ = np.meshgrid(kx, kz, indexing='ij')
Lap = -(KX**2 + KZ**2)
InvLap = np.zeros_like(Lap)
InvLap[Lap != 0] = 1.0 / Lap[Lap != 0]
# Standard 2/3 de-aliasing mask to block high-frequency spectral grid noise
kx_max = np.max(np.abs(kx))
kz_max = np.max(np.abs(kz))
DealiasMask = (np.abs(KX) < (2.0/3.0)*kx_max) * (np.abs(KZ) < (2.0/3.0)*kz_max)

# High-Order Hyperviscosity filter to maintain stability over deep mixing passes
K_norm = np.sqrt((KX/kx_max)**2 + (KZ/kz_max)**2)
GridFilter = np.exp(-22.0 * (K_norm)**8) * DealiasMask
#
# 3. KINEMATIC & DE-ALIASED ADVECTIVE ENGINE
#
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

    # Non-linear coupled evolution engine equations matching your best setup
    d_zeta = -J_zeta + Pr * Lap * zeta_hat - Pr * Ra * 1j * KX * theta_hat + Pr * Rs * 1j * KX * sigma_hat
    d_theta = -J_theta + Lap * theta_hat - 1j * KX * psi_hat
    d_sigma = -J_sigma + tau * Lap * sigma_hat - 1j * KX * psi_hat
    return np.stack([d_zeta, d_theta, d_sigma], axis=-1) * np.expand_dims(GridFilter, axis=-1)
#
# 4. INITIALIZATION (Tiling original noise pockets across the wide domain)
#
state = np.zeros((Nx, Nz, 3))
# Two-layer binary distribution
for j in range(Nz):
    if z[j] > Lz / 2.0:
        state[:, j, 1] = 0.5
        state[:, j, 2] = 0.5
    else:
        state[:, j, 1] = -0.5
        state[:, j, 2] = -0.5
# Tiling your exact localized random bulge loop across the broader horizontal tank width
np.random.seed(42)
for i in range(Nx):
    x_local = x[i] % (4.0 * np.pi)
    interface_envelope = np.exp(-((z - Lz/2.0)/0.4)**2)
    organic_bump = 0.04 * (np.sin(2.0 * x_local) + 0.3 * np.sin(5.0 * x_local) + 0.1 * np.random.randn())
    state[i, :, 1] += organic_bump * interface_envelope
    state[i, :, 2] += organic_bump * interface_envelope
state_hat = np.fft.fft2(state, axes=(0, 1))
#
# 5. FAST PHYSICS PASS: PRE-ALLOCATE RAM MEMORY (No Drawing overhead)
#
print("Executing Step 1/2: Running high-speed mathematical calculation pass...")
salinity_history = np.zeros((total_frames, Nx, Nz))
t = 0.0
dt = 0.0001
for frame_idx in range(total_frames):
    for _ in range(steps_per_frame):
        _, u, w = compute_velocities(state_hat[:, :, 0])
        max_vel = np.max(np.sqrt(u**2 + w**2))
        if max_vel > 1e-5:
            dt_cfl_x = (CFL_target * dx) / max_vel
            dt_cfl_z = (CFL_target * dz) / max_vel
            dt = np.min([0.00025, dt_cfl_x, dt_cfl_z])
        else:
            dt = 0.0001
        t += dt
        k1 = get_derivatives(state_hat)
        k2 = get_derivatives(state_hat + 0.5 * dt * k1)
        k3 = get_derivatives(state_hat + 0.5 * dt * k2)
        k4 = get_derivatives(state_hat + dt * k3)
        state_hat += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    real_space = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))
    salinity_history[frame_idx, :, :] = real_space[:, :, 2]
print(" -> Physics calculations complete. Matrix allocated.")
#
# 6. EXPORT PASS: DIRECT PIXEL IMAGE BINDING (High-Contrast Rendering)
#
print("\nExecuting Step 2/2: Rendering uncompromised details straight to MP4...")
fig = plt.figure(figsize=(12, 6.5), dpi=130) # High DPI canvas for crisp playback tracking
ax = fig.add_axes([0.08, 0.10, 0.78, 0.78])
cax = fig.add_axes([0.88, 0.10, 0.02, 0.78])
# FIX: Changed interpolation to 'nearest' to ensure every single grid point
# renders as a sharp pixel edge, eliminating the blurry gradient smudging completely.
im = ax.imshow(salinity_history[0, :, :].T, extent=[0, Lx, 0, Lz], origin='lower', cmap='YlGnBu_r', vmin=-0.55, vmax=0.55, aspect='auto', interpolation='nearest')
fig.colorbar(im, cax=cax, label='Salinity Value')
ax.set_ylabel('Vertical Depth Axis (z)')
ax.set_xlabel('Horizontal Tank Axis (x)')
title_text = fig.text(0.5, 0.92, '', fontsize=13, fontweight='bold', ha='center')
def update_frame(frame_idx):
    im.set_data(salinity_history[frame_idx, :, :].T)
    ax.set_title('Double-Diffusive Organic Salt Fingers Pack', fontsize=11, fontweight='bold')
    title_text.set_text(f'10-Second High-Resolution Presentation\nFrame: {frame_idx+1}/{total_frames} | Grid: 384x256 Uncompromised')
    return im, title_text
ani = animation.FuncAnimation(fig, update_frame, frames=range(total_frames), blit=True)
output_filename = "salt_fingers_high_quality.mp4"
ani.save(output_filename, writer='ffmpeg', fps=fps, bitrate=3200)
plt.close()
print(f"\n[Success] Animation compiled smoothly! Crisp presentation video saved as: '{output_filename}'")
