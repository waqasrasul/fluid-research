# Author: Waqas Rasul
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
#
# 1. THE ORGANIC MUSHROOM PROFILE GEAR (Tuned to your Best Setup)
#
Nx = 128        # Horizontal resolution
Nz = 256        # Vertical resolution (High enough to capture long vertical wakes)
Lx =4.0*np.pi #Widened domain gives room for 3-4 separate plumes to stand out
Lz=6.0*np.pi # Elongated height matching your reference slot structure
total_frames = 160 # Frame capture length
steps_per_frame = 12 # Time steps packed between animation frames
CFL_target = 0.12 # Keep strict safety fractions to prevent grid distortion

# YOUR EXACT HIGH-RAYLEIGH PHYSICAL METRICS (Drives the beautiful mushroom rolls)
Pr = 7.0         # Prandtl number (Seawater)
tau = 0.03       # Low Salt diffusion coefficient (yields crisp boundaries)
Ra = 7000.0      # Powerful thermal driving force
Rs = 5500.0      # Saline counterbalancing stabilization layer (Ra > Rs)

#
# 2. SPECTRAL VECTOR OPERATORS SETUP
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
    # Non-linear evolution engine equations

    d_zeta = -J_zeta + Pr * Lap * zeta_hat - Pr * Ra * 1j * KX * theta_hat + Pr * Rs * 1j * KX * sigma_hat
    d_theta = -J_theta + Lap * theta_hat - 1j * KX * psi_hat
    d_sigma = -J_sigma + tau * Lap * sigma_hat - 1j * KX * psi_hat
    return np.stack([d_zeta, d_theta, d_sigma], axis=-1) * np.expand_dims(DealiasMask, axis=-1)
#
# 4. INITIALIZATION (Sharp Split Interface + Localized Cluster Bulges)
#
state = np.zeros((Nx, Nz, 3))
# Your exact two-layer binary boundary setup (Creates raw buoyancy momentum)
for j in range(Nz):
    if z[j] > Lz / 2.0:
        state[:, j, 1] = 0.5 # Warm top
        state[:, j, 2] = 0.5 # Salty top
    else:
        state[:, j, 1] = -0.5 # Cold bottom
        state[:, j, 2] = -0.5 # Fresh bottom
# FIX: Drop localized random Gaussian "pockets" at separated locations along the interface.
# This prevents uniform geometric alignment and allows real organic plumes to sprout.
np.random.seed(42)
mid_j = Nz // 2
for i in range(Nx):
    # Seeding broad fluid indentations rather than sharp grid waves
    interface_envelope = np.exp(-((z - Lz/2.0)/0.4)**2)
    organic_bump = 0.04 * (np.sin(2.0 * x[i]) + 0.3 * np.sin(5.0 * x[i]) + 0.1 * np.random.randn())
    state[i, :, 1] += organic_bump * interface_envelope
    state[i, :, 2] += organic_bump * interface_envelope
state_hat = np.fft.fft2(state, axes=(0, 1))
#
# 5. FIXED FIGURE RECTANGULAR CANVAS VIEWPORT
#
# Exact coordinate locking [left, bottom, width, height] prevents layout distortion
fig = plt.figure(figsize=(11, 7.5), dpi=110)
ax1 = fig.add_axes([0.08, 0.10, 0.38, 0.78])
cax1 = fig.add_axes([0.47, 0.10, 0.02, 0.78])
ax2 = fig.add_axes([0.55, 0.10, 0.38, 0.78])
cax2 = fig.add_axes([0.94, 0.10, 0.02, 0.78])

# Exact color ranges from your reference to ensure absolute frame contrast limits
color_levels = np.linspace(-0.55, 0.55, 120)
t = 0.0
dt = 0.0001 # Safe explicit start

# Draw initial frames
real_space_init = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))
im1 = ax1.contourf(X, Z, real_space_init[:, :, 1], levels=color_levels, cmap='coolwarm', extend='both')
im2 = ax2.contourf(X, Z, real_space_init[:, :, 2], levels=color_levels, cmap='YlGnBu_r', extend='both')
fig.colorbar(im1, cax=cax1, label='Temperature Value')
fig.colorbar(im2, cax=cax2, label='Salinity Value')
ax1.set_ylabel('Vertical Depth Axis (z)')
ax1.set_xlabel('Horizontal Axis (x)')
ax2.set_xlabel('Horizontal Axis (x)')

title_text = fig.text(0.5, 0.93, '', fontsize=13, fontweight='bold', ha='center')

#
# 6. HIGH-PRECISION RUNTIME ANIMATION ENGINE
#
def update_frame(frame_idx):
    global state_hat, t, dt
    # Process multiple adaptive integration loops to keep velocity curves stable
    for _ in range(steps_per_frame):
        _, u, w = compute_velocities(state_hat[:, :, 0])
        max_vel = np.max(np.sqrt(u**2 + w**2))
        if max_vel > 1e-5:
            dt_cfl_x = (CFL_target * dx) / max_vel
            dt_cfl_z = (CFL_target * dz) / max_vel
            dt = np.min([0.0003, dt_cfl_x, dt_cfl_z])
        else:
            dt = 0.0001
        t += dt
        k1 = get_derivatives(state_hat)
        k2 = get_derivatives(state_hat + 0.5 * dt * k1)
        k3 = get_derivatives(state_hat + 0.5 * dt * k2)
        k4 = get_derivatives(state_hat + dt * k3)
        state_hat += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    real_space = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))
    # Overwrite data rapidly without sliding, resetting, or jumping axes scales
    ax1.clear()
    ax2.clear()
    ax1.contourf(X, Z, real_space[:, :, 1], levels=color_levels, cmap='coolwarm', extend='both')
    ax2.contourf(X, Z, real_space[:, :, 2], levels=color_levels, cmap='YlGnBu_r', extend='both')
    ax1.set_title('Evolving Temperature Profile', fontsize=11, fontweight='bold')
    ax2.set_title('Organic Salt Fingers Pack', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Vertical Depth Axis (z)')
    ax1.set_xlabel('Horizontal Axis (x)')
    ax2.set_xlabel('Horizontal Axis (x)')
    title_text.set_text(f'Double-Diffusive Plume Pack Evolution (Mushroom Aesthetic)\nFrame: {frame_idx}/{total_frames} | Simulated Time: {t:.4f}')
    return ax1, ax2, title_text
print("Compiling organic plumal salt finger video file...")
ani = animation.FuncAnimation(fig, update_frame, frames=range(1, total_frames + 1), blit=False)
output_filename = "salt_fingers_organic_plumes.mp4"
ani.save(output_filename, writer='ffmpeg', fps=24, bitrate=2600)

plt.close()

print(f"\n[Success] Animation compiled smoothly! Fixed video file exported as: '{output_filename}'")
