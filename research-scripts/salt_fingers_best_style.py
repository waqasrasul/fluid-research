# Author: Waqas Rasul
import numpy as np
import matplotlib.pyplot as plt
#
# 1. PHYSICAL & GEOMETRIC PARAMETERS (Tall, Narrow Slot Configuration)
#
Nx = 128        # Horizontal resolution
Nz = 256        # Vertical resolution (higher to resolve the tall domain)
Lx =2.0*np.pi # Width of the domain
Lz=6.0*np.pi # Height of the domain (1:3 Aspect Ratio matching panels a & b)
max_steps = 2000 # Allowed steps for deep finger propagation
CFL_target=0.12 # Strict safety fraction for high-Rayleigh stability

# High-precision finger parameters to sharpen structural resolution
Pr=7.0        # Prandtl number (seawater)
tau = 0.03       # Low diffusivity ratio (produces ultra-thin fingers)
Ra = 7000.0      # High Thermal Rayleigh (Strong driving power)
Rs = 5500.0      # High Salinity Rayleigh (Strong opposing stabilization)

#
# 2. MESH & SPECTRAL OPERATORS SETUP
#
dx = Lx / Nx
dz =Lz/Nz
x = np.linspace(0, Lx, Nx, endpoint=False)
z = np.linspace(0, Lz, Nz, endpoint=False)
X, Z = np.meshgrid(x, z, indexing='ij')

# Wavenumbers scaled directly to asymmetric domain sizes
kx = np.fft.fftfreq(Nx, d=dx) * (2.0 * np.pi)
kz = np.fft.fftfreq(Nz, d=dz) * (2.0 * np.pi)
KX, KZ = np.meshgrid(kx, kz, indexing='ij')
Lap = -(KX**2 + KZ**2)
InvLap = np.zeros_like(Lap)
InvLap[Lap != 0] = 1.0 / Lap[Lap != 0]

# 2/3 De-aliasing rule tailored for the rectangular grid scales
kx_max = np.max(np.abs(kx))
kz_max = np.max(np.abs(kz))
DealiasMask = (np.abs(KX) < (2.0/3.0)*kx_max) * (np.abs(KZ) < (2.0/3.0)*kz_max)

#
# 3. CORE FIELD SOLVERS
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

    # Non-linear coupled transport steps
    d_zeta = -J_zeta + Pr * Lap * zeta_hat - Pr * Ra * 1j * KX * theta_hat + Pr * Rs * 1j * KX * sigma_hat
    d_theta = -J_theta + Lap * theta_hat - 1j * KX * psi_hat
    d_sigma = -J_sigma + tau * Lap * sigma_hat - 1j * KX * psi_hat
    return np.stack([d_zeta, d_theta, d_sigma], axis=-1) * np.expand_dims(DealiasMask, axis=-1)
#
# 4. TWO-LAYER INITIALIZATION WITH INTERFACIAL SEED NOISE
#
state = np.zeros((Nx, Nz, 3))
# Define the two-layer step function: Top half is warm/salty (+0.5), bottom is cold/fresh (-0.5)
for j in range(Nz):
    if z[j] > Lz / 2.0:
        state[:, j, 1] = 0.5 # Warm top layer
        state[:, j, 2] = 0.5 # Salty top layer
    else:
        state[:, j, 1] = -0.5 # Cold bottom layer
        state[:, j, 2] = -0.5 # Fresh bottom layer
# Inject white noise perturbations ONLY near the sharp central interface line
np.random.seed(42)
interface_zone = (Z > (Lz/2.0 - 0.5)) & (Z < (Lz/2.0 + 0.5))
state[:, :, 1] += np.where(interface_zone, 0.02 * np.random.randn(Nx, Nz), 0.0)
state[:, :, 2] += np.where(interface_zone, 0.02 * np.random.randn(Nx, Nz), 0.0)
state_hat = np.fft.fft2(state, axes=(0, 1))
#
# 5. TEMPORAL INTEGRATION WITH ADAPTIVE TIMESTEPPING
#
print("Launching Asymmetric Slot Pseudo-Spectral Solver...")
t = 0.0
dt = 0.0002 # Initial ultra-safe step to handle sharp layer initialization
for step in range(1, max_steps + 1):
    _, u, w = compute_velocities(state_hat[:, :, 0])

    max_vel = np.max(np.sqrt(u**2 + w**2))
    if max_vel > 1e-6:
        dt_cfl_x = (CFL_target * dx) / max_vel
        dt_cfl_z = (CFL_target * dz) / max_vel
        dt = np.min([0.0008, dt_cfl_x, dt_cfl_z])
    else:
        dt = 0.0004
    t += dt
    k1 = get_derivatives(state_hat)
    k2 = get_derivatives(state_hat + 0.5 * dt * k1)
    k3 = get_derivatives(state_hat + 0.5 * dt * k2)
    k4 = get_derivatives(state_hat + dt * k3)
    state_hat += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    if step % 400 == 0 or step == max_steps:
        print(f"Step {step:4d}/{max_steps} | Simulated Time: {t:.4f} | dt: {dt:.6f} | Peak Velocity: {max_vel:6.2f}")

# Extract final real space variables
final_state = np.real(np.fft.ifft2(state_hat, axes=(0, 1)))
temperature_field = final_state[:, :, 1]
salinity_field = final_state[:, :, 2]

#
# 6. SIDE-BY-SIDE HIGH-RESOLUTION RECONSTRUCTION PLOT
#
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 8), dpi=150)

# Temperature Subplot (Left)
im1 = ax1.contourf(X, Z, temperature_field, 100, cmap='coolwarm')
fig.colorbar(im1, ax=ax1, label='Temperature Value')
ax1.set_title('Evolving Temperature Profile', fontsize=12)
ax1.set_xlabel('Horizontal Axis (x)')
ax1.set_ylabel('Vertical Depth Axis (z)')

# Salinity Subplot (Right)
im2 = ax2.contourf(X, Z, salinity_field, 100, cmap='YlGnBu_r')
fig.colorbar(im2, ax=ax2, label='Salinity Value')
ax2.set_title('Sharpened Salt Fingers Profile', fontsize=12)
ax2.set_xlabel('Horizontal Axis (x)')
ax2.set_ylabel('Vertical Depth Axis (z)')
plt.suptitle(f'Double Diffusive Interface Evolution (Slot Aspect Ratio 1:3)\nStep: {max_steps} | Total Time: {t:.3f}', fontsize=14, y=0.98)

plt.tight_layout()
output_filename = "salt_fingers_sharpened_comparison.png"
plt.savefig(output_filename, bbox_inches='tight')
plt.close()
print(f"\n[Success] Analysis matching panels (a)/(b) completed. Side-by-side export saved as: '{output_filename}'")
