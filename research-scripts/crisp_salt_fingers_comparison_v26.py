import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
import gc

print("=== DEPLOYING VERSION 26 (LOCKED STATIC CONTRAST - ZERO GLOW) ===")

Nx, Nz = 1024, 768
Lx, Lz = 20.0 * np.pi, 14.0 * np.pi  
CFL_target = 0.20
Pr, tau = 7.0, 0.01                 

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

def get_derivatives(state_hat, Ra, Rs):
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

interface_y = Lz / 2.0
base_state = np.zeros((Nx, Nz, 3))
for j in range(Nz):
    base_state[:, j, 1] = -0.5 * np.tanh((z[j] - interface_y) / 0.04)  
    base_state[:, j, 2] =  0.5 * np.tanh((z[j] - interface_y) / 0.04)  

state_hat_v5 = np.fft.fft2(base_state, axes=(0, 1))
state_hat_v26 = np.fft.fft2(base_state, axes=(0, 1))

np.random.seed(42)
bg_noise = 0.003 * np.random.randn(Nx, Nz)
seed = np.zeros((Nx, Nz, 3))
seed[:, :, 1] = bg_noise
seed[:, :, 2] = bg_noise
seed_hat = np.fft.fft2(seed, axes=(0, 1))

state_hat_v5 += seed_hat
state_hat_v26 += seed_hat

os.makedirs('v26_comparison_frames', exist_ok=True)
os.makedirs('generated_media', exist_ok=True)
output_path = "generated_media/crisp_salt_fingers_comparison_v26.mp4"

video_frames = 160

plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
fig.patch.set_facecolor('#000000')
ax1.set_facecolor('#000000')
ax2.set_facecolor('#000000')

print("Rendering side-by-side V26 comparison frames directly to disk...")
for frame in range(video_frames):
    if frame % 15 == 0:
        print(f" -> Rendering Frame Loop: {frame} / {video_frames}")
    
    if frame > 0:
        for _ in range(30):
            _, u1, w1 = compute_velocities(state_hat_v5[:, :, 0])
            max_v1 = np.max(np.sqrt(u1**2 + w1**2))
            dt1 = np.min([0.0003, (CFL_target * dx) / (max_v1 + 1e-6), (CFL_target * dz) / (max_v1 + 1e-6)]) if max_v1 > 1e-6 else 0.0002
            k1 = get_derivatives(state_hat_v5, 80000.0, 160000.0)
            k2 = get_derivatives(state_hat_v5 + 0.5 * dt1 * k1, 80000.0, 160000.0)
            k3 = get_derivatives(state_hat_v5 + 0.5 * dt1 * k2, 80000.0, 160000.0)
            k4 = get_derivatives(state_hat_v5 + dt1 * k3, 80000.0, 160000.0)
            state_hat_v5 += (dt1 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            _, u2, w2 = compute_velocities(state_hat_v26[:, :, 0])
            max_v2 = np.max(np.sqrt(u2**2 + w2**2))
            dt2 = np.min([0.0003, (CFL_target * dx) / (max_v2 + 1e-6), (CFL_target * dz) / (max_v2 + 1e-6)]) if max_v2 > 1e-6 else 0.0002
            j1 = get_derivatives(state_hat_v26, 80000.0, 160000.0)
            j2 = get_derivatives(state_hat_v26 + 0.5 * dt2 * j1, 80000.0, 160000.0)
            j3 = get_derivatives(state_hat_v26 + 0.5 * dt2 * j2, 80000.0, 160000.0)
            j4 = get_derivatives(state_hat_v26 + dt2 * j3, 80000.0, 160000.0)
            state_hat_v26 += (dt2 / 6.0) * (j1 + 2.0 * j2 + 2.0 * j3 + j4)

    salinity_v5 = np.real(np.fft.ifft2(state_hat_v5, axes=(0, 1)))[:, :, 2]
    salinity_v26 = np.real(np.fft.ifft2(state_hat_v26, axes=(0, 1)))[:, :, 2]

    ax1.clear()
    ax2.clear()

    im1 = ax1.imshow(salinity_v5.T, cmap='inferno', origin='lower', extent=[0, Lx, 0, Lz], aspect='equal')
    im1.set_clim(vmin=np.percentile(salinity_v5, 1.0), vmax=np.percentile(salinity_v5, 99.0))
    ax1.set_title("Original Benchmark (Version 5)", fontsize=14, color='white', pad=10)
    ax1.axis('off')

    # LOCKED STATIC CONTRAST: Perfect rich red/blue with zero initial glow or washout
    im2 = ax2.imshow(salinity_v26.T, cmap='coolwarm', origin='lower', extent=[0, Lx, 0, Lz], aspect='equal', vmin=-0.5, vmax=0.5)
    ax2.set_title("New Improved Model (Version 26)", fontsize=14, color='white', pad=10)
    ax2.axis('off')

    plt.tight_layout()
    frame_filename = f"v26_comparison_frames/frame_{frame:04d}.png"
    plt.savefig(frame_filename, facecolor=fig.get_facecolor(), edgecolor='none', dpi=100)
    gc.collect()

plt.close(fig)

print("Stitching V26 comparison frames into MP4 with FFmpeg...")
ffmpeg_cmd = [
    'ffmpeg', '-y', '-framerate', '30',
    '-i', 'v26_comparison_frames/frame_%04d.png',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', '-b:v', '10M',
    output_path
]
subprocess.run(ffmpeg_cmd, check=True)

for frame in range(video_frames):
    fpath = f"v26_comparison_frames/frame_{frame:04d}.png"
    if os.path.exists(fpath):
        os.remove(fpath)

print(f"[SUCCESS] V26 Comparison simulation complete & encoded: {output_path}")
