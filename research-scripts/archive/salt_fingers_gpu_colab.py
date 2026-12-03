# =============================================================================
# SALT FINGERS: FULL-RESOLUTION GPU RUN (Google Colab, CuPy)
# =============================================================================
# Same physics and parameters as crisp_salt_fingers_comparison_v26.py
# (2D vorticity-temperature-salinity, Pr=7, tau=0.01, Ra=8e4, Rs=1.6e5,
#  1024 x 768 pseudo-spectral grid, RK4, CFL 0.2), but run on the GPU and
# exported as colour JPEG frames the website can play directly.
#
# HOW TO RUN IN COLAB
#   1. Runtime > Change runtime type > GPU (T4 is fine).
#   2. New cell:      !pip -q install cupy-cuda12x
#   3. Upload this file (or paste it into a cell) and run:  %run salt_fingers_gpu_colab.py
#   4. Download salt_fingers_frames.zip, unzip it, and copy the f00.jpg ... f79.jpg
#      files into  assets/m10/  in the fluid-research repository.
#
# Runs on the CPU with NumPy as a fallback (very slow at full resolution).
# =============================================================================
import os, sys, time, zipfile
import numpy as np

try:
    import cupy as xp
    ON_GPU = True
except Exception:
    xp = np
    ON_GPU = False
print("Backend:", "CuPy (GPU)" if ON_GPU else "NumPy (CPU fallback)")

# ------------------------- settings you may change ---------------------------
PRESET = "short"         # "v26" = exact v26 domain (20pi x 14pi, 1024x768, short run)
                         # "short" = square domain, 1024x1024, long run (closer to your YouTube Short)
if PRESET == "v26":
    Nx, Nz = (1024, 768) if ON_GPU else (256, 192)
    Lx, Lz = 20.0 * np.pi, 14.0 * np.pi
    STEPS_PER_FRAME = 30
else:
    Nx, Nz = (1024, 1024) if ON_GPU else (256, 256)
    Lx, Lz = 14.0 * np.pi, 14.0 * np.pi
    STEPS_PER_FRAME = 400    # 80 frames x 400 = 32,000 steps. TEST FIRST with 20 (see below)
Pr, tau = 7.0, 0.01
Ra, Rs = 80000.0, 160000.0
CFL_target = 0.20
DT_MAX = 3.0e-4
N_FRAMES = 80            # frames exported (website expects 80)
NOISE_AMP, SEED = 0.003, 42
INTERFACE_WIDTH = 0.04
VMIN, VMAX = -0.5, 0.5   # coolwarm limits, as in v26
SPECTRAL_FILTER = True   # gentle exponential filter at the highest wavenumbers (stability)
OUT_DIR = "salt_frames"
JPEG_QUALITY = 92
# TIMING TIP: the script prints seconds per frame. If frame 5 shows e.g. 40 s, the full run
# takes about 80 x 40 s. Set STEPS_PER_FRAME = 20 first for a 2-minute smoke test.
# -----------------------------------------------------------------------------

dx, dz = Lx / Nx, Lz / Nz
z = xp.linspace(0, Lz, Nz, endpoint=False)
kx = xp.fft.fftfreq(Nx, d=dx) * (2.0 * np.pi)
kz = xp.fft.fftfreq(Nz, d=dz) * (2.0 * np.pi)
KX, KZ = xp.meshgrid(kx, kz, indexing="ij")
Lap = -(KX ** 2 + KZ ** 2)
InvLap = xp.zeros_like(Lap)
InvLap[Lap != 0] = 1.0 / Lap[Lap != 0]
kx_max, kz_max = float(xp.max(xp.abs(kx))), float(xp.max(xp.abs(kz)))
Mask = ((xp.abs(KX) < (2.0 / 3.0) * kx_max) & (xp.abs(KZ) < (2.0 / 3.0) * kz_max)).astype(xp.float64)
if SPECTRAL_FILTER:
    Mask = Mask * xp.exp(-36.0 * ((xp.abs(KX) / kx_max) ** 16 + (xp.abs(KZ) / kz_max) ** 16))

def velocities(zeta_hat):
    psi_hat = zeta_hat * InvLap
    u = xp.fft.ifft2(-1j * KZ * psi_hat).real
    w = xp.fft.ifft2(1j * KX * psi_hat).real
    return psi_hat, u, w

def jac(f_hat, u, w):
    return u * xp.fft.ifft2(1j * KX * f_hat).real + w * xp.fft.ifft2(1j * KZ * f_hat).real

def rhs(S):
    zh, th, sh = S
    psi_hat, u, w = velocities(zh)
    dz_ = -xp.fft.fft2(jac(zh, u, w)) + Pr * Lap * zh + Pr * Ra * 1j * KX * th + Pr * Rs * 1j * KX * sh
    dt_ = -xp.fft.fft2(jac(th, u, w)) + Lap * th + 1j * KX * psi_hat
    ds_ = -xp.fft.fft2(jac(sh, u, w)) + tau * Lap * sh + 1j * KX * psi_hat
    return xp.stack([dz_ * Mask, dt_ * Mask, ds_ * Mask])

# initial state: tanh interface (warm salty over cool fresh) + seeded noise
interface = Lz / 2.0
prof = 0.5 * xp.tanh((z - interface) / INTERFACE_WIDTH)
theta0 = xp.tile(-prof, (Nx, 1))
sigma0 = xp.tile(prof, (Nx, 1))
rng = np.random.RandomState(SEED)
noise = NOISE_AMP * rng.randn(Nx, Nz)
noise = xp.asarray(noise)
S = xp.stack([xp.zeros((Nx, Nz), dtype=xp.complex128),
              xp.fft.fft2(theta0 + noise), xp.fft.fft2(sigma0 + noise)])

# colour mapping (matplotlib coolwarm) -> 8-bit RGB frames
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
lut = (plt.get_cmap("coolwarm")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
os.makedirs(OUT_DIR, exist_ok=True)

def save_frame(i):
    sal = xp.fft.ifft2(S[2]).real
    sal = sal.get() if ON_GPU else sal
    img = np.clip((sal.T - VMIN) / (VMAX - VMIN), 0, 1)
    rgb = lut[(img * 255).astype(np.uint8)][::-1]          # z up
    Image.fromarray(rgb).resize((1024, 768) if Nx >= 1024 else (Nx * 2, Nz * 2), Image.LANCZOS) \
         .save(f"{OUT_DIR}/f{i:02d}.jpg", quality=JPEG_QUALITY, optimize=True)

t0, t_sim = time.time(), 0.0
for frame in range(N_FRAMES):
    if frame > 0:
        for _ in range(STEPS_PER_FRAME):
            _, u, w = velocities(S[0])
            vmax = float(xp.max(xp.sqrt(u * u + w * w)))
            dt = DT_MAX if vmax < 1e-6 else min(DT_MAX, CFL_target * dx / vmax, CFL_target * dz / vmax)
            k1 = rhs(S); k2 = rhs(S + 0.5 * dt * k1); k3 = rhs(S + 0.5 * dt * k2); k4 = rhs(S + dt * k3)
            S = S + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t_sim += dt
        if not bool(xp.isfinite(S).all()):
            sys.exit(f"Numerical blow-up at frame {frame}. Lower DT_MAX/CFL_target or keep SPECTRAL_FILTER=True.")
    save_frame(frame)
    if frame % 5 == 0:
        print(f"frame {frame:3d}/{N_FRAMES}  t_sim={t_sim:.4f}  elapsed={time.time() - t0:.0f}s", flush=True)

with zipfile.ZipFile("salt_fingers_frames.zip", "w", zipfile.ZIP_STORED) as zf:
    for i in range(N_FRAMES):
        zf.write(f"{OUT_DIR}/f{i:02d}.jpg", f"f{i:02d}.jpg")
print("Done. Download salt_fingers_frames.zip and copy the JPEGs into assets/m10/")
