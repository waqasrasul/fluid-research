#!/usr/bin/env python3
"""
Independent mathematical verification for Module 16 (Parabolic Attractor Streamfunction).

Checks:
  1. Analytical Maas & Lam (1995, JFM 300, Fig. 15) parabolic basin geometry at tau = 0.9:
     - Basin bottom z = -tau * (1 - x^2), free surface z = 0
     - Exact 6-segment attractor nodes xa = sqrt(4 - 3/tau^2) = sqrt(8/27)
     - Exact bounce vertices P0..P5, slopes +-1, and 1-step / 2-step multipliers
     - Exact critical-slope points (+-xc, zc) where |dz_b/dx| = 1 and inward rays to z = 0
  2. Point-by-point comparison of f(x) from research-scripts/streamfunction_parabola_comparison.py
     against assets/data/m16.json (which Module 16 now renders directly) and against the
     pre-fix fabricated drawM16Fx formula.
  3. Streamfunction Psi(x, z) symmetry, free-surface boundary condition Psi(x, 0) = 0, and
     non-vanishing values along x = 0 (proving x = 0 is NOT a nodal/cell divider).
"""
import json
import base64
import zlib
import math
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
TAU = 0.9
XS = 2.0 / TAU - 3.0


def bimodal_forward(x, s):
    """Exact bi-modal return map from research-scripts/streamfunction_parabola_comparison.py."""
    if s == 1.0 and -1.0 <= x <= XS:
        term = 4.0 * x / TAU + 4.0 + 1.0 / (TAU ** 2)
        return -x - 1.0 / TAU + math.sqrt(max(0.0, term)), 1.0
    elif s == 1.0 and XS < x <= 1.0:
        term = 4.0 * x / TAU + 4.0 + 1.0 / (TAU ** 2)
        x_virt = -x - 1.0 / TAU + math.sqrt(max(0.0, term))
        return (2.0 / TAU) - x - 2.0 * x_virt, -1.0
    elif s == -1.0 and -XS <= x <= 1.0:
        term = -4.0 * x / TAU + 4.0 + 1.0 / (TAU ** 2)
        x_virt = x - 1.0 / TAU + math.sqrt(max(0.0, term))
        return -x_virt, -1.0
    else:
        term = -4.0 * x / TAU + 4.0 + 1.0 / (TAU ** 2)
        x_virt = x - 1.0 / TAU + math.sqrt(max(0.0, term))
        return -2.0 / TAU - x + 2.0 * x_virt, 1.0


def compute_script_benchmark(wn, grid_res=350):
    """Exact reproduction of compute_field(wn, improved=False) from streamfunction_parabola_comparison.py."""
    x_collect, f_collect = [], []
    for x0 in np.linspace(-1.0, 1.0, 1200):
        cx, cs = float(x0), (1.0 if x0 <= 0 else -1.0)
        val = math.sin(wn * math.pi * x0)
        for _ in range(20):
            x_collect.append(cx)
            f_collect.append(val)
            cx, cs = bimodal_forward(cx, cs)

    bin_edges = np.linspace(-1.0, 1.0, 600)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    counts, _ = np.histogram(x_collect, bins=bin_edges)
    sums, _ = np.histogram(x_collect, bins=bin_edges, weights=f_collect)
    f_binned = np.zeros_like(bin_centers)
    valid = counts > 0
    f_binned[valid] = sums[valid] / counts[valid]
    if np.any(~valid):
        f_binned[~valid] = np.interp(bin_centers[~valid], bin_centers[valid], f_binned[valid])
    f_smoothed = np.convolve(f_binned, np.ones(3) / 3.0, mode="same")

    xs_g = np.linspace(-1.0, 1.0, grid_res)
    zs_g = np.linspace(-TAU, 0.0, grid_res)
    X, Z = np.meshgrid(xs_g, zs_g)
    Psi = (
        np.interp(X - Z, bin_centers, f_smoothed, left=0.0, right=0.0)
        - np.interp(X + Z, bin_centers, f_smoothed, left=0.0, right=0.0)
    )
    max_psi = np.nanmax(np.abs(Psi))
    if max_psi > 0:
        Psi = 2.0 * (Psi / max_psi)
    Psi[Z < -TAU * (1.0 - X ** 2)] = np.nan
    return bin_centers, f_smoothed, Psi


def eval_old_broken_fx(x0, k_val=6.0):
    """Pre-fix fabricated drawM16Fx formula from commit 7d41852."""
    xa = 0.54433105
    ln_lam = math.log(0.367832)
    d_a = min(abs(x0 - xa), abs(x0 + xa))
    if d_a < 1e-4:
        return 0.0
    x, s, n = float(x0), (1.0 if x0 >= 0 else -1.0), 0
    while n < 45:
        tgt = xa if s == 1.0 else -xa
        if abs(x - tgt) < 1e-3:
            break
        x, s = bimodal_forward(x, s)
        n += 1
    tgt = xa if s == 1.0 else -xa
    dist = max(1e-12, abs(x - tgt))
    coord = n + math.log(dist / 1e-3) / (0.5 * ln_lam)
    t = max(0.0, min(1.0, (d_a - 0.002) / (0.036 - 0.002)))
    node_taper = t * t * (3.0 - 2.0 * t)
    wall_taper = (max(0.0, 1.0 - x0 * x0)) ** 0.35
    return math.sin(math.pi * (k_val / 3.0) * coord) * wall_taper * node_taper


def main():
    # 1. Analytical attractor verification
    xa = math.sqrt(4.0 - 3.0 / (TAU ** 2))  # sqrt(8/27)
    x1 = 0.5 * (1.0 / TAU + xa)
    x2 = 0.5 * (1.0 / TAU - xa)
    z1 = -TAU * (1.0 - x1 ** 2)
    z2 = -TAU * (1.0 - x2 ** 2)
    lam1 = -(2.0 - TAU * xa) / (2.0 + TAU * xa)
    lam2 = lam1 ** 2

    # Numerical fixed-point check via bimodal_forward
    x_num, s_num = 0.23, 1.0
    for _ in range(200):
        x_num, s_num = bimodal_forward(x_num, s_num)
    assert abs(abs(x_num) - xa) < 1e-10, f"Attractor mismatch: {x_num} vs {xa}"

    att = [
        (xa, 0.0), (x1, z1), (x2, z2),
        (-xa, 0.0), (-x1, z1), (-x2, z2), (xa, 0.0),
    ]
    for i in range(6):
        dx = att[i + 1][0] - att[i][0]
        dz = att[i + 1][1] - att[i][1]
        slope = dz / dx
        assert abs(abs(slope) - 1.0) < 1e-12, f"Segment {i} slope {slope} != +-1"

    # Critical-slope separatrices
    xc = 1.0 / (2.0 * TAU)
    zc = -TAU * (1.0 - xc ** 2)
    assert abs(2.0 * TAU * xc - 1.0) < 1e-12
    assert abs((0.0 - zc) / ((xc + zc) - xc) - (-1.0)) < 1e-12

    print("=== 1. Analytical Maas & Lam (1995) Parabolic Basin Geometry (tau = 0.9) ===")
    print(f"  x_a = sqrt(8/27) = {xa:.10f}  (numerical iterate = {abs(x_num):.10f})")
    print(f"  P1 = ({x1:.8f}, {z1:.8f}), P2 = ({x2:.8f}, {z2:.8f})")
    print(f"  1-step multiplier = {lam1:.10f}, 2-step multiplier = {lam2:.10f}")
    print(f"  Critical point (x_c, z_c) = ({xc:.8f}, {zc:.8f}) -> surface ({xc + zc:.8f}, 0)")
    print("  All 6 attractor segments verified to have |dz/dx| = 1.000000000000")

    # 2. Source script vs m16.json vs pre-fix drawM16Fx
    data = json.loads((ROOT / "assets/data/m16.json").read_text())
    print("\n=== 2. f(x) Comparison: Source Script vs m16.json (AFTER) vs Pre-Fix drawM16Fx (BEFORE) ===")
    for fi, wn in [(0, 6.0), (20, 6.0 + 46 * 8.0 / 89.0), (39, 14.0)]:
        xb, fb, psi_s = compute_script_benchmark(wn)
        jx = np.array(data["fr"][fi][2]["lines"][0]["x"])
        jf = np.array(data["fr"][fi][2]["lines"][0]["y"])
        max_err = float(np.max(np.abs(fb - jf)))
        odd_err = float(np.max(np.abs(jf + jf[::-1])))
        print(f"  Frame {fi:2d} (k = {wn:5.2f}): max|f_after - f_script| = {max_err:.2e}, odd-symmetry err = {odd_err:.2e}")
        # For exact frames 0 and 39, k matches exactly so error is pure 4-decimal JSON rounding (<= 5e-5)
        if fi in (0, 20, 39):
            assert max_err < 1e-4, f"Frame {fi} f(x) mismatch: {max_err}"
        assert odd_err < 1e-4, f"Frame {fi} f(x) not odd: {odd_err}"

    # Detailed point table at k = 6.00 (frame 0)
    xb0, fb0, psi0 = compute_script_benchmark(6.0)
    jx0 = np.array(data["fr"][0][2]["lines"][0]["x"])
    jf0 = np.array(data["fr"][0][2]["lines"][0]["y"])
    print("\n  Point-by-point table at k = 6.00 (Frame 0):")
    print(f"  {'x':>8s} | {'Ref (script)':>12s} | {'Before (7d41852)':>16s} | {'After (PR)':>12s} | {'|After-Ref|':>11s}")
    print("  " + "-" * 70)
    for xt in [-0.90, -0.75, -0.5443, -0.40, -0.20, 0.0, 0.20, 0.40, 0.5443, 0.75, 0.90]:
        idx = int(np.argmin(np.abs(jx0 - xt)))
        xv = float(jx0[idx])
        ref = float(fb0[idx])
        bef = eval_old_broken_fx(xv, 6.0)
        aft = float(jf0[idx])
        print(f"  {xv:+8.4f} | {ref:+12.6f} | {bef:+16.6f} | {aft:+12.6f} | {abs(aft - ref):11.2e}")

    # 3. Streamfunction Psi(x, z) invariants
    raw0 = zlib.decompress(base64.b64decode(data["fr"][0][0]["f"]))
    arr0 = np.frombuffer(raw0, dtype=np.uint8).reshape(220, 220)
    psi_j = np.where(arr0 == 255, np.nan, -2.0 + 4.0 * arr0 / 254.0)
    even_err = float(np.nanmax(np.abs(psi_j - psi_j[:, ::-1])))
    surf_err = float(np.nanmax(np.abs(psi_j[0])))
    center_max = float(np.nanmax(np.abs(psi_j[:, 110])))
    assert even_err < 1e-12, f"Psi not even in x: {even_err}"
    assert surf_err < 1e-12, f"Psi(x, 0) != 0: {surf_err}"
    assert center_max > 0.5, f"Expected non-zero anti-nodes along x=0, got {center_max}"

    print("\n=== 3. Streamfunction Psi(x, z) Invariants (Frame 0, k = 6.00) ===")
    print(f"  Even symmetry max|Psi(x,z) - Psi(-x,z)| = {even_err:.2e}")
    print(f"  Free-surface BC max|Psi(x, 0)|          = {surf_err:.2e}")
    print(f"  Max |Psi(0, z)| along x = 0             = {center_max:.4f} (confirms x=0 is NOT a nodal/cell divider)")
    print("\nALL MODULE 16 CHECKS PASSED.")


if __name__ == "__main__":
    main()
