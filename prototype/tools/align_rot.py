"""Rigid 2D+Z registration (rotation about Z + translation) of survey <tag> onto <ref>.
Brute-force rotation with phase correlation of 1 m height-edge rasters, then ICP refinement
(rotation about Z + XYZ translation) on the construction site.
Usage: python align_rot.py <ref> <tag>
Prints: ROT <deg> SHIFT dx dy dz  (apply as: p' = Rz(deg) @ p + shift)
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

from common import all_vertices, height_raster, load_survey

SITE = (-385, -45, -20, 230)
ref, tag = sys.argv[1], sys.argv[2]
a, b = all_vertices(load_survey(ref)), all_vertices(load_survey(tag))
RES = 1.0
N = 2048


def edges_centered(v, centre):
    lo = centre - N * RES / 2
    r = height_raster(v, lo, (N, N), RES)
    z = np.nan_to_num(r, nan=np.nanmedian(r))
    gy, gx = np.gradient(z)
    return np.clip(np.hypot(gx, gy), 0, 2)


def rot(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


ca, cb = np.median(a[:, :2], 0), np.median(b[:, :2], 0)
EA = np.fft.fft2(edges_centered(a, ca))
best = None
for deg in np.arange(-30, 30.01, 1.0):
    bb = (b - [*cb, 0]) @ rot(deg).T + [*ca, 0]
    F = EA * np.conj(np.fft.fft2(edges_centered(bb, ca)))
    c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    k = c.argmax()
    if best is None or c.flat[k] > best[0]:
        dy, dx = np.unravel_index(k, c.shape)
        dy = dy - N if dy > N // 2 else dy
        dx = dx - N if dx > N // 2 else dx
        best = (c.flat[k], deg, dx * RES, dy * RES)
peak, deg, dx, dy = best
print(f"coarse rot {deg}° shift ({dx},{dy}) peak {peak:.3f}")
R = rot(deg)
t = np.array([*ca, 0]) - R @ np.array([*cb, 0]) + [dx, dy, 0]

x0, x1, y0, y1 = SITE
A = a[(a[:, 0] > x0 - 30) & (a[:, 0] < x1 + 30) & (a[:, 1] > y0 - 30) & (a[:, 1] < y1 + 30)]
tree = cKDTree(A)
rng = np.random.default_rng(0)
for it in range(60):
    bt = b @ R.T + t
    m = (bt[:, 0] > x0) & (bt[:, 0] < x1) & (bt[:, 1] > y0) & (bt[:, 1] < y1)
    src = b[m][rng.choice(m.sum(), min(m.sum(), 200000), replace=False)]
    cur = src @ R.T + t
    d, j = tree.query(cur, k=1, workers=-1)
    keep = d < max(np.percentile(d, 60), 0.05)
    P, Q = cur[keep], A[j[keep]]
    # best rotation about Z + translation (2D Kabsch on XY, median on Z)
    pc, qc = P[:, :2].mean(0), Q[:, :2].mean(0)
    H = (P[:, :2] - pc).T @ (Q[:, :2] - qc)
    U, _, Vt = np.linalg.svd(H)
    R2 = Vt.T @ U.T
    if np.linalg.det(R2) < 0:
        Vt[1] *= -1
        R2 = Vt.T @ U.T
    Rz = np.eye(3)
    Rz[:2, :2] = R2
    tz = np.zeros(3)
    tz[:2] = qc - R2 @ pc
    tz[2] = np.median(Q[:, 2] - P[:, 2])
    R, t = Rz @ R, Rz @ t + tz
    if np.linalg.norm(tz) < 1e-3 and abs(np.arctan2(R2[1, 0], R2[0, 0])) < 1e-6:
        break
bt = b @ R.T + t
m = (bt[:, 0] > x0) & (bt[:, 0] < x1) & (bt[:, 1] > y0) & (bt[:, 1] < y1)
d, _ = tree.query(bt[m], k=1, workers=-1)
ang = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
print(f"refined: rot {ang:.4f}° t {np.round(t, 3)}; median residual {np.median(d):.3f} m, share<10cm {np.mean(d < 0.1):.2f}")
print("ROT", round(ang, 5), "SHIFT", *np.round(t, 4))
