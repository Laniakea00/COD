"""Tie WGS84 (drone RTK) to the site frame of the surveys.

Nadir photos (gimbal pitch -90°) are located on an orthophoto rendered from the survey mesh: each
photo is scaled to the orthophoto's resolution and found by phase correlation over a few rotations.
The ground point under the camera (image centre) then pairs the camera's RTK position (WGS84, turned
into a local east/north frame) with site coordinates; a 2D rigid fit over many photos gives the
transform. Heights in both frames are ellipsoidal, so z needs no offset (checked later).

Usage: python georef.py <date> <nadir photo folder> [step]
Writes work/georef.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import snapshots

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work" / "georef.json"
RES = 0.25                       # m/px of the orthophoto and of the scaled photos
SITE = (-400.0, -40.0, -20.0, 250.0)   # x0, x1, y0, y1 of the orthophoto (site frame)
F35 = 24.0                       # mm, 35-mm equivalent focal length of the M4TD wide camera
A_WGS = 6378137.0
E2 = 6.69437999014e-3


def xmp(path):
    raw = open(path, "rb").read(150000).decode("latin1")
    g = lambda k: float(re.search(rf'drone-dji:{k}="([^"]*)"', raw).group(1))
    return dict(lat=g("GpsLatitude"), lon=g("GpsLongitude"), alt=g("AbsoluteAltitude"), rel=g("RelativeAltitude"),
                pitch=g("GimbalPitchDegree"), yaw=g("GimbalYawDegree"), roll=g("GimbalRollDegree"))


def enu(lat, lon, lat0, lon0):
    """Local east/north metres around (lat0, lon0) on the WGS84 ellipsoid (fine over a few km)."""
    s = np.sin(np.radians(lat0))
    rn = A_WGS / np.sqrt(1 - E2 * s * s)
    rm = rn * (1 - E2) / (1 - E2 * s * s)
    return (np.radians(np.asarray(lon) - lon0) * rn * np.cos(np.radians(lat0)),
            np.radians(np.asarray(lat) - lat0) * rm)


def ortho(date):
    x0, x1, y0, y1 = SITE
    side = max(x1 - x0, y1 - y0)
    snapshots.PX = int(side / RES)
    img, _ = snapshots.Survey(date).render(x0, y0 + side, side, {})
    return img, (x0, y0 + side)


def gray_edges(a):
    g = a.astype(np.float32).mean(-1) if a.ndim == 3 else a.astype(np.float32)
    g = ndimage.gaussian_filter(g, 1.0)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))


def locate(photo, meta, ref_edges, ref_valid, gsd):
    """Best (row, col) of the photo centre in the orthophoto, rotation and correlation peak."""
    im = Image.open(photo)
    scale = gsd / RES
    small = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    best = None
    H, W = ref_edges.shape
    for ang in np.arange(0, 360, 3.0):
        rot = small.rotate(ang, expand=True, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        e = gray_edges(np.asarray(rot))
        mask = np.asarray(rot.convert("L")) > 0
        e[~ndimage.binary_erosion(mask, iterations=4)] = 0
        pad = np.zeros((H, W), np.float32)
        h, w = e.shape
        if h > H or w > W:
            continue
        pad[:h, :w] = e
        F = np.fft.fft2(ref_edges) * np.conj(np.fft.fft2(pad))
        c = np.fft.ifft2(F / (np.abs(F) + 1e-6)).real
        k = c.argmax()
        if best is None or c.flat[k] > best[0]:
            dy, dx = np.unravel_index(k, c.shape)
            best = (c.flat[k], ang, dy + h / 2, dx + w / 2)
    return best


def locate_at(img_small, ref_edges, angles):
    """Phase-correlate a scaled photo against the orthophoto edges for the given rotations."""
    best = None
    H, W = ref_edges.shape
    for ang in angles:
        rot = img_small.rotate(ang, expand=True, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        e = gray_edges(np.asarray(rot))
        mask = np.asarray(rot.convert("L")) > 0
        e[~ndimage.binary_erosion(mask, iterations=3)] = 0
        h, w = e.shape
        if h > H or w > W:
            continue
        pad = np.zeros((H, W), np.float32)
        pad[:h, :w] = e
        F = np.fft.fft2(ref_edges) * np.conj(np.fft.fft2(pad))
        c = np.fft.ifft2(F / (np.abs(F) + 1e-6)).real
        k = c.argmax()
        if best is None or c.flat[k] > best[0]:
            dy, dx = np.unravel_index(k, c.shape)
            best = (float(c.flat[k]), float(ang), dy + h / 2, dx + w / 2)
    return best


def scaled(path, meta, res):
    im = Image.open(path)
    im.draft("RGB", (im.width // 4, im.height // 4))     # fast JPEG decode at 1/4 size
    w0 = Image.open(path).width
    f_px = F35 / np.hypot(36, 24) * np.hypot(w0, w0 * 3 / 4)
    gsd = meta["rel"] / f_px * (w0 / im.width)
    k = gsd / res
    return im.convert("RGB").resize((max(int(im.width * k), 8), max(int(im.height * k), 8)), Image.LANCZOS)


def main():
    date, folder = sys.argv[1], Path(sys.argv[2])
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    photos = [p for p in sorted(folder.glob("*.jpeg"))[::step]]
    metas = {p: xmp(p) for p in photos}
    photos = [p for p in photos if metas[p]["pitch"] <= -85]
    lat0, lon0 = metas[photos[0]]["lat"], metas[photos[0]]["lon"]

    # Image "up" vs north: found on a first run over all photos with 4 conventions; the best matches
    # all agreed on rotation = 180° - gimbal yaw for this camera.
    global RES
    RES = 0.5
    ref, (ox, oy) = ortho(date)
    ef = gray_edges(ref)
    rows = []
    for p in photos:
        m = metas[p]
        best = None
        for sc in (0.96, 1.0, 1.04):
            img = scaled(p, m, RES / sc)
            b_ = locate_at(img, ef, 180 - m["yaw"] + np.array([-1.5, 0, 1.5]))
            if b_ and (best is None or b_[0] > best[0]):
                best = b_ + (sc,)
        peak, a, r, c, sc = best
        x, yy = ox + c * RES, oy - r * RES
        e, n = enu(m["lat"], m["lon"], lat0, lon0)
        rows.append(dict(photo=p.name, peak=round(peak, 4), rot=a, scale=sc, yaw=m["yaw"], x=float(x), y=float(yy),
                         e=float(e), n=float(n), alt=m["alt"]))
    noise = float(np.median([r["peak"] for r in rows]))
    rows = [r for r in rows if r["peak"] > 2.5 * noise]
    print(f"{len(rows)} photos matched above 2.5x noise ({noise:.3f})")
    for r in rows:
        print(f"  {r['photo']} peak {r['peak']:.3f} scale {r['scale']} site ({r['x']:7.1f},{r['y']:7.1f}) enu ({r['e']:7.1f},{r['n']:7.1f})")
    P = np.array([[r["e"], r["n"]] for r in rows])
    Q = np.array([[r["x"], r["y"]] for r in rows])
    keep = np.ones(len(P), bool)
    for it in range(8):                              # rigid fit with outlier rejection
        p_, q_ = P[keep], Q[keep]
        mp, mq = p_.mean(0), q_.mean(0)
        U, _, Vt = np.linalg.svd((q_ - mq).T @ (p_ - mp))
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        t = mq - R @ mp
        res = np.linalg.norm(Q - (P @ R.T + t), axis=1)
        new = res < max(3 * np.median(res[keep]), 1.0)
        if (new == keep).all():
            break
        keep = new
    th = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print(f"\n{keep.sum()}/{len(rows)} photos used; rotation {th:.3f}°, t {t.round(2)}, residual median {np.median(res[keep]):.2f} m")
    OUT.write_text(json.dumps(dict(lat0=lat0, lon0=lon0, rot_deg=th, t=t.tolist(), R=R.tolist(),
                                   residual_m=float(np.median(res[keep])), n=int(keep.sum()), rows=rows), indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
