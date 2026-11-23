"""Check trusses (not reconstructed by photogrammetry) on the original drone photos.

For every oblique photo of a survey:
  1. camera from the photo itself: RTK position (WGS84 -> site frame via work/georef.json) and the
     gimbal angles; DJI M4TD wide camera, f ≈ 24 mm equivalent;
  2. the textured survey mesh is rendered from that camera on the GPU (NVIDIA Warp ray casting);
     the photo/render offset (phase correlation of edges) corrects yaw/pitch, a few iterations;
  3. each designed truss of the 4D model (fourd_model.py, registered by fourd.py) is projected into
     the photo. The mesh has no trusses, so the render shows what lies behind them: where the photo
     differs from the render along the projected truss — and not along parallel lines next to it —
     the truss is there.
Per truss the scores of all photos that see it are combined.

Usage (Python with warp-lang, e.g. GRES/gres_omniverse/.venv):
    python photo_check.py <date> <photo folder> [<photo folder> ...]
Writes work/fourd/photos_<date>.json and evidence crops to work/fourd/crops_<date>/.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw

from fourd import load_mesh
from fourd_model import OBJS, OUT, axes_u, roof_y, v_of

ROOT = Path(__file__).resolve().parent.parent
F35 = 24.0
DOWN = 4                  # work at 1/4 photo resolution (1008 x 756)
MIN_PEAK = 0.012          # photo/render phase-correlation peak below which the pose is not trusted
MAX_DIST = 100.0          # m, farther views see a truss chord as ~1 px and are not used
TOL_M = 0.35              # m, position tolerance of a truss point (height known to a few tenths of a metre)
A_WGS, E2 = 6378137.0, 6.69437999014e-3


# ---------------------------------------------------------------- camera
def xmp(path):
    raw = open(path, "rb").read(150000).decode("latin1")
    g = lambda k: float(re.search(rf'drone-dji:{k}="([^"]*)"', raw).group(1))
    return dict(lat=g("GpsLatitude"), lon=g("GpsLongitude"), alt=g("AbsoluteAltitude"),
                pitch=g("GimbalPitchDegree"), yaw=g("GimbalYawDegree"), roll=g("GimbalRollDegree"))


def enu(lat, lon, lat0, lon0):
    s = np.sin(np.radians(lat0))
    rn = A_WGS / np.sqrt(1 - E2 * s * s)
    rm = rn * (1 - E2) / (1 - E2 * s * s)
    return (np.radians(lon - lon0) * rn * np.cos(np.radians(lat0)), np.radians(lat - lat0) * rm)


def camera(meta, geo, w, h, dyaw=0.0, dpitch=0.0, droll=0.0):
    """Pinhole camera in the site frame: centre C, rotation rows (right, down, forward), focal f, principal point."""
    e, n = enu(meta["lat"], meta["lon"], geo["lat0"], geo["lon0"])
    R2 = np.array(geo["R"])
    xy = R2 @ np.array([e, n]) + np.array(geo["t"])
    C = np.array([xy[0], xy[1], meta["alt"] + geo.get("dz", 0.0)])
    psi = np.radians(meta["yaw"] + dyaw)
    th = np.radians(meta["pitch"] + dpitch)
    ro = np.radians(meta["roll"] + droll)
    fwd = np.array([np.sin(psi) * np.cos(th), np.cos(psi) * np.cos(th), np.sin(th)])
    right = np.array([np.cos(psi), -np.sin(psi), 0.0])
    down = np.cross(fwd, right)
    right, down = np.cos(ro) * right + np.sin(ro) * down, -np.sin(ro) * right + np.cos(ro) * down
    rot = np.eye(3)
    rot[:2, :2] = R2                                   # ENU directions -> site frame
    M = np.stack([rot @ right, rot @ down, rot @ fwd])
    f = F35 / np.hypot(36, 24) * np.hypot(w, h)
    return dict(C=C, M=M, f=f, cx=w / 2, cy=h / 2, w=w, h=h)


def project(cam, P):
    q = (np.asarray(P) - cam["C"]) @ cam["M"].T
    z = q[:, 2]
    return np.stack([cam["f"] * q[:, 0] / z + cam["cx"], cam["f"] * q[:, 1] / z + cam["cy"]], 1), z


# ---------------------------------------------------------------- rendering the mesh from the camera
@wp.kernel
def render_kernel(mesh: wp.uint64, origin: wp.vec3, M: wp.mat33, f: float, cx: float, cy: float, w: int,
                  out_face: wp.array(dtype=int), out_u: wp.array(dtype=float), out_v: wp.array(dtype=float),
                  out_t: wp.array(dtype=float)):
    i = wp.tid()
    px = float(i % w) + 0.5
    py = float(i // w) + 0.5
    d_cam = wp.normalize(wp.vec3((px - cx) / f, (py - cy) / f, 1.0))
    d = wp.transpose(M) * d_cam
    q = wp.mesh_query_ray(mesh, origin, d, 2000.0)
    out_face[i] = -1
    if q.result:
        out_face[i] = q.face
        out_u[i] = q.u
        out_v[i] = q.v
        out_t[i] = q.t


def render(mesh, shift, keep, cam):
    w, h = int(cam["w"]), int(cam["h"])
    n = w * h
    face, u, v, t = (wp.zeros(n, dtype=int), wp.zeros(n, dtype=float), wp.zeros(n, dtype=float), wp.zeros(n, dtype=float))
    wp.launch(render_kernel, dim=n, inputs=[mesh.id, wp.vec3(*(cam["C"] - shift)), wp.mat33(*cam["M"].ravel()),
                                            float(cam["f"]), float(cam["cx"]), float(cam["cy"]), w, face, u, v, t])
    face, u, v, t = face.numpy(), u.numpy(), v.numpy(), t.numpy()
    img = np.zeros((n, 3), np.uint8)
    hit = face >= 0
    tri = keep["tris"][face[hit]]
    uv = (u[hit, None] * keep["uv"][tri[:, 0]] + v[hit, None] * keep["uv"][tri[:, 1]]
          + (1 - u[hit, None] - v[hit, None]) * keep["uv"][tri[:, 2]])
    prim = np.searchsorted(keep["face_off"], face[hit], side="right") - 1
    col = np.zeros((hit.sum(), 3), np.uint8)
    for p in np.unique(prim):
        m = prim == p
        tx = keep["tex"][p]
        th, tw = tx.shape[:2]
        col[m] = tx[np.clip((uv[m, 1] * th).astype(int), 0, th - 1), np.clip((uv[m, 0] * tw).astype(int), 0, tw - 1)]
    img[hit] = col
    depth = np.where(hit, t, np.inf)
    return img.reshape(h, w, 3), depth.reshape(h, w)


def edges(a):
    g = a.astype(np.float32).mean(-1) if a.ndim == 3 else a.astype(np.float32)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def shift_between(a, b):
    """(dy, dx) that moves image b onto image a (phase correlation of edge maps)."""
    ea, eb = edges(a), edges(b)
    win = np.outer(np.hanning(ea.shape[0]), np.hanning(ea.shape[1]))
    F = np.fft.fft2(ea * win) * np.conj(np.fft.fft2(eb * win))
    c = np.fft.ifft2(F / (np.abs(F) + 1e-6)).real
    k = c.argmax()
    dy, dx = np.unravel_index(k, c.shape)
    dy = dy - c.shape[0] if dy > c.shape[0] // 2 else dy
    dx = dx - c.shape[1] if dx > c.shape[1] // 2 else dx
    return dy, dx, float(c.flat[k])


def refine(mesh, shift, keep, meta, geo, photo_small):
    """Correct yaw/pitch so that the render lines up with the photo."""
    h, w = photo_small.shape[:2]
    dyaw = dpitch = 0.0
    peak = 0.0
    for _ in range(4):
        cam = camera(meta, geo, w, h, dyaw, dpitch)
        rend, _ = render(mesh, shift, keep, cam)
        dy, dx, peak = shift_between(photo_small, rend)
        if abs(dx) < 1 and abs(dy) < 1:
            break
        # Content of the render must move by (dx, dy): turning the camera by +a moves content by -f*a.
        dyaw -= np.degrees(np.arctan(dx / cam["f"]))
        dpitch += np.degrees(np.arctan(dy / cam["f"]))
    return camera(meta, geo, w, h, dyaw, dpitch), dict(dyaw=dyaw, dpitch=dpitch, peak=peak)


# ---------------------------------------------------------------- trusses
def truss_lines(oid, T):
    """Per truss: its chords in site coordinates, and the same chords shifted half a bay to each side
    (mid-bay, where there is no truss) as the local background."""
    o = OBJS[oid]
    th, tx, ty, z0 = T
    c, s = np.cos(th), np.sin(th)
    ax = axes_u(o)
    out = []

    def chords(u):
        d = np.arange(0.5, 27.01, 0.25)
        v = v_of(o, d)
        return np.concatenate([np.stack([c * u - s * v + tx, s * u + c * v + ty, h + z0], 1)
                               for h in (np.full_like(d, 9.85), roof_y(d) - 0.2)])

    for i, u in enumerate(ax):
        twins = [chords(u + du) for du in (-3.0, 3.0) if ax[0] + 1 < u + du < ax[-1] - 1]
        out.append((i, chords(u), twins))
    return out


def red_steel(img):
    a = img.astype(np.float32) / 255
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    return ((hue <= 20) | (hue >= 335)) & (sat >= 0.3) & (mx >= 0.2)


def point_hits(red, depth, cam, P, max_dist=MAX_DIST):
    """Per 3D point: visible in this photo (and near enough)? red steel at its projection (3x3)?
    `red` is the full-resolution mask; `depth` and `cam` are at the working (1/DOWN) resolution."""
    uv, z = project(cam, P)
    h, w = depth.shape
    dist = np.linalg.norm(P - cam["C"], axis=1)
    vis = (z > 1) & (uv[:, 0] > 2) & (uv[:, 1] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] < h - 3) & (dist < max_dist)
    ri = np.clip(uv[:, 1].astype(int), 0, h - 1)
    ci = np.clip(uv[:, 0].astype(int), 0, w - 1)
    vis &= depth[ri, ci] > dist - 1.0
    # Red steel anywhere within ±TOL_M (projected to pixels at the point's distance) of the projection:
    # the chord height is known to a few tenths of a metre, which is 15-20 px at 50 m on the full frame.
    H, W = red.shape
    ii = np.pad(np.cumsum(np.cumsum(red.astype(np.int32), 0), 1), ((1, 0), (1, 0)))
    rf = np.clip((uv[:, 1] * DOWN).astype(int), 0, H - 1)
    cf = np.clip((uv[:, 0] * DOWN).astype(int), 0, W - 1)
    rad = np.clip((cam["f"] * DOWN * TOL_M / np.maximum(dist, 1)).astype(int), 2, 40)
    r0, r1 = np.clip(rf - rad, 0, H), np.clip(rf + rad + 1, 0, H)
    c0, c1 = np.clip(cf - rad, 0, W), np.clip(cf + rad + 1, 0, W)
    hit = (ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]) > 0
    return vis, hit & vis


CONSISTENT = 0.7    # a point is "steel" when red in at least this share of the views that see it
MIN_VIEWS = 5


def consistency(acc):
    seen, red = acc
    ok = seen >= MIN_VIEWS
    if ok.sum() < 20:
        return None
    return float(np.mean(red[ok] / seen[ok] >= CONSISTENT)), int(ok.sum()), float(np.median(seen[ok]))


def main():
    date = sys.argv[1]
    folders = [Path(p) for p in sys.argv[2:]]
    geo = json.loads((ROOT / "work" / "georef.json").read_text())
    T = json.loads((OUT / f"elements_{date}.json").read_text(encoding="utf-8"))["transforms"]
    wp.init()
    mesh, shift, keep = load_mesh(date)
    lines = {oid: truss_lines(oid, T[oid]) for oid in OBJS}
    centres = {oid: np.mean([P.mean(0) for _, P, _t in lines[oid]], 0) for oid in OBJS}
    crops = OUT / f"crops_{date}"
    crops.mkdir(parents=True, exist_ok=True)
    scores = {}       # (oid, axis) -> list of per-photo ratios
    log = []
    photos = [p for f in folders for p in sorted(f.glob("*.jpeg"))]
    import os
    if os.environ.get("PC_EVERY"):                      # quick runs: every N-th photo
        photos = photos[::int(os.environ["PC_EVERY"])]
    debug_left = int(os.environ.get("PC_DEBUG", "0"))
    for k, p in enumerate(photos):
        meta = xmp(p)
        if meta["pitch"] > -20 or meta["pitch"] < -80:     # oblique only: trusses are seen from the side
            continue
        w0, h0 = 4032 // DOWN, 3024 // DOWN
        cam0 = camera(meta, geo, w0, h0)
        seen = [oid for oid, c in centres.items()
                if (lambda uv, z: z[0] > 5 and 0 < uv[0, 0] < w0 and 0 < uv[0, 1] < h0)(*project(cam0, c[None]))]
        if not seen:
            continue
        im = Image.open(p)
        im.draft("RGB", (w0, h0))
        photo = np.asarray(im.convert("RGB").resize((w0, h0)))
        cam, info = refine(mesh, shift, keep, meta, geo, photo)
        # A good pose needs only a small correction and a clear photo/render match; skip the rest.
        if abs(info["dyaw"]) > 3 or abs(info["dpitch"]) > 3 or info["peak"] < MIN_PEAK:
            print(f"{k + 1}/{len(photos)} {p.name}: skipped (Δyaw {info['dyaw']:+.1f}°, Δpitch {info['dpitch']:+.1f}°, peak {info['peak']:.3f})", flush=True)
            continue
        rend, depth = render(mesh, shift, keep, cam)
        log.append(dict(photo=p.name, **info, seen=seen))
        if debug_left > 0:                               # photo | render with the designed trusses drawn on both
            debug_left -= 1
            sheet = Image.new("RGB", (w0 * 2, h0))
            for k2, a in enumerate((photo, rend)):
                pim = Image.fromarray(a)
                d = ImageDraw.Draw(pim)
                for oid in seen:
                    for axis, P, _tw in lines[oid]:
                        uv, z = project(cam, P)
                        okp = z > 1
                        if okp.sum() > 1:
                            d.line([tuple(q) for q in uv[okp]], fill=(0, 255, 255), width=1)
                sheet.paste(pim, (k2 * w0, 0))
            sheet.save(crops / f"debug_{p.stem}.jpg", quality=85)
        red = red_steel(np.asarray(Image.open(p).convert("RGB")))      # full resolution for thin members
        for oid in seen:
            for axis, P, twins in lines[oid]:
                for tag, Q in [("on", P)] + [(f"off{j}", Qj) for j, Qj in enumerate(twins)]:
                    key = f"{oid}|{axis}|{tag}"
                    acc = scores.setdefault(key, [np.zeros(len(Q)), np.zeros(len(Q))])
                    vis, hit = point_hits(red, depth, cam, Q)
                    acc[0] += vis
                    acc[1] += hit
        print(f"{k + 1}/{len(photos)} {p.name}: Δyaw {info['dyaw']:+.2f}° Δpitch {info['dpitch']:+.2f}° peak {info['peak']:.3f} sees {seen}", flush=True)
    out = {}
    for oid in OBJS:
        for axis in range(len(axes_u(OBJS[oid]))):
            on = consistency(scores.get(f"{oid}|{axis}|on", (np.zeros(1), np.zeros(1))))
            offs = [consistency(scores[k]) for k in (f"{oid}|{axis}|off0", f"{oid}|{axis}|off1") if k in scores]
            offs = [o for o in offs if o]
            if on:
                out[f"{oid}|{axis}"] = dict(on=on[0], points=on[1], views=on[2],
                                            off=float(np.mean([o[0] for o in offs])) if offs else None)
    (OUT / f"photos_{date}.json").write_text(json.dumps(dict(date=date, log=log, trusses=out), indent=1))
    print(OUT / f"photos_{date}.json", len(out), "trusses scored")


if __name__ == "__main__":
    main()
