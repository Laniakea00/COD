"""Scan vs 4D model, element by element, on the GPU with NVIDIA Warp.

The 4D model of the platform (cod.qtwin.io, demo/analytics/cod/data.json) describes every
building parametrically; this file rebuilds the structural elements of the power-centre
buildings (EC01-xx) from those parameters, registers the 4D frame to the drone survey
mesh, and measures for every element how much of it is actually present in the scan.

Pilot scope: EC01-01..04. Run with a Python that has warp-lang + numpy
(e.g. GRES/gres_omniverse/.venv):
    python fourd.py 2026-11-07 2026-11-11
Writes work/fourd/elements_<date>.json and prints the comparison with the manual
drone notes of the platform (fx, survey 11.11).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "work" / "site"
OUT = ROOT / "work" / "fourd"

from fourd_model import (CROSS, FX_1111, GRID_EC01, OBJS, STEP, axes_u, build_elements, line,
                         manual_expected, roof_y, state, v_of)

# ---------------------------------------------------------------- survey mesh + Warp queries
def load_mesh(date):
    meta = json.loads((SITE / date / "meta.json").read_text())
    P, I, UV, off, face_off, tex = [], [], [], 0, [0], []
    for m in meta:
        pos = np.fromfile(SITE / date / f"{m['name']}.pos", np.float32).reshape(-1, 3)
        idx = np.fromfile(SITE / date / f"{m['name']}.idx", np.uint32).reshape(-1, 3)
        UV.append(np.fromfile(SITE / date / f"{m['name']}.uv", np.float32).reshape(-1, 2))
        tex.append(np.asarray(Image.open(SITE / date / m["tex"]).convert("RGB")))
        P.append(pos)
        I.append(idx + off)
        off += len(pos)
        face_off.append(face_off[-1] + len(idx))
    P = np.concatenate(P).astype(np.float64)
    shift = P.mean(0)                                           # keep float32 precise
    pts = wp.array((P - shift).astype(np.float32), dtype=wp.vec3)
    tris = np.concatenate(I).astype(np.int32)
    idx = wp.array(tris.ravel(), dtype=wp.int32)
    keep = dict(arrays=(pts, idx), tris=tris, uv=np.concatenate(UV), face_off=np.array(face_off), tex=tex)
    return wp.Mesh(points=pts, indices=idx), shift, keep


@wp.kernel
def ray_down_kernel(mesh: wp.uint64, orig: wp.array(dtype=wp.vec3), out_t: wp.array(dtype=float),
                    out_face: wp.array(dtype=int), out_u: wp.array(dtype=float), out_v: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, orig[i], wp.vec3(0.0, 0.0, -1.0), 50.0)
    out_t[i] = -1.0
    out_face[i] = -1
    if q.result:
        out_t[i] = q.t
        out_face[i] = q.face
        out_u[i] = q.u
        out_v[i] = q.v


def ray_down(mesh, shift, keep, xyz_top):
    """First surface hit straight down from each point (survey coords): hit height and texture colour."""
    n = len(xyz_top)
    o = wp.array((np.asarray(xyz_top) - shift).astype(np.float32), dtype=wp.vec3)
    t, f, u, v = (wp.zeros(n, dtype=float), wp.zeros(n, dtype=int), wp.zeros(n, dtype=float), wp.zeros(n, dtype=float))
    wp.launch(ray_down_kernel, dim=n, inputs=[mesh.id, o, t, f, u, v])
    t, f, u, v = t.numpy(), f.numpy(), u.numpy(), v.numpy()
    hit = f >= 0
    z = np.where(hit, np.asarray(xyz_top)[:, 2] - t, np.nan)
    col = np.zeros((n, 3), np.uint8)
    if hit.any():
        fh = f[hit]
        tri = keep["tris"][fh]
        uv = (u[hit, None] * keep["uv"][tri[:, 0]] + v[hit, None] * keep["uv"][tri[:, 1]]
              + (1 - u[hit, None] - v[hit, None]) * keep["uv"][tri[:, 2]])
        prim = np.searchsorted(keep["face_off"], fh, side="right") - 1
        c = np.zeros((len(fh), 3), np.uint8)
        for p in np.unique(prim):
            m = prim == p
            tx = keep["tex"][p]
            th, tw = tx.shape[:2]
            c[m] = tx[np.clip((uv[m, 1] * th).astype(int), 0, th - 1), np.clip((uv[m, 0] * tw).astype(int), 0, tw - 1)]
        col[hit] = c
    return z, col


def is_red_steel(col):
    """Red-brown painted steel (the lattice of beams / trusses), as opposed to grey sheet, concrete or snow."""
    a = col.astype(np.float32) / 255
    mx, mn = a.max(-1), a.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    return ((hue <= 20) | (hue >= 335)) & (s >= 0.3) & (mx >= 0.2)


@wp.kernel
def dist_kernel(mesh: wp.uint64, local: wp.array(dtype=wp.vec3), params: wp.array(dtype=wp.vec4),
                n_pts: int, max_d: float, out: wp.array(dtype=float)):
    tid = wp.tid()
    e = tid // n_pts
    p = local[tid - e * n_pts]
    th, tx, ty, tz = params[e][0], params[e][1], params[e][2], params[e][3]
    c, s = wp.cos(th), wp.sin(th)
    q = wp.vec3(c * p[0] - s * p[1] + tx, s * p[0] + c * p[1] + ty, p[2] + tz)
    r = wp.mesh_query_point_no_sign(mesh, q, max_d)
    d = max_d
    if r.result:
        d = wp.length(wp.mesh_eval_position(mesh, r.face, r.u, r.v) - q)
    out[tid] = d


def distances(mesh, shift, pts, params, max_d=3.0):
    """Distance from every point (plan frame) to the scan, for every parameter set (θ, tx, ty, z0)."""
    params = np.atleast_2d(np.asarray(params, np.float64)).copy()
    params[:, 1:4] -= shift                                      # transform straight into the shifted mesh frame
    loc = wp.array(np.asarray(pts, np.float32), dtype=wp.vec3)
    prm = wp.array(params.astype(np.float32), dtype=wp.vec4)
    out = wp.zeros(len(params) * len(pts), dtype=float)
    wp.launch(dist_kernel, dim=out.shape[0], inputs=[mesh.id, loc, prm, len(pts), max_d, out])
    return out.numpy().reshape(len(params), len(pts))


# ---------------------------------------------------------------- registration
def initial_guess():
    """Rough plan transform from the hand-drawn zones (≈10–20 m), refined by register()."""
    z = {q["id"]: np.array(q["polygon"]) for q in json.loads((ROOT / "zones.json").read_text(encoding="utf-8"))["zones"]}
    src = np.array([[-15, 101], [195, 101], [195, 73.5], [-15, 73.5], [-15, -32.5], [195, -32.5], [195, -60], [-15, -60]], float)
    dst = np.concatenate([z["north"], z["south"]])
    ms, md = src.mean(0), dst.mean(0)
    U, S, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    R = U @ Vt
    th = np.arctan2(R[1, 0], R[0, 0])
    t = md - R @ ms
    return th, t[0], t[1]


ROWS = {"north": ["1-EC01-01", "1-EC01-02"], "south": ["1-EC01-03", "1-EC01-04"]}


def refine(mesh, shift, els, date, oid, T):
    """Fine-tune one building inside its row fit (the platform's gap between buildings is approximate):
    a narrow window, so the row fit still rules out a whole-bay shift."""
    cols = np.concatenate([e["pts"] for e in els if e["kind"] == "col" and e["obj"] == oid])
    floor = np.concatenate([e["pts"] for e in els if e["kind"] == "floor" and e["obj"] == oid])
    # A regular column grid also fits when shifted by one bay (then only the end axes miss):
    # try whole-bay shifts along the building explicitly and keep the best.
    th, tx, ty, z0 = T
    along = np.array([np.cos(th), np.sin(th)])
    cand = np.array([(th, tx + k * along[0], ty + k * along[1], z0) for k in (-12, -6.7, -6, -5.3, 0, 5.3, 6, 6.7, 12)])
    best = cand[np.argmin(np.minimum(distances(mesh, shift, cols, cand, 2.0), 2.0).mean(1))]
    for step, ang in ((0.4, 0.3), (0.15, 0.12), (0.05, 0.04)):
        th, tx, ty, z0 = best
        g = np.array([(th + np.radians(a), tx + dx, ty + dy, z0) for a in np.linspace(-ang, ang, 5)
                      for dx in np.arange(-4, 4.1) * step for dy in np.arange(-4, 4.1) * step])
        best = g[np.argmin(np.minimum(distances(mesh, shift, cols, g, 2.0), 2.0).mean(1))]
        th, tx, ty, z0 = best
        g = np.array([(th, tx, ty, z) for z in z0 + np.linspace(-6 * step, 6 * step, 25)])
        best = g[np.argmin(np.minimum(distances(mesh, shift, floor, g, 1.0), 1.0).mean(1))]
    d = distances(mesh, shift, cols, best[None], 3.0)[0]
    print(f"[{date}]   {oid}: shift vs row ({best[1] - T[1]:+.2f}, {best[2] - T[2]:+.2f}) m,"
          f" Δθ {np.degrees(best[0] - T[0]):+.2f}°, columns within 0.3 m: {np.mean(d < 0.3):.0%}")
    return best


def register(mesh, shift, els, date, row):
    """Fit (θ, tx, ty, z0) of one row of buildings: plan from the columns, height from the floor slab.
    The platform's site plan is schematic (row spacing is ~15 m off), but within a row the grid follows
    the drawings, so every row gets its own rigid transform. A whole row is fitted at once: the
    irregular grid and the empty ground past the row ends rule out a shift by one bay.
    Columns and floor are used (the manual fact has them built); trusses, purlins and roof stay out
    of the fit and are the independent check."""
    oids = ROWS[row]
    cols = [e for e in els if e["kind"] == "col" and e["obj"] in oids]
    floor = np.concatenate([e["pts"] for e in els if e["kind"] == "floor" and e["obj"] in oids])
    full = np.concatenate([e["pts"] for e in cols])
    top = np.concatenate([e["pts"][len(e["pts"]) // 2::max(len(e["pts"]) // 6, 1)] for e in cols])
    th0, tx0, ty0 = initial_guess()

    def score(P, grid):
        d = distances(mesh, shift, P, grid, 2.0)
        return np.minimum(d, 2.0).mean(1)

    # Coarse: a few high points per column, wide window in plan and height.
    g = np.array([(th0 + np.radians(a), tx0 + dx, ty0 + dy, z0) for a in (-1, 0, 1)
                  for dx in np.arange(-20, 20.1, 1) for dy in np.arange(-20, 20.1, 1)
                  for z0 in np.arange(130, 142.1, 1.0)])
    best = g[np.argmin(score(top, g))]
    # Refine: all column samples, shrinking steps, rotation included.
    for step, ang in ((0.5, 0.6), (0.2, 0.25), (0.08, 0.1), (0.03, 0.04)):
        th, tx, ty, z0 = best
        g = np.array([(th + np.radians(a), tx + dx, ty + dy, z0)
                      for a in np.linspace(-ang, ang, 5) for dx in np.arange(-3, 3.1) * step
                      for dy in np.arange(-3, 3.1) * step])
        best = g[np.argmin(score(full, g))]
        # Height: the floor slab top is ±0.000 (columns slide along their own axis and cannot fix it).
        th, tx, ty, z0 = best
        span = 4.0 if step == 0.5 else 6 * step
        g = np.array([(th, tx, ty, z) for z in z0 + np.linspace(-span, span, 41)])
        d = distances(mesh, shift, floor, g, 1.0)
        best = g[np.argmin(np.minimum(d, 1.0).mean(1))]
    d = distances(mesh, shift, full, best[None], 3.0)[0]
    df = distances(mesh, shift, floor, best[None], 3.0)[0]
    print(f"[{date}] {row}: θ={np.degrees(best[0]):.3f}°  t=({best[1]:.2f}, {best[2]:.2f})  z0={best[3]:.2f}"
          f"  columns within 0.3 m: {np.mean(d < 0.3):.0%} (median {np.median(d):.2f} m),"
          f" floor median {np.median(df):.2f} m")
    return best


# ---------------------------------------------------------------- per-element evidence
TOL = {"col": 0.35, "truss": 0.4, "purl": 0.35, "roof": 0.25, "floor": 0.3}


DECK_BAND = 0.3   # m around the deck plane


def assess_deck(mesh, shift, keep, e, T):
    """Profiled deck: the first surface seen from below the trusses must lie on the deck plane AND not be
    red steel. Photogrammetry already stretches a surface over the beam lattice at this height, so the
    height alone cannot tell sheet from lattice; the texture can (grey sheet / snow vs red-brown steel)."""
    th, tx, ty, z0 = T
    c, s = np.cos(th), np.sin(th)
    u, v, h = e["pts"].T
    top = np.stack([c * u - s * v + tx, s * u + c * v + ty, np.full_like(u, 9.0 + z0)], 1)
    z, col = ray_down(mesh, shift, keep, top)
    on_plane = np.abs(z - z0 - h) < DECK_BAND
    sheet = on_plane & ~is_red_steel(col)
    return float(np.mean(sheet)), float(np.mean(on_plane))


def assess(mesh, shift, keep, els, Ts):
    out = []
    for e in els:
        if e["kind"] == "deck":
            frac, plane = assess_deck(mesh, shift, keep, e, Ts[e["obj"]])
            out.append(dict(obj=e["obj"], kind="deck", idx=e["idx"], stage=e["stage"], present=round(frac, 3),
                            median=None, plane=round(plane, 3)))
            continue
        de = distances(mesh, shift, e["pts"], Ts[e["obj"]][None], 3.0)[0]
        frac = float(np.mean(de < TOL[e["kind"]]))
        out.append(dict(obj=e["obj"], kind=e["kind"], idx=e["idx"], stage=e["stage"], present=round(frac, 3),
                        median=round(float(np.median(de)), 3)))
    return out


def main():
    dates = sys.argv[1:] or ["2026-11-07", "2026-11-11"]
    wp.init()
    els = build_elements()
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for date in dates:
        t0 = time.time()
        mesh, shift, keep = load_mesh(date)
        Ts = {}
        for row, oids in ROWS.items():
            T = register(mesh, shift, els, date, row)
            Ts.update({oid: refine(mesh, shift, els, date, oid, T) for oid in oids})
        res = assess(mesh, shift, keep, els, Ts)
        results[date] = res
        (OUT / f"elements_{date}.json").write_text(json.dumps(dict(date=date, transforms={k: v.tolist() for k, v in Ts.items()},
                                                                   elements=res),
                                                              ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"[{date}] {len(res)} elements in {time.time() - t0:.1f}s")

    last = dates[-1]
    if last == "2026-11-11":
        print("\nСверка со ручным фактом платформы на 11.11 (порог «есть» ≥ 60 % точек на скане):")
        agree = {}
        for r in results[last]:
            exp = manual_expected(r["obj"], r["kind"], r["idx"])
            if exp not in (0, 1) and r["kind"] != "floor":
                continue
            ok = (r["present"] >= 0.6) == (exp >= 0.5) if r["present"] >= 0.6 or r["present"] < 0.25 else None
            agree.setdefault(r["kind"], []).append(ok)
        for kind, v in agree.items():
            sure = [x for x in v if x is not None]
            print(f"  {kind:<6} элементов {len(v):>3}: совпало {sum(sure)}/{len(sure)} уверенных, неуверенных {len(v) - len(sure)}")
    if len(dates) == 2:
        a, b = ({(r['obj'], r['kind'], str(r['idx'])): r for r in results[d]} for d in dates)
        print(f"\nИзменения {dates[0]} → {dates[1]} (элемент сменил состояние):")
        for key, rb in b.items():
            ra = a[key]
            if state(ra["present"]) != state(rb["present"]):
                print(f"  {key[0]} {key[1]:<6} {key[2]:<5} {state(ra['present']):>8} → {state(rb['present']):<8}"
                      f" ({ra['present']:.0%} → {rb['present']:.0%})")


if __name__ == "__main__":
    main()
