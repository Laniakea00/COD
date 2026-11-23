"""Every element of the 4D model against one drone survey: is it there, absent, or not visible?

Geometry only, no image models. For each element (model4d.py) we place sample points on its surface in the
survey frame and ask the survey mesh two questions on the GPU (NVIDIA Warp):

  * support — is there scanned surface within TOL of the point? (the element's own surface was reconstructed)
  * view from above — where does a vertical ray from high above first hit the scan, compared with the
    element's top? at the top = seen; clearly below = the place is empty ("seen through");
    clearly above = something covers it (roof, backfill) -> it cannot be judged from this survey.

The answer per element is one of: built, absent, hidden (covered), unsure (evidence too weak or mixed),
n/a (not checkable from a drone survey: interior, equipment, layers thinner than the scan noise).
"Absent" is only claimed with positive evidence of empty space, never from a missing reconstruction alone.

Registration model -> survey: plan rotation + shift shared by the whole site (4D v34 positions), height
z = h + (ABS0[obj] - REF_ABS) + Z0; then every building may move by a small, reported correction.

Usage: python scan4d.py <date> [<date> ...]       e.g.  python scan4d.py 2026-11-11
Writes work/scan4d/<date>.json
"""
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image

from model4d import ABS0, elements, sample

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "work" / "site"
OUT = ROOT / "work" / "scan4d"
REF_ABS = 169.60                      # ±0.000 of 1-EC01-01: the height datum of Z0
# Starting transform (from the per-row fits of 07.11–16.11 converted to the v34 model): θ, tx, ty, Z0.
INIT = (np.radians(5.43), -281.92, 77.45, 138.45)

# Shapes of elements and how each can be judged.
#   solid: all sides >= 0.3 m (columns, footings, pedestals) - support and view from above
#   flat:  slabs / floors / decks - height of the first surface seen from above
#   panel: wall panels and sheets standing upright - support only
#   linear: beams, purlins, braces, trusses - support only, never "absent" (thin steel is often not reconstructed)
TOL = {"solid": 0.30, "panel": 0.30, "linear": 0.35, "flat": 0.10, "wall": 0.30}
STEP = {"solid": 0.25, "panel": 0.35, "linear": 0.25, "flat": 0.6, "wall": 0.35}
WALL_BUILT, WALL_EMPTY = 0.6, 0.15   # share of a panel's points with scanned surface on its plane
WALL_BAND = 1.5                      # m, height of the bands a panel is checked in
PARTIAL_AREA = 200.0                 # m², elevated slabs/decks this large may be partly laid
PARTIAL_MIN = 0.2                    # share of their area covered (seen from above) to count as started


def wall_neighbours(els, res):
    """A clad panel needs a clad neighbour (index ± 1 in the same row of panels): cladding is continuous, a lone
    covered panel is scan noise (5-10 % of panels on frames with no cladding at all)."""
    rows = {}
    for e in els:
        if e.get("shape") == "wall":
            rows.setdefault((e["obj"], e["key"], e["part"]), {})[e["n"]] = e["id"]
    for ids in rows.values():
        for n, i in ids.items():
            r = res.get(i)
            if r and r["state"] == "built":
                nb = [res.get(ids.get(n + k), {}).get("state") for k in (-1, 1)]
                if "built" not in nb:
                    r["state"] = "unsure"
                    r["why"] = "одна обшитая панель без соседних — похоже на шум съёмки"
MAX_PTS = 600
SEEN_BELOW = 0.35     # m, a first hit this far below the top means the place is empty
COVER_ABOVE = 0.40    # m, a first hit this far above the top means the element is covered


# Wall panels are 0.12 m thick, below the thin-layer limit, but they are 1 m wide and 6 m tall: the scan sees
# their face from the oblique photos. Judged by surface on their plane (shape "wall"); added 2026-11-20 after the
# survey of 16.11 showed cladding on 1-EC01 that the page did not know about.
WALL_KEYS = {"wall", "wall1", "wall2", "wallE", "wallH", "wallL", "wallend", "wallpar"}
SOLID_FIT_KEYS = {"stair"}
# Floor slabs and decks may be laid in part; roof insulation/membranes lie on the same plane as the slab under
# them and would read as partly done when only the slab is (1-AD01 roof insulation, 16.11), so they are not here.
DECK_KEYS = {"slab", "slabs", "slab0", "slab1", "slab2", "deck"}
LONG_WALL_KEYS = {"wall", "brick"}       # masonry walls modelled as one element per side and floor


def shape_of(e):
    if e["check"] == "thin" and e["key"] in WALL_KEYS and e["hi"][2] - e["lo"][2] > 1.0:
        return "wall"
    if e["key"] in SOLID_FIT_KEYS:
        # Stair towers at the west end of every energy centre: a 2.4 x 5 x 6.5 m masonry block, in the model's
        # fit-out layer (not checked before) but built early - seen on the 16.11 photos at 1-EC01-01/02.
        return "solid"
    if e["check"] not in ("structure", "envelope"):
        return None
    ext = np.sort(e["hi"] - e["lo"])
    dz = e["hi"][2] - e["lo"][2]
    if dz < 0.15 and ext[1] > 1.0:
        return None                                       # blinding, membranes, finishes: below scan noise
    if dz <= 0.35 and ext[1] > 1.0:
        return "flat"
    if ext[0] < 0.3 and ext[1] < 0.3:
        return "linear"
    long_horizontal = ext[2] > 4 * ext[1] and dz < ext[2] * 0.5     # beams: the long side lies flat
    if long_horizontal and ext[1] < 0.6:
        return "linear"
    if ext[0] < 0.3:
        return "panel" if dz > 1.0 and ext[1] >= 0.8 and ext[1] < 3 else "linear"
    return "solid"


# ---------------------------------------------------------------- survey mesh
def load_mesh(date):
    meta = json.loads((SITE / date / "meta.json").read_text())
    P, I, UV, face_off, tex, off = [], [], [], [0], [], 0
    for m in meta:
        pos = np.fromfile(SITE / date / f"{m['name']}.pos", np.float32).reshape(-1, 3).astype(np.float64)
        idx = np.fromfile(SITE / date / f"{m['name']}.idx", np.uint32).reshape(-1, 3)
        UV.append(np.fromfile(SITE / date / f"{m['name']}.uv", np.float32).reshape(-1, 2))
        tex.append(SITE / date / m["tex"])
        P.append(pos)
        I.append(idx + off)
        off += len(pos)
        face_off.append(face_off[-1] + len(idx))
    P = np.concatenate(P)
    shift = P.mean(0)
    pts = wp.array((P - shift).astype(np.float32), dtype=wp.vec3)
    tris = np.concatenate(I).astype(np.int32)
    idx = wp.array(tris.ravel(), dtype=wp.int32)
    mesh = wp.Mesh(points=pts, indices=idx)
    keep = dict(arrays=(pts, idx), tris=tris, uv=np.concatenate(UV), face_off=np.array(face_off), tex=tex,
                lo=P.min(0), hi=P.max(0))
    return mesh, shift, keep


@wp.kernel
def nearest_kernel(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), max_d: float, out: wp.array(dtype=float)):
    i = wp.tid()
    r = wp.mesh_query_point_no_sign(mesh, q[i], max_d)
    d = max_d
    if r.result:
        d = wp.length(wp.mesh_eval_position(mesh, r.face, r.u, r.v) - q[i])
    out[i] = d


@wp.kernel
def down_kernel(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), out_t: wp.array(dtype=float),
                out_f: wp.array(dtype=int), out_u: wp.array(dtype=float), out_v: wp.array(dtype=float)):
    i = wp.tid()
    r = wp.mesh_query_ray(mesh, q[i], wp.vec3(0.0, 0.0, -1.0), 200.0)
    out_t[i] = -1.0
    out_f[i] = -1
    if r.result:
        out_t[i] = r.t
        out_f[i] = r.face
        out_u[i] = r.u
        out_v[i] = r.v


class Scan:
    def __init__(self, date):
        self.date = date
        self.mesh, self.shift, self.keep = load_mesh(date)
        self._tex = {}

    def nearest(self, xyz, max_d=2.0):
        q = wp.array((np.asarray(xyz) - self.shift).astype(np.float32), dtype=wp.vec3)
        out = wp.zeros(len(xyz), dtype=float)
        wp.launch(nearest_kernel, dim=len(xyz), inputs=[self.mesh.id, q, max_d, out])
        return out.numpy()

    def first_hit_z(self, xy, top=60.0, colours=False):
        """Height of the first scanned surface straight below (x, y) from high above (NaN = no surface)."""
        n = len(xy)
        q = np.column_stack([xy, np.full(n, self.keep["hi"][2] + top)])
        qa = wp.array((q - self.shift).astype(np.float32), dtype=wp.vec3)
        t, f, u, v = (wp.zeros(n, dtype=float), wp.zeros(n, dtype=int), wp.zeros(n, dtype=float), wp.zeros(n, dtype=float))
        wp.launch(down_kernel, dim=n, inputs=[self.mesh.id, qa, t, f, u, v])
        t, f = t.numpy(), f.numpy()
        z = np.where(f >= 0, q[:, 2] - t, np.nan)
        if not colours:
            return z
        return z, self.colour(f, u.numpy(), v.numpy())

    def colour(self, f, u, v):
        col = np.zeros((len(f), 3), np.uint8)
        hit = f >= 0
        if not hit.any():
            return col
        k = self.keep
        fh = f[hit]
        tri = k["tris"][fh]
        uv = u[hit, None] * k["uv"][tri[:, 0]] + v[hit, None] * k["uv"][tri[:, 1]] + (1 - u[hit, None] - v[hit, None]) * k["uv"][tri[:, 2]]
        prim = np.searchsorted(k["face_off"], fh, side="right") - 1
        c = np.zeros((len(fh), 3), np.uint8)
        for p in np.unique(prim):
            if p not in self._tex:
                self._tex[p] = np.asarray(Image.open(k["tex"][p]).convert("RGB"))
            tx = self._tex[p]
            m = prim == p
            th, tw = tx.shape[:2]
            c[m] = tx[np.clip((uv[m, 1] * th).astype(int), 0, th - 1), np.clip((uv[m, 0] * tw).astype(int), 0, tw - 1)]
        col[hit] = c
        return col


# ---------------------------------------------------------------- model elements as sample sets
DISTINCT = 0.6   # m: a point of an element closer than this to another element cannot tell the two apart


def prepare_elements():
    from scipy.spatial import cKDTree
    els, _ = elements()
    out = []
    for e in els:
        s = shape_of(e)
        if s is None:
            out.append(dict(e, shape=None))
            continue
        pts = sample(e["tris"], STEP[s])
        if len(pts) > MAX_PTS:
            pts = pts[np.random.default_rng(0).choice(len(pts), MAX_PTS, replace=False)]
        top = e["hi"][2]
        # Points on the upward-facing top of the element: these can be seen from above.
        top_pts = pts[pts[:, 2] > top - 0.05]
        out.append(dict(e, shape=s, pts=pts, top_pts=top_pts if len(top_pts) >= 3 else pts[np.argsort(-pts[:, 2])[:8]]))
    # Distinctive points: away from every other checkable element of the same building. Scanned surface next
    # to a beam may belong to the truss it rests on, so support is measured on the distinctive points only.
    by_obj = {}
    for i, e in enumerate(out):
        # wall panels stand against the columns and girts: they must not take the distinctive points of those
        if e.get("shape") and e["shape"] != "wall":
            by_obj.setdefault(e["obj"], []).append(i)
    # Wall panels: only their points away from everything else of the same building count - columns, girts,
    # floor decks, slabs, cores, equipment, ground works - densely sampled and whether checkable or not. A panel
    # in front of a column read as cladding (every 6th panel = the column spacing), and so did the top band of
    # the panels where the first-floor deck of 1-EC01-01 meets the wall line (survey of 16.11).
    others = {}
    for e in out:
        if e.get("shape") != "wall":
            others.setdefault(e["obj"], []).append(sample(e["tris"], 0.3))
    for obj, pts_list in others.items():
        tree = cKDTree(np.concatenate(pts_list))
        for e in out:
            if e.get("shape") == "wall" and e["obj"] == obj:
                e["free"] = np.array([not n for n in tree.query_ball_point(e["pts"], DISTINCT)])
    for obj, idx in by_obj.items():
        P = np.concatenate([out[i]["pts"] for i in idx])
        owner = np.concatenate([[i] * len(out[i]["pts"]) for i in idx])
        tree = cKDTree(P)
        for i in idx:
            e = out[i]
            nb = tree.query_ball_point(e["pts"], DISTINCT)
            e["distinct"] = np.array([not any(owner[j] != i for j in n) for n in nb])
    return out


def to_survey(pts, obj, T, corr=None):
    th, tx, ty, z0 = T
    c, s = np.cos(th), np.sin(th)
    x = c * pts[:, 0] - s * pts[:, 1] + tx
    y = s * pts[:, 0] + c * pts[:, 1] + ty
    z = pts[:, 2] + (ABS0.get(obj, REF_ABS) - REF_ABS) + z0
    if corr is not None:
        x, y, z = x + corr[0], y + corr[1], z + corr[2]
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------- registration
COLUMN_KEYS = {"colA", "colB", "colH", "colL", "col0", "col1", "col2"}
FLOOR_KEYS = {"floor", "slab0"}


def register(scan, els, T0):
    """Site transform (θ, tx, ty, Z0). Plan from the columns (vertical, so height does not move them),
    then Z0 from the floor slabs (seen from above: their top is ±0.000 of each building).
    Distances are truncated, so elements that are not built yet add a constant and cannot pull the fit."""
    rng = np.random.default_rng(1)
    cols = [e for e in els if e["shape"] and e["key"] in COLUMN_KEYS and e["obj"] in ABS0]
    P = np.concatenate([e["pts"][rng.choice(len(e["pts"]), min(16, len(e["pts"])), replace=False)] for e in cols])
    dzc = np.concatenate([[ABS0[e["obj"]] - REF_ABS] * min(16, len(e["pts"])) for e in cols])
    floors = [e for e in els if e["key"] in FLOOR_KEYS and e["obj"] in ABS0 and e.get("pts") is not None]
    F = np.concatenate([e["top_pts"] for e in floors])
    dzf = np.concatenate([[ABS0[e["obj"]] - REF_ABS] * len(e["top_pts"]) for e in floors])

    def plan(T):
        th, tx, ty = T[:3]
        c, s = np.cos(th), np.sin(th)
        return lambda X: np.column_stack([c * X[:, 0] - s * X[:, 1] + tx, s * X[:, 0] + c * X[:, 1] + ty])

    def score_plan(T, cap):
        q = np.column_stack([plan(T)(P), P[:, 2] + dzc + T[3]])
        return np.minimum(scan.nearest(q, cap), cap).mean()

    best = np.array(T0, float)
    for span_xy, span_z, span_a, n, cap in ((2.0, 2.5, 0.3, 5, 1.5), (0.6, 0.6, 0.1, 5, 0.8),
                                            (0.2, 0.2, 0.03, 5, 0.5), (0.06, 0.06, 0.01, 5, 0.35)):
        for _ in range(2):
            cands = [best.copy()]
            for k, span in ((0, np.radians(span_a)), (1, span_xy), (2, span_xy), (3, span_z)):
                for d in np.linspace(-span, span, n):
                    c = best.copy()
                    c[k] += d
                    cands.append(c)
            best = cands[int(np.argmin([score_plan(c, cap) for c in cands]))]
    # Height datum from the floors: median of (first hit from above - designed top) over floor points that
    # are clearly on a slab (within 0.4 m of the column-based estimate).
    zf = scan.first_hit_z(plan(best)(F))
    r = zf - (F[:, 2] + dzf + best[3])
    r = r[np.isfinite(r) & (np.abs(r) < 0.4)]
    if len(r) > 200:
        best[3] += float(np.median(r))
    return best, float(score_plan(best, 0.35))


ANCHOR_KEYS = COLUMN_KEYS | {"foot", "ped", "stm", "fml", "fm7", "fp1", "fbs", "plate"}
WIDE_U, WIDE_V = 45.0, 6.0      # m, how far a building may sit from its model position (along / across rows)


def refine_object(scan, els_obj, T, prior=None):
    """Position of one building on the scan relative to the model: (dx, dy, dz) in survey axes.

    First a wide search along and across the rows (the model may place a whole building tens of metres off,
    as it did with the computing halls), then a fine one. A shift is only accepted when it clearly improves
    how much of the building lies on the scan AND no other shift (e.g. by one bay of a regular grid) is about
    as good; the shift found on the previous survey is tried first, since buildings do not move.
    Returns (correction, share of anchor points on the scan, note)."""
    anchors = [e for e in els_obj if e["key"] in ANCHOR_KEYS and e["shape"] == "solid"]
    if len(anchors) < 8:
        return np.zeros(3), 0.0, ""
    obj = anchors[0]["obj"]
    rng = np.random.default_rng(2)
    P = np.concatenate([e["pts"] for e in anchors])
    if len(P) > 8000:
        P = P[rng.choice(len(P), 8000, replace=False)]
    base = to_survey(P, obj, T)
    th = T[0]
    au, av = np.array([np.cos(th), np.sin(th), 0]), np.array([-np.sin(th), np.cos(th), 0])

    def score(c):
        return float(np.minimum(scan.nearest(base + c, 1.0), 0.6).mean())

    def support(c):
        return float(np.mean(scan.nearest(base + c, 1.0) < 0.3))

    s0 = support(np.zeros(3))
    cands = []
    for du in np.arange(-WIDE_U, WIDE_U + 0.01, 0.5):
        for dv in np.arange(-WIDE_V, WIDE_V + 0.01, 0.5):
            c = du * au + dv * av
            cands.append((score(c), du, dv))
    cands.sort()
    s_best, du, dv = cands[0]
    # A rival: a clearly different shift (> 2 m away) scoring within 4 % of the best -> ambiguous.
    rival = next(((s, u, v) for s, u, v in cands[1:] if np.hypot(u - du, v - dv) > 2.0), None)
    ambiguous = rival is not None and rival[0] < s_best * 1.04
    note = ""
    if ambiguous:
        # A regular grid matches itself one bay over; prefer the previous survey's position, then the model's own.
        for pu, pv, why in ((*(np.dot(prior[:3], au), np.dot(prior[:3], av)), "взято положение прошлой съёмки")
                            if prior is not None else (None, None, None), (0.0, 0.0, "")):
            if pu is None:
                continue
            near = [c for c in cands if np.hypot(c[1] - pu, c[2] - pv) < 1.5]
            if near and near[0][0] < s_best * 1.04:
                s_best, du, dv = near[0]
                ambiguous = False
                note = f"неоднозначно по сетке, {why}" if why else ""
                break
    best = du * au + dv * av
    for span, n in ((0.5, 11), (0.1, 11)):
        cur = best.copy()
        for a in np.linspace(-span, span, n):
            for b in np.linspace(-span, span, n):
                c = cur + a * au + b * av
                if score(c) < score(best):
                    best = c
    s1 = support(best)
    if ambiguous or s1 < 0.45 or (np.hypot(best[0], best[1]) > 1.0 and s1 - s0 < 0.1):
        if prior is not None and np.any(prior[:2] != 0):
            # Not enough evidence on this survey - but buildings do not move: keep the earlier position.
            best = np.array([prior[0], prior[1], 0.0])
            s1 = support(best)
            note = "положение по прошлой съёмке (на этой мало опорных точек)"
        else:
            if ambiguous:
                note = f"положение неоднозначно (вариант {rival[1]:+.1f}/{rival[2]:+.1f} м почти так же хорош) — сдвиг не применён"
            best = np.zeros(3)
            s1 = s0
    # Height: columns slide along their own axis, so dz comes from the building's floor slab, when it is there.
    fl = [e for e in els_obj if e["key"] in FLOOR_KEYS and e.get("top_pts") is not None]
    if fl:
        F = to_survey(np.concatenate([e["top_pts"] for e in fl]), obj, T) + [best[0], best[1], 0]
        r = scan.first_hit_z(F[:, :2]) - F[:, 2]
        r = r[np.isfinite(r) & (np.abs(r) < 0.4)]
        if len(r) > 0.5 * len(F):
            best[2] = float(np.median(r))
    return best, s1, note


# ---------------------------------------------------------------- evidence per element
def standing_nearby(scan, e, T, corr, r0=0.5, r1=1.5):
    """Is there scanned surface standing above the element's bottom in a ring around it?"""
    c = (e["lo"] + e["hi"]) / 2
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.concatenate([np.column_stack([c[0] + r * np.cos(ang) * (1 + (e["hi"][0] - e["lo"][0]) / 2 / r),
                                            c[1] + r * np.sin(ang) * (1 + (e["hi"][1] - e["lo"][1]) / 2 / r),
                                            np.full(16, e["hi"][2])]) for r in (r0, (r0 + r1) / 2, r1)])
    p = to_survey(ring, e["obj"], T, corr)
    bottom = to_survey(np.array([[c[0], c[1], e["lo"][2]]]), e["obj"], T, corr)[0, 2]
    z = scan.first_hit_z(p[:, :2])
    return bool(np.mean(z > bottom + 0.3) >= 0.2)


def load_zones():
    """Zones of interest (zones.json, survey plan coordinates): only elements inside them are compared."""
    from shapely.geometry import Polygon
    z = json.loads((ROOT / "zones.json").read_text(encoding="utf-8"))
    return [(q["id"], q["name"], Polygon(q["polygon"])) for q in z["zones"]]


ZONES = None


def zone_of(pts):
    """Zone id holding at least 90 % of the points, else None."""
    from shapely import contains_xy
    global ZONES
    if ZONES is None:
        ZONES = load_zones()
    for zid, _, poly in ZONES:
        if np.mean(contains_xy(poly, pts[:, 0], pts[:, 1])) >= 0.9:
            return zid
    return None


def judge(scan, e, T, corr):
    s = e["shape"]
    pts = to_survey(e["pts"], e["obj"], T, corr)
    zone = zone_of(pts)
    if zone is None:
        return dict(state="outside", why="вне зон интереса")
    r = judge_in_zone(scan, e, T, corr, s, pts)
    r["zone"] = zone
    return r


def judge_in_zone(scan, e, T, corr, s, pts):
    d = scan.nearest(pts, 2.0)
    if s == "wall":
        # Surface on the panel's plane = cladding; columns and girts behind an open frame give some support too,
        # so "empty" needs nearly none.
        free = e.get("free")
        if free is None or free.sum() < 12:
            return dict(state="unsure", why="панель вплотную к каркасу, по скану не отделить", dmed=round(float(np.median(d)), 3))
        support = float(np.mean(d[free] < TOL[s]))
        # Cladding goes on in horizontal bands (on 16.11 1-EC01-01 started from the top): a panel counts as clad
        # when any 1.5 m band of it is covered; the neighbour check in wall_neighbours() removes lone hits.
        z = e["pts"][free, 2]
        bands = []
        for a in np.arange(e["lo"][2], e["hi"][2] - 0.5, WALL_BAND):
            m = (z >= a) & (z < a + WALL_BAND)
            if m.sum() >= 4:
                bands.append(float(np.mean(d[free][m] < TOL[s])))
        best = max(bands) if bands else support
        # Only "empty" is trusted. "Clad" was wrong in all 22 cases checked against the hand-made fact of 11.11
        # (and on 16.11 the user's photo shows the frame of 1-EC01-01 open, only the first-floor deck laid):
        # photogrammetry drapes a surface between girts and deck edges that reads as a wall. Empty was right in
        # 2606 of 2606.
        st = "absent" if support <= WALL_EMPTY else "unsure"
        ev = dict(support=round(support, 3), band=round(best, 3), free=int(free.sum()), dmed=round(float(np.median(d[free])), 3))
        if best >= WALL_BUILT:
            ev["why"] = "на плоскости стены есть поверхность, но обшивку по 3D-модели съёмки не отличить от натянутой сетки"
        return dict(state=st, **ev)
    dm = e.get("distinct")
    own = dm is not None and dm.sum() >= max(3, 0.2 * len(dm))
    if s == "linear" and not own:
        # Every point of the member touches another element: the scan cannot tell them apart.
        return dict(state="unsure", why="элемент вплотную к другим, по скану не отделить", dmed=round(float(np.median(d)), 3))
    support = float(np.mean(d[dm] < TOL[s])) if own else float(np.mean(d < TOL[s]))
    # Tall elements must have scanned surface along their upper part too: surface only at the foot of a
    # post can be the structure it stands on.
    h0, h1 = e["lo"][2], e["hi"][2]
    tall = h1 - h0 > 1.5 and s in ("solid", "linear")
    upper = e["pts"][:, 2] > h1 - 0.3 * (h1 - h0)
    support_top = float(np.mean(d[upper] < TOL[s])) if tall and upper.any() else support
    top = to_survey(e["top_pts"], e["obj"], T, corr)
    zt = scan.first_hit_z(top[:, :2])
    rel = zt - top[:, 2]
    nohit = np.isnan(rel)
    seen = float(np.mean(np.abs(rel) <= max(TOL[s], 0.12)))
    below = float(np.mean(rel < -SEEN_BELOW))
    above = float(np.mean(rel > COVER_ABOVE))
    ev = dict(support=round(support, 3), top=round(support_top, 3), seen=round(seen, 3), below=round(below, 3),
              above=round(above, 3), nohit=round(float(nohit.mean()), 3), dmed=round(float(np.median(d)), 3))
    if nohit.mean() > 0.5:
        return dict(state="unsure", why="нет поверхности под элементом (дыра в съёмке)", **ev)
    if e["key"] in SOLID_FIT_KEYS:
        # Masonry stair towers stand a little off the model position: judged by their upper part (16.11: 0.58 and
        # 0.60 at 1-EC01-01/02, which have them on the photos; 0.00-0.07 and empty from above at the others).
        if support_top >= 0.5 and support >= 0.2:
            return dict(state="built", **ev)
        if support_top <= 0.1 and below >= 0.9:
            return dict(state="absent", **ev)
        return dict(state="unsure", **ev)
    if s == "flat":
        ext = e["hi"] - e["lo"]
        big = ext[0] * ext[1] > PARTIAL_AREA and e["lo"][2] > 1.0 and e["key"] in DECK_KEYS
        m = e["distinct"] & (e["pts"][:, 2] > e["hi"][2] - 0.05) if big and e.get("distinct") is not None else None
        if m is not None and m.sum() >= 20:
            # A floor deck over a whole building is one element in the model, laid sheet by sheet on site. Its
            # share = top points away from beams/columns (distinct) with surface within 0.5 m seen from above
            # (profiled sheeting lies a little below the model's slab top). 1-EC01-01: 07.11 ~10 % (noise),
            # 11.11 ~30 % (first sheets, on the photos), 16.11 ~95 %.
            P = pts[m]
            on = np.abs(scan.first_hit_z(P[:, :2]) - P[:, 2]) <= 0.5
            cov = float(on.mean())
            ev["cover"] = round(cov, 3)
            if cov >= 0.9:
                return dict(state="built", **ev)
            if cov >= PARTIAL_MIN:
                sides = []
                for ax in (0, 1):                      # along u, along v: which end is laid
                    c = e["pts"][m, ax]
                    low = c < np.median(c)
                    sides.append("low" if on[low].mean() >= on[~low].mean() else "high")
                return dict(state="partial", fill=round(cov, 3), side_u=sides[0], side_v=sides[1], **ev)
            if cov <= 0.12 and below >= 0.6:
                return dict(state="absent", **ev)
            if above >= 0.7:
                return dict(state="hidden", **ev)      # under the floor above it (1-AD01 slab0 under slab1)
            return dict(state="unsure", **ev)
        if seen >= 0.7:
            st = "built"
        elif below >= 0.7:
            st = "absent"
        elif above >= 0.7:
            st = "hidden"
        else:
            st = "unsure"
    elif s == "linear":
        st = "built" if support >= 0.6 and support_top >= 0.5 else ("hidden" if above >= 0.7 else "unsure")
        if st == "built" and tall and below >= 0.75:
            return dict(state="unsure", why="рядом есть поверхность, но сверху над элементом пусто — улики противоречат", **ev)
    elif s == "panel":
        st = "built" if support >= 0.6 else ("absent" if support <= 0.05 and below >= 0.7 else "unsure")
    else:  # solid
        ext = e["hi"] - e["lo"]
        if e["key"] in LONG_WALL_KEYS and max(ext[0], ext[1]) > 10.0:
            # A whole wall of a side and floor is one element (1-AD01: 17-60 m); masonry goes up bay by bay with
            # openings left, so on 16.11 its walls showed 43-54 % surface. Share kept like a partly laid deck.
            if support >= 0.85:
                return dict(state="built", **ev)
            if support >= 0.2:
                on = d < TOL[s]
                ax = 0 if ext[0] >= ext[1] else 1      # along the wall
                c = e["pts"][:, ax]
                low = c < np.median(c)
                side = "low" if on[low].mean() >= on[~low].mean() else "high"
                return dict(state="partial", fill=round(support, 3),
                            side_u=side if ax == 0 else "low", side_v=side if ax == 1 else "low", **ev)
            if support <= 0.08 and below >= 0.6:
                return dict(state="absent", **ev)
            return dict(state="unsure", **ev)
        slender = min(ext[0], ext[1]) < 0.5 and ext[2] > 3.0      # thin columns: photogrammetry may lose them
        if support >= 0.5 and support_top >= 0.4 and above < 0.7:
            st = "built"
            if tall and below >= 0.75:
                return dict(state="unsure", why="рядом есть поверхность, но сверху над элементом пусто — улики противоречат", **ev)
        elif above >= 0.7 and support < 0.5:
            st = "hidden"
        elif (support <= 0.02 and below >= 0.9) if slender else (support <= 0.1 and below >= 0.8):
            # Empty where the model puts it - but is it empty around too? Something standing within 1.5 m
            # means the element may be built a little off the model position, not missing.
            if standing_nearby(scan, e, T, corr):
                return dict(state="unsure", why="на месте модели пусто, но рядом стоит конструкция — возможно смещён", **ev)
            st = "absent"
        else:
            st = "unsure"
    return dict(state=st, **ev)


def datum_reference(date):
    """The registered survey with the best fit (other than `date`), whose height datum is trusted."""
    runs = [json.loads(p.read_text()) for p in OUT.glob("20*.json") if p.stem != date]
    good = [r for r in runs if r.get("datum_ok", True) and r["fit"] < 0.26]
    return min(good, key=lambda r: r["fit"]) if good else None


def height_offset(scan, ref, n=40000):
    """Vertical offset of `scan` against `ref`: the mode of the height difference of the first surface seen
    from above at random points of the site (most of the ground does not change between two surveys)."""
    lo = np.maximum(scan.keep["lo"], ref.keep["lo"])
    hi = np.minimum(scan.keep["hi"], ref.keep["hi"])
    rng = np.random.default_rng(3)
    xy = np.column_stack([rng.uniform(lo[0], hi[0], n), rng.uniform(lo[1], hi[1], n)])
    d = scan.first_hit_z(xy) - ref.first_hit_z(xy)
    d = d[np.isfinite(d)]
    if len(d) < 1000:
        return 0.0, 0.0
    h, e = np.histogram(d, bins=np.arange(-5, 5.001, 0.05))
    m = e[np.argmax(h)] + 0.025
    near = d[np.abs(d - m) < 0.3]
    return float(np.median(near)), len(near) / len(d)


def run(date, els=None, T0=None):
    t0 = time.time()
    els = els or prepare_elements()
    scan = Scan(date)
    prev = OUT / f"{date}.json"
    # Nearest other survey already registered (either side in time): buildings do not move between surveys.
    others = [p for p in OUT.glob("20*.json") if p.stem != date]
    near = min(others, key=lambda p: abs((dt.date.fromisoformat(p.stem) - dt.date.fromisoformat(date)).days), default=None)
    prior = json.loads(near.read_text()) if near else None
    T0 = T0 if T0 is not None else (prior["T"] if prior else INIT)
    T, fit = register(scan, els, T0)
    ref = datum_reference(date)
    if ref is not None:
        # Height from an already registered survey over unchanged ground: robust even when nothing with a
        # known height (floor slabs, columns) is built yet - the early surveys drifted by metres without it.
        dz, share = height_offset(scan, Scan(ref["date"]))
        if share >= 0.5:
            z_ref = ref["T"][3] + dz
            if abs(z_ref - T[3]) > 0.15:
                print(f"[{date}] height datum from {ref['date']} over unchanged ground: Z0 {T[3]:.2f} -> {z_ref:.2f}")
                T[3] = z_ref
    print(f"[{date}] site: θ={np.degrees(T[0]):.3f}° t=({T[1]:.2f}, {T[2]:.2f}) Z0={T[3]:.2f}  mean truncated distance {fit:.3f} m")
    corr, notes, res = {}, {}, {}
    by_obj = {}
    for e in els:
        if e.get("shape"):
            by_obj.setdefault(e["obj"], []).append(e)
    for obj, eo in by_obj.items():
        pc = np.array(prior["corr"][obj]) if prior and obj in prior.get("corr", {}) else None
        c, share, note = refine_object(scan, eo, T, pc)
        corr[obj] = c
        if note:
            notes[obj] = note
        if np.any(c != 0) or note:
            print(f"   {obj:20} correction dx={c[0]:+.2f} dy={c[1]:+.2f} dz={c[2]:+.2f} m (anchors on scan {share:.0%}) {note}")
    for e in els:
        if not e.get("shape"):
            res[e["id"]] = dict(state="n/a")
            continue
        res[e["id"]] = judge(scan, e, T, corr.get(e["obj"]))
    wall_neighbours(els, res)
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(date=date, T=[float(x) for x in T], fit=fit, corr={k: [round(float(x), 3) for x in v] for k, v in corr.items()},
               notes=notes, elements=res)
    prev.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"[{date}] {Counter(r['state'] for r in res.values())}  in {time.time() - t0:.0f}s")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    wp.init()
    els = prepare_elements()
    # Latest first: the latest survey has the most built columns and slabs to register on; earlier ones
    # then take their height datum and building positions from an already registered neighbour.
    order = sorted(sys.argv[1:], reverse=True)
    for d in order:
        run(d, els)
    if len(order) > 1:
        # The first survey had no registered neighbour for ambiguous building positions: redo it now.
        print(f"[{order[0]}] second pass with neighbours registered")
        run(order[0], els)
