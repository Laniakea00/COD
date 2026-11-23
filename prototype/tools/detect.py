"""Find geometric changes between two surveys inside the zones of interest.

For every triangle of survey X we measure how far it is from the surface of survey Y
(surface approximated by dense samples + KD-tree). Triangles far from the other
survey are "added" (new survey) or "removed" (old survey). Changed triangles are
grouped into pieces by 3D voxel connectivity with hysteresis thresholds, small
pieces are dropped as noise.

Usage: python detect.py <old> <new>      e.g.  python detect.py 04 07
Writes work/changes_<old>_<new>.npz (+ prints a summary).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon

from common import WORK, load_survey, pair_name
from features import features as piece_features
from features import piece_triangles

ROOT = Path(__file__).resolve().parent.parent
CFG = dict(
    sample_step=0.08,   # m, spacing of surface samples used as the "other" surface
    t_high=0.45,        # m, a triangle this far from the other survey is surely changed
    t_low=0.22,         # m, weaker changes are kept only when connected to strong ones
    voxel=0.6,          # m, connectivity grid for grouping
    min_area=4.0,       # m², smaller pieces are noise
    min_strong=25,      # strong triangles a piece must contain
    tall=13.0,          # m above zone ground: taller changed geometry is a crane / boom, not the building
    tall_radius=4.0,    # m, pieces mostly within this radius of tall changed geometry belong to the crane
    tall_share=0.4,     # share of a piece's triangles near a crane that makes it "equipment"
    context=4.0,        # m, the "other" surface is taken this far beyond the zone so edges are not false changes
    ground_cell=6.0,    # m, local ground raster cell
    low_height=1.0,     # m above local ground: a piece entirely below this is ground-level stuff
    low_min_area=40.0,  # m², ground-level pieces smaller than this (stones, debris, ruts) are dropped
    # Equipment / vehicles / temporary materials (see classify_equipment):
    eq_yellow=0.15,     # share of machinery-yellow surface
    eq_yellow_len=30.0,   # m, longest side of a machine (excavator, crane boom on the ground)
    eq_yellow_area=400.0,  # m², bigger yellow pieces are sand / soil, not machinery
    eq_steel_red=0.25,  # pieces this red are steel structure, never equipment
    eq_h_min=1.2,       # m, top of a vehicle-like object (p90 height above ground) between these
    eq_h_max=4.5,
    eq_len=14.0,        # m, longest side of a vehicle-like object
    eq_area=120.0,      # m², surface area of a vehicle-like object
    eq_white=0.10,      # painted cabins / trailers / containers
    eq_sat=0.30,        # saturated colours (blue tarps, green trucks); concrete and soil are dull
)

old_tag, new_tag = sys.argv[1], sys.argv[2]
zcfg = json.loads((ROOT / "zones.json").read_text(encoding="utf-8"))
zones = [(z["id"], Polygon(z["polygon"]).buffer(zcfg["buffer_m"], join_style=2)) for z in zcfg["zones"]]
zones_ctx = [poly.buffer(CFG["context"], join_style=2) for _, poly in zones]


def zone_of(xy, polys):
    out = np.full(len(xy), -1, np.int16)
    for k, poly in enumerate(polys):
        out[(out < 0) & contains_xy(poly, xy[:, 0], xy[:, 1])] = k
    return out


def corners_zone(corners, polys):
    """Zone index if all three corners are inside the same zone, else -1."""
    z = np.stack([zone_of(corners[:, k, :2], polys) for k in range(3)], 1)
    return np.where((z[:, 0] >= 0) & (z[:, 0] == z[:, 1]) & (z[:, 0] == z[:, 2]), z[:, 0], -1)


def triangles_in_zones(prims):
    """Flatten primitives into one triangle table: triangles inside the zones plus a context margin.
    `inside` marks triangles fully inside a zone: only those can become changes."""
    lo = np.min([p.bounds[:2] for p in zones_ctx], 0)
    hi = np.max([p.bounds[2:] for p in zones_ctx], 0)
    rows = []
    for pi, p in enumerate(prims):
        v, t = p["pos"], p["idx"]
        cen = v[t].mean(1)
        cand = np.nonzero((cen[:, 0] > lo[0]) & (cen[:, 1] > lo[1]) & (cen[:, 0] < hi[0]) & (cen[:, 1] < hi[1]))[0]
        corners = v[t[cand]]
        zc = corners_zone(corners, zones_ctx)
        keep = zc >= 0
        cand, corners, zc = cand[keep], corners[keep], zc[keep]
        zi = corners_zone(corners, [poly for _, poly in zones])
        rows.append(dict(prim=np.full(len(cand), pi, np.int16), tri=cand.astype(np.int32),
                         zone=np.where(zi >= 0, zi, zc).astype(np.int16), inside=zi >= 0, corners=corners))
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    a, b, c = cat["corners"][:, 0], cat["corners"][:, 1], cat["corners"][:, 2]
    cat["area"] = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    cat["centroid"] = cat["corners"].mean(1)
    return cat


def surface_samples(T, step):
    """Uniform-ish samples on triangles: per triangle n ~ area/step²."""
    n = np.clip(np.ceil(T["area"] / step**2).astype(np.int64), 1, 400)
    rep = np.repeat(np.arange(len(n)), n)
    r1, r2 = np.random.rand(len(rep)), np.random.rand(len(rep))
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    C = T["corners"][rep]
    pts = C[:, 0] * w0[:, None] + C[:, 1] * w1[:, None] + C[:, 2] * w2[:, None]
    return np.concatenate([pts, T["corners"].reshape(-1, 3)])


def distance_to(T, tree):
    """Per-triangle distance: max over centroid + corners of nearest-sample distance,
    so a triangle counts as changed only if all of it is away from the other surface."""
    q = np.concatenate([T["centroid"][:, None], T["corners"]], axis=1).reshape(-1, 3)
    d, _ = tree.query(q, k=1, workers=-1)
    d = d.reshape(-1, 4)
    return np.minimum(d.max(1), np.sort(d, 1)[:, 2])  # robust: 2nd largest of 4


class LocalGround:
    """Ground height per XY cell: lowest surface of both surveys in the cell, smoothed so that
    single pits do not pull it down. Height above ground = z - ground(x, y)."""

    def __init__(self, *tables):
        pts = np.concatenate([T["centroid"] for T in tables])
        self.lo = pts[:, :2].min(0)
        ij = np.floor((pts[:, :2] - self.lo) / CFG["ground_cell"]).astype(np.int64)
        shape = ij.max(0) + 1
        g = np.full(shape, np.inf)
        np.minimum.at(g, (ij[:, 0], ij[:, 1]), pts[:, 2])
        fill = np.isinf(g)
        g[fill] = np.median(g[~fill])
        self.g = ndimage.median_filter(g, size=3)

    def height(self, xyz):
        ij = np.floor((xyz[:, :2] - self.lo) / CFG["ground_cell"]).astype(np.int64)
        ij = np.clip(ij, 0, np.array(self.g.shape) - 1)
        return xyz[:, 2] - self.g[ij[:, 0], ij[:, 1]]


def crane_mask_xy(T, dist, ground):
    """XY positions of changed geometry far above the ground (crane booms, masts)."""
    h = ground.height(T["centroid"])
    tall = (dist > CFG["t_low"]) & (h > CFG["tall"])
    xy = T["centroid"][tall, :2]
    return xy


def near_cranes(T, sel, crane_xy):
    if len(crane_xy) == 0:
        return 0.0
    d, _ = cKDTree(crane_xy).query(T["centroid"][sel, :2], k=1, distance_upper_bound=CFG["tall_radius"])
    return float(np.isfinite(d).mean())


def group(T, dist, kind, crane_xy, ground):
    strong = (dist > CFG["t_high"]) & T["inside"]
    weak = (dist > CFG["t_low"]) & T["inside"]
    h = ground.height(T["centroid"])
    if len(crane_xy):
        # Cut the crane footprint out completely so booms/bases never glue onto building pieces.
        d, _ = cKDTree(crane_xy).query(T["centroid"][:, :2], k=1, distance_upper_bound=CFG["tall_radius"])
        on_crane = np.isfinite(d)
        strong &= ~on_crane
        weak &= ~on_crane
    cen = T["centroid"]
    lo = cen.min(0)
    vox = np.floor((cen - lo) / CFG["voxel"]).astype(np.int64)
    shape = vox.max(0) + 1
    grid = np.zeros(shape, bool)
    grid[tuple(vox[weak].T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    tri_lab = np.where(weak, lab[tuple(vox.T)], 0)
    pieces = []
    for L in range(1, n + 1):
        sel = np.nonzero(tri_lab == L)[0]
        if len(sel) == 0:
            continue
        n_strong = int(strong[sel].sum())
        area = float(T["area"][sel].sum())
        if n_strong < CFG["min_strong"] or area < CFG["min_area"]:
            continue
        if near_cranes(T, sel, crane_xy) > CFG["tall_share"]:
            dropped["equipment"] += 1
            continue
        if np.percentile(h[sel], 90) < CFG["low_height"] and area < CFG["low_min_area"]:
            dropped["ground"] += 1
            continue
        pieces.append(dict(kind=kind, tris=sel, area=area, n_strong=n_strong))
    return pieces


def classify_equipment(f):
    """Return a reason string if a piece looks like machinery / a vehicle / temporary material, else None.
    Rules, not ML: yellow machinery anywhere; otherwise a compact object standing up to ~4.5 m
    above the ground, painted (white/bright) rather than concrete-grey, and not red steel."""
    if f["red"] >= CFG["eq_steel_red"]:
        return None
    # Yellow machinery is compact; sand and soil are yellow-orange too, so a large yellow piece is ground works.
    if f["yellow"] >= CFG["eq_yellow"] and f["length"] <= CFG["eq_yellow_len"] and f["area"] <= CFG["eq_yellow_area"]:
        return "yellow machinery"
    compact = f["length"] <= CFG["eq_len"] and f["area"] <= CFG["eq_area"]
    vehicle_height = CFG["eq_h_min"] <= f["h90"] <= CFG["eq_h_max"]
    painted = f["white"] >= CFG["eq_white"] or f["sat"] >= CFG["eq_sat"]
    if compact and vehicle_height and painted:
        return "vehicle / material"
    return None


def split_equipment(pieces, T, prims, h):
    keep, eq = [], []
    for p in pieces:
        corners, cols = piece_triangles(prims, T["prim"], T["tri"], p["tris"])
        f = piece_features(corners, cols, h[p["tris"]])
        reason = classify_equipment(f)
        p["features"] = f
        (eq if reason else keep).append(p)
        if reason:
            p["reason"] = reason
    return keep, eq


print("loading")
old, new = load_survey(old_tag), load_survey(new_tag)
TO, TN = triangles_in_zones(old), triangles_in_zones(new)
print("zone triangles old", len(TO["tri"]), "new", len(TN["tri"]))

np.random.seed(0)
tree_old = cKDTree(surface_samples(TO, CFG["sample_step"]))
tree_new = cKDTree(surface_samples(TN, CFG["sample_step"]))
print("samples old", tree_old.n, "new", tree_new.n)

d_new = distance_to(TN, tree_old)   # new triangles far from old surface -> added
d_old = distance_to(TO, tree_new)   # old triangles far from new surface -> removed
for name, d in (("new->old", d_new), ("old->new", d_old)):
    print(name, "share >t_low", round(float((d > CFG["t_low"]).mean()), 3), " >t_high", round(float((d > CFG["t_high"]).mean()), 3))

dropped = {"equipment": 0, "ground": 0}
ground = LocalGround(TN, TO)
# A crane that moved shows up in both surveys: collect tall changes from both sides.
crane_xy = np.concatenate([crane_mask_xy(TN, d_new, ground), crane_mask_xy(TO, d_old, ground)])
added = group(TN, d_new, "added", crane_xy, ground)
removed = group(TO, d_old, "removed", crane_xy, ground)
h_new, h_old = ground.height(TN["centroid"]), ground.height(TO["centroid"])
added, eq_added = split_equipment(added, TN, new, h_new)
removed, eq_removed = split_equipment(removed, TO, old, h_old)
print("pieces added", len(added), "removed", len(removed), "dropped:", dropped,
      "equipment added", len(eq_added), "removed", len(eq_removed))
for p in eq_added + eq_removed:
    f = p["features"]
    print(f"  equipment: {p['kind']:8s} {p['reason']:18s} area={f['area']:.0f} L={f['length']} h90={f['h90']} "
          f"yellow={f['yellow']} white={f['white']} sat={f['sat']}")

np.savez_compressed(
    WORK / f"changes_{pair_name(old_tag, new_tag)}.npz",
    new_prim=TN["prim"], new_tri=TN["tri"], new_zone=TN["zone"], new_dist=d_new.astype(np.float32),
    old_prim=TO["prim"], old_tri=TO["tri"], old_zone=TO["zone"], old_dist=d_old.astype(np.float32),
    new_h=ground.height(TN["centroid"]).astype(np.float32), old_h=ground.height(TO["centroid"]).astype(np.float32),
    added=np.array([p["tris"] for p in added], dtype=object),
    removed=np.array([p["tris"] for p in removed], dtype=object),
    eq_added=np.array([p["tris"] for p in eq_added], dtype=object),
    eq_removed=np.array([p["tris"] for p in eq_removed], dtype=object),
    cfg=json.dumps(CFG),
    allow_pickle=True,
)
for p in sorted(added + removed, key=lambda p: -p["area"])[:25]:
    T = TN if p["kind"] == "added" else TO
    c = T["centroid"][p["tris"]]
    print(f"{p['kind']:8s} zone={zones[int(np.bincount(T['zone'][p['tris']]).argmax())][0]:7s} area={p['area']:8.1f} "
          f"tris={len(p['tris']):6d} z={c[:, 2].min():.1f}..{c[:, 2].max():.1f} xy=({c[:, 0].mean():.0f},{c[:, 1].mean():.0f})")
