"""Clean, signed outlines of detected changes for the viewer.

Two kinds of changes are drawn differently:

* Ground works (the change is low, < GROUND_H tall): the old and new surfaces are rasterised
  (max-Z top view, RES m cells) and differenced. Only cells that really rose (fill / material
  brought in) or sank (cut / excavation) by more than DZ are outlined, separately, with their
  volumes. Raised ground is never shown as "removed" just because the old surface vanished,
  and the outline follows where the sand actually lies, not the whole hull of the change.
* Structures: the changed triangles of each side are projected to plan, merged, closed
  (gaps under ~2×CLOSE bridged), crumbs dropped and simplified — new-side parts as "added",
  old-side parts as "removed".

Every part becomes a prism the viewer extrudes over its height range.
"""
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon, box

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "work" / "site"
CLOSE = 0.45      # m, gaps narrower than ~2×CLOSE are bridged
MIN_AREA = 1.0    # m², smaller islands are dropped
SIMPLIFY = 0.15   # m, outline tolerance
GROUND_H = 5.0    # m, changes lower than this (and not machinery) are ground works
RES = 0.4         # m, height raster cell for ground works
DZ = 0.25         # m, height change that counts (snow and mesh noise stay below)
FLAT = 0.75       # plan area / surface area of the changed triangles above which a change lies flat

_cache = {}


def survey(date):
    if date not in _cache:
        d = SITE / date
        prims = {}
        for m in json.loads((d / "meta.json").read_text()):
            pos = np.fromfile(d / f"{m['name']}.pos", np.float32).reshape(-1, 3).astype(np.float64)
            idx = np.fromfile(d / f"{m['name']}.idx", np.uint32).reshape(-1, 3)
            tri = pos[idx]
            prims[m["node"]] = (pos, idx, tri[:, :, :2].min(1), tri[:, :, :2].max(1))
        _cache[date] = prims
    return _cache[date]


def _clean(geom):
    geom = geom.buffer(CLOSE, join_style=2).buffer(-CLOSE, join_style=2)
    parts = [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, Polygon) and g.area >= MIN_AREA]
    return MultiPolygon(parts).simplify(SIMPLIFY, preserve_topology=True) if parts else None


def _rings(geom):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        r = [np.round(np.asarray(g.exterior.coords)[:-1], 2).tolist()]
        r += [np.round(np.asarray(h.coords)[:-1], 2).tolist() for h in g.interiors if Polygon(h).area >= MIN_AREA]
        out.append(r)
    return out


def height_raster(date, x0, y0, nx, ny):
    """Max-Z top view of a survey over the window (RES cells); NaN where nothing was hit."""
    z = np.full((ny, nx), -np.inf)
    x1, y1 = x0 + nx * RES, y0 + ny * RES
    for pos, idx, lo, hi in survey(date).values():
        sel = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
        if not sel.any():
            continue
        V = pos[idx[sel]]
        edge = np.max(np.linalg.norm(V[:, :, :2] - np.roll(V[:, :, :2], 1, 1), axis=-1), 1)
        n = np.clip(np.ceil(edge / RES * 1.5).astype(int) + 1, 1, 40)
        for k in np.unique(n):
            a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
            keep = a + b <= k
            w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], 1) / k
            P = np.einsum("sk,tkd->tsd", w, V[n == k]).reshape(-1, 3)
            j = ((P[:, 0] - x0) / RES).astype(int)
            i = ((P[:, 1] - y0) / RES).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < ny) & (j < nx)
            np.maximum.at(z, (i[ok], j[ok]), P[ok, 2])
    z[~np.isfinite(z)] = np.nan
    return z


def _mask_poly(mask, x0, y0):
    ii, jj = np.nonzero(mask)
    if not len(ii):
        return None
    cells = shapely.box(x0 + jj * RES, y0 + ii * RES, x0 + (jj + 1) * RES, y0 + (ii + 1) * RES)
    return shapely.union_all(cells)


def _change_triangles(change, old_date, new_date):
    out = {"old": [], "new": []}
    for part in change["parts"]:
        pos, idx, _, _ = survey(old_date if part["side"] == "old" else new_date)[part["node"]]
        out[part["side"]].append(pos[idx[np.asarray(part["tris"])]])
    return {k: np.concatenate(v) if v else np.zeros((0, 3, 3)) for k, v in out.items()}


def _hull(T):
    polys = shapely.polygons(T[:, :, :2])
    polys = polys[shapely.area(polys) > 1e-6]
    return shapely.union_all(polys) if len(polys) else None


def footprint(change, old_date, new_date):
    T = _change_triangles(change, old_date, new_date)
    allT = np.concatenate([T["old"], T["new"]])
    if not len(allT):
        return None
    parts = []
    # Ground works are low AND lie flat: their triangles face up, so plan area ≈ surface area.
    # Walls, columns and beams stand up: plenty of surface, little plan area (the model caught walls
    # claimed as "fill" when only the height was checked).
    a3 = 0.5 * np.linalg.norm(np.cross(allT[:, 1] - allT[:, 0], allT[:, 2] - allT[:, 0]), axis=1)
    e1, e2 = allT[:, 1, :2] - allT[:, 0, :2], allT[:, 2, :2] - allT[:, 0, :2]
    a2 = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    flat = a2.sum() / max(a3.sum(), 1e-9)
    ground = bool(change.get("height", 99) < GROUND_H and change.get("kind") != "equipment" and flat >= FLAT)
    if ground:
        # Ground works: difference of the two surfaces inside the (slightly grown) change area.
        area = _hull(allT)
        if area is None:
            return None
        area = area.buffer(1.0)
        bx0, by0, bx1, by1 = area.bounds
        nx, ny = int(np.ceil((bx1 - bx0) / RES)) + 1, int(np.ceil((by1 - by0) / RES)) + 1
        zo, zn = height_raster(old_date, bx0, by0, nx, ny), height_raster(new_date, bx0, by0, nx, ny)
        dz = zn - zo
        inside = shapely.contains_xy(area, bx0 + (np.arange(nx) + 0.5) * RES, (by0 + (np.arange(ny) + 0.5) * RES)[:, None])
        for sign, m in (("fill", dz > DZ), ("cut", dz < -DZ)):
            m = m & inside & np.isfinite(dz)
            g = _mask_poly(m, bx0, by0)
            g = _clean(g) if g is not None else None
            if g is None:
                continue
            # Volume and height range of the cells kept by the clean outline.
            kept = m & shapely.contains_xy(g.buffer(RES), bx0 + (np.arange(nx) + 0.5) * RES, (by0 + (np.arange(ny) + 0.5) * RES)[:, None])
            vol = float(np.nansum(dz[kept]) * RES * RES)
            lo = np.nanpercentile(np.minimum(zo, zn)[kept], 10)
            hi = np.nanpercentile(np.maximum(zo, zn)[kept], 90)
            parts.append(dict(sign=sign, z=[round(float(lo), 2), round(float(max(hi, lo + 0.2)), 2)],
                              area=round(g.area, 1), vol=round(vol, 1), polys=_rings(g)))
        ground = bool(parts)          # nothing rose or sank enough: draw it as a structure change
    if not ground:
        for side, sign in (("new", "added"), ("old", "removed")):
            if not len(T[side]):
                continue
            g = _hull(T[side])
            g = _clean(g) if g is not None else None
            if g is None:
                continue
            z = T[side][:, :, 2].ravel()
            z0, z1 = np.percentile(z, 3), np.percentile(z, 97)
            parts.append(dict(sign=sign, z=[round(float(z0), 2), round(float(max(z1, z0 + 0.3)), 2)],
                              area=round(g.area, 1), polys=_rings(g)))
    return dict(ground=ground, parts=parts) if parts else None
