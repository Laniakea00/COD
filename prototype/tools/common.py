"""Shared helpers: load dumped survey meshes, build height rasters."""
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent.parent / "work"


def load_survey(tag):
    """Return list of primitives: dict(name, pos (N,3), uv (N,2), idx (M,3), tex path)."""
    d = WORK / tag
    meta = json.loads((d / "meta.json").read_text())
    prims = []
    for m in meta:
        pos = np.fromfile(d / f"{m['name']}.pos", dtype=np.float32).reshape(-1, 3).astype(np.float64)
        uv = np.fromfile(d / f"{m['name']}.uv", dtype=np.float32).reshape(-1, 2)
        idx = np.fromfile(d / f"{m['name']}.idx", dtype=np.uint32).reshape(-1, 3)
        prims.append(dict(name=m["name"], pos=pos, uv=uv, idx=idx, tex=d / m["tex"]))
    return prims


def all_vertices(prims):
    return np.concatenate([p["pos"] for p in prims])


def height_raster(points, origin, shape, res):
    """Max-Z raster (NaN where empty). origin = (xmin, ymin), shape = (rows, cols)."""
    ij = np.floor((points[:, :2] - origin) / res).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] < shape[0])
    ij, z = ij[ok], points[ok, 2]
    order = np.argsort(z)
    r = np.full(shape, np.nan)
    r[ij[order, 1], ij[order, 0]] = z[order]
    return r


def pair_name(old_tag, new_tag):
    """File-name-safe id of a survey pair, e.g. 'site/2026-11-04' + 'site/2026-11-07' -> '2026-11-04_2026-11-07'."""
    return f"{Path(old_tag).name}_{Path(new_tag).name}"
