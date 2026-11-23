"""Automatic labels on the drone photos: where each element of the fact layer (facts4d.py) is on each photo.

No manual labelling. For every photo of a survey:
  1. camera from the photo itself (photo_check.py): RTK position and gimbal angles from the DJI XMP, then
     turned about its own axes (and for nadir photos rotated in the frame) so that the survey mesh rendered
     from that camera lines up with the photo;
  2. the photo is kept only if it sees a zone of interest;
  3. every element of the 4D model in the zones is projected into the photo. A sample point of the element
     counts as visible when the survey mesh, seen from the camera, is not in front of it (buried footings,
     covered pedestals and the far sides of columns drop out);
  4. per element: the box around its visible points and its state on the survey date:
       built   -> a positive label of its type (column, beam, ...)
       absent  -> nothing: the place is empty, a negative example
       unknown / conflict / not checkable types -> an "ignore" box: training must not learn from it
  5. the zone mask of the photo (pixels whose ground point lies in a zone of interest): outside it there may be
     things the model does not contain, so it is not used for training either.

Usage: python photo_labels.py <date> <photo folder> [<photo folder> ...] [--every N] [--debug K] [--limit N]
Writes work/photos/<date>/labels.json, work/photos/<date>/masks/<photo>.png and with --debug K the first K
photos with the boxes drawn to work/photos/<date>/debug/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw

from fourd import load_mesh
from photo_check import DOWN, MIN_PEAK, camera, project, render, shift_between, xmp
from scan4d import ROOT, prepare_elements, to_survey


def rotate_cam(cam, rotvec):
    """The camera turned by a rotation given in its own axes (x right, y down, z forward)."""
    from scipy.spatial.transform import Rotation
    A = Rotation.from_rotvec(rotvec).as_matrix()
    return dict(cam, M=A @ cam["M"])


def refine(mesh, shift, keep, meta, geo, photo_small, roll_search=False):
    """Correct the camera so that the survey mesh rendered from it lines up with the photo.
    An image shift (dx, dy) is a turn of the camera about its own down / right axis - not about the vertical
    (gimbal yaw): for a nadir photo a yaw error rotates the image and shifts nothing, so correcting the shift
    by yaw (as photo_check.refine does) ran away by 10-15° on nadir photos. With `roll_search` the rotation of
    the frame about the view axis is searched too (nadir: the gimbal yaw is known to a few degrees only)."""
    h, w = photo_small.shape[:2]
    base = camera(meta, geo, w, h)

    def fit(rz):
        cam = rotate_cam(base, [0.0, 0.0, np.radians(rz)])
        r = np.zeros(3)
        r[2] = np.radians(rz)
        peak = 0.0
        for _ in range(5):
            rend, _ = render(mesh, shift, keep, cam)
            dy, dx, peak = shift_between(photo_small, rend)
            if abs(dx) < 1 and abs(dy) < 1:
                break
            # move the rendered content by (+dx, +dy): x' = x + (dx/f) z, y' = y + (dy/f) z
            step = np.array([-np.arctan(dy / cam["f"]), np.arctan(dx / cam["f"]), 0.0])
            cam = rotate_cam(cam, step)
            r += step
        return peak, cam, r

    tries = [fit(0.0)]
    first_ok = np.degrees(np.hypot(*tries[0][2][:2])) <= MAX_TURN and tries[0][0] >= 0.02
    if roll_search and not first_ok:          # the search costs 6 more fits: only when the plain fit is weak
        tries += [fit(rz) for rz in (-6, -4, -2, 2, 4, 6)]
    peak, cam, r = max(tries, key=lambda t: t[0])
    return cam, dict(turn=float(np.degrees(np.hypot(r[0], r[1]))), roll=float(np.degrees(r[2])), peak=peak)


MAX_TURN = 3.0     # deg: a larger correction of the camera from the photo metadata is not trusted

OUT = ROOT / "work" / "photos"
FACTS = ROOT / "work" / "facts"
W0, H0 = 4032, 3024
# Types the photo detector learns: compact elements, one box each. Long members (beams, trusses) and large
# surfaces (walls, slabs) give huge overlapping boxes on oblique photos and stay with the 3D layer; on the
# photos they are background. A column is labelled by its head (top COLUMN_HEAD m): a compact box that does
# not overlap the neighbours, one per column.
CLASSES = ["foundation", "pedestal", "column"]
CLASS_OF = {"foundation": "foundation", "pedestal": "pedestal", "column": "column"}
COLUMN_HEAD = 1.5
VIS_TOL = 0.5          # m: a point is hidden when the mesh is this much nearer to the camera than the point
MIN_VIS_PTS = 6        # visible sample points needed for a box
MIN_VIS_SHARE = 0.25   # of the element's points that are inside the frame
MIN_BOX = 10           # px on the full photo
MAX_DIST = 160.0       # m: farther elements are too small on the photo to label


def zone_grid(step=4.0):
    """Points every `step` m inside the zones of interest (plan), for the photo filter."""
    from scan4d import load_zones
    from shapely import contains_xy
    pts = []
    for _, _, poly in load_zones():
        x0, y0, x1, y1 = poly.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        m = contains_xy(poly, X.ravel(), Y.ravel())
        pts.append(np.column_stack([X.ravel()[m], Y.ravel()[m]]))
    return np.concatenate(pts)


def zone_mask(cam, depth):
    """Per pixel (working resolution): does the surface seen there lie in a zone of interest?"""
    from scan4d import load_zones
    from shapely import contains_xy
    h, w = depth.shape
    px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(px - cam["cx"]) / cam["f"], (py - cam["cy"]) / cam["f"], np.ones_like(px)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    world = cam["C"] + (d @ cam["M"]) * np.where(np.isfinite(depth), depth, 0)[..., None]
    m = np.zeros(h * w, bool)
    for _, _, poly in load_zones():
        m |= contains_xy(poly, world[..., 0].ravel(), world[..., 1].ravel())
    return (m.reshape(h, w) & np.isfinite(depth))


def element_boxes(cam, depth, items):
    """Boxes (full-resolution pixels) of the visible part of each element."""
    out = []
    h, w = depth.shape
    for it in items:
        P = it["P"]
        uv, z = project(cam, P)
        dist = np.linalg.norm(P - cam["C"], axis=1)
        inside = (z > 1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h) & (dist < MAX_DIST)
        if inside.sum() < MIN_VIS_PTS:
            continue
        ri = uv[inside, 1].astype(int)
        ci = uv[inside, 0].astype(int)
        vis = np.zeros(len(P), bool)
        vis[inside] = depth[ri, ci] > dist[inside] - VIS_TOL
        if vis.sum() < MIN_VIS_PTS or vis.sum() < MIN_VIS_SHARE * inside.sum():
            continue
        q = uv[vis] * DOWN
        pad = cam["f"] * DOWN * 0.15 / np.median(dist[vis])          # half the sample step, in px
        x0, y0 = np.clip(q.min(0) - pad, 0, None)
        x1, y1 = np.minimum(q.max(0) + pad, [W0, H0])
        if x1 - x0 < MIN_BOX or y1 - y0 < MIN_BOX:
            continue
        out.append(dict(id=it["id"], obj=it["obj"], cls=it["cls"], state=it["state"], label=it["label"],
                        box=[round(float(x0)), round(float(y0)), round(float(x1)), round(float(y1))],
                        vis=round(float(vis.sum() / len(P)), 3), dist=round(float(np.median(dist[vis])), 1)))
    return out


def label_items(date):
    """Elements in the zones with their sample points in survey coordinates and their label kind."""
    f = json.loads((FACTS / f"{date}.json").read_text(encoding="utf-8"))
    T, corr = f["registration"]["T"], f["registration"]["corr"]
    rec = {r["id"]: r for r in f["elements"]}
    items = []
    for e in prepare_elements():
        r = rec.get(e["id"])
        if r is None or e.get("shape") is None:
            continue
        cls = CLASS_OF.get(r["category"])
        if cls is None:
            continue
        label = {"built": "positive", "absent": "empty"}.get(r["state"], "ignore")
        P = to_survey(e["pts"], e["obj"], T, corr.get(e["obj"]))
        if cls == "column":
            P = P[P[:, 2] > P[:, 2].max() - COLUMN_HEAD]
        items.append(dict(id=e["id"], obj=e["obj"], cls=cls, state=r["state"], label=label, P=P))
    return items, T


def draw_debug(path, photo, boxes, mask, out):
    im = Image.fromarray(photo)
    d = ImageDraw.Draw(im, "RGBA")
    m = Image.fromarray((~mask * 90).astype(np.uint8)).resize(im.size)
    im.paste(Image.new("RGB", im.size, (0, 0, 0)), (0, 0), m)
    col = {"positive": (0, 255, 0), "empty": (255, 60, 60), "ignore": (255, 210, 0)}
    for b in boxes:
        x0, y0, x1, y1 = [v / DOWN for v in b["box"]]
        d.rectangle([x0, y0, x1, y1], outline=col[b["label"]], width=1)
        if b["label"] == "positive":
            d.text((x0 + 1, y0), b["cls"][:3], fill=(0, 255, 0))
    im.save(out, quality=88)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--debug", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    geo = json.loads((ROOT / "work" / "georef.json").read_text())
    out_dir = OUT / a.date
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "debug").mkdir(exist_ok=True)
    wp.init()
    mesh, shift, keep = load_mesh(a.date)
    items, T = label_items(a.date)
    grid = zone_grid()
    grid3 = np.column_stack([grid, np.full(len(grid), T[3])])
    print(f"{len(items)} elements in the zones, {len(grid)} zone grid points", flush=True)
    photos = [p for f in a.folders for p in sorted(Path(f).glob("*.jp*g"))][::a.every]
    w, h = W0 // DOWN, H0 // DOWN
    log, n_used, debug_left, t0 = [], 0, a.debug, time.time()
    for k, p in enumerate(photos):
        try:
            meta = xmp(p)
        except AttributeError:                        # no DJI position in the file (e.g. a truncated photo)
            print(f"{k + 1}/{len(photos)} {p.name}: no DJI position metadata, skipped", flush=True)
            continue
        cam0 = camera(meta, geo, w, h)
        uv, z = project(cam0, grid3)
        in_frame = (z > 1) & (uv[:, 0] > 0) & (uv[:, 1] > 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
        if in_frame.sum() < 40:                       # does not see a zone of interest
            continue
        im = Image.open(p)
        im.draft("RGB", (w, h))
        photo = np.asarray(im.convert("RGB").resize((w, h)))
        cam, info = refine(mesh, shift, keep, meta, geo, photo, roll_search=meta["pitch"] < -70)
        ok = bool(info["turn"] <= MAX_TURN and info["peak"] >= MIN_PEAK)
        entry = dict(photo=str(p), name=p.name, pitch=meta["pitch"], yaw=meta["yaw"], alt=meta["alt"],
                     turn=round(info["turn"], 3), roll=round(info["roll"], 2), peak=round(info["peak"], 4), pose_ok=ok)
        if not ok:
            log.append(entry)
            print(f"{k + 1}/{len(photos)} {p.name}: pose not trusted (turn {info['turn']:.1f}°, roll {info['roll']:+.0f}°, peak {info['peak']:.3f})", flush=True)
            continue
        _, depth = render(mesh, shift, keep, cam)
        mask = zone_mask(cam, depth)
        boxes = element_boxes(cam, depth, items)
        Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / "masks" / f"{p.stem}.png")
        entry.update(cam=dict(C=cam["C"].tolist(), M=cam["M"].tolist(), f=cam["f"] * DOWN), zone_share=round(float(mask.mean()), 3),
                     boxes=boxes)
        log.append(entry)
        n_used += 1
        if debug_left > 0:
            debug_left -= 1
            draw_debug(p, photo, boxes, mask, out_dir / "debug" / f"{p.stem}.jpg")
        npos = sum(b["label"] == "positive" for b in boxes)
        print(f"{k + 1}/{len(photos)} {p.name}: pitch {meta['pitch']:.0f}° peak {info['peak']:.3f} zone {mask.mean():.0%} "
              f"boxes {len(boxes)} (built {npos})", flush=True)
        if a.limit and n_used >= a.limit:
            break
    (out_dir / "labels.json").write_text(json.dumps(dict(date=a.date, classes=CLASSES, photos=log), ensure_ascii=False),
                                         encoding="utf-8")
    print(f"{n_used} photos labelled of {len(photos)} in {time.time() - t0:.0f}s -> {out_dir / 'labels.json'}")


if __name__ == "__main__":
    main()
