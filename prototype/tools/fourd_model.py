"""Parametric 4D model of the EC01 power-centre buildings (from the platform's data.json).

Plan frame of the platform: u along the building rows (east), v across; heights from ±0.000.
No GPU dependencies: used by fourd.py (Warp checks) and fourd_texture.py (orthophoto checks).
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "work" / "fourd"
# Plan frame of the platform: u along the building rows (east), v across; heights from ±0.000.
GRID_EC01 = [6.7, 5.3, 6, 6, 6, 6, 6, 6, 6]           # 10 axes, 54 m
CROSS = [4, 4, 4.5, 5, 5, 5]                          # rows A..Ж across, 27.5 m
OBJS = {
    "1-EC01-01": dict(u0=-15, v0=73.5, L=54, W=27.5, mir=False),
    "1-EC01-02": dict(u0=40, v0=73.5, L=54, W=27.5, mir=False),
    "1-EC01-03": dict(u0=-15, v0=-60, L=54, W=27.5, mir=True),
    "1-EC01-04": dict(u0=40, v0=-60, L=54, W=27.5, mir=True),
}
# Manual drone fact of the platform for survey 2026-11-11 (drone.obs[].fx), the reference.
FX_1111 = {
    "1-EC01-01": dict(cols=1, truss=[1] * 10, purl=1.0, floor=1.0, roof=0, deck=0),
    "1-EC01-02": dict(cols=1, truss=[1] * 10, purl=1.0, floor=1.0, roof=0, deck=0),
    "1-EC01-03": dict(cols=1, truss=[0] * 5 + [1] * 5, purl=-0.45, floor=1.0, roof=0, deck=0),
    "1-EC01-04": dict(cols=1, truss=[0] * 6 + [1] * 4, purl=-0.35, floor=0.85, roof=0, deck=0),
}
STEP = 0.5  # m, sample spacing along elements
DECK_H = 6.42  # m, top of the mezzanine profiled deck (Пм2 +6,500 / beams +6,300)


def axes_u(o):
    return o["u0"] + np.concatenate([[0], np.cumsum(GRID_EC01)])


def v_of(o, d):
    """Plan v of a line at distance d from row A (mirrored buildings have row A on the other side)."""
    d = np.asarray(d, float)
    return (o["v0"] + o["W"] - d) if o["mir"] else (o["v0"] + d)


def line(p0, p1, step=STEP):
    n = max(int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / step)), 1)
    t = (np.arange(n + 1) / n)[:, None]
    return np.asarray(p0) * (1 - t) + np.asarray(p1) * t


def roof_y(d):
    """Top of the purlins across the building (eaves A 11.745, ridge Г 12.975, eaves Ж 11.495)."""
    return np.interp(d, [0, 12.5, 27.5], [11.83, 12.81, 11.62])


def build_elements():
    """Structural elements of the EC01 buildings as sample points in the plan frame (u, v, h)."""
    els = []
    rows = np.concatenate([[0], np.cumsum(CROSS)])            # 0 4 8 12.5 17.5 22.5 27.5
    for oid, o in OBJS.items():
        ax = axes_u(o)
        # Columns: K1/K2 on rows A, Г, Ж full height; K3 / wind posts on the other rows.
        for i, u in enumerate(ax):
            for r, d in enumerate(rows):
                main = r in (0, 3, 6)
                end_axis = i in (0, len(ax) - 1)
                if not main and not end_axis:
                    top = 5.8                                   # K3 up to the mezzanine (+6.300)
                else:
                    top = float(roof_y(d)) - 0.3
                v = float(v_of(o, d))
                els.append(dict(obj=oid, kind="col", idx=f"{i + 1}/{'АБВГДЕЖ'[r]}", stage="frame",
                                pts=line((u, v, 1.5), (u, v, top))))
        # Trusses on every axis: bottom chord at +9.750 and top chord under the purlins.
        for i, u in enumerate(ax):
            d = np.arange(0.5, 27.01, STEP)
            bot = np.stack([np.full_like(d, u), v_of(o, d), np.full_like(d, 9.85)], 1)
            top = np.stack([np.full_like(d, u), v_of(o, d), roof_y(d) - 0.25], 1)
            els.append(dict(obj=oid, kind="truss", idx=i, stage="frame", pts=np.concatenate([bot, top])))
        # Purlins: 15 lines along the building, split into the 9 bays so partial work shows.
        pd = np.concatenate([np.arange(0, 9.01, 1.5), np.arange(16.5, 27.01, 1.5)])
        for b in range(len(ax) - 1):
            pts = [line((ax[b] + 0.3, float(v_of(o, d)), float(roof_y(d)) - 0.1),
                        (ax[b + 1] - 0.3, float(v_of(o, d)), float(roof_y(d)) - 0.1)) for d in pd]
            els.append(dict(obj=oid, kind="purl", idx=b, stage="frame", pts=np.concatenate(pts)))
        # Roof panels per bay: points mid-way between purlins, just above them.
        mid = (pd[:-1] + pd[1:]) / 2
        mid = mid[np.diff(pd) < 2]
        for b in range(len(ax) - 1):
            us = np.arange(ax[b] + 0.75, ax[b + 1] - 0.5, 1.5)
            U, D = np.meshgrid(us, mid)
            els.append(dict(obj=oid, kind="roof", idx=b, stage="roof",
                            pts=np.stack([U.ravel(), v_of(o, D.ravel()), roof_y(D.ravel()) + 0.1], 1)))
        # Mezzanine deck: profiled sheet Н114 (+6.300, top ≈ +6.42) between rows Б and Ж, per bay.
        for b in range(len(ax) - 1):
            us = np.arange(ax[b] + 0.6, ax[b + 1] - 0.4, 0.75)
            ds = np.arange(4.6, 27.01, 0.75)
            U, D = np.meshgrid(us, ds)
            els.append(dict(obj=oid, kind="deck", idx=b, stage="frame",
                            pts=np.stack([U.ravel(), v_of(o, D.ravel()), np.full(U.size, DECK_H)], 1)))
        # Floor slab per bay (top at ±0.000).
        for b in range(len(ax) - 1):
            us = np.arange(ax[b] + 0.75, ax[b + 1] - 0.5, 1.5)
            ds = np.arange(1.0, 27.0, 1.5)
            U, D = np.meshgrid(us, ds)
            els.append(dict(obj=oid, kind="floor", idx=b, stage="found",
                            pts=np.stack([U.ravel(), v_of(o, D.ravel()), np.zeros(U.size)], 1)))
    return els


def state(frac):
    return "есть" if frac >= 0.6 else ("нет" if frac < 0.25 else "частично")


def manual_expected(oid, kind, idx):
    """Manual 11.11 fact as a 0..1 value per element (purlins: negative = share built from the east end)."""
    fx = FX_1111[oid]
    if kind == "truss":
        return fx["truss"][idx]
    if kind == "purl":
        p = fx["purl"]
        if p >= 0:
            return p
        nb = len(GRID_EC01)
        return 1.0 if idx >= nb - round(-p * nb) else 0.0
    if kind == "floor":
        return fx["floor"]
    if kind == "roof":
        return fx["roof"]
    if kind == "deck":
        return fx["deck"]
    return fx["cols"]


