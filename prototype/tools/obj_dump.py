"""Convert an Agisoft OBJ (+MTL, one texture per material) into the same dump format as dump.mjs.

UVs are flipped to the glTF convention (v = 1 - vt) so all surveys share one sampler convention.
An optional XYZ shift moves the OBJ into the platform's coordinate frame.

Usage: python obj_dump.py <file.obj> <outDir> [dx dy dz]
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
shift = np.array([float(a) for a in sys.argv[3:6]]) if len(sys.argv) >= 6 else np.zeros(3)
out.mkdir(parents=True, exist_ok=True)

# Materials -> textures
mtl_tex, cur = {}, None
for line in (src.parent / next(l.split()[1] for l in open(src, encoding="utf-8", errors="ignore") if l.startswith("mtllib"))).read_text().splitlines():
    if line.startswith("newmtl"):
        cur = line.split()[1]
    elif line.startswith("map_Kd") and cur:
        mtl_tex[cur] = line.split()[1]

V, VT, faces = [], [], {}
mat = None
with open(src, "rb") as f:
    for line in f:
        t = line[:2]
        if t == b"v ":
            V.append(line[2:].split()[:3])
        elif t == b"vt":
            VT.append(line[3:].split()[:2])
        elif t == b"f ":
            faces.setdefault(mat, []).append(line[2:].split()[:3])
        elif line.startswith(b"usemtl"):
            mat = line.split()[1].decode()
V = np.array(V, dtype=np.float64) + shift
VT = np.array(VT, dtype=np.float32)
print("vertices", len(V), "uvs", len(VT), "materials with faces", len(faces))

meta = []
for i, (m, fl) in enumerate(sorted(faces.items(), key=lambda kv: str(kv[0]))):
    if m not in mtl_tex:
        print("skip material without texture", m, len(fl))
        continue
    pairs = np.array([[int(x) for x in c.split(b"/")[:2]] for tri in fl for c in tri], dtype=np.int64) - 1
    key = pairs[:, 0] * (len(VT) + 1) + pairs[:, 1]
    uniq, inv = np.unique(key, return_inverse=True)
    vi, ti = uniq // (len(VT) + 1), uniq % (len(VT) + 1)
    pos = V[vi].astype(np.float32)
    uv = VT[ti].copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    idx = inv.astype(np.uint32)
    name = f"p{len(meta):02d}"
    pos.tofile(out / f"{name}.pos")
    uv.tofile(out / f"{name}.uv")
    idx.tofile(out / f"{name}.idx")
    ext = Path(mtl_tex[m]).suffix
    shutil.copyfile(src.parent / mtl_tex[m], out / f"{name}{ext}")
    meta.append(dict(name=name, verts=len(pos), tris=len(idx) // 3, tex=f"{name}{ext}", node=m, world=None))
    print(name, m, len(idx) // 3, "tris")
(out / "meta.json").write_text(json.dumps(meta, indent=1))
