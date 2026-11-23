// Decode a Draco GLB and dump each primitive as raw arrays + its texture.
// Usage: node dump.mjs <in.glb> <outDir>
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import draco3d from 'draco3dgltf';
import fs from 'node:fs';
import path from 'node:path';

const [, , input, outDir] = process.argv;
fs.mkdirSync(outDir, { recursive: true });

const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'draco3d.decoder': await draco3d.createDecoderModule() });
const doc = await io.read(input);

const meta = [];
let i = 0;
for (const node of doc.getRoot().listNodes()) {
  const mesh = node.getMesh();
  if (!mesh) continue;
  const world = node.getWorldMatrix();
  for (const prim of mesh.listPrimitives()) {
    const pos = prim.getAttribute('POSITION');
    const uv = prim.getAttribute('TEXCOORD_0');
    const idx = prim.getIndices();
    const tex = prim.getMaterial()?.getBaseColorTexture();
    const name = `p${String(i).padStart(2, '0')}`;
    const p = new Float32Array(pos.getCount() * 3);
    for (let k = 0, e = [0, 0, 0]; k < pos.getCount(); k++) {
      pos.getElement(k, e);
      p.set(e, k * 3);
    }
    const t = new Float32Array(uv.getCount() * 2);
    for (let k = 0, e = [0, 0]; k < uv.getCount(); k++) {
      uv.getElement(k, e);
      t.set(e, k * 2);
    }
    fs.writeFileSync(path.join(outDir, `${name}.pos`), Buffer.from(p.buffer));
    fs.writeFileSync(path.join(outDir, `${name}.uv`), Buffer.from(t.buffer));
    fs.writeFileSync(path.join(outDir, `${name}.idx`), Buffer.from(new Uint32Array(idx.getArray()).buffer));
    const ext = tex.getMimeType() === 'image/webp' ? 'webp' : 'jpg';
    fs.writeFileSync(path.join(outDir, `${name}.${ext}`), Buffer.from(tex.getImage()));
    meta.push({ name, verts: pos.getCount(), tris: idx.getCount() / 3, tex: `${name}.${ext}`, world, node: node.getName() });
    i++;
  }
}
fs.writeFileSync(path.join(outDir, 'meta.json'), JSON.stringify(meta, null, 1));
console.log(input, meta.length, 'primitives', meta.reduce((a, m) => a + m.tris, 0), 'tris');
