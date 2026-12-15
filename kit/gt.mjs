// Ground truth for the carving kit: a mug (hollow inside, handle with a hole), rendered by cpu3d from known cameras.
// Writes views/NN.png, views/NN.depth (Float32 1/w, 0 = background), cameras.json and mug.obj.
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve } from 'node:path';
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CPU3D = process.env.CPU3D || resolve(ROOT, 'vendor/cpu3d');   // github.com/alparn/cpu3d at 122de8a
const load = (f) => import(pathToFileURL(resolve(CPU3D, f)).href);
const { Renderer, Mesh, Camera } = await load('src/renderer.js');
const G = await load('src/geometry.js');
const { encodePNG } = await load('server/png.js');
import { mkdirSync, writeFileSync } from 'node:fs';

const OUT = resolve(ROOT, 'out/mug/gt'); mkdirSync(`${OUT}/views`, { recursive: true });
// body: one lathe profile up the outside, over the rim, down the inside to an inner floor: a real hollow
const prof = [[0, 0], [0.40, 0], [0.42, 0.03]];
for (let y = 0.05; y < 0.999; y += 0.025) prof.push([0.42, +y.toFixed(3)]);              // dense walls: crisp band
prof.push([0.42, 1.0], [0.38, 1.0]);
for (let y = 0.975; y > 0.11; y -= 0.025) prof.push([0.38, +y.toFixed(3)]);
prof.push([0.38, 0.10], [0.2, 0.10], [0, 0.10]);
const body = G.lathe(prof, 64);
body.setFaceColors((x, y, z) => {
  const r = Math.hypot(x, z);
  if (r < 0.395 && y > 0.095) return [0.55, 0.42, 0.33];                 // inside: brown glaze
  return y > 0.55 && y < 0.70 ? [0.15, 0.35, 0.75] : [0.93, 0.90, 0.84];   // cream with a blue band
});
// handle: a tube along a half loop on the +x side (leaves a see-through hole)
const path = []; for (let i = 0; i <= 24; i++) { const a = -Math.PI / 2 + Math.PI * i / 24; path.push([0.40 + 0.24 * Math.cos(a), 0.52 + 0.27 * Math.sin(a), 0]); }
const handle = G.tube(path, 0.045, 14);
handle.setFaceColors(() => [0.15, 0.35, 0.75]);
const geo = G.merge ? G.merge([body, handle]) : null;
const meshes = [new Mesh(body, { specular: 0.15 }), new Mesh(handle, { specular: 0.15 })];

// cameras: 8 around at 25 degrees up, 4 higher at 60 degrees (those see into the mug)
const W = 384, H = 384, FOV = 35, DIST = 3.2, TARGET = [0.08, 0.5, 0];
const cams = [];
for (let i = 0; i < 8; i++) cams.push({ az: i * 45, el: 25 });
for (let i = 0; i < 4; i++) cams.push({ az: 22.5 + i * 90, el: 60 });
const r = new Renderer({ width: W, height: H });
r.quality = 'fast'; r.shading = 'gouraud'; r.fog = false;
const scene = { meshes, background: { top: [0.97, 0.97, 0.97], bottom: [0.97, 0.97, 0.97] },
  light: { direction: [0.4, 0.8, 0.5], color: [1, 1, 1], sky: [0.55, 0.55, 0.6], ground: [0.3, 0.28, 0.26] } };
const out = [];
cams.forEach((c, i) => {
  const az = c.az * Math.PI / 180, el = c.el * Math.PI / 180;
  const pos = [TARGET[0] + DIST * Math.cos(el) * Math.sin(az), TARGET[1] + DIST * Math.sin(el), TARGET[2] + DIST * Math.cos(el) * Math.cos(az)];
  const cam = new Camera({ fov: FOV, near: 0.1, far: 20, position: pos, target: TARGET });
  r.render(scene, cam);
  const n = String(i).padStart(2, '0');
  writeFileSync(`${OUT}/views/${n}.png`, encodePNG(r.pixels, W, H));
  writeFileSync(`${OUT}/views/${n}.depth`, Buffer.from(new Float32Array(r.depth).buffer));
  out.push({ file: `views/${n}.png`, az: c.az, el: c.el, position: pos, target: TARGET, fov: FOV, W, H });
});
writeFileSync(`${OUT}/cameras.json`, JSON.stringify(out, null, 1));
// ground-truth mesh as OBJ (body + handle)
let obj = '', off = 1;
for (const g of [body, handle]) {
  for (let i = 0; i < g.positions.length; i += 3) obj += `v ${g.positions[i]} ${g.positions[i + 1]} ${g.positions[i + 2]}\n`;
  for (let i = 0; i < g.indices.length; i += 3) obj += `f ${g.indices[i] + off} ${g.indices[i + 1] + off} ${g.indices[i + 2] + off}\n`;
  off += g.positions.length / 3;
}
writeFileSync(`${OUT}/mug.obj`, obj);
console.log(`${cams.length} views at ${W}x${H}, ${body.indices.length / 3 + handle.indices.length / 3} triangles`);
