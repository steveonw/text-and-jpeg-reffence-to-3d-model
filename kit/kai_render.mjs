// Render the carved Kai with cpu3d (vertex colours): the 8 input angles, plus a turntable (frames to stdout dir).
// node kai_render.mjs model.json outdir
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve } from 'node:path';
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CPU3D = process.env.CPU3D || resolve(ROOT, 'vendor/cpu3d');   // github.com/alparn/cpu3d at 122de8a
const load = (f) => import(pathToFileURL(resolve(CPU3D, f)).href);
const { Renderer, Mesh, Camera } = await load('src/renderer.js');
const { Geometry } = await load('src/geometry.js');
const { encodePNG } = await load('server/png.js');
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const [, , file, out] = process.argv; mkdirSync(out, { recursive: true });
const M = JSON.parse(readFileSync(file));
const geo = new Geometry(M.positions, M.indices, { colors: M.colors });
const scene = { meshes: [new Mesh(geo, { color: [1, 1, 1], specular: 0.05, doubleSided: true })],
  background: { top: [0.9, 0.9, 0.9], bottom: [0.9, 0.9, 0.9] },
  light: { direction: [0.3, 0.6, 0.8], color: [0.55, 0.55, 0.55], sky: [0.75, 0.75, 0.75], ground: [0.55, 0.55, 0.55] } };
const W = 512, H = 640, r = new Renderer({ width: W, height: H }); r.quality = 'fast'; r.shading = 'gouraud'; r.fog = false;
const shot = (deg, el, name) => {
  const a = deg * Math.PI / 180, e = el * Math.PI / 180, d = 9;
  // orthographic-like: far camera, narrow lens; angle convention matches the carving (front = +z, turning to +x)
  const cam = new Camera({ fov: 7.4, near: 1, far: 30, target: [0, 0.5, 0],
    position: [-d * Math.cos(e) * Math.sin(a), 0.5 + d * Math.sin(e), d * Math.cos(e) * Math.cos(a)] });
  r.render(scene, cam); writeFileSync(`${out}/${name}.png`, encodePNG(r.pixels, W, H));
};
for (let k = 0; k < 8; k++) shot(k * 45, 0, `view_${k * 45}`);
shot(30, 25, 'new_high'); shot(200, 10, 'new_back');
for (let i = 0; i < 72; i++) shot(i * 5, 8, `turn_${String(i).padStart(3, '0')}`);
console.log('rendered', 10 + 72, 'frames');
