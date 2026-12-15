// node r2_render.mjs job.json : render a vertex-coloured model with cpu3d from given cameras (far + narrow lens = nearly orthographic)
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve } from 'node:path';
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CPU3D = process.env.CPU3D || resolve(ROOT, 'vendor/cpu3d');   // github.com/alparn/cpu3d at 122de8a
const load = (f) => import(pathToFileURL(resolve(CPU3D, f)).href);
const { Renderer, Mesh, Camera } = await load('src/renderer.js');
const { Geometry } = await load('src/geometry.js');
const { encodePNG } = await load('server/png.js');
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';

const J = JSON.parse(readFileSync(process.argv[2])); mkdirSync(J.out, { recursive: true });
const M = JSON.parse(readFileSync(J.model));
const geo = new Geometry(M.positions, M.indices, { colors: M.colors });
const scene = { meshes: [new Mesh(geo, { color: [1, 1, 1], specular: 0.04, doubleSided: true })],
  background: { top: [0.902, 0.902, 0.902], bottom: [0.902, 0.902, 0.902] },
  light: { direction: [0.3, 0.6, 0.8], color: [0.5, 0.5, 0.5], sky: [0.78, 0.78, 0.78], ground: [0.6, 0.6, 0.6] } };
const r = new Renderer({ width: J.W, height: J.H }); r.quality = 'fast'; r.shading = 'gouraud'; r.fog = false;
for (const s of J.shots) {
  const cam = new Camera({ fov: s.fov, near: 1, far: 200, target: s.target, position: s.pos });
  r.render(scene, cam); writeFileSync(`${J.out}/${s.name}.png`, encodePNG(r.pixels, J.W, J.H));
}
console.log('rendered', J.shots.length);
