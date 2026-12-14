// node tools/test/test_facespace.mjs  — compares js/facespace.js with the numpy reference.
import { readFileSync } from 'node:fs';
import { FaceSpace, similarity } from '../../js/facespace.js';
const meta = JSON.parse(readFileSync('data/facespace.json', 'utf8'));
const bin = readFileSync('data/facespace.bin');
const fs = new FaceSpace(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const ref = JSON.parse(readFileSync('tools/.cache/ref_analysis.json', 'utf8'));
let worst = { S: 0, Nn: 0, z: 0, feat: 0, pose: 0 };
for (const r of ref) {
  const a = fs.analyze(r.points, r.blend);
  const maxdiff = (u, v) => u.reduce((m, x, k) => Math.max(m, Math.abs(x - v[k])), 0);
  worst.S = Math.max(worst.S, maxdiff(Array.from(a.S), r.S));
  worst.Nn = Math.max(worst.Nn, maxdiff(Array.from(a.Nn), r.Nn));
  worst.z = Math.max(worst.z, maxdiff(Array.from(a.z), r.z));
  worst.pose = Math.max(worst.pose, Math.abs(a.yaw - r.yaw), Math.abs(a.pitch - r.pitch));
  for (const f of a.feats) worst.feat = Math.max(worst.feat, Math.abs(f.value - r.feats[f.id]) / Math.abs(r.feats[f.id] || 1));
  const top = [...a.feats].sort((x, y) => Math.abs(y.z) - Math.abs(x.z)).slice(0, 3);
  console.log(`face ${r.i}: yaw ${(a.yaw * 57.3).toFixed(1)} pitch ${(a.pitch * 57.3).toFixed(1)} distinct ${(a.distinctPct * 100).toFixed(0)}%  top: ` +
    top.map((f) => `${f.label} ${(f.pct * 100).toFixed(0)}%`).join(', '));
  // Identity caricature at 1 must reproduce the input image points.
  const same = fs.caricature(a, { identity: 1, expression: 1 });
  const err = same.reduce((m, p, l) => Math.max(m, Math.hypot(p[0] - r.points[l][0], p[1] - r.points[l][1])), 0);
  if (err > 1e-6) throw new Error(`round trip error ${err}`);
}
// Similarity on a known transform.
const ang = 0.4, c = Math.cos(ang), s = Math.sin(ang);
const A = Array.from({ length: 12 }, (_, i) => [Math.sin(i * 1.3), Math.cos(i * 0.7), Math.sin(i * 2.1)]);
const Bp = A.map(([x, y, z]) => [2 * (c * x - s * z) + 1, 2 * y - 3, 2 * (s * x + c * z) + 0.5]);
const T = similarity(A, Bp, A.length);
console.log('similarity check s =', T.s.toFixed(6), 'R00 =', T.R[0].toFixed(6), 'expected', 2, c.toFixed(6));
console.log('max abs differences vs numpy:', JSON.stringify(worst));
const ok = worst.S < 1e-4 && worst.Nn < 1e-4 && worst.z < 1e-3 && worst.feat < 1e-4 && worst.pose < 1e-6 && Math.abs(T.s - 2) < 1e-9;
console.log(ok ? 'PASS' : 'FAIL'); process.exit(ok ? 0 : 1);
