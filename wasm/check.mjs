// The browser build against the native one, byte for byte.
//
//     cargo build --release && wasm/build.sh
//     node wasm/check.mjs [CASES] [SEED]
//
// Random gaits, routes and scenes go through both. Fails on any clip that
// differs by more than the last decimals, and says how many differ at all.
import { execFile } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';

const root = new URL('..', import.meta.url).pathname;
const native = join(root, 'target/release/ajian-motion');
const wasm = readFileSync(join(root, 'wasm/target/wasm32-unknown-unknown/release/ajian_motion_wasm.wasm'));
const openEngine = new Function(`${readFileSync(join(root, 'wasm/engine.js'), 'utf8')}; return openEngine;`)();
const [cases, first] = [Number(process.argv[2] || 120), Number(process.argv[3] || 1)];
const CLOSE = { gait: 2e-6, route: 2e-6, scene: 1e-9 }; // gaits and routes are written to 1e-6

function random(seed) { // mulberry32
  return () => {
    seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function request(seed) {
  const r = random(seed), between = (a, b, places = 2) => Number((a + r() * (b - a)).toFixed(places));
  const kind = ['gait', 'route', 'scene'][seed % 3];
  if (kind === 'gait') {
    const [gait, lo, hi] = [['walk', .85, 1.48], ['run', 1.92, 4.05], ['sprint', 4.1, 6.2]][r() * 3 | 0];
    return { kind, ask: { gait, speed: between(lo, hi), seconds: between(1.5, 9), turn: between(-120, 120, 0), seed: r() * 9999 | 0 } };
  }
  if (kind === 'route') {
    const [a, b, turn] = [between(.9, 1.5), between(2, 3.6), between(-70, 70, 0)];
    return { kind, ask: { route: { levels: [[0, .4], [a, between(1.2, 1.8)], [b, between(1, 2)], [0, .9]], turns: [[0, 0], [.2, 0], [.6, turn], [1, turn]], seed: r() * 9999 | 0 } } };
  }
  const events = [{ kind: 'look', at: between(.2, 1), duration: between(1.2, 2), yaw: between(-40, 40, 0), pitch: between(-10, 10, 0), roll: 0 },
    { kind: 'nod', at: between(3, 3.4), duration: .9, cycles: 1, amount: between(4, 9) }];
  if (r() < .5) events.unshift({ kind: 'walk', at: .4, duration: between(1.8, 2.4), count: 3, stride: between(.3, .45), side: r() < .5 ? 'left' : 'right' });
  return { kind, ask: { scene: { label: 'Check', seconds: 5, events } } };
}
function furthest(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b);
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const keys = Object.keys(a);
    if (keys.join() !== Object.keys(b).join()) return Infinity;
    return keys.reduce((worst, k) => Math.max(worst, furthest(a[k], b[k])), 0);
  }
  return a === b ? 0 : Infinity;
}

const engine = await openEngine(wasm);
const folder = mkdtempSync(join(tmpdir(), 'ajian_wasm_'));
const run = promisify(execFile), tally = {};
let failed = 0;
async function one(seed) {
  const { kind, ask } = request(seed), out = join(folder, `${seed}.json`), recipe = join(folder, `${seed}.in.json`);
  let argv;
  if (kind === 'gait') argv = ['--example', ask.gait, ...['speed', 'seconds', 'turn', 'seed'].flatMap(k => [`--${k}`, `${ask[k]}`])];
  else { writeFileSync(recipe, JSON.stringify(ask[kind])); argv = [`--${kind}`, recipe]; }
  const theirs = await run(native, [...argv, '--out', out]).then(() => readFileSync(out, 'utf8'), () => null);
  const start = performance.now(), { clip, refusal } = engine(ask), took = performance.now() - start;
  const row = tally[kind] ??= { cases: 0, refused: 0, identical: 0, close: 0, worst: 0, times: [] };
  row.cases++;
  if (theirs === null || clip === undefined) {
    if ((theirs === null) === (clip === undefined)) row.refused++;
    else { failed++; console.log(`seed ${seed}: only one side refused (${refusal})`, JSON.stringify(ask)); }
    return;
  }
  row.times.push(took);
  if (theirs === clip) { row.identical++; return; }
  const far = furthest(JSON.parse(theirs), JSON.parse(clip));
  row.worst = Math.max(row.worst, far);
  if (far <= CLOSE[kind]) row.close++;
  else { failed++; console.log(`seed ${seed}: ${far} apart`, JSON.stringify(ask)); }
}
try {
  let next = first;
  await Promise.all(Array.from({ length: Math.min(4, availableParallelism()) }, async () => {
    while (next < first + cases) await one(next++);
  }));
} finally { rmSync(folder, { recursive: true }); }
for (const [kind, { times, ...row }] of Object.entries(tally)) {
  times.sort((a, b) => a - b);
  console.log(kind.padEnd(6), row, `median ${times[times.length >> 1]?.toFixed(1)} ms`);
}
process.exit(failed ? 1 : 0);
