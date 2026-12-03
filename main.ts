// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Pipeline per puzzle: exact line propagation -> belief propagation (cavity
// messages over a compact line automaton) -> confident fixing + DFS ->
// Divide-and-Concur (RRR) with decaying step from the BP beliefs.
// All budgets are work-based (iterations / nodes), never clock-based, so two
// executions produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function buildLine(clue) {
  const k = clue.length;
  let S = 1;
  for (const c of clue) S += c + 1;
  const stay0 = new Uint8Array(S), to1 = new Uint8Array(S), to0 = new Uint8Array(S);
  let s = 0;
  for (let j = 0; j < k; j++) {
    const c = clue[j];
    stay0[s] = 1; to1[s] = 1; s++;
    for (let r = 1; r < c; r++) { to1[s] = 1; s++; }
    if (c >= 1) { to0[s] = 1; s++; }
  }
  stay0[s] = 1;
  return { S, stay0, to1, to0, clue };
}

// Forward-backward marginals of one line under per-cell priors p.
// Returns m (P(cell filled)) or null when no arrangement fits.
function marginals(p, line, alpha, beta, m) {
  const L = p.length, { S, stay0, to1, to0, clue } = line;
  if (clue.length === 0) { m.fill(0); return m; }
  alpha.fill(0, 0, (L + 1) * S); beta.fill(0, 0, (L + 1) * S);
  alpha[0] = 1;
  for (let pos = 0; pos < L; pos++) {
    const pv = p[pos], qv = 1 - pv, base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (!a) continue;
      if (stay0[s]) alpha[nb + s] += a * qv;
      if (s + 1 < S) {
        if (to1[s]) alpha[nb + s + 1] += a * pv;
        if (to0[s]) alpha[nb + s + 1] += a * qv;
      }
    }
    let sum = 0; for (let s = 0; s < S; s++) sum += alpha[nb + s];
    if (sum === 0) return null;
    for (let s = 0; s < S; s++) alpha[nb + s] /= sum;
  }
  if (alpha[L * S + S - 1] + alpha[L * S + S - 2] === 0) return null;
  beta[L * S + S - 1] = 1; beta[L * S + S - 2] = 1;
  for (let pos = L - 1; pos >= 0; pos--) {
    const pv = p[pos], qv = 1 - pv, base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let t = 0;
      if (stay0[s]) t += qv * beta[nb + s];
      if (s + 1 < S) {
        if (to1[s]) t += pv * beta[nb + s + 1];
        if (to0[s]) t += qv * beta[nb + s + 1];
      }
      beta[base + s] = t;
    }
    let sum = 0; for (let s = 0; s < S; s++) sum += beta[base + s];
    if (sum === 0) return null;
    for (let s = 0; s < S; s++) beta[base + s] /= sum;
  }
  for (let pos = 0; pos < L; pos++) {
    const pv = p[pos], qv = 1 - pv, base = pos * S, nb = (pos + 1) * S;
    let num = 0, den = 0;
    for (let s = 0; s < S; s++) {
      const a = alpha[base + s]; if (!a) continue;
      if (stay0[s]) den += a * qv * beta[nb + s];
      if (s + 1 < S) {
        if (to1[s]) { const t = a * pv * beta[nb + s + 1]; den += t; num += t; }
        if (to0[s]) den += a * qv * beta[nb + s + 1];
      }
    }
    m[pos] = den > 0 ? num / den : pv;
  }
  return m;
}

const clamp = (x) => Math.min(0.9999, Math.max(0.0001, x));
const odds = (p) => p / (1 - p);
const prob = (o) => o / (1 + o);

class Solver {
  constructor(puz) {
    this.puz = puz; this.W = puz.width; this.H = puz.height; this.N = this.W * this.H;
    this.rowLines = puz.rows.map(buildLine);
    this.colLines = puz.cols.map(buildLine);
    const maxL = Math.max(this.W, this.H);
    let maxS = 0; for (const l of [...this.rowLines, ...this.colLines]) maxS = Math.max(maxS, l.S);
    this.maxL = maxL; this.maxS = maxS;
    this.alpha = new Float64Array((maxL + 1) * maxS);
    this.beta = new Float64Array((maxL + 1) * maxS);
    this.tmpP = new Float64Array(maxL);
    this.tmpM = new Float64Array(maxL);
    this.nodes = 0;
  }
  // Exact propagation: repeatedly force cells every line arrangement agrees on.
  // fixed: Int8Array, -1 unknown, 0 empty, 1 filled. Returns solved/stuck/contradiction.
  propagate(fixed, dirtyRows = null, dirtyCols = null) {
    const { W, H } = this;
    const rd = dirtyRows ? dirtyRows.slice() : new Uint8Array(H).fill(1);
    const cd = dirtyCols ? dirtyCols.slice() : new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let r = 0; r < H; r++) {
        if (!rd[r]) continue; rd[r] = 0;
        for (let c = 0; c < W; c++) { const f = fixed[r * W + c]; this.tmpP[c] = f < 0 ? 0.5 : f; }
        const m = marginals(this.tmpP.subarray(0, W), this.rowLines[r], this.alpha, this.beta, this.tmpM);
        if (!m) return 'contradiction';
        for (let c = 0; c < W; c++) {
          const i = r * W + c; if (fixed[i] >= 0) continue;
          if (m[c] < 1e-9) { fixed[i] = 0; cd[c] = 1; more = true; }
          else if (m[c] > 1 - 1e-9) { fixed[i] = 1; cd[c] = 1; more = true; }
        }
      }
      for (let c = 0; c < W; c++) {
        if (!cd[c]) continue; cd[c] = 0;
        for (let r = 0; r < H; r++) { const f = fixed[r * W + c]; this.tmpP[r] = f < 0 ? 0.5 : f; }
        const m = marginals(this.tmpP.subarray(0, H), this.colLines[c], this.alpha, this.beta, this.tmpM);
        if (!m) return 'contradiction';
        for (let r = 0; r < H; r++) {
          const i = r * W + c; if (fixed[i] >= 0) continue;
          if (m[r] < 1e-9) { fixed[i] = 0; rd[r] = 1; more = true; }
          else if (m[r] > 1 - 1e-9) { fixed[i] = 1; rd[r] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < fixed.length; i++) if (fixed[i] < 0) return 'stuck';
    return 'solved';
  }
  // Belief propagation with cavity messages. A = col->cell, B = row->cell.
  runBP(A, B, fixed, iters, damp = 0.7) {
    const { W, H, N } = this;
    const newB = new Float64Array(N), newA = new Float64Array(N);
    for (let it = 0; it < iters; it++) {
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) { const i = r * W + c; this.tmpP[c] = fixed[i] >= 0 ? fixed[i] : A[i]; }
        const m = marginals(this.tmpP.subarray(0, W), this.rowLines[r], this.alpha, this.beta, this.tmpM);
        if (!m) return null;
        for (let c = 0; c < W; c++) { const i = r * W + c; newB[i] = fixed[i] >= 0 ? fixed[i] : prob(odds(clamp(m[c])) / odds(clamp(A[i]))); }
      }
      for (let i = 0; i < N; i++) B[i] = fixed[i] >= 0 ? fixed[i] : clamp((1 - damp) * B[i] + damp * newB[i]);
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) { const i = r * W + c; this.tmpP[r] = fixed[i] >= 0 ? fixed[i] : B[i]; }
        const m = marginals(this.tmpP.subarray(0, H), this.colLines[c], this.alpha, this.beta, this.tmpM);
        if (!m) return null;
        for (let r = 0; r < H; r++) { const i = r * W + c; newA[i] = fixed[i] >= 0 ? fixed[i] : prob(odds(clamp(m[r])) / odds(clamp(B[i]))); }
      }
      for (let i = 0; i < N; i++) A[i] = fixed[i] >= 0 ? fixed[i] : clamp((1 - damp) * A[i] + damp * newA[i]);
    }
    const p = new Float64Array(N);
    for (let i = 0; i < N; i++) p[i] = fixed[i] >= 0 ? fixed[i] : prob(odds(A[i]) * odds(B[i]));
    return p;
  }
  // DFS with dirty-only propagation. fixed must already be propagated.
  dfsFast(fixed, belief, budget) {
    if (this.nodes > budget) return null;
    this.nodes++;
    const { W, H } = this;
    let bestCount = 1e9, bestIsRow = true, bestIdx = -1;
    for (let r = 0; r < H; r++) { let n = 0; for (let c = 0; c < W; c++) if (fixed[r * W + c] < 0) n++; if (n > 0 && n < bestCount) { bestCount = n; bestIsRow = true; bestIdx = r; } }
    for (let c = 0; c < W; c++) { let n = 0; for (let r = 0; r < H; r++) if (fixed[r * W + c] < 0) n++; if (n > 0 && n < bestCount) { bestCount = n; bestIsRow = false; bestIdx = c; } }
    if (bestIdx < 0) return fixed;
    let cell = -1, bestUnc = 1e9;
    if (bestIsRow) { for (let c = 0; c < W; c++) { const i = bestIdx * W + c; if (fixed[i] < 0) { const u = Math.abs((belief ? belief[i] : 0.5) - 0.5); if (u < bestUnc) { bestUnc = u; cell = i; } } } }
    else { for (let r = 0; r < H; r++) { const i = r * W + bestIdx; if (fixed[i] < 0) { const u = Math.abs((belief ? belief[i] : 0.5) - 0.5); if (u < bestUnc) { bestUnc = u; cell = i; } } } }
    const pref = belief ? (belief[cell] > 0.5 ? 1 : 0) : 1;
    for (const v of [pref, 1 - pref]) {
      const copy = fixed.slice(); copy[cell] = v;
      const dr = new Uint8Array(H); dr[(cell / W) | 0] = 1;
      const dc = new Uint8Array(W); dc[cell % W] = 1;
      const st = this.propagate(copy, dr, dc);
      if (st === 'contradiction') continue;
      if (st === 'solved') return copy;
      const res = this.dfsFast(copy, belief, budget);
      if (res) return res;
      if (this.nodes > budget) return null;
    }
    return null;
  }
}

// Max-weight line projection (closest clue-satisfying binary line to v).
function projectLine(v, line, out, dp, ch) {
  const L = v.length, { S, stay0, to1, to0, clue } = line;
  if (clue.length === 0) { out.fill(0); return; }
  dp.fill(-1e18, 0, (L + 1) * S); dp[0] = 0;
  for (let pos = 0; pos < L; pos++) {
    const w = 2 * v[pos] - 1, base = pos * S, nb = (pos + 1) * S;
    for (let s = 0; s < S; s++) dp[nb + s] = -1e18;
    for (let s = 0; s < S; s++) {
      const a = dp[base + s]; if (a < -1e17) continue;
      if (stay0[s]) { if (a > dp[nb + s]) { dp[nb + s] = a; ch[nb + s] = 0; } }
      if (s + 1 < S) {
        if (to1[s]) { const val = a + w; if (val > dp[nb + s + 1]) { dp[nb + s + 1] = val; ch[nb + s + 1] = 1; } }
        if (to0[s]) { if (a > dp[nb + s + 1]) { dp[nb + s + 1] = a; ch[nb + s + 1] = 0; } }
      }
    }
  }
  let s = dp[L * S + S - 1] >= dp[L * S + S - 2] ? S - 1 : S - 2;
  for (let pos = L - 1; pos >= 0; pos--) {
    const c = ch[(pos + 1) * S + s]; out[pos] = c;
    const base = pos * S; let found = false;
    if (c === 0 && stay0[s] && Math.abs(dp[base + s] - dp[(pos + 1) * S + s]) < 1e-9) { found = true; }
    else if (s > 0) {
      const ps = s - 1;
      if (c === 1 && to1[ps] && Math.abs(dp[base + ps] + (2 * v[pos] - 1) - dp[(pos + 1) * S + s]) < 1e-9) { s = ps; found = true; }
      else if (c === 0 && to0[ps] && Math.abs(dp[base + ps] - dp[(pos + 1) * S + s]) < 1e-9) { s = ps; found = true; }
    }
    if (!found) { if (c === 1) s = s - 1; else if (!stay0[s]) s = s - 1; }
  }
}

// Divide-and-Concur (RRR) with decaying step. Returns {grid, itersUsed, minDiff}.
function solveRRR(solver, puz, x0, maxIter, beta0, betaScale) {
  const W = puz.width, H = puz.height, N = W * H;
  const maxL = solver.maxL, maxS = solver.maxS;
  const dp = new Float64Array((maxL + 1) * maxS), ch = new Int8Array((maxL + 1) * maxS);
  const lineV = new Float64Array(maxL), lineO = new Int8Array(maxL);
  const x = Float64Array.from(x0), a = new Int8Array(N), b = new Int8Array(N), y = new Float64Array(N);
  let minDiff = 1e9, bestA = null;
  for (let iter = 0; iter < maxIter; iter++) {
    for (let r = 0; r < H; r++) { for (let c = 0; c < W; c++) lineV[c] = x[r * W + c]; projectLine(lineV.subarray(0, W), solver.rowLines[r], lineO.subarray(0, W), dp, ch); for (let c = 0; c < W; c++) a[r * W + c] = lineO[c]; }
    for (let i = 0; i < N; i++) y[i] = 2 * a[i] - x[i];
    for (let c = 0; c < W; c++) { for (let r = 0; r < H; r++) lineV[r] = y[r * W + c]; projectLine(lineV.subarray(0, H), solver.colLines[c], lineO.subarray(0, H), dp, ch); for (let r = 0; r < H; r++) b[r * W + c] = lineO[r]; }
    let diff = 0; for (let i = 0; i < N; i++) if (a[i] !== b[i]) diff++;
    if (diff < minDiff) { minDiff = diff; bestA = a.slice(); }
    if (diff === 0) return { grid: a.slice(), itersUsed: iter + 1, minDiff: 0 };
    const beta = beta0 / (1 + iter / betaScale);
    for (let i = 0; i < N; i++) x[i] += beta * (b[i] - a[i]);
  }
  return { grid: bestA, itersUsed: maxIter, minDiff };
}

function lineClueOf(cells) {
  const out = []; let run = 0;
  for (const c of cells) { if (c) run++; else if (run > 0) { out.push(run); run = 0; } }
  if (run > 0) out.push(run);
  return out;
}
function verifyGrid(puz, g) {
  const { width: W, height: H } = puz;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < H; r++) { const row = []; for (let c = 0; c < W; c++) row.push(g[r * W + c]); if (!same(lineClueOf(row), puz.rows[r])) return false; }
  for (let c = 0; c < W; c++) { const col = []; for (let r = 0; r < H; r++) col.push(g[r * W + c]); if (!same(lineClueOf(col), puz.cols[c])) return false; }
  return true;
}

// Shared work budgets across the whole set (work units, never clock).
let rrrItersLeft = 2500;
let dfsNodesLeft = 2000;

function solvePuzzle(puz) {
  const W = puz.width, H = puz.height, N = W * H;
  const solver = new Solver(puz);
  const fixed0 = new Int8Array(N).fill(-1);
  let st = solver.propagate(fixed0);
  if (st === 'solved') return fixed0;
  const A = new Float64Array(N).fill(0.5), B = new Float64Array(N).fill(0.5);
  const belief = st === 'contradiction' ? null : solver.runBP(A, B, fixed0, 50, 0.7);
  if (!belief) {
    const g = new Int8Array(N); for (let i = 0; i < N; i++) g[i] = fixed0[i] > 0 ? 1 : 0;
    return g;
  }
  const fixed = fixed0.slice();
  for (let i = 0; i < N; i++) if (fixed[i] < 0) { if (belief[i] > 0.99) fixed[i] = 1; else if (belief[i] < 0.01) fixed[i] = 0; }
  st = solver.propagate(fixed);
  if (st === 'solved') return fixed;
  if (st === 'stuck' && dfsNodesLeft > 0) {
    solver.nodes = 0;
    const res = solver.dfsFast(fixed.slice(), belief, Math.min(400, dfsNodesLeft));
    dfsNodesLeft -= solver.nodes;
    if (res) return res;
  }
  let best = null, bestDiff = 1e9;
  if (rrrItersLeft > 0) {
    const r1 = solveRRR(solver, puz, belief, Math.min(3000, rrrItersLeft), 0.3, 400);
    rrrItersLeft -= r1.itersUsed;
    if (r1.minDiff === 0) return r1.grid;
    best = r1.grid; bestDiff = r1.minDiff;
  }
  if (rrrItersLeft > 500) {
    const r2 = solveRRR(solver, puz, belief, Math.min(3000, rrrItersLeft), 0.5, 200);
    rrrItersLeft -= r2.itersUsed;
    if (r2.minDiff === 0) return r2.grid;
    if (r2.minDiff < bestDiff) { best = r2.grid; bestDiff = r2.minDiff; }
  }
  if (best && verifyGrid(puz, best)) return best;
  if (best) return best;
  const g = new Int8Array(N);
  for (let i = 0; i < N; i++) g[i] = fixed0[i] >= 0 ? fixed0[i] : (belief[i] > 0.5 ? 1 : 0);
  return g;
}

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim());
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const parseClue = (s) => {
    if (!s) return [];
    const nums = s.split(/\s+/).map(Number);
    return nums.length === 1 && nums[0] === 0 ? [] : nums;
  };
  const rows = [], cols = [];
  for (let i = 0; i < height; i++) rows.push(parseClue(lines[1 + i] ?? ''));
  for (let i = 0; i < width; i++) cols.push(parseClue(lines[1 + height + i] ?? ''));
  return { width, height, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solvePuzzle(puz);
  const rows = [];
  for (let r = 0; r < puz.height; r++) {
    let row = '';
    for (let c = 0; c < puz.width; c++) row += g[r * puz.width + c] ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
