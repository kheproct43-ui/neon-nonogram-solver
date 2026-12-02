import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// 0 = unknown, 1 = EMPTY (.), 2 = FILLED (#)
const MAX_N = 80;
const MAX_K = 45;
const STRIDE = MAX_N + 2;

const fwd = new Int32Array((MAX_K + 1) * STRIDE);
const bwd = new Int32Array((MAX_K + 1) * STRIDE);
const canEmpty = new Int32Array(MAX_N + 2);
const prefE = new Int32Array(MAX_N + 2);
const diffFill = new Int32Array(MAX_N + 2);
const lineBuf = new Uint8Array(MAX_N + 2);
const minStart = new Int32Array(MAX_K + 2);
const maxStart = new Int32Array(MAX_K + 2);
let stamp = 1;

const fwdW = new Float64Array((MAX_K + 1) * STRIDE);
const bwdW = new Float64Array((MAX_K + 1) * STRIDE);
const emptyW = new Float64Array(MAX_N + 2);
const wFill = new Float64Array(MAX_N + 2);
const wEmpty = new Float64Array(MAX_N + 2);
const prefLogF = new Float64Array(MAX_N + 2);
const prefZeroF = new Int32Array(MAX_N + 2);
const margOut = new Float64Array(MAX_N + 2);

interface Puzzle { w: number; h: number; rows: Int32Array[]; cols: Int32Array[]; }

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parse = (s: string) => {
    const t = s.trim();
    return t === '0' || !t ? new Int32Array(0) : Int32Array.from(t.split(/\s+/).map(Number));
  };
  const rows: Int32Array[] = [];
  for (let y = 0; y < h; y++) rows.push(parse(lines[1 + y]!));
  const cols: Int32Array[] = [];
  for (let x = 0; x < w; x++) cols.push(parse(lines[1 + h + x]!));
  return { w, h, rows, cols };
}

function checkClue(g: Uint8Array, start: number, step: number, len: number, clue: Int32Array): boolean {
  let j = 0, run = 0;
  for (let i = 0; i < len; i++) {
    const v = g[start + i * step]!;
    if (v === 0) return false;
    if (v === 2) run++;
    else if (run > 0) { if (j >= clue.length || clue[j] !== run) return false; j++; run = 0; }
  }
  if (run > 0) { if (j >= clue.length || clue[j] !== run) return false; j++; }
  return j === clue.length;
}

function verifyGrid(p: Puzzle, g: Uint8Array): boolean {
  for (let y = 0; y < p.h; y++) if (!checkClue(g, y * p.w, 1, p.w, p.rows[y]!)) return false;
  for (let x = 0; x < p.w; x++) if (!checkClue(g, x, p.w, p.h, p.cols[x]!)) return false;
  return true;
}

function setBounds(L: number, clue: Int32Array): boolean {
  const K = clue.length;
  let pos = 0;
  for (let j = 0; j < K; j++) { minStart[j] = pos; pos += clue[j]! + 1; }
  minStart[K] = pos;
  if (pos > L + 1) return false;
  pos = L + 1;
  maxStart[K] = pos;
  for (let j = K - 1; j >= 0; j--) { pos -= clue[j]! + 1; maxStart[j] = pos; }
  return true;
}

function solveLine(L: number, clue: Int32Array, unkCount: number): number {
  const K = clue.length;
  if (unkCount === 0) {
    let j = 0, run = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === 2) run++;
      else if (run > 0) { if (j >= K || clue[j] !== run) return -1; j++; run = 0; }
    }
    if (run > 0) { if (j >= K || clue[j] !== run) return -1; j++; }
    return j === K ? 0 : -1;
  }
  if (K === 0) {
    let ch = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === 2) return -1;
      if (lineBuf[i] === 0) { lineBuf[i] = 1; ch++; }
    }
    return ch;
  }

  lineBuf[L] = 1;
  prefE[0] = 0;
  for (let i = 0; i <= L; i++) prefE[i + 1] = prefE[i]! + (lineBuf[i] === 1 ? 1 : 0);
  if (!setBounds(L, clue)) return -1;

  const st = ++stamp;
  const S = L + 2;
  fwd[0] = st;
  for (let j = 0; j <= K; j++) {
    const rOff = j * S, nOff = rOff + S, b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!, iHi = j < K ? maxStart[j]! : L;
    for (let i = iLo; i <= iHi; i++) {
      if (fwd[rOff + i] !== st) continue;
      if (lineBuf[i] !== 2 && (i < iHi || j === K)) fwd[rOff + i + 1] = st;
      if (j < K && prefE[i + b] === prefE[i] && lineBuf[i + b] !== 2) fwd[nOff + i + b + 1] = st;
    }
  }
  if (fwd[K * S + L + 1] !== st) return -1;

  diffFill.fill(0, 0, L + 2);
  bwd[K * S + L + 1] = st;
  for (let j = K; j >= 0; j--) {
    const rOff = j * S, nOff = rOff + S, b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!, iHi = j < K ? maxStart[j]! : L;
    for (let i = iHi; i >= iLo; i--) {
      let ok = false;
      if (lineBuf[i] !== 2 && bwd[rOff + i + 1] === st) {
        ok = true;
        if (fwd[rOff + i] === st) canEmpty[i] = st;
      }
      if (j < K && bwd[nOff + i + b + 1] === st && prefE[i + b] === prefE[i] && lineBuf[i + b] !== 2) {
        ok = true;
        if (fwd[rOff + i] === st) {
          diffFill[i] = diffFill[i]! + 1;
          diffFill[i + b] = diffFill[i + b]! - 1;
          canEmpty[i + b] = st;
        }
      }
      if (ok) bwd[rOff + i] = st;
    }
  }

  let ch = 0, af = 0;
  for (let i = 0; i < L; i++) {
    af += diffFill[i]!;
    if (lineBuf[i] === 0) {
      const f = af > 0, e = canEmpty[i] === st;
      if (!f && !e) return -1;
      if (f !== e) { lineBuf[i] = f ? 2 : 1; ch++; }
    }
  }
  return ch;
}

function weightedMarginals(L: number, clue: Int32Array): boolean {
  const K = clue.length;
  if (K === 0) {
    for (let i = 0; i < L; i++) { if (wEmpty[i]! <= 0) return false; margOut[i] = 0; }
    return true;
  }
  wFill[L] = 0;
  wEmpty[L] = 1;
  prefZeroF[0] = 0;
  prefLogF[0] = 0;
  for (let i = 0; i <= L; i++) {
    const wf = wFill[i]!;
    prefZeroF[i + 1] = prefZeroF[i]! + (wf <= 0 ? 1 : 0);
    prefLogF[i + 1] = prefLogF[i]! + (wf <= 0 ? 0 : Math.log(wf));
  }
  if (!setBounds(L, clue)) return false;

  const S = L + 2;
  const states = (K + 1) * S;
  fwdW.fill(0, 0, states);
  bwdW.fill(0, 0, states);
  emptyW.fill(0, 0, L + 2);

  fwdW[0] = 1;
  for (let j = 0; j <= K; j++) {
    const rOff = j * S, nOff = rOff + S, b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!, iHi = j < K ? maxStart[j]! : L;
    for (let i = iLo; i <= iHi; i++) {
      const fv = fwdW[rOff + i]!;
      if (fv === 0) continue;
      const we = wEmpty[i]!;
      if (we > 0 && (i < iHi || j === K)) fwdW[rOff + i + 1] = fwdW[rOff + i + 1]! + fv * we;
      if (j < K && prefZeroF[i + b] === prefZeroF[i] && wEmpty[i + b]! > 0) {
        fwdW[nOff + i + b + 1] = fwdW[nOff + i + b + 1]! + fv * Math.exp(prefLogF[i + b]! - prefLogF[i]!) * wEmpty[i + b]!;
      }
    }
  }
  const total = fwdW[K * S + L + 1]!;
  if (!(total > 0) || !Number.isFinite(total)) return false;

  bwdW[K * S + L + 1] = 1;
  for (let j = K; j >= 0; j--) {
    const rOff = j * S, nOff = rOff + S, b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!, iHi = j < K ? maxStart[j]! : L;
    for (let i = iHi; i >= iLo; i--) {
      let bv = 0;
      const we = wEmpty[i]!, fv = fwdW[rOff + i]!;
      if (we > 0) {
        const w1 = bwdW[rOff + i + 1]!;
        if (w1 > 0) { const t = w1 * we; bv += t; if (fv > 0) emptyW[i] = emptyW[i]! + fv * t; }
      }
      if (j < K && prefZeroF[i + b] === prefZeroF[i] && wEmpty[i + b]! > 0) {
        const w2 = bwdW[nOff + i + b + 1]!;
        if (w2 > 0) {
          const t = w2 * Math.exp(prefLogF[i + b]! - prefLogF[i]!) * wEmpty[i + b]!;
          bv += t;
          if (fv > 0) emptyW[i + b] = emptyW[i + b]! + fv * t;
        }
      }
      bwdW[rOff + i] = bv;
    }
  }

  const inv = 1 / total;
  for (let i = 0; i < L; i++) {
    const pe = emptyW[i]! * inv;
    margOut[i] = pe <= 0 ? 1 : pe >= 1 ? 0 : 1 - pe;
  }
  return true;
}

class Solver {
  p: Puzzle; w: number; h: number; n: number;
  rows: Int32Array[]; cols: Int32Array[];
  dirtyR: Uint8Array; dirtyC: Uint8Array; q: Int32Array;
  qh = 0; qt = 0;
  gF: Uint8Array; gE: Uint8Array; rowTmp: Uint8Array;
  chList: Int32Array; chLen = 0; interBuf: Int32Array;
  probes = 0; maxProbes = 0; mode = 0;

  constructor(p: Puzzle) {
    this.p = p; this.w = p.w; this.h = p.h; this.n = p.w * p.h;
    this.rows = p.rows; this.cols = p.cols;
    this.dirtyR = new Uint8Array(p.h);
    this.dirtyC = new Uint8Array(p.w);
    this.q = new Int32Array((p.w + p.h) * 4);
    this.gF = new Uint8Array(this.n);
    this.gE = new Uint8Array(this.n);
    this.rowTmp = new Uint8Array(MAX_N + 2);
    this.chList = new Int32Array(this.n);
    this.interBuf = new Int32Array(this.n);
  }

  enqR(y: number) { if (!this.dirtyR[y]) { this.dirtyR[y] = 1; this.q[this.qt++] = y; if (this.qt === this.q.length) this.qt = 0; } }
  enqC(x: number) { if (!this.dirtyC[x]) { this.dirtyC[x] = 1; this.q[this.qt++] = this.h + x; if (this.qt === this.q.length) this.qt = 0; } }

  drain(g: Uint8Array, track: boolean, tr?: Uint8Array, tc?: Uint8Array): number {
    const { w, h } = this;
    let tot = 0;
    while (this.qh !== this.qt) {
      const idx = this.q[this.qh++]!;
      if (this.qh === this.q.length) this.qh = 0;
      const isRow = idx < h;
      const k = isRow ? idx : idx - h;
      if (isRow) this.dirtyR[k] = 0; else this.dirtyC[k] = 0;
      const len = isRow ? w : h, start = isRow ? k * w : k, step = isRow ? 1 : w;
      let unk = 0;
      for (let i = 0; i < len; i++) { const v = g[start + i * step]!; lineBuf[i] = v; if (v === 0) unk++; }
      const r = solveLine(len, isRow ? this.rows[k]! : this.cols[k]!, unk);
      if (r < 0) return -1;
      if (r > 0) {
        tot += r;
        if (isRow && tr) tr[k] = 1;
        if (!isRow && tc) tc[k] = 1;
        for (let i = 0; i < len; i++) {
          const v = lineBuf[i]!, p = start + i * step;
          if (g[p] !== v) {
            g[p] = v;
            if (track) this.chList[this.chLen++] = p;
            if (isRow) { if (tc) tc[i] = 1; this.enqC(i); }
            else { if (tr) tr[i] = 1; this.enqR(i); }
          }
        }
      }
    }
    return tot;
  }

  resetQ() { this.qh = 0; this.qt = 0; this.dirtyR.fill(0); this.dirtyC.fill(0); }

  propAll(g: Uint8Array): number {
    this.resetQ();
    for (let y = 0; y < this.h; y++) this.enqR(y);
    for (let x = 0; x < this.w; x++) this.enqC(x);
    return this.drain(g, false);
  }

  propCell(g: Uint8Array, pos: number, tr?: Uint8Array, tc?: Uint8Array): number {
    this.resetQ();
    const y = (pos / this.w) | 0;
    this.enqR(y); this.enqC(pos - y * this.w);
    return this.drain(g, false, tr, tc);
  }

  propList(g: Uint8Array, cells: Int32Array, cnt: number, tr?: Uint8Array, tc?: Uint8Array): number {
    this.resetQ();
    for (let i = 0; i < cnt; i++) {
      const p = cells[i]!, y = (p / this.w) | 0;
      this.enqR(y); this.enqC(p - y * this.w);
    }
    return this.drain(g, false, tr, tc);
  }

  bpPass(g: Uint8Array, mIn: Float64Array, mOut: Float64Array, bel: Float64Array | null, isRow: boolean, damp: number): boolean {
    const { w, h } = this;
    const eps = 1e-4, outer = isRow ? h : w, len = isRow ? w : h;
    for (let k = 0; k < outer; k++) {
      const start = isRow ? k * w : k, step = isRow ? 1 : w;
      let hasUnk = false;
      for (let i = 0; i < len; i++) {
        const pos = start + i * step, gv = g[pos]!;
        if (gv === 2) { wFill[i] = 1; wEmpty[i] = 0; }
        else if (gv === 1) { wFill[i] = 0; wEmpty[i] = 1; }
        else { hasUnk = true; const pIn = Math.min(1 - eps, Math.max(eps, mIn[pos]!)); wFill[i] = pIn; wEmpty[i] = 1 - pIn; }
      }
      if (!hasUnk) continue;
      if (!weightedMarginals(len, isRow ? this.rows[k]! : this.cols[k]!)) return false;
      for (let i = 0; i < len; i++) {
        const pos = start + i * step;
        if (g[pos] !== 0) continue;
        const post = Math.min(1 - eps, Math.max(eps, margOut[i]!));
        const pIn = Math.min(1 - eps, Math.max(eps, mIn[pos]!));
        const num = post / pIn;
        const msg = Math.min(1 - eps, Math.max(eps, num / (num + (1 - post) / (1 - pIn))));
        mOut[pos] = damp * mOut[pos]! + (1 - damp) * msg;
        if (bel) bel[pos] = post;
      }
    }
    return true;
  }

  runBP(g: Uint8Array, mR: Float64Array, mC: Float64Array, iters: number, damp: number): Float64Array | null {
    const bel = new Float64Array(this.n);
    for (let it = 0; it < iters; it++) {
      if (!this.bpPass(g, mC, mR, null, true, damp)) return null;
      if (!this.bpPass(g, mR, mC, bel, false, damp)) return null;
    }
    return bel;
  }

  solveBP(root: Uint8Array, damp: number, seed: number): Uint8Array | null {
    const g = new Uint8Array(root);
    const mR = new Float64Array(this.n).fill(0.5);
    const mC = new Float64Array(this.n).fill(0.5);
    if (seed > 0) {
      let s = seed | 0;
      for (let i = 0; i < this.n; i++) {
        s = (Math.imul(s, 1664525) + 1013904223) | 0;
        const r = ((s >>> 0) / 4294967296 - 0.5) * 0.14;
        mR[i] = 0.5 + r; mC[i] = 0.5 - r;
      }
    }
    let bel = this.runBP(g, mR, mC, 40, damp);
    if (!bel) return null;

    const cand = new Uint8Array(this.n);
    const checkRound = () => {
      for (let i = 0; i < this.n; i++) cand[i] = g[i] !== 0 ? g[i]! : bel![i]! >= 0.5 ? 2 : 1;
      return verifyGrid(this.p, cand) ? cand : null;
    };
    const r0 = checkRound();
    if (r0) return r0;

    for (let step = 0; step < this.n; step++) {
      let bestPos = -1, bestConf = -1, bestVal = 2, unkCnt = 0;
      for (let i = 0; i < this.n; i++) {
        if (g[i] !== 0) continue;
        unkCnt++;
        const b = bel[i]!, conf = Math.abs(b - 0.5);
        if (conf > bestConf) { bestConf = conf; bestPos = i; bestVal = b >= 0.5 ? 2 : 1; }
      }
      if (unkCnt === 0) return verifyGrid(this.p, g) ? g : null;
      if (unkCnt <= 80) return this.runFP1(g, 0, 40000);

      const save = new Uint8Array(g);
      g[bestPos] = bestVal;
      if (this.propCell(g, bestPos) < 0) {
        g.set(save);
        g[bestPos] = bestVal === 2 ? 1 : 2;
        if (this.propCell(g, bestPos) < 0) return null;
      }

      let rem = 0;
      for (let i = 0; i < this.n; i++) if (g[i] === 0) rem++;
      if (rem === 0) return verifyGrid(this.p, g) ? g : null;

      bel = this.runBP(g, mR, mC, rem < 200 ? 5 : 3, damp);
      if (!bel) return null;
      const r1 = checkRound();
      if (r1) return r1;
    }
    return null;
  }

  fastProbe(g: Uint8Array, outG: Uint8Array, pos: number, val: number, track: boolean): number {
    this.probes++;
    const { w, h } = this, y = (pos / w) | 0, x = pos - y * w, base = y * w;

    let unkR = 0;
    for (let i = 0; i < w; i++) { const v = i === x ? val : g[base + i]!; lineBuf[i] = v; if (v === 0) unkR++; }
    const rRow = solveLine(w, this.rows[y]!, unkR);
    if (rRow < 0) return -1;
    if (rRow > 0) for (let i = 0; i < w; i++) this.rowTmp[i] = lineBuf[i]!;

    let unkC = 0;
    for (let i = 0; i < h; i++) { const v = i === y ? val : g[i * w + x]!; lineBuf[i] = v; if (v === 0) unkC++; }
    const rCol = solveLine(h, this.cols[x]!, unkC);
    if (rCol < 0) return -1;
    if (rRow === 0 && rCol === 0) { if (track) this.chLen = 0; return 0; }

    outG.set(g);
    outG[pos] = val;
    this.resetQ();
    if (track) this.chLen = 0;
    let tot = 0;
    if (rRow > 0) {
      for (let i = 0; i < w; i++) {
        const v = this.rowTmp[i]!, p = base + i;
        if (outG[p] !== v) { outG[p] = v; tot++; if (track) this.chList[this.chLen++] = p; this.enqC(i); }
      }
    }
    if (rCol > 0) {
      for (let i = 0; i < h; i++) {
        const v = lineBuf[i]!, p = i * w + x;
        if (outG[p] !== v) { outG[p] = v; tot++; if (track) this.chList[this.chLen++] = p; this.enqR(i); }
      }
    }
    const rest = this.drain(outG, track);
    return rest < 0 ? -1 : tot + rest;
  }

  dfs(g: Uint8Array, initR: Uint8Array, initC: Uint8Array, pSc: Int32Array, pVal: Uint8Array): Uint8Array | null {
    if (this.probes >= this.maxProbes) return null;
    const { w, h, n, gF, gE } = this;
    const scArr = new Int32Array(pSc), vArr = new Uint8Array(pVal);
    const pr = new Uint8Array(initR), pc = new Uint8Array(initC);
    const nr = new Uint8Array(h), nc = new Uint8Array(w);

    while (true) {
      let ded = false;
      nr.fill(0); nc.fill(0);
      for (let y = 0; y < h; y++) {
        const rr = pr[y] === 1, base = y * w;
        for (let x = 0; x < w; x++) {
          if (!rr && pc[x] === 0) continue;
          const pos = base + x;
          if (g[pos] !== 0) continue;
          if (this.probes >= this.maxProbes) return null;

          const rF = this.fastProbe(g, gF, pos, 2, true);
          if (rF < 0) {
            g[pos] = 1; nr[y] = 1; nc[x] = 1;
            if (this.propCell(g, pos, nr, nc) < 0) return null;
            ded = true; continue;
          }
          const lF = this.chLen;

          const rE = this.fastProbe(g, gE, pos, 1, false);
          if (rE < 0) {
            g[pos] = 2; nr[y] = 1; nc[x] = 1;
            if (this.propCell(g, pos, nr, nc) < 0) return null;
            ded = true; continue;
          }

          if (lF > 0 && rE > 0) {
            let ic = 0;
            for (let k = 0; k < lF; k++) {
              const p = this.chList[k]!;
              if (g[p] === 0 && gF[p] === gE[p]) {
                g[p] = gF[p]!; this.interBuf[ic++] = p;
                const py = (p / w) | 0; nr[py] = 1; nc[p - py * w] = 1;
              }
            }
            if (ic > 0) {
              if (this.propList(g, this.interBuf, ic, nr, nc) < 0) return null;
              ded = true; continue;
            }
          }
          scArr[pos] = this.mode === 0 ? Math.min(rF, rE) * 10000 + (rF + rE) : (rF + 1) * (rE + 1);
          vArr[pos] = rF >= rE ? 2 : 1;
        }
      }
      if (!ded) break;
      pr.set(nr); pc.set(nc);
    }

    let best = -1, bestSc = -1, bestV = 2;
    for (let pos = 0; pos < n; pos++) {
      if (g[pos] === 0 && scArr[pos]! > bestSc) { bestSc = scArr[pos]!; best = pos; bestV = vArr[pos] || 2; }
    }
    if (best < 0) return g;

    const py = (best / w) | 0, px = best - py * w;
    for (const v of [bestV, bestV === 2 ? 1 : 2]) {
      if (this.probes >= this.maxProbes) return null;
      const b = new Uint8Array(g), tr = new Uint8Array(h), tc = new Uint8Array(w);
      b[best] = v; tr[py] = 1; tc[px] = 1;
      if (this.propCell(b, best, tr, tc) >= 0) {
        const s = this.dfs(b, tr, tc, scArr, vArr);
        if (s) return s;
      }
    }
    return null;
  }

  runFP1(root: Uint8Array, mode: number, budget: number): Uint8Array | null {
    this.mode = mode; this.probes = 0; this.maxProbes = budget;
    return this.dfs(
      new Uint8Array(root), new Uint8Array(this.h).fill(1), new Uint8Array(this.w).fill(1),
      new Int32Array(this.n), new Uint8Array(this.n).fill(2),
    );
  }

  solve(): Uint8Array {
    const root = new Uint8Array(this.n);
    if (this.propAll(root) < 0) return root;
    let unk = 0;
    for (let i = 0; i < this.n; i++) if (root[i] === 0) unk++;
    if (unk === 0) return root;

    if (unk <= 200) {
      const s = this.runFP1(root, 0, 80000);
      if (s) return s;
    }
    return (
      this.solveBP(root, 0.5, 0) ??
      this.solveBP(root, 0.7, 0) ??
      this.runFP1(root, 0, 180000) ??
      this.solveBP(root, 0.5, 12345) ??
      this.solveBP(root, 0.75, 67890) ??
      this.runFP1(root, 1, 80000) ??
      root
    );
  }
}

function formatGrid(g: Uint8Array, w: number, h: number): string {
  const lines: string[] = new Array(h);
  for (let y = 0; y < h; y++) {
    let s = '';
    const base = y * w;
    for (let x = 0; x < w; x++) s += g[base + x] === 2 ? '#' : '.';
    lines[y] = s;
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const sol = new Solver(p).solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), formatGrid(sol, p.w, p.h));
}
