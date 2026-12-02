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

interface Puzzle {
  w: number;
  h: number;
  rows: Int32Array[];
  cols: Int32Array[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const parseClue = (s: string): Int32Array => {
    const t = s.trim();
    return t === '0' || t === '' ? new Int32Array(0) : Int32Array.from(t.split(/\s+/).map(Number));
  };
  const rows: Int32Array[] = [];
  for (let y = 0; y < h; y++) rows.push(parseClue(lines[1 + y]!));
  const cols: Int32Array[] = [];
  for (let x = 0; x < w; x++) cols.push(parseClue(lines[1 + h + x]!));
  return { w, h, rows, cols };
}

function solveLine(L: number, clue: Int32Array, unkCount: number): number {
  const K = clue.length;
  if (unkCount === 0) {
    let j = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === 2) run++;
      else if (run > 0) {
        if (j >= K || clue[j] !== run) return -1;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= K || clue[j] !== run) return -1;
      j++;
    }
    return j === K ? 0 : -1;
  }

  if (K === 0) {
    let ch = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === 2) return -1;
      if (lineBuf[i] === 0) {
        lineBuf[i] = 1;
        ch++;
      }
    }
    return ch;
  }

  lineBuf[L] = 1;
  prefE[0] = 0;
  for (let i = 0; i <= L; i++) prefE[i + 1] = prefE[i]! + (lineBuf[i] === 1 ? 1 : 0);

  let pos = 0;
  for (let j = 0; j < K; j++) {
    minStart[j] = pos;
    pos += clue[j]! + 1;
  }
  minStart[K] = pos;
  if (pos > L + 1) return -1;

  pos = L + 1;
  maxStart[K] = pos;
  for (let j = K - 1; j >= 0; j--) {
    pos -= clue[j]! + 1;
    maxStart[j] = pos;
  }

  const st = ++stamp;
  const S = L + 2;
  fwd[0] = st;
  for (let j = 0; j <= K; j++) {
    const rowOff = j * S;
    const nextOff = rowOff + S;
    const b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!;
    const iHi = j < K ? maxStart[j]! : L;
    for (let i = iLo; i <= iHi; i++) {
      if (fwd[rowOff + i] !== st) continue;
      if (lineBuf[i] !== 2 && (i < iHi || j === K)) fwd[rowOff + i + 1] = st;
      if (j < K && prefE[i + b] === prefE[i] && lineBuf[i + b] !== 2) fwd[nextOff + i + b + 1] = st;
    }
  }
  if (fwd[K * S + L + 1] !== st) return -1;

  diffFill.fill(0, 0, L + 2);
  bwd[K * S + L + 1] = st;
  for (let j = K; j >= 0; j--) {
    const rowOff = j * S;
    const nextOff = rowOff + S;
    const b = j < K ? clue[j]! : 0;
    const iLo = minStart[j]!;
    const iHi = j < K ? maxStart[j]! : L;
    for (let i = iHi; i >= iLo; i--) {
      let ok = false;
      if (lineBuf[i] !== 2 && bwd[rowOff + i + 1] === st) {
        ok = true;
        if (fwd[rowOff + i] === st) canEmpty[i] = st;
      }
      if (j < K && bwd[nextOff + i + b + 1] === st && prefE[i + b] === prefE[i] && lineBuf[i + b] !== 2) {
        ok = true;
        if (fwd[rowOff + i] === st) {
          diffFill[i] = diffFill[i]! + 1;
          diffFill[i + b] = diffFill[i + b]! - 1;
          canEmpty[i + b] = st;
        }
      }
      if (ok) bwd[rowOff + i] = st;
    }
  }

  let ch = 0;
  let af = 0;
  for (let i = 0; i < L; i++) {
    af += diffFill[i]!;
    if (lineBuf[i] === 0) {
      const f = af > 0;
      const e = canEmpty[i] === st;
      if (!f && !e) return -1;
      if (f && !e) {
        lineBuf[i] = 2;
        ch++;
      } else if (e && !f) {
        lineBuf[i] = 1;
        ch++;
      }
    }
  }
  return ch;
}

class Solver {
  w: number;
  h: number;
  n: number;
  rows: Int32Array[];
  cols: Int32Array[];
  dirtyR: Uint8Array;
  dirtyC: Uint8Array;
  q: Int32Array;
  qh = 0;
  qt = 0;
  gF: Uint8Array;
  gE: Uint8Array;
  rowTmp: Uint8Array;
  chList: Int32Array;
  chLen = 0;
  interBuf: Int32Array;
  probes = 0;
  maxProbes = 0;
  mode = 0;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.n = p.w * p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.dirtyR = new Uint8Array(p.h);
    this.dirtyC = new Uint8Array(p.w);
    this.q = new Int32Array((p.w + p.h) * 4);
    this.gF = new Uint8Array(this.n);
    this.gE = new Uint8Array(this.n);
    this.rowTmp = new Uint8Array(MAX_N + 2);
    this.chList = new Int32Array(this.n);
    this.interBuf = new Int32Array(this.n);
  }

  enqR(y: number) {
    if (!this.dirtyR[y]) {
      this.dirtyR[y] = 1;
      this.q[this.qt++] = y;
      if (this.qt === this.q.length) this.qt = 0;
    }
  }

  enqC(x: number) {
    if (!this.dirtyC[x]) {
      this.dirtyC[x] = 1;
      this.q[this.qt++] = this.h + x;
      if (this.qt === this.q.length) this.qt = 0;
    }
  }

  drainQueue(g: Uint8Array, track: boolean, tr?: Uint8Array, tc?: Uint8Array): number {
    const { w, h } = this;
    let tot = 0;
    while (this.qh !== this.qt) {
      const idx = this.q[this.qh++]!;
      if (this.qh === this.q.length) this.qh = 0;
      if (idx < h) {
        this.dirtyR[idx] = 0;
        const b = idx * w;
        let unk = 0;
        for (let x = 0; x < w; x++) {
          const v = g[b + x]!;
          lineBuf[x] = v;
          if (v === 0) unk++;
        }
        const r = solveLine(w, this.rows[idx]!, unk);
        if (r < 0) return -1;
        if (r > 0) {
          tot += r;
          if (tr) tr[idx] = 1;
          for (let x = 0; x < w; x++) {
            const v = lineBuf[x]!;
            const p = b + x;
            if (g[p] !== v) {
              g[p] = v;
              if (track) this.chList[this.chLen++] = p;
              if (tc) tc[x] = 1;
              this.enqC(x);
            }
          }
        }
      } else {
        const x = idx - h;
        this.dirtyC[x] = 0;
        let unk = 0;
        for (let y = 0; y < h; y++) {
          const v = g[y * w + x]!;
          lineBuf[y] = v;
          if (v === 0) unk++;
        }
        const r = solveLine(h, this.cols[x]!, unk);
        if (r < 0) return -1;
        if (r > 0) {
          tot += r;
          if (tc) tc[x] = 1;
          for (let y = 0; y < h; y++) {
            const v = lineBuf[y]!;
            const p = y * w + x;
            if (g[p] !== v) {
              g[p] = v;
              if (track) this.chList[this.chLen++] = p;
              if (tr) tr[y] = 1;
              this.enqR(y);
            }
          }
        }
      }
    }
    return tot;
  }

  propAll(g: Uint8Array): number {
    this.qh = 0;
    this.qt = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    for (let y = 0; y < this.h; y++) this.enqR(y);
    for (let x = 0; x < this.w; x++) this.enqC(x);
    return this.drainQueue(g, false);
  }

  propCell(g: Uint8Array, pos: number, tr?: Uint8Array, tc?: Uint8Array): number {
    this.qh = 0;
    this.qt = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    const y = (pos / this.w) | 0;
    this.enqR(y);
    this.enqC(pos - y * this.w);
    return this.drainQueue(g, false, tr, tc);
  }

  propList(g: Uint8Array, cells: Int32Array, cnt: number, tr?: Uint8Array, tc?: Uint8Array): number {
    this.qh = 0;
    this.qt = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    for (let i = 0; i < cnt; i++) {
      const p = cells[i]!;
      const y = (p / this.w) | 0;
      this.enqR(y);
      this.enqC(p - y * this.w);
    }
    return this.drainQueue(g, false, tr, tc);
  }

  fastProbe(g: Uint8Array, outG: Uint8Array, pos: number, val: number, track: boolean): number {
    this.probes++;
    const { w, h } = this;
    const y = (pos / w) | 0;
    const x = pos - y * w;
    const base = y * w;

    let unkR = 0;
    for (let i = 0; i < w; i++) {
      const v = i === x ? val : g[base + i]!;
      lineBuf[i] = v;
      if (v === 0) unkR++;
    }
    const rRow = solveLine(w, this.rows[y]!, unkR);
    if (rRow < 0) return -1;
    if (rRow > 0) for (let i = 0; i < w; i++) this.rowTmp[i] = lineBuf[i]!;

    let unkC = 0;
    for (let i = 0; i < h; i++) {
      const v = i === y ? val : g[i * w + x]!;
      lineBuf[i] = v;
      if (v === 0) unkC++;
    }
    const rCol = solveLine(h, this.cols[x]!, unkC);
    if (rCol < 0) return -1;
    if (rRow === 0 && rCol === 0) {
      if (track) this.chLen = 0;
      return 0;
    }

    outG.set(g);
    outG[pos] = val;
    this.qh = 0;
    this.qt = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    if (track) this.chLen = 0;
    let tot = 0;

    if (rRow > 0) {
      for (let i = 0; i < w; i++) {
        const v = this.rowTmp[i]!;
        const p = base + i;
        if (outG[p] !== v) {
          outG[p] = v;
          tot++;
          if (track) this.chList[this.chLen++] = p;
          this.enqC(i);
        }
      }
    }
    if (rCol > 0) {
      for (let i = 0; i < h; i++) {
        const v = lineBuf[i]!;
        const p = i * w + x;
        if (outG[p] !== v) {
          outG[p] = v;
          tot++;
          if (track) this.chList[this.chLen++] = p;
          this.enqR(i);
        }
      }
    }
    const rest = this.drainQueue(outG, track);
    return rest < 0 ? -1 : tot + rest;
  }

  dfs(g: Uint8Array, initR: Uint8Array, initC: Uint8Array, pSc: Int32Array, pVal: Uint8Array): Uint8Array | null {
    if (this.probes >= this.maxProbes) return null;
    const { w, h, n, gF, gE } = this;
    const scArr = new Int32Array(pSc);
    const vArr = new Uint8Array(pVal);
    const pr = new Uint8Array(initR);
    const pc = new Uint8Array(initC);
    const nr = new Uint8Array(h);
    const nc = new Uint8Array(w);

    while (true) {
      let ded = false;
      nr.fill(0);
      nc.fill(0);
      for (let y = 0; y < h; y++) {
        const rr = pr[y] === 1;
        const base = y * w;
        for (let x = 0; x < w; x++) {
          if (!rr && pc[x] === 0) continue;
          const pos = base + x;
          if (g[pos] !== 0) continue;
          if (this.probes >= this.maxProbes) return null;

          const rF = this.fastProbe(g, gF, pos, 2, true);
          if (rF < 0) {
            g[pos] = 1;
            nr[y] = 1;
            nc[x] = 1;
            if (this.propCell(g, pos, nr, nc) < 0) return null;
            ded = true;
            continue;
          }
          const lF = this.chLen;

          const rE = this.fastProbe(g, gE, pos, 1, false);
          if (rE < 0) {
            g[pos] = 2;
            nr[y] = 1;
            nc[x] = 1;
            if (this.propCell(g, pos, nr, nc) < 0) return null;
            ded = true;
            continue;
          }

          if (lF > 0 && rE > 0) {
            let ic = 0;
            for (let k = 0; k < lF; k++) {
              const p = this.chList[k]!;
              if (g[p] === 0 && gF[p] === gE[p]) {
                g[p] = gF[p]!;
                this.interBuf[ic++] = p;
                const py = (p / w) | 0;
                nr[py] = 1;
                nc[p - py * w] = 1;
              }
            }
            if (ic > 0) {
              if (this.propList(g, this.interBuf, ic, nr, nc) < 0) return null;
              ded = true;
              continue;
            }
          }

          scArr[pos] = this.mode === 0 ? Math.min(rF, rE) * 10000 + (rF + rE) : (rF + 1) * (rE + 1);
          vArr[pos] = this.mode === 2 ? (rF < rE ? 2 : 1) : (rF >= rE ? 2 : 1);
        }
      }
      if (!ded) break;
      pr.set(nr);
      pc.set(nc);
    }

    let best = -1;
    let bestSc = -1;
    let bestV = 2;
    for (let pos = 0; pos < n; pos++) {
      if (g[pos] === 0 && scArr[pos]! > bestSc) {
        bestSc = scArr[pos]!;
        best = pos;
        bestV = vArr[pos] || 2;
      }
    }
    if (best < 0) return g;

    const py = (best / w) | 0;
    const px = best - py * w;
    for (const v of [bestV, bestV === 2 ? 1 : 2]) {
      if (this.probes >= this.maxProbes) return null;
      const b = new Uint8Array(g);
      const tr = new Uint8Array(h);
      const tc = new Uint8Array(w);
      b[best] = v;
      tr[py] = 1;
      tc[px] = 1;
      if (this.propCell(b, best, tr, tc) >= 0) {
        const s = this.dfs(b, tr, tc, scArr, vArr);
        if (s) return s;
      }
    }
    return null;
  }

  solve(budgets: number[]): Uint8Array {
    const root = new Uint8Array(this.n);
    if (this.propAll(root) < 0) return root;
    const allR = new Uint8Array(this.h).fill(1);
    const allC = new Uint8Array(this.w).fill(1);
    for (let m = 0; m < budgets.length; m++) {
      this.mode = m;
      this.probes = 0;
      this.maxProbes = budgets[m]!;
      const sol = this.dfs(new Uint8Array(root), allR, allC, new Int32Array(this.n), new Uint8Array(this.n).fill(2));
      if (sol) return sol;
    }
    return root;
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
  const sol = new Solver(p).solve([160000, 80000]);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), formatGrid(sol, p.w, p.h));
}
