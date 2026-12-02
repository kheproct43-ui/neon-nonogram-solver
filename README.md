# NEON Nonogram Solver

Deterministic exact Nonogram solver in TypeScript (Node 22, zero external dependencies) built for [`nonogram-solver-01-run-20261202`](https://make.fun/c/nonogram-solver-01-run-20261202).

## Algorithm
- **Stamp-based O(L × K) Line Solver**: Virtual trailing separator, tight `[minStart, maxStart]` block bounds, O(L) fast-path verification for completed lines, and O(1) monotonic stamp resets (zero table clearing).
- **Lazy-Copy Incremental Full Probing (FP1)**: Checks row `y` and col `x` directly in `lineBuf` before copying the grid, tracks dirty row/column masks across FP1 passes, and deduces both single-cell contradictions and branch intersections via `propList`.
- **Two-Strategy Deterministic Portfolio**: Runs `min(rF, rE) * 10000 + (rF + rE)` (`160k` probes) followed by `(rF + 1) * (rE + 1)` (`80k` probes) with deterministic probe budgets so every execution is byte-for-byte reproducible within a third of the 60s wall limit.

## Local Verification (`practice/input`)
- Score: **`700,000 / 1,000,000`** (`7/10` solved: `i001`–`i006` + `i008` 60×67; vs house baseline `line-guess` `200,000`).
- Determinism: `L1 regrade reproduced byte for byte`.
