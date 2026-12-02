// Nonogram solver: exact line deduction by dynamic programming, constraint propagation to a
// fixed point, singleton probing, and depth-first search on top. All budgets are deterministic
// work counts (cells processed by the line solver), never the clock, so two runs on the same
// input produce byte-identical output.
//
// A grid is an Int8Array of width*height cells, row-major: 0 unknown, 1 filled, 2 empty.
// A puzzle is {width, height, rows, cols}: rows/cols are arrays of block-length arrays.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

/** Parse puzzle.txt's text: "<w> <h>", then height row clues, then width column clues ("0" = none). */
export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** solution.txt's text for a grid: one line a row, '#' filled, '.' otherwise. */
export function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    const base = y * W;
    for (let x = 0; x < W; x++) row += grid[base + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/** Whether a complete grid satisfies every clue (used to confirm a search result). */
export function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineOk = (get, len, clue) => {
    let ci = 0, run = 0;
    for (let i = 0; i < len; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++; run = 0;
      }
    }
    if (run > 0) {
      if (ci >= clue.length || clue[ci] !== run) return false;
      ci++;
    }
    return ci === clue.length;
  };
  for (let y = 0; y < H; y++) if (!lineOk((x) => grid[y * W + x], W, rows[y])) return false;
  for (let x = 0; x < W; x++) if (!lineOk((y) => grid[y * W + x], H, cols[x])) return false;
  return true;
}

// ------------------------------------------------------------------ line solving by DP
// Scratch buffers, sized for the largest line this competition draws (70 cells, at most 35
// blocks). Line solving is never re-entrant, so one shared set of buffers serves every call.

const MAXL = 72;
const MAXK = 37;
const prefE = new Int16Array(MAXL + 1); // prefE[i]: EMPTY cells in [0, i)
const prefF = new Int16Array(MAXL + 1); // prefF[i]: FILLED cells in [0, i)
const fwd = new Uint8Array(MAXK * (MAXL + 1)); // fwd[j*(L+1)+i]: blocks 0..j-1 fit in [0, i)
const bwd = new Uint8Array(MAXK * (MAXL + 2)); // bwd[j*(L+2)+i]: blocks j..k-1 fit in [i, L)
const fillMark = new Int16Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);

/**
 * Solve one line exactly: `cells` (length L) against `clue`. Writes into `out` every cell that
 * has the same value in all consistent placements (UNKNOWN where placements disagree).
 * Returns false when no placement is consistent (a contradiction).
 */
function solveLine(cells, clue, L, out) {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) fwd[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1, prev = (j - 1) * W1;
    fwd[row] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[row + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[row + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = prefF[L] - prefF[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W2, next = (j + 1) * W2;
    bwd[row + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[row + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[row + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1, next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ------------------------------------------------------- placement counting (for branching)
// The same automaton with counts instead of booleans: how many placements a line has, and in
// how many of them each cell is filled. Counts are capped so they stay small integers in f64.

const cf = new Float64Array(MAXK * (MAXL + 1));
const cb = new Float64Array(MAXK * (MAXL + 2));
const fillWays = new Float64Array(MAXL);
const COUNT_CAP = 1e12;

/** {total, fill} for a line: total placements consistent with `cells`, fill[c] of them fill c. */
function countLine(cells, clue, L) {
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
  const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  for (let i = 0; i <= L; i++) cf[i] = prefF[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * W1, prev = (j - 1) * W1;
    cf[row] = 0;
    for (let i = 1; i <= L; i++) {
      let ways = cells[i - 1] !== FILLED ? cf[row + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        ways += j === 1 ? cf[s] : s >= 1 && cells[s - 1] !== FILLED ? cf[prev + s - 1] : 0;
      }
      cf[row + i] = ways > COUNT_CAP ? COUNT_CAP : ways;
    }
  }
  for (let i = 0; i <= L; i++) cb[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * W2, next = (j + 1) * W2;
    cb[row + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ways = cells[i] !== FILLED ? cb[row + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        ways += j === k - 1 ? cb[k * W2 + e] : e < L && cells[e] !== FILLED ? cb[next + e + 1] : 0;
      }
      cb[row + i] = ways > COUNT_CAP ? COUNT_CAP : ways;
    }
  }
  const total = cf[k * W1 + L];
  fillWays.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = j === 0 ? cf[s] : s >= 1 && cells[s - 1] !== FILLED ? cf[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const right = j === k - 1 ? cb[k * W2 + e] : e < L && cells[e] !== FILLED ? cb[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const w = Math.min(left * right, COUNT_CAP);
      for (let c = s; c < e; c++) fillWays[c] += w;
    }
  }
  return { total, fill: fillWays };
}

// ------------------------------------------------------------------ propagation
// A solver context holds the puzzle, reusable line buffers and the work counter. Propagation
// runs a queue of dirty lines; `work` grows by each solved line's length (cells processed).

function makeCtx(puzzle) {
  const { width: W, height: H } = puzzle;
  return {
    p: puzzle,
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    work: 0,
  };
}

/**
 * Propagate `grid` from the given dirty lines (all lines when null) to a fixed point.
 * Returns 'solved' | 'stuck' | 'contradiction'. Stops early with 'stuck' when work passes
 * `budget` (the grid may then be only partly propagated, but never wrongly set).
 */
function propagate(ctx, grid, dirtyRows, dirtyCols, budget) {
  const { width: W, height: H, rows, cols } = ctx.p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowQ = [];
  const colQ = [];
  for (let y = H - 1; y >= 0; y--) if (rowDirty[y]) rowQ.push(y);
  for (let x = W - 1; x >= 0; x--) if (colDirty[x]) colQ.push(x);
  let unknown = -1; // lazily counted when the queues drain
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const y = rowQ.pop();
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      const base = y * W;
      let hasUnknown = false;
      for (let x = 0; x < W; x++) {
        const v = grid[base + x];
        ctx.rowBuf[x] = v;
        if (v === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      ctx.work += W;
      if (ctx.work > budget) return 'stuck';
      if (!solveLine(ctx.rowBuf, rows[y], W, ctx.rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const v = ctx.rowOut[x];
        if (v !== ctx.rowBuf[x]) {
          grid[base + x] = v;
          if (!colDirty[x]) { colDirty[x] = 1; colQ.push(x); }
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop();
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let hasUnknown = false;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        ctx.colBuf[y] = v;
        if (v === UNKNOWN) hasUnknown = true;
      }
      if (!hasUnknown) continue;
      ctx.work += H;
      if (ctx.work > budget) return 'stuck';
      if (!solveLine(ctx.colBuf, cols[x], H, ctx.colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const v = ctx.colOut[y];
        if (v !== ctx.colBuf[y]) {
          grid[y * W + x] = v;
          if (!rowDirty[y]) { rowDirty[y] = 1; rowQ.push(y); }
        }
      }
    }
  }
  if (unknown < 0) {
    unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  }
  if (unknown > 0) return 'stuck';
  return verify(ctx.p, grid) ? 'solved' : 'contradiction';
}

/** Propagate a copy of `grid` with one cell set; {grid, status} (the copy is fresh). */
function trial(ctx, grid, cell, value, budget) {
  const { width: W, height: H } = ctx.p;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(ctx, g, dr, dc, budget);
  return { grid: g, status };
}

// ------------------------------------------------------------------ probing
/**
 * Singleton probing on `grid` (changed in place): repeatedly try every unknown cell both ways
 * on copies; a value that contradicts is ruled out, cells both trials settle the same way are
 * set, and a trial that solves the puzzle ends it. Returns propagate()'s status vocabulary.
 * Stops with 'stuck' when the work budget is spent.
 */
function probe(ctx, grid, budget, maxRounds = Infinity) {
  let status = propagate(ctx, grid, null, null, budget);
  if (status !== 'stuck' || ctx.work > budget) return status;
  let rounds = 0;
  for (let moved = true; moved && rounds < maxRounds; rounds++) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(ctx, grid, cell, FILLED, budget);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (ctx.work > budget) return 'stuck';
      const b = trial(ctx, grid, cell, EMPTY, budget);
      if (ctx.work > budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(ctx, grid, null, null, budget);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
      if (ctx.work > budget) return 'stuck';
    }
  }
  return 'stuck';
}

// ------------------------------------------------------------------ search
/**
 * Choose the branch cell: the unknown cell of the line with the fewest consistent placements,
 * within that line the cell whose filled-share is closest to one half. Also returns the value
 * to try first (the majority value). {cell, firstValue} or null when no line has an unknown.
 */
function branchCell(ctx, grid, mode = 'count') {
  const { width: W, height: H, rows, cols } = ctx.p;
  if (mode === 'first') {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { cell: i, firstValue: FILLED };
    return null;
  }
  if (mode === 'minline') {
    let bestCell = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; bestCell = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; bestCell = first; }
    }
    return bestCell < 0 ? null : { cell: bestCell, firstValue: FILLED };
  }
  let best = null;
  const consider = (cells, clue, L, indexOf) => {
    let unknowns = 0;
    for (let i = 0; i < L; i++) if (cells[i] === UNKNOWN) unknowns++;
    if (unknowns === 0) return;
    const { total, fill } = countLine(cells, clue, L);
    if (total <= 0) return; // a contradiction propagation would have caught; skip defensively
    if (best !== null && total >= best.total) return;
    let cell = -1, cellFill = 0, cellScore = Infinity;
    for (let i = 0; i < L; i++) {
      if (cells[i] !== UNKNOWN) continue;
      const score = Math.abs(fill[i] * 2 - total);
      if (score < cellScore) { cellScore = score; cell = i; cellFill = fill[i]; }
    }
    if (cell >= 0) best = { total, cell: indexOf(cell), firstValue: cellFill * 2 >= total ? FILLED : EMPTY };
  };
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    consider(line, rows[y], W, (x) => y * W + x);
    if (best !== null && best.total <= 2) return best;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    consider(line, cols[x], H, (y) => y * W + x);
    if (best !== null && best.total <= 2) return best;
  }
  return best;
}

/**
 * Solve `puzzle` within `budget` work units: propagate, probe, then depth-first search with
 * probing at shallow nodes. Returns {grid, solved, work}: the grid is always complete-or-partial
 * current state (unknowns remain only when the budget ran out mid-search).
 */
export function solvePuzzle(puzzle, budget, { probeDepth = 2, useProbe = true, branchMode = 'count' } = {}) {
  const ctx = makeCtx(puzzle);
  const root = new Int8Array(puzzle.width * puzzle.height);
  let solvedGrid = null;
  let nodes = 0;

  const dfs = (grid, depth) => {
    if (solvedGrid !== null || ctx.work > budget) return;
    nodes++;
    let status;
    if (useProbe && depth <= probeDepth) status = probe(ctx, grid, budget);
    else status = propagate(ctx, grid, null, null, budget);
    if (status === 'solved') { solvedGrid = grid; return; }
    if (status === 'contradiction' || ctx.work > budget) return;
    const branch = branchCell(ctx, grid, branchMode);
    if (branch === null) return;
    for (const v of [branch.firstValue, branch.firstValue === FILLED ? EMPTY : FILLED]) {
      const g = grid.slice();
      g[branch.cell] = v;
      dfs(g, depth + 1);
      if (solvedGrid !== null || ctx.work > budget) return;
    }
  };

  dfs(root, 0);
  if (solvedGrid !== null) return { grid: solvedGrid, solved: true, work: ctx.work, nodes };
  // Budget spent or tree exhausted without a solution: answer with the probed root state.
  return { grid: root, solved: false, work: ctx.work, nodes };
}


