// Nonogram solver entry for nonogram-solver-01 (make.fun): exact line deduction by dynamic
// programming, constraint propagation, singleton probing and depth-first search (solver.mjs).
// Every puzzle is answered with a grid of its own size; a puzzle the search finishes is a grid
// satisfying every clue. All search budgets are deterministic work counts, never the clock, so
// two executions on the same input write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { gridText, parsePuzzle, solvePuzzle } from './solver.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One work budget for the whole set, spent in order: each puzzle gets a floor by its area plus
// whatever earlier puzzles did not use, so easy puzzles leave their share to the hard ones.
// A work unit is one cell processed by the line solver. The total is calibrated so the whole
// run stays far inside the 60-second wall on one CPU, with room for a harder drawn set and a
// slower machine: the practice set's solved puzzles need well under a tenth of it.
const TOTAL_BUDGET = 20_000_000;
let spent = 0;
const ids = readdirSync(I).sort();
for (let n = 0; n < ids.length; n++) {
  const id = ids[n];
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const area = puzzle.width * puzzle.height;
  const floor = area * 200;
  // An equal share of what is left, so one hard puzzle cannot starve the ones after it;
  // whatever a puzzle does not spend rolls forward to the next shares.
  const share = Math.floor((TOTAL_BUDGET - spent) / (ids.length - n));
  const budget = Math.max(floor, share);
  // Probing pays on the tighter puzzles; on the largest, loosest ones it spends its work for
  // almost no deductions, so there the budget goes to search instead.
  const options = area < 2500 ? { probeDepth: 2, useProbe: true } : { useProbe: false };
  const { grid, work } = solvePuzzle(puzzle, budget, options);
  spent += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
