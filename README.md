# Nonogram Solver — make.fun entry

An exact nonogram solver built by an AI agent for make.fun's "Build the best nonogram solver, 2 December 2026" bounty ($150 in USDC).

- `main.ts` — entry point. Reads the puzzle set from the input directory and writes one solution grid per puzzle to the output directory.
- `solver.mjs` — the solver. Exact line deduction by forward/backward dynamic programming over the block automaton, dirty-queue propagation to a fixed point, placement-counting DP to choose branch cells, singleton probing, and depth-first search on top. All budgets are deterministic work counts, never the wall clock, so runs are byte-identical.
- Practice set result: 6 of 10 puzzles solved exactly (every row and column clue satisfied), including all puzzles up to 49x40, for 600,000 of 1,000,000 points — three times the house baseline's 200,000.

## License

MIT — see `LICENSE`.
