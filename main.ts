// Nonogram solver: exact line DP propagation + full agreement probing +
// depth-first search over single cells.
//
// One program answers a whole set (10 puzzles) in a single run. Everything is
// deterministic: search is cut off by counted work only, never by the wall
// clock, so two executions write the same bytes.
//
// Method:
//  1. Exact line solving. For one line, a forward/backward DP over the block
//     clues decides, for every cell, whether some clue-consistent placement
//     fills it and whether some placement leaves it empty. Cells forced one
//     way in every placement are fixed; a line with no placement at all is a
//     contradiction. All DP scratch is reused across calls (no allocation in
//     the hot loop).
//  2. Incremental propagation. Rows and columns are re-solved only when a
//     cell they touch changes (dirty queue seeded by the branch that led
//     here), to a fixed point.
//  3. Full probing, to a fixed point, at every search node: each unknown
//     cell is tried both ways, each trial propagated to its own fixed point.
//     A side that contradicts forces the other side, adopting its whole
//     trial grid; when both sides work, every cell the trials agree on is
//     forced. All deduction, never guessing: this is what exposes a wrong
//     branch early and often finishes a puzzle with no branching at all.
//  4. Search. When propagation and probing stall, branch on the first
//     unknown cell of the line with the fewest unknowns, FILLED first.
//  5. Work budgets. Each puzzle gets a share of one global work budget
//     (counted line solves), sized by its area, with a second pass handing
//     leftover work to puzzles still unsolved. A puzzle that exhausts its
//     budget is answered with its best partial grid (valid format, scores 0
//     for that instance, but never blocks the rest of the set).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { id, width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Work accounting (deterministic budgets; no clock anywhere)
// ---------------------------------------------------------------------------

class Ctx {
  work = 0; // line solves performed
  nodes = 0; // DFS nodes entered
  probes = 0; // probe attempts performed
  limit = 0; // work limit for the current puzzle (0 = unlimited)
  hitLimit = false;

  charge(n: number): boolean {
    this.work += n;
    if (this.limit > 0 && this.work >= this.limit) {
      this.hitLimit = true;
      return false;
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Exact line solver (forward/backward DP over block placements)
// ---------------------------------------------------------------------------

// Reused scratch. solveLine never re-enters itself, so module-level buffers
// are safe; they keep the hot loop allocation-free.
const MAXL = 80;
const MAXK = 64;
const fwdBuf = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwdBuf = new Uint8Array((MAXK + 1) * (MAXL + 2));
const filledBefore = new Int32Array(MAXL + 1);
const emptyBefore = new Int32Array(MAXL + 1);
const canEmptyBuf = new Uint8Array(MAXL);
const fillMarkBuf = new Int32Array(MAXL + 1);

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY, `clue` the block
 * lengths. Writes the forced value (or UNKNOWN) of every cell into `out`.
 * Returns false when no placement is consistent with the known cells.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;

  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  // Prefix checks are inlined (no closures in the hot loop):
  // noFilled(a,b) <=> filledBefore[b]-filledBefore[a]===0, same for empty.

  // Clear the used region: boundary cells fwd[j][0] (j >= 1) and bwd[j][L],
  // bwd[j][L+1] are never written by the loops below but are read by the
  // feasibility checks, so stale values would corrupt this call.
  fwdBuf.fill(0, 0, (k + 1) * W1);
  bwdBuf.fill(0, 0, (k + 1) * W2);

  // fwd[j*W1+i]: first j blocks fit inside [0, i).
  for (let i = 0; i <= L; i++) fwdBuf[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwdBuf[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
        if (j === 1) ok = fwdBuf[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwdBuf[prev + s - 1] === 1;
      }
      fwdBuf[base + i] = ok ? 1 : 0;
    }
  }
  if (fwdBuf[k * W1 + L] !== 1) return false;

  // bwd[j*W2+i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwdBuf[k * W2 + i] = filledBefore[L]! - filledBefore[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwdBuf[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e]! - emptyBefore[i]! === 0) {
        if (j === k - 1) ok = bwdBuf[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwdBuf[next + e + 1] === 1;
      }
      bwdBuf[base + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[i]: some j with first j blocks in [0,i) and blocks j.. in [i+1,L).
  canEmptyBuf.fill(0, 0, L);
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdBuf[j * W1 + i] === 1 && bwdBuf[j * W2 + i + 1] === 1) {
        canEmptyBuf[i] = 1;
        break;
      }
    }
  }
  // canFill[i]: some block j placed over i, with both sides feasible.
  fillMarkBuf.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len]! - emptyBefore[s]! !== 0) continue;
      const left =
        j === 0 ? fwdBuf[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwdBuf[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwdBuf[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwdBuf[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMarkBuf[s]++;
      fillMarkBuf[e]--;
    }
  }
  let run = 0;
  for (let i = 0; i < L; i++) {
    run += fillMarkBuf[i]!;
    const f = run > 0;
    const e = canEmptyBuf[i] === 1;
    if (!f && !e) return false;
    out[i] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Incremental propagation to a fixed point.
// seedRows/seedCols name the lines to (re-)solve first; null means all lines.
// Returns 0 solved, 1 stuck, 2 contradiction (or work limit hit).
// ---------------------------------------------------------------------------

function propagate(
  p: Puzzle,
  grid: Int8Array,
  ctx: Ctx,
  seedRows: number[] | null,
  seedCols: number[] | null,
  changed: number[] | null = null,
): number {
  const W = p.width;
  const H = p.height;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const queue: number[] = [];
  const inQueue = new Uint8Array(H + W);
  const push = (id: number): void => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seedRows === null || seedCols === null) {
    for (let y = 0; y < H; y++) push(y);
    for (let x = 0; x < W; x++) push(H + x);
  } else {
    for (const y of seedRows) push(y);
    for (const x of seedCols) push(H + x);
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    if (id < H) {
      const y = id;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
      if (!ctx.charge(1)) return 2;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 2;
      for (let x = 0; x < W; x++) {
        const v = rowOut[x]!;
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          if (changed !== null) changed.push(y * W + x);
          push(H + x);
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
      if (!ctx.charge(1)) return 2;
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 2;
      for (let y = 0; y < H; y++) {
        const v = colOut[y]!;
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          if (changed !== null) changed.push(y * W + x);
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 1;
  return 0;
}

// ---------------------------------------------------------------------------
// Probing: try an unknown cell both ways; a contradicting side fixes it.
// Returns 1 when it fixed a cell, 0 when it made no progress,
// -1 on a real contradiction, -2 when the work limit was hit.
// ---------------------------------------------------------------------------

// Probing, ordered by belief: try an unknown cell's unlikely value first;
// if that side contradicts, the likely value is forced (a deduction, not a
// guess). Candidates are the cells whose combined belief is most extreme,
// where the unlikely side is most likely to contradict. Returns 1 when it
// fixed a cell, 0 when no candidate fixed anything, -1 on a real
// contradiction, -2 when the work limit was hit. Leaves fresh beliefs in
// beliefRow / beliefCol.
// Full probing (agreement probing over every unknown cell, to a fixed
// point): line solving, then each unknown cell tried both ways, each trial
// propagated to its own fixed point. A side that contradicts forces the
// other side, adopting its whole trial grid; when both sides work, every
// cell the two trials agree on is forced. Cells are visited in order of
// their line's constrainedness (fewest unknowns first), so early fixes
// shrink the rest of the pass. Returns 1 when the grid is solved, 0 when
// stuck (a full pass moved nothing), -1 on contradiction, -2 on work limit.
function probeFull(p: Puzzle, grid: Int8Array, ctx: Ctx): number {
  const W = p.width;
  const H = p.height;
  let st = propagate(p, grid, ctx, null, null);
  if (ctx.hitLimit) return -2;
  if (st === 2) return -1;
  if (st === 0) return 1;
  // Reused scratch for the cells each trial fixes (agreement is only ever
  // found among those cells, so the scan stays small).
  const chA: number[] = [];
  const chB: number[] = [];
  const seenCh = new Uint8Array(W * H);
  let chMark = 1;
  for (let moved = true; moved; ) {
    moved = false;
    // A pass that fixes nothing for a long stretch is abandoned early:
    // on flat puzzles most cells probe clean, and trying all of them would
    // burn the node's whole budget for nothing. Productive passes keep
    // fixing cells and run to their end.
    let sinceFix = 0;
    let aborted = false;
    // Visit lines most constrained first: count unknowns per line.
    const lines: { isRow: boolean; idx: number; u: number }[] = [];
    for (let y = 0; y < H; y++) {
      let u = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
      if (u > 0) lines.push({ isRow: true, idx: y, u });
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
      if (u > 0) lines.push({ isRow: false, idx: x, u });
    }
    lines.sort((a, b) => a.u - b.u);
    const seen = new Uint8Array(W * H);
    for (const ln of lines) {
      const cells: number[] = [];
      if (ln.isRow) {
        for (let x = 0; x < W; x++) {
          const i = ln.idx * W + x;
          if (grid[i] === UNKNOWN && !seen[i]) { seen[i] = 1; cells.push(i); }
        }
      } else {
        for (let y = 0; y < H; y++) {
          const i = y * W + ln.idx;
          if (grid[i] === UNKNOWN && !seen[i]) { seen[i] = 1; cells.push(i); }
        }
      }
      for (const cell of cells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (ctx.hitLimit) return -2;
        if (sinceFix > 1500) {
          aborted = true;
          break;
        }
        const y = Math.floor(cell / W);
        const x = cell % W;
        ctx.probes++;
        sinceFix++;
        chA.length = 0;
        chB.length = 0;
        const a = Int8Array.from(grid);
        a[cell] = FILLED;
        const sa = propagate(p, a, ctx, [y], [x], chA);
        if (ctx.hitLimit) return -2;
        if (sa === 0) {
          grid.set(a);
          return 1;
        }
        const b = Int8Array.from(grid);
        b[cell] = EMPTY;
        const sb = propagate(p, b, ctx, [y], [x], chB);
        if (ctx.hitLimit) return -2;
        if (sb === 0 && sa === 2) {
          grid.set(b);
          return 1;
        }
        if (sa === 2 && sb === 2) return -1;
        if (sa === 2) {
          grid.set(b);
          moved = true;
          sinceFix = 0;
        } else if (sb === 2) {
          grid.set(a);
          moved = true;
          sinceFix = 0;
        } else {
          // Both sides work: adopt the cells the two trials agree on.
          // Only cells either trial fixed can agree, so scan just those.
          let changed = false;
          const rows = new Set<number>();
          const cols = new Set<number>();
          chMark++;
          if (chMark === 256) {
            seenCh.fill(0);
            chMark = 1;
          }
          const consider = (j: number): void => {
            if (seenCh[j] === chMark) return;
            seenCh[j] = chMark;
            if (grid[j] === UNKNOWN && a[j] !== UNKNOWN && a[j] === b[j]) {
              grid[j] = a[j];
              changed = true;
              rows.add(Math.floor(j / W));
              cols.add(j % W);
            }
          };
          for (const j of chA) consider(j);
          for (const j of chB) consider(j);
          if (changed) {
            const st2 = propagate(p, grid, ctx, [...rows], [...cols]);
            if (ctx.hitLimit) return -2;
            if (st2 === 2) return -1;
            if (st2 === 0) return 1;
            moved = true;
            sinceFix = 0;
          }
        }
      }
      if (aborted) break;
    }
    if (aborted) break;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Depth-first search over line placements
// ---------------------------------------------------------------------------

function dfs(p: Puzzle, grid: Int8Array, ctx: Ctx, depth: number): boolean {
  ctx.nodes++;
  const W = p.width;
  const H = p.height;
  // Settle this node: propagate, then full probing to a fixed point. The
  // probe does the heavy lifting: it exposes wrong branches early and often
  // finishes the puzzle with no branching at all.
  const st = probeFull(p, grid, ctx);
  if (st === -1 || st === -2) return false;
  if (st === 1) return true;
  if (ctx.hitLimit) return false;

  // Branch on the first unknown cell of the line with the fewest unknowns
  // (rows first, then columns), FILLED first: the planted density is about
  // one half, and a filled guess constrains more.
  let cell = -1;
  let bestU = Infinity;
  for (let y = 0; y < H; y++) {
    let u = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        u++;
        if (first < 0) first = y * W + x;
      }
    }
    if (u > 0 && u < bestU) {
      bestU = u;
      cell = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        u++;
        if (first < 0) first = y * W + x;
      }
    }
    if (u > 0 && u < bestU) {
      bestU = u;
      cell = first;
    }
  }
  if (cell === -1) return true;
  const cy = Math.floor(cell / W);
  const cx = cell % W;
  for (const v of [FILLED, EMPTY]) {
    if (ctx.hitLimit) return false;
    const next = Int8Array.from(grid);
    next[cell] = v;
    if (dfs(p, next, ctx, depth + 1)) {
      grid.set(next);
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver
// ---------------------------------------------------------------------------

function isSolved(p: Puzzle, grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function solvePuzzle(p: Puzzle, workAllowance: number): { grid: Int8Array; solved: boolean; work: number } {
  const grid = new Int8Array(p.width * p.height);
  const ctx = new Ctx();
  ctx.limit = workAllowance;
  const ok = dfs(p, grid, ctx, 0);
  return { grid, solved: ok && isSolved(p, grid), work: ctx.work };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) {
      s += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set, work budgeted by puzzle area.
// ---------------------------------------------------------------------------

const TOTAL_WORK = 900_000; // counted line solves for the whole set

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => parsePuzzle(id, readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  // Smallest first: bank the easy wins, leave the big puzzles the most room.
  const order = [...puzzles].sort((a, b) => a.width * a.height - b.width * b.height);
  const totalArea = order.reduce((s, p) => s + p.width * p.height, 0);

  const results = new Map<string, Int8Array>();
  const solved = new Set<string>();

  // Pass 1: each puzzle gets its full area share of the global budget.
  let remaining = TOTAL_WORK;
  for (const p of order) {
    const area = p.width * p.height;
    const share = Math.floor(TOTAL_WORK * (area / totalArea));
    const allowance = Math.max(20_000, share);
    const r = solvePuzzle(p, allowance);
    remaining -= r.work;
    results.set(p.id, r.grid);
    if (r.solved) solved.add(p.id);
  }
  // Pass 2: hand all remaining work to the unsolved puzzles, smallest first
  // (the ones closest to solved), one at a time.
  const unsolved = order.filter((p) => !solved.has(p.id));
  for (const p of unsolved) {
    if (remaining <= 0) break;
    const allowance = Math.max(20_000, Math.floor(remaining / 2));
    const r = solvePuzzle(p, allowance);
    remaining -= r.work;
    results.set(p.id, r.grid);
    if (r.solved) solved.add(p.id);
  }

  for (const p of puzzles) {
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), gridText(p, results.get(p.id)!));
  }
}

main();
