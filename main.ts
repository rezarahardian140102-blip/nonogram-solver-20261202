import { readFileSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const CAP = 1e30;
let remainingNodes = 400000;

function solve(w, h, clues, allowance) {
  const lines = clues.map((blocks, l) => {
    const n = l < h ? w : h;
    const cells = Int32Array.from({ length: n }, (_, p) => l < h ? l * w + p : p * w + l - h);
    return { blocks, n, cells, cache: new Map() };
  });
  const size = Math.max(w, h) + 1;
  const states = size * (Math.max(...clues.map(c => c.length)) + 1);
  const back = new Float64Array(states);
  const reach = new Float64Array(states);
  const zeros = new Int16Array(size);
  const delta = new Float64Array(size), support = new Int16Array(size);
  const empty = new Uint8Array(size);
  const values = new Int8Array(size);
  let nodes = 0, work = 0, stopped = false, branches = 0, maxDepth = 0;
  let conflict = 0n;
  // A second deterministic bound limits propagation cost even on hostile searches.
  const workLimit = 90000000;

  function analyze(line, grid) {
    const { n, blocks, cells, cache } = line;
    let key = '';
    for (let p = 0; p < n;) {
      let packed = 0, shift = 0;
      for (const end = Math.min(p + 7, n); p < end; p++, shift += 2) {
        values[p] = grid[cells[p]];
        packed |= (values[p] + 1) << shift;
      }
      key += String.fromCharCode(packed);
    }
    const cached = cache.get(key);
    if (cached) return cached;
    const stride = n + 1, k = blocks.length, len = stride * (k + 1);
    work += len;
    if (work > workLimit) { stopped = true; return null; }
    back.fill(0, 0, len);
    reach.fill(0, 0, len);
    zeros[0] = 0;
    for (let p = 0; p < n; p++) zeros[p + 1] = zeros[p] + (values[p] === 0 ? 1 : 0);
    // State (j,p): place blocks j..k-1 in the remaining suffix p..n-1.
    back[k * stride + n] = 1;
    for (let j = k; j >= 0; j--) {
      const base = j * stride, b = blocks[j];
      for (let p = n - 1; p >= 0; p--) {
        let count = values[p] !== 1 ? back[base + p + 1] : 0;
        const end = p + b;
        if (j < k && end <= n && zeros[end] === zeros[p]) {
          if (j === k - 1) count += back[(j + 1) * stride + end];
          else if (end < n && values[end] !== 1) count += back[(j + 1) * stride + end + 1];
        }
        back[base + p] = Math.min(CAP, count);
      }
    }
    const count = back[0];
    if (!count) return { count: 0, forced: null };
    empty.fill(0, 0, n);
    delta.fill(0, 0, n + 1); support.fill(0, 0, n + 1);
    reach[0] = 1;
    // Mark every edge belonging to a complete path through the DP DAG.
    for (let j = 0; j <= k; j++) {
      const base = j * stride, b = blocks[j];
      for (let p = 0; p < n; p++) {
        if (!reach[base + p]) continue;
        if (values[p] !== 1 && back[base + p + 1]) {
          reach[base + p + 1] += reach[base + p];
          empty[p] = 1;
        }
        const end = p + b;
        if (j >= k || end > n || zeros[end] !== zeros[p]) continue;
        const next = j === k - 1 ? end : end + 1;
        if (next > n || (j < k - 1 && values[end] === 1) || !back[(j + 1) * stride + next]) continue;
        reach[(j + 1) * stride + next] += reach[base + p];
        const weight = reach[base + p] * back[(j + 1) * stride + next];
        delta[p] += weight; delta[end] -= weight;
        support[p]++; support[end]--;
        if (next > end) empty[end] = 1;
      }
    }
    const forced = new Int8Array(n), probabilities = new Float64Array(n);
    let cover = 0, supported = 0;
    for (let p = 0; p < n; p++) {
      cover += delta[p]; supported += support[p];
      probabilities[p] = Math.max(0, Math.min(1, cover / count));
      forced[p] = !supported ? 0 : !empty[p] ? 1 : -1;
    }
    const result = { count, forced, probabilities };
    if (cache.size >= 256) cache.delete(cache.keys().next().value);
    cache.set(key, result);
    return result;
  }

  // OR of the decision bits the assigned cells of a line depend on, for
  // conflict-directed backjumping. Computed only when a line forces a cell
  // or fails (most line visits force nothing, so computing it eagerly for
  // every visit was the main CPU cost).
  function lineReason(line, grid, deps) {
    let reason = 0n;
    for (const i of line.cells) if (grid[i] >= 0) reason |= deps[i];
    return reason;
  }

  function propagate(grid, counts, initial, deps, analyses) {
    const queue = initial.slice(), queued = new Uint8Array(lines.length);
    for (const l of queue) queued[l] = 1;
    for (let head = 0; head < queue.length; head++) {
      const l = queue[head]; queued[l] = 0;
      const line = lines[l], result = analyze(line, grid); // Always fresh: analyze() has its own state-keyed per-line cache, so unchanged lines are cheap and changed lines never reuse a stale result.
      analyses[l] = result;
      if (!result) return false;
      if (!result.count) { conflict = lineReason(line, grid, deps); return false; }
      counts[l] = result.count;
      let reason = null;
      for (let p = 0; p < line.n; p++) {
        const v = result.forced[p], i = line.cells[p];
        if (v < 0 || grid[i] === v) continue;
        if (grid[i] >= 0) { conflict = lineReason(line, grid, deps) | deps[i]; return false; }
        if (reason === null) reason = lineReason(line, grid, deps);
        grid[i] = v; deps[i] = reason;
        const other = l < h ? h + p : p;
        analyses[other] = null;
        if (!queued[other]) { queued[other] = 1; queue.push(other); }
      }
    }
    return true;
  }

  // Enumerate only after DP has selected a line with a small placement count.
  function placements(line, grid) {
    const { n, cells, blocks } = line, stride = n + 1, k = blocks.length;
    const memo = new Int8Array(stride * (k + 1)); memo.fill(-1);
    const a = Int8Array.from(cells, i => grid[i]);
    function possible(j, p) {
      const index = j * stride + p;
      if (memo[index] >= 0) return memo[index];
      if (j === k) {
        for (let t = p; t < n; t++) if (a[t] === 1) return memo[index] = 0;
        return memo[index] = 1;
      }
      const e = p + blocks[j], q = j + 1 === k ? e : e + 1;
      let fits = q <= n;
      for (let t = p; fits && t < e; t++) if (a[t] === 0) fits = false;
      if (fits && q > e && a[e] === 1) fits = false;
      return memo[index] = (fits && possible(j + 1, q)) || (p < n && a[p] !== 1 && possible(j, p + 1)) ? 1 : 0;
    }
    const out = [], row = new Int8Array(n);
    function visit(j, p) {
      if (j === k) { row.fill(0, p); out.push(row.slice()); return; }
      const e = p + blocks[j], q = j + 1 === k ? e : e + 1;
      let fits = q <= n;
      for (let t = p; fits && t < e; t++) if (a[t] === 0) fits = false;
      if (fits && q > e && a[e] === 1) fits = false;
      if (fits && possible(j + 1, q)) {
        row.fill(1, p, e); if (q > e) row[e] = 0;
        visit(j + 1, q);
      }
      if (p < n && a[p] !== 1 && possible(j, p + 1)) { row[p] = 0; visit(j, p + 1); }
    }
    if (possible(0, 0)) visit(0, 0);
    return out;
  }

  const root = new Int8Array(w * h); root.fill(-1);
  const counts = new Float64Array(lines.length);
  const deps = Array(w * h).fill(0n);
  const analyses = Array(lines.length).fill(null);
  if (!propagate(root, counts, lines.map((_, i) => i), deps, analyses)) return { grid: root, nodes };
  const partial = root.slice();
  function dfs(grid, counts, deps, analyses, depth = 0) {
    maxDepth = Math.max(maxDepth, depth);
    const bit = 1n << BigInt(depth);
    // Trial propagation (probing): try both values of the most-constrained
    // unknown cells; a value that contradicts is ruled out, and cells both
    // trials agree on are forced. One pass over the ranked candidates per
    // node (the fixed-point loop re-sorted all unknown cells after every
    // deduction, which dominated runtime); the next dfs node re-probes.
    // (Round-1 code; round 2 dropped it and i005 regressed from ~5k nodes
    // solved to >40k nodes unsolved.)
    const candidates = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] < 0) {
      const y = Math.floor(i / w), x = h + i % w;
      candidates.push({ i, score: Math.log(counts[y]) + Math.log(counts[x]) });
    }
    candidates.sort((a, b) => a.score - b.score || a.i - b.i);
    const limit = Math.min(candidates.length, depth === 0 ? 1000 : 40);
    for (let c = 0; c < limit; c++) {
      const i = candidates[c].i;
      if (grid[i] >= 0) continue; // Assigned by an earlier deduction this pass.
      const y = Math.floor(i / w), x = h + i % w;
      const trials = [], tcs = [], tds = [], tas = [], good = [];
      for (let v = 0; v < 2; v++) {
        if (nodes >= allowance || stopped) return null;
        nodes++;
        const g = grid.slice(), cc = counts.slice(), dd = deps.slice(), aa = analyses.slice();
        g[i] = v; dd[i] = bit; aa[y] = aa[x] = null;
        good[v] = propagate(g, cc, [y, x], dd, aa);
        trials[v] = g; tcs[v] = cc; tds[v] = dd; tas[v] = aa;
      }
      if (stopped) return null;
      if (!good[0] && !good[1]) return { conflict };
      if (!good[0] || !good[1]) {
        const v = good[1] ? 1 : 0;
        grid = trials[v]; counts = tcs[v]; deps = tds[v]; analyses = tas[v];
      } else {
        const dirty = new Set();
        let changed = false;
        for (let t = 0; t < grid.length; t++) {
          if (grid[t] < 0 && trials[0][t] >= 0 && trials[0][t] === trials[1][t]) {
            grid[t] = trials[0][t];
            deps[t] = tds[0][t] | tds[1][t];
            analyses[Math.floor(t / w)] = null;
            analyses[h + t % w] = null;
            dirty.add(Math.floor(t / w)); dirty.add(h + t % w);
            changed = true;
          }
        }
        if (changed) {
          if (!propagate(grid, counts, [...dirty], deps, analyses)) {
            if (stopped) return null;
            return { conflict };
          }
        }
      }
    }
    if (stopped) return null;
    let chosen = -1, fewest = Infinity;
    for (let l = 0; l < lines.length; l++) {
      if (counts[l] > 1 && counts[l] < fewest) { chosen = l; fewest = counts[l]; }
    }
    if (chosen < 0) return { grid };
    if (stopped || nodes >= allowance) return null;
    const line = lines[chosen];
    let options, targets;
    if (fewest <= 64) {
      options = placements(line, grid); targets = line.cells;
      const weights = Array.from(targets, (i, p) => {
        if (grid[i] >= 0) return 0;
        const cross = chosen < h ? h + p : p;
        const cp = chosen < h ? Math.floor(i / w) : i % w;
        const probability = analyses[cross]?.probabilities[cp] ?? 0.5;
        return Math.log(Math.max(1e-9, probability) / Math.max(1e-9, 1 - probability));
      });
      options.sort((a, b) => {
        let diff = 0; for (let p = 0; p < weights.length; p++) diff += (b[p] - a[p]) * weights[p];
        return diff;
      });
    }
    else {
      // Branch on the MOST certain unknown cell of the chosen line (largest
      // |probability - 0.5|): trying its likely value first is usually right,
      // and a failure there is strong information. (Closest-to-0.5 selection
      // regressed i005: it needed >40k nodes where this needs ~5k.)
      let best = -1, score = -Infinity, value = 1;
      const probabilities = analyses[chosen]?.probabilities;
      for (let p = 0; p < line.n; p++) {
        const i = line.cells[p]; if (grid[i] >= 0) continue;
        const cross = chosen < h ? h + p : p;
        const cp = chosen < h ? Math.floor(i / w) : i % w;
        const a = probabilities?.[p] ?? 0.5;
        const b = analyses[cross]?.probabilities?.[cp] ?? 0.5;
        const filled = a * b, vacant = (1 - a) * (1 - b);
        const probability = filled + vacant > 0 ? filled / (filled + vacant) : 0.5;
        const strength = Math.abs(probability - 0.5);
        if (strength > score) { score = strength; best = i; value = probability >= 0.5 ? 1 : 0; }
      }
      targets = [best]; options = [[value], [1 - value]];
    }

    let failures = 0n;
    for (const i of targets) if (grid[i] >= 0) failures |= deps[i];
    for (const option of options) {
      branches++;
      if (stopped || nodes >= allowance) break;
      nodes++;
      const na = analyses.slice();
      const next = grid.slice(), nc = counts.slice(), nd = deps.slice(), dirty = [], marked = new Uint8Array(lines.length);
      for (let p = 0; p < targets.length; p++) {
        const i = targets[p]; if (next[i] === option[p]) continue;
        next[i] = option[p]; nd[i] = bit;
        const y = Math.floor(i / w), x = h + i % w;
        na[y] = na[x] = null;
        if (!marked[y]) { marked[y] = 1; dirty.push(y); }
        if (!marked[x]) { marked[x] = 1; dirty.push(x); }
      }
      let failed;
      if (propagate(next, nc, dirty, nd, na)) {
        const result = dfs(next, nc, nd, na, depth + 1);
        if (!result || result.grid) return result;
        failed = result.conflict;
      } else {
        if (stopped) return null;
        failed = conflict;
      }
      if (!(failed & bit)) return { conflict: failed };
      failures |= failed & ~bit;
    }
    if (stopped || nodes >= allowance) return null;
    return { conflict: failures };
  }
  const answer = dfs(root, counts, deps, analyses);
  return { grid: answer?.grid ?? partial, partial, nodes, work, branches, maxDepth };
}

function valid(grid, w, h, clues) {
  for (let l = 0; l < w + h; l++) {
    const runs = []; let run = 0;
    for (let p = 0; p <= (l < h ? w : h); p++) {
      const v = p === (l < h ? w : h) ? 0 : grid[l < h ? l * w + p : p * w + l - h];
      if (v < 0) return false;
      if (v === 1) run++;
      else if (run) { runs.push(run); run = 0; }
    }
    if (runs.length !== clues[l].length || runs.some((v, i) => v !== clues[l][i])) return false;
  }
  return true;
}

const ids = readdirSync(input).sort();
for (let z = 0; z < ids.length; z++) {
  const id = ids[z], text = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [w, h] = text[0].trim().split(/\s+/).map(Number);
  const clues = text.slice(1, 1 + w + h).map(s => s.trim().split(/\s+/).map(Number).filter(v => v > 0));
  const allowance = Math.min(40000, Math.floor(remainingNodes / (ids.length - z))); // Cap per puzzle: the big ones fail far past 40k anyway; uncapped shares burn wall time toward the 60s grader limit.
  const result = solve(w, h, clues, allowance);
  remainingNodes -= result.nodes; // Spend only nodes actually used: easy puzzles leave their share for the hard ones.
  const verified = valid(result.grid, w, h, clues);
  const rows = Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => result.grid[y * w + x] === 1 ? '#' : '.').join(''));
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
}
