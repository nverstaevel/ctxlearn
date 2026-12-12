/* ctxlearn live demo, part 2: a tree of rules distilled from the organisation, in two dimensions.
 * Agents follow the library's rules (boxes, bounded memory, a Gaussian process each with one learned length scale per
 * input, criticality against the source). Every second, as inspect.distill_tree does:
 *   - points are labelled by the family of the agent that weighs most there (families: k-means on the agents'
 *     centred log relevances and mean output level);
 *   - each point is weighted by 0.05 + that agent's confidence 1 - sqrt(err / err_source);
 *   - a classification tree (weighted Gini, best-first, at most L leaves) is fitted to these labels;
 *   - each leaf reports the inputs y depends on, confidence, error, purity and share.
 * Everything runs in your browser. */
(function () {
  "use strict";
  function start() {
  const root = document.getElementById("ctx-tree-demo");
  if (!root || root.dataset.ready) return;
  root.dataset.ready = "1";

  const P = { radius: 0.22, neighbourhood: 0.04, tau: 3.0, n_min: 6, destroy: 50.0, ema: 0.05, capacity: 60,
              memory: 40, length_scale: 0.25, noise: 0.01, adapt_every: 10, adapt_steps: 3, adapt_rate: 0.3, range: 20 };
  const NOISE_SD = 0.05, NMAP = 36, NPTS = 900, K_FAM = 3, LEVEL_WEIGHT = 0.5;
  const FAM = ["#2f6fdf", "#e08a1e", "#2a9d5b", "#b04fbf", "#c94a4a", "#7a7f87"];

  // ------------------------------------------------------------------ random numbers
  let seed = 11;
  function rand() { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
  function gauss() { const u = 1 - rand(), v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ------------------------------------------------------------------ worlds: three regimes, known boundaries
  // regime A (x0 < 0.5): y depends on x1 only; B (x0 >= 0.5, lower): on x0 only; C (upper right): on both.
  let worldKind = "aligned", changed = false;
  function regime(x0, x1) {
    if (x0 < 0.5) return 0;
    return worldKind === "aligned" ? (x1 < 0.4 ? 1 : 2) : (x0 + x1 < 1.1 ? 1 : 2);
  }
  function truth(x0, x1) {
    const r = regime(x0, x1);
    if (r === 0) return changed ? -0.8 * Math.cos(2 * Math.PI * 1.5 * x1) : 0.9 * Math.sin(2 * Math.PI * 1.5 * x1);
    if (r === 1) return 2.4 * (x0 - 0.5) - 0.9;
    return 0.8 * Math.sin(2 * Math.PI * (x0 + x1)) + 0.6;
  }
  const DEPENDS = ["x1", "x0", "x0, x1"];

  // ------------------------------------------------------------------ linear algebra
  function chol(K, n) {
    const L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = K[i * n + j]; for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
    }
    return L;
  }
  function solveL(L, n, b) {
    const z = new Float64Array(n), x = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * z[k]; z[i] = s / L[i * n + i]; }
    for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
    return x;
  }
  const kern = (a, b, ls) => Math.exp(-0.5 * (((a[0] - b[0]) / ls[0]) ** 2 + ((a[1] - b[1]) / ls[1]) ** 2));

  // ------------------------------------------------------------------ agents
  let agents, t, nextId, stats;
  class Agent {
    constructor(x, y, es) {
      this.lo = [x[0] - P.radius / 2, x[1] - P.radius / 2]; this.hi = [x[0] + P.radius / 2, x[1] + P.radius / 2];
      this.X = [x]; this.Y = [y]; this.err = es; this.errsrc = es; this.ls = [P.length_scale, P.length_scale];
      this.dirty = true; this.since = 0; this.id = ++nextId;
    }
    get n() { return this.X.length; }
    fit() {
      if (!this.dirty) return; const n = this.n, K = new Float64Array(n * n);
      this.mu = this.Y.reduce((a, b) => a + b, 0) / n;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = kern(this.X[i], this.X[j], this.ls) + (i === j ? P.noise : 0);
      this.alpha = solveL(chol(K, n), n, this.Y.map((v) => v - this.mu)); this.dirty = false;
    }
    f(x) { this.fit(); let v = this.mu; for (let i = 0; i < this.n; i++) v += kern(this.X[i], x, this.ls) * this.alpha[i]; return v; }
    add(x, y) {
      this.X.push(x); this.Y.push(y); this.since++; if (this.n > P.memory) { this.X.shift(); this.Y.shift(); }
      this.dirty = true;
      if (this.since >= P.adapt_every && this.n >= 2 * P.n_min) { this.since = 0; this.adapt(); }
    }
    adapt() {   // learned sensitivity: gradient ascent of the log marginal likelihood w.r.t. log(ls_k), k = 0, 1
      const n = this.n, mu = this.Y.reduce((a, b) => a + b, 0) / n, y = this.Y.map((v) => v - mu);
      const lo = Math.log(P.length_scale / P.range), hi = Math.log(P.length_scale * P.range);
      let th = this.ls.map(Math.log);
      for (let s = 0; s < P.adapt_steps; s++) {
        const ls = th.map(Math.exp), Kf = new Float64Array(n * n), K = new Float64Array(n * n);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { Kf[i * n + j] = kern(this.X[i], this.X[j], ls); K[i * n + j] = Kf[i * n + j] + (i === j ? P.noise : 0); }
        const L = chol(K, n), al = solveL(L, n, y), Ki = [];
        for (let j = 0; j < n; j++) { const e = new Float64Array(n); e[j] = 1; Ki.push(solveL(L, n, e)); }
        for (let d = 0; d < 2; d++) {
          let g = 0;
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) g += (al[i] * al[j] - Ki[j][i]) * Kf[i * n + j] * (this.X[i][d] - this.X[j][d]) ** 2;
          g *= 0.5 / (ls[d] * ls[d]) / n;
          th[d] = Math.min(hi, Math.max(lo, th[d] + P.adapt_rate * g / Math.max(1, Math.abs(g))));
        }
      }
      this.ls = th.map(Math.exp); this.dirty = true;     // zone_follows=False: the box does not follow
    }
    useful() { return this.n >= P.n_min && this.err < this.errsrc; }
    crit() { return this.err / Math.max(this.errsrc, 1e-12); }
    conf() { return Math.max(0, Math.min(1, 1 - Math.sqrt(this.crit()))); }
    inside(x, m) { return this.lo[0] - m <= x[0] && x[0] <= this.hi[0] + m && this.lo[1] - m <= x[1] && x[1] <= this.hi[1] + m; }
  }
  let meanAcc = 0, meanN = 0;
  const source = () => (meanN ? meanAcc / meanN : 0);
  function answering(x) {   // useful covering agents (else useful neighbours), with weights 1/err
    for (const m of [0, P.neighbourhood]) {
      const U = agents.filter((a) => a.inside(x, m) && a.useful());
      if (U.length) { const w = U.map((a) => 1 / Math.max(a.err, 1e-12)), s = w.reduce((p, q) => p + q, 0); return U.map((a, i) => ({ a, w: w[i] / s })); }
    }
    return [];
  }
  function predict(x) { const A = answering(x); return A.length ? A.reduce((p, c) => p + c.w * c.a.f(x), 0) : source(); }
  function learn(x, y) {
    const s = source(), es = (y - s) ** 2, eta = P.ema, tau2 = P.tau ** 2;
    const cov = agents.filter((a) => a.inside(x, 0));
    if (cov.length) {
      for (const a of cov) {
        const e2 = (y - a.f(x)) ** 2;
        a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es;
        if (a.n >= P.n_min && e2 > tau2 * a.err) retract(a, x); else a.add(x, y);
      }
    } else {
      let best = null, bq = Infinity;
      for (const a of agents) if (a.inside(x, P.neighbourhood)) { const q = (y - a.f(x)) ** 2; if (q < bq) { bq = q; best = a; } }
      if (best && bq <= tau2 * best.err) {
        for (let d = 0; d < 2; d++) { const m = 0.05 * (best.hi[d] - best.lo[d]); best.lo[d] = Math.min(best.lo[d], x[d] - m); best.hi[d] = Math.max(best.hi[d], x[d] + m); }
        best.err = (1 - eta) * best.err + eta * bq; best.errsrc = (1 - eta) * best.errsrc + eta * es; best.add(x, y);
      } else {
        if (agents.length >= P.capacity) { let k = 0; agents.forEach((a, i) => { if (a.crit() > agents[k].crit()) k = i; }); agents.splice(k, 1); }
        agents.push(new Agent(x, y, es)); stats.created++;
      }
    }
    agents = agents.filter((a) => !(a.n >= 3 * P.n_min && a.crit() > P.destroy));
    meanAcc += y; meanN++;
  }
  function retract(a, x) {   // move the face nearest to x just past x, along the dimension where it is nearest
    let bd = 0, bs = 0, bdist = Infinity;
    for (let d = 0; d < 2; d++) for (const side of [0, 1]) { const dist = side ? a.hi[d] - x[d] : x[d] - a.lo[d]; if (dist < bdist) { bdist = dist; bd = d; bs = side; } }
    if (bs) a.hi[bd] = x[bd] - 1e-6; else a.lo[bd] = x[bd] + 1e-6;
    stats.retracted++;
    if (a.hi[0] <= a.lo[0] || a.hi[1] <= a.lo[1]) agents.splice(agents.indexOf(a), 1);
  }
  let roll = [];
  function step() {
    const x = [rand(), rand()], y = truth(x[0], x[1]) + NOISE_SD * gauss();
    roll.push((predict(x) - y) ** 2); if (roll.length > 300) roll.shift();
    learn(x, y); t++;
  }

  // ------------------------------------------------------------------ the tree of rules (as inspect.distill_tree)
  function families(U) {
    // features: centred log relevance (1/ls) per input, and the mean output level (scaled)
    const F = U.map((a) => { const r = a.ls.map((l) => Math.log(1 / l)), m = (r[0] + r[1]) / 2; return [r[0] - m, r[1] - m, a.mu ?? 0]; });
    const sd = Math.sqrt(F.reduce((p, f) => p + f[2] ** 2, 0) / Math.max(1, F.length)) || 1;
    F.forEach((f) => { f[2] *= LEVEL_WEIGHT / sd; });
    const k = Math.min(K_FAM, F.length), C = [F[0].slice()];
    while (C.length < k) {          // farthest-point initialisation (deterministic)
      let bi = 0, bd = -1; F.forEach((f, i) => { const d = Math.min(...C.map((c) => (f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2 + (f[2] - c[2]) ** 2)); if (d > bd) { bd = d; bi = i; } });
      C.push(F[bi].slice());
    }
    let lab = new Array(F.length).fill(0);
    for (let it = 0; it < 15; it++) {
      lab = F.map((f) => { let b = 0, bd = Infinity; C.forEach((c, j) => { const d = (f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2 + (f[2] - c[2]) ** 2; if (d < bd) { bd = d; b = j; } }); return b; });
      C.forEach((c, j) => { const m = F.filter((_, i) => lab[i] === j); if (m.length) for (let d = 0; d < 3; d++) c[d] = m.reduce((p, f) => p + f[d], 0) / m.length; });
    }
    const map = new Map(); U.forEach((a, i) => map.set(a.id, lab[i])); return map;
  }
  let tree = null, famColour = new Map();
  function distill(maxLeaves, weighted) {
    const U = agents.filter((a) => a.useful()); if (U.length < 2) { tree = null; return; }
    const fam = families(U);
    // stable colours: a family takes the colour of the previous family of most of its agents
    const pts = [];
    const r = (() => { let s = 99; return () => { s = (s * 16807) % 2147483647; return s / 2147483647; }; })();
    for (let i = 0; i < NPTS; i++) {
      const x = [r(), r()], A = answering(x);
      if (!A.length) { pts.push({ x, lab: -1, w: 0.05, a: null }); continue; }
      const top = A.reduce((p, c) => (c.w > p.w ? c : p)).a;
      pts.push({ x, lab: fam.get(top.id), w: weighted ? 0.05 + top.conf() : 1, a: top });
    }
    const labs = [...new Set(pts.map((p) => p.lab))];
    const gini = (S) => { const W = S.reduce((p, q) => p + q.w, 0); if (!W) return 0; let g = 1; for (const l of labs) { const w = S.filter((p) => p.lab === l).reduce((p, q) => p + q.w, 0) / W; g -= w * w; } return g * W; };
    const bestSplit = (S) => {
      let best = null; const base = gini(S);
      for (let d = 0; d < 2; d++) {
        const xs = [...new Set(S.map((p) => Math.round(p.x[d] * 100) / 100))].sort((a, b) => a - b);
        for (let i = 1; i < xs.length; i++) {
          const c = (xs[i - 1] + xs[i]) / 2, L = S.filter((p) => p.x[d] < c), R = S.filter((p) => p.x[d] >= c);
          if (L.length < 15 || R.length < 15) continue;
          const gain = base - gini(L) - gini(R);
          if (!best || gain > best.gain) best = { d, c, gain, L, R };
        }
      }
      return best;
    };
    const rootN = { S: pts, lo: [0, 0], hi: [1, 1] }; let leaves = [rootN];
    while (leaves.length < maxLeaves) {          // best-first growth
      let bi = -1, bs = null;
      leaves.forEach((n, i) => { if (n.split === undefined) n.split = bestSplit(n.S); if (n.split && n.split.gain > 1e-9 && (!bs || n.split.gain > bs.gain)) { bs = n.split; bi = i; } });
      if (bi < 0) break;
      const n = leaves[bi], { d, c, L, R } = bs;
      n.d = d; n.c = c;
      n.left = { S: L, lo: n.lo.slice(), hi: n.hi.slice() }; n.left.hi[d] = c;
      n.right = { S: R, lo: n.lo.slice(), hi: n.hi.slice() }; n.right.lo[d] = c;
      leaves.splice(bi, 1, n.left, n.right);
    }
    let agree = 0, wsum = 0;
    for (const L of leaves) {                     // leaf statistics
      const S = L.S, W = S.reduce((p, q) => p + q.w, 0), byLab = new Map();
      S.forEach((p) => byLab.set(p.lab, (byLab.get(p.lab) || 0) + p.w));
      const [maj, wm] = [...byLab.entries()].reduce((p, q) => (q[1] > p[1] ? q : p), [null, -1]);
      L.maj = maj; L.purity = wm / W; agree += wm; wsum += W; L.share = S.length / pts.length;
      const A = S.filter((p) => p.a), wa = A.reduce((p, q) => p + q.w, 0) || 1;
      L.conf = A.reduce((p, q) => p + q.w * q.a.conf(), 0) / wa; L.err = A.reduce((p, q) => p + q.w * Math.sqrt(q.a.err), 0) / wa;
      // the leaf's rule: sensitivities of the agents of its main family (the impurity is reported apart)
      const Am = A.filter((p) => p.lab === maj).length ? A.filter((p) => p.lab === maj) : A, wm2 = Am.reduce((p, q) => p + q.w, 0) || 1;
      const rel = [0, 1].map((d) => Am.reduce((p, q) => p + q.w * (1 / q.a.ls[d]), 0) / wm2), mx = Math.max(...rel);
      L.depends = rel.map((v, d) => (v >= 0.5 * mx ? `x${d}` : null)).filter(Boolean).join(", ") || "-";
      L.source = S.filter((p) => !p.a).length / S.length;
      // truth for comparison: majority regime of the leaf's points, and its inputs
      const rg = [0, 0, 0]; S.forEach((p) => rg[regime(p.x[0], p.x[1])]++); L.regime = rg.indexOf(Math.max(...rg)); L.regimePurity = Math.max(...rg) / S.length;
    }
    tree = { root: rootN, leaves, fidelity: agree / wsum, n: U.length };
    // colours per family
    // each family keeps the colour most of its agents had before; collisions get a free colour
    const votes = new Map();
    for (const [id, f] of fam) { const c = famColour.get(id); if (c === undefined) continue; const v = votes.get(f) || new Map(); v.set(c, (v.get(c) || 0) + 1); votes.set(f, v); }
    const nc = new Map(), used = new Set();
    const cand = []; for (const [f, v] of votes) for (const [c, n] of v) cand.push([n, f, c]);
    cand.sort((a, b) => b[0] - a[0]);
    for (const [, f, c] of cand) if (!nc.has(f) && !used.has(c)) { nc.set(f, c); used.add(c); }
    let next = 0; for (const f of new Set(fam.values())) if (!nc.has(f)) { while (used.has(next)) next++; nc.set(f, next); used.add(next); }
    famColour = new Map(); for (const [id, f] of fam) famColour.set(id, nc.get(f));
    tree.colourOf = (lab) => (lab < 0 ? FAM[5] : FAM[nc.get(lab) % 5]);
  }

  // ------------------------------------------------------------------ interface
  root.innerHTML = `
    <div class="ctxd-controls">
      <button data-a="play" class="md-button md-button--primary">Pause</button>
      <button data-a="reset" class="md-button">Reset</button>
      <button data-a="change" class="md-button" title="Change the function in the left half (regime A)">Change regime A</button>
      <label>World <select data-a="world"><option value="aligned">aligned boundaries</option><option value="oblique">oblique boundary (B | C)</option></select></label>
      <label>Leaves <select data-a="leaves"><option>2</option><option selected>3</option><option>4</option><option>6</option><option>8</option></select></label>
      <label><input type="checkbox" data-a="weighted" checked> weight by the agents' quality</label>
      <label><input type="checkbox" data-a="truth" checked> true boundaries</label>
      <label>Speed <select data-a="speed"><option value="4">slow</option><option value="15" selected>normal</option><option value="40">fast</option></select></label>
    </div>
    <div class="ctxt-row"><canvas class="ctxt-map"></canvas><canvas class="ctxt-tree"></canvas></div>
    <div class="ctxd-stats ctxt-stats"></div>
    <div class="ctxd-rules ctxt-rules"></div>`;
  const cMap = root.querySelector(".ctxt-map"), cTree = root.querySelector(".ctxt-tree"),
    statsEl = root.querySelector(".ctxt-stats"), rulesEl = root.querySelector(".ctxt-rules");
  let playing = true, speed = 15, maxLeaves = 3, weighted = true, showTruth = true;
  function reset() { seed = 11; agents = []; t = 0; nextId = 0; stats = { created: 0, retracted: 0 }; meanAcc = 0; meanN = 0; roll = []; tree = null; famColour = new Map(); changed = false; }
  root.addEventListener("click", (e) => {
    const a = e.target.dataset && e.target.dataset.a;
    if (a === "play") { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; }
    if (a === "reset") reset();
    if (a === "change") changed = !changed;
  });
  root.addEventListener("change", (e) => {
    const a = e.target.dataset.a;
    if (a === "world") worldKind = e.target.value;
    if (a === "leaves") { maxLeaves = +e.target.value; distill(maxLeaves, weighted); }
    if (a === "weighted") { weighted = e.target.checked; distill(maxLeaves, weighted); }
    if (a === "truth") showTruth = e.target.checked;
    if (a === "speed") speed = +e.target.value;
  });
  function css(v, d) { return getComputedStyle(root).getPropertyValue(v).trim() || d; }
  function size(c, w, h) {
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    c.style.width = w + "px"; c.style.height = h + "px"; const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return g;
  }
  const confFill = (c, alpha) => `rgba(47,111,223,${((0.12 + 0.8 * c) * (alpha ?? 1)).toFixed(2)})`;

  let mapCache = null;
  function drawMap() {
    const W = Math.min(340, root.clientWidth * 0.42), M = 26, S = W - M - 6, g = size(cMap, W, W);
    const X = (x) => M + x * S, Y = (y) => 6 + (1 - y) * S, fgm = css("--md-default-fg-color--light", "#777");
    g.clearRect(0, 0, W, W);
    if (!mapCache || t % 4 === 0) {   // who answers: colour of its family, opacity = its confidence
      mapCache = [];
      for (let i = 0; i < NMAP; i++) for (let j = 0; j < NMAP; j++) {
        const x = [(i + 0.5) / NMAP, (j + 0.5) / NMAP], A = answering(x);
        if (!A.length) { mapCache.push([i, j, null, 0]); continue; }
        const top = A.reduce((p, c) => (c.w > p.w ? c : p)).a; mapCache.push([i, j, top, top.conf()]);
      }
    }
    for (const [i, j, a, c] of mapCache) {
      g.fillStyle = a ? (FAM[(famColour.get(a.id) ?? 5) % 5]) : "#ddd"; g.globalAlpha = a ? 0.1 + 0.45 * c : 0.4;
      g.fillRect(X(i / NMAP), Y((j + 1) / NMAP), S / NMAP + 0.5, S / NMAP + 0.5);
    }
    g.globalAlpha = 1;
    // agents' boxes
    g.strokeStyle = "rgba(0,0,0,0.18)"; g.lineWidth = 0.6;
    for (const a of agents) if (a.useful()) g.strokeRect(X(Math.max(0, a.lo[0])), Y(Math.min(1, a.hi[1])), (Math.min(1, a.hi[0]) - Math.max(0, a.lo[0])) * S, (Math.min(1, a.hi[1]) - Math.max(0, a.lo[1])) * S);
    // the tree's partition
    if (tree) {
      g.strokeStyle = "#111"; g.lineWidth = 2;
      (function walk(n) { if (n.d === undefined) return;
        g.beginPath(); if (n.d === 0) { g.moveTo(X(n.c), Y(n.lo[1])); g.lineTo(X(n.c), Y(n.hi[1])); } else { g.moveTo(X(n.lo[0]), Y(n.c)); g.lineTo(X(n.hi[0]), Y(n.c)); }
        g.stroke(); walk(n.left); walk(n.right); })(tree.root);
      tree.leaves.forEach((L, k) => { g.fillStyle = "#111"; g.font = "bold 12px sans-serif"; g.fillText(String(k + 1), X((L.lo[0] + L.hi[0]) / 2) - 4, Y((L.lo[1] + L.hi[1]) / 2) + 4); });
    }
    // true boundaries
    if (showTruth) {
      g.strokeStyle = "#d64545"; g.setLineDash([5, 4]); g.lineWidth = 1.5; g.beginPath();
      g.moveTo(X(0.5), Y(0)); g.lineTo(X(0.5), Y(1));
      if (worldKind === "aligned") { g.moveTo(X(0.5), Y(0.4)); g.lineTo(X(1), Y(0.4)); } else { g.moveTo(X(0.5), Y(0.6)); g.lineTo(X(1), Y(0.1)); }
      g.stroke(); g.setLineDash([]);
      g.fillStyle = "#d64545"; g.font = "11px sans-serif";
      g.fillText("A", X(0.25), Y(0.95)); g.fillText("B", X(0.9), Y(0.08)); g.fillText("C", X(0.9), Y(0.9));
    }
    g.fillStyle = fgm; g.font = "11px sans-serif"; g.fillText("x0 →", X(0.85), W - 1); g.save(); g.translate(10, Y(0.1)); g.rotate(-Math.PI / 2); g.fillText("x1 →", 0, 0); g.restore();
    g.strokeStyle = fgm; g.lineWidth = 1; g.strokeRect(X(0), Y(1), S, S);
  }

  function drawTree() {
    const W = Math.max(280, root.clientWidth - Math.min(340, root.clientWidth * 0.42) - 16), H = Math.min(340, root.clientWidth * 0.42), g = size(cTree, W, H);
    g.clearRect(0, 0, W, H); const fg = css("--md-default-fg-color", "#222"), fgm = css("--md-default-fg-color--light", "#777");
    if (!tree) { g.fillStyle = fgm; g.font = "12px sans-serif"; g.fillText("waiting for useful agents…", 10, 20); return; }
    // layout: leaves evenly spaced, internal nodes centred over their leaves; depth sets y
    let k = 0, depth = 0;
    (function lay(n, d) { depth = Math.max(depth, d); n.depth = d; if (n.d === undefined) { n.px = k++; return; } lay(n.left, d + 1); lay(n.right, d + 1); n.px = (n.left.px + n.right.px) / 2; })(tree.root, 0);
    const nl = tree.leaves.length, bw = Math.min(118, (W - 10) / nl - 6), xs = (p) => 5 + (p + 0.5) * (W - 10) / nl, ys = (d) => 18 + d * (H - 100) / Math.max(1, depth);
    g.font = "11px sans-serif"; g.textAlign = "center";
    (function draw(n) {
      if (n.d === undefined) return;
      for (const ch of [n.left, n.right]) { g.strokeStyle = fgm; g.lineWidth = 1; g.beginPath(); g.moveTo(xs(n.px), ys(n.depth) + 8); g.lineTo(xs(ch.px), ys(ch.depth) - 8); g.stroke(); draw(ch); }
      const txt = `x${n.d} < ${n.c.toFixed(2)}`, w = g.measureText(txt).width + 10;
      g.fillStyle = css("--md-default-bg-color", "#fff"); g.strokeStyle = fg; g.fillRect(xs(n.px) - w / 2, ys(n.depth) - 9, w, 18); g.strokeRect(xs(n.px) - w / 2, ys(n.depth) - 9, w, 18);
      g.fillStyle = fg; g.fillText(txt, xs(n.px), ys(n.depth) + 4);
    })(tree.root);
    tree.leaves.forEach((L, i) => {
      const x = xs(L.px), y = ys(L.depth) - 9, h = 74;
      g.fillStyle = confFill(L.conf); g.fillRect(x - bw / 2, y, bw, h);
      g.strokeStyle = tree.colourOf(L.maj); g.lineWidth = 3; g.setLineDash(L.purity < 0.7 ? [4, 3] : []); g.strokeRect(x - bw / 2, y, bw, h); g.setLineDash([]);
      g.fillStyle = L.conf > 0.55 ? "#fff" : fg;
      const wide = bw >= 100, fs = wide ? 11 : 9.5;
      g.font = `bold ${fs}px sans-serif`; g.fillText(wide ? `leaf ${i + 1}: y(${L.depends})` : `${i + 1}: y(${L.depends.replace(" ", "")})`, x, y + 14);
      g.font = `${fs}px sans-serif`;
      if (wide) {
        g.fillText(`confidence ${L.conf.toFixed(2)}`, x, y + 29); g.fillText(`error ${L.err.toFixed(3)}`, x, y + 43);
        g.fillText(`purity ${L.purity.toFixed(2)}`, x, y + 57); g.fillText(`${(100 * L.share).toFixed(0)} % of points`, x, y + 71);
      } else {
        g.fillText(`conf ${L.conf.toFixed(2)}`, x, y + 29); g.fillText(`err ${L.err.toFixed(2)}`, x, y + 43);
        g.fillText(`pur ${L.purity.toFixed(2)}`, x, y + 57); g.fillText(`${(100 * L.share).toFixed(0)} %`, x, y + 71);
      }
    });
    g.textAlign = "left"; g.fillStyle = fgm;
    g.fillText(`fidelity ${tree.fidelity.toFixed(2)} · fill = confidence · outline = family · dashed: purity < 0.7`, 5, H - 4);
  }

  function drawText() {
    const rmse = roll.length ? Math.sqrt(roll.reduce((a, b) => a + b, 0) / roll.length) : 0;
    statsEl.innerHTML = `t = ${t} · RMSE (last 300) <b>${rmse.toFixed(3)}</b> (noise ${NOISE_SD}) · ${agents.length} agents, ${agents.filter((a) => a.useful()).length} useful
      · ${tree ? tree.leaves.length : 0} leaves from ${K_FAM} families${changed ? " · <b>regime A changed</b>" : ""}`;
    if (!tree) { rulesEl.innerHTML = ""; return; }
    rulesEl.innerHTML = tree.leaves.map((L, i) => {
      const cond = []; for (let d = 0; d < 2; d++) { if (L.lo[d] > 0) cond.push(`x${d} ≥ ${L.lo[d].toFixed(2)}`); if (L.hi[d] < 1) cond.push(`x${d} < ${L.hi[d].toFixed(2)}`); }
      const ok = L.depends === DEPENDS[L.regime];
      return `<div class="ctxd-rule" style="border-left-color:${confFill(L.conf)}"><b>${i + 1}.</b> if ${cond.join(" and ") || "anywhere"}: y depends on <b>${L.depends}</b>
        | confidence ${L.conf.toFixed(2)}, error ${L.err.toFixed(3)}, purity ${L.purity.toFixed(2)}, ${(100 * L.share).toFixed(0)} % of points
        <span class="ctxt-truth">— truth: mostly regime ${"ABC"[L.regime]} (${(100 * L.regimePurity).toFixed(0)} %), which depends on ${DEPENDS[L.regime]} ${ok ? "✓" : "✗"}</span></div>`;
    }).join("");
  }

  let visible = true;
  if ("IntersectionObserver" in window) new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(root);
  let frames = 0;
  function frame() {
    if (!document.body.contains(root)) return;
    if (playing && visible) for (let i = 0; i < speed; i++) step();
    if (visible) { if (frames % 45 === 0) distill(maxLeaves, weighted); drawMap(); drawTree(); if (frames % 15 === 0) drawText(); }
    frames++; requestAnimationFrame(frame);
  }
  root._agents = () => agents; root._tree = () => tree;   // for inspection from the console
  reset(); requestAnimationFrame(frame);
  }
  if (typeof document$ !== "undefined") document$.subscribe(start);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
