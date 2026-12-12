/* ctxlearn live demo: kernel context agents learning a 1-D stream that you can change.
 * The agents follow the same rules as the library (python/ctxlearn/reference.py), in one dimension:
 * box zones, bounded memory with forgetting, a small Gaussian-process model each, criticality err / err_source,
 * retraction (inexactitude), extension or creation (incompetence), destruction (uselessness), 1/err weighting.
 * Everything runs in your browser; nothing is precomputed. */
(function () {
  "use strict";
  function start() {
  const root = document.getElementById("ctx-demo");
  if (!root || root.dataset.ready) return;
  root.dataset.ready = "1";

  // ------------------------------------------------------------------ parameters (as in ctxlearn.Params)
  const P = {
    radius: 0.12, neighbourhood: 0.03, tau: 3.0, n_min: 6, destroy: 50.0, ema: 0.05,
    capacity: 60, memory: 30, length_scale: 0.035, noise: 0.01,
    adapt_every: 10, adapt_steps: 5, adapt_rate: 0.3, sensitivity_range: 20,   // learned sensitivity (when ticked)
    boundary_split: 0.05,                                   // cut at hidden boundaries (when ticked)
    conflict: 0.3, conflict_rate: 0.05, wake: 0.1,          // dormancy (when ticked; rate 0.02 in the library)
  };
  let adaptOn = false, splitOn = false, dormOn = false;
  const WINDOW = 1500, NOISE_SD = 0.05, YMIN = -2.4, YMAX = 2.4, GRID = 300, HIST = 4000, ROLL = 200;
  const COL = { agents: "#2f6fdf", useless: "#9aa3ad", source: "#7a7f87", window: "#e08a1e",
                retract: "#d64545", create: "#2a9d5b", neighbour: "#8fb3f0", sleep: "#8a4fbf", wake: "#d9a400",
                split: "#222222" };

  // ------------------------------------------------------------------ seeded random numbers
  let seed = 7;
  function rand() {            // mulberry32
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function gauss() { const u = 1 - rand(), v = rand(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ------------------------------------------------------------------ the world
  const WORLDS = {
    waves: (x) => 0.8 * Math.sin(2 * Math.PI * 2 * x) + 0.3 * Math.sin(2 * Math.PI * 5 * x),
    steps: (x) => [0.9, -0.6, 1.4, 0.2, -1.2, 0.7, -0.2, 1.1][Math.min(7, Math.floor(x * 8))],
    chirp: (x) => 2.2 * Math.sqrt(x * (1 - x)) * Math.sin(2 * Math.PI * 1.05 / (x + 0.08)),
  };
  const ORDER = ["waves", "steps", "chirp"];
  let world, bumps, modelWorld;
  function truth(x) {
    let v = WORLDS[world](x);
    for (const b of bumps) v += b.a * Math.exp(-0.5 * ((x - b.x) / b.w) ** 2);
    return v;
  }

  // ------------------------------------------------------------------ small linear algebra
  function cholSolve(K, n, b) {          // K symmetric positive definite (row-major n x n), returns K^-1 b
    const L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = K[i * n + j];
        for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
        L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
      }
    }
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * z[k]; z[i] = s / L[i * n + i]; }
    const x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
    return x;
  }
  function logML(X, Y, ls) {             // log marginal likelihood of a GP (constant mean = data mean)
    const n = X.length; if (n < 2) return 0;
    const mu = Y.reduce((a, b) => a + b, 0) / n, y = Y.map((v) => v - mu), L = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      let s = kern(X[i], X[j], ls) + (i === j ? P.noise : 0);
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j * n + j];
    }
    const z = new Float64Array(n); let q = 0, ld = 0;
    for (let i = 0; i < n; i++) { let s = y[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * z[k]; z[i] = s / L[i * n + i]; q += z[i] * z[i]; ld += Math.log(L[i * n + i]); }
    return -0.5 * q - ld - 0.5 * n * Math.log(2 * Math.PI);
  }
  const kern = (a, b, ls) => Math.exp(-0.5 * ((a - b) / ls) ** 2);

  // ------------------------------------------------------------------ one context agent
  class Agent {
    constructor(x, y, es) {
      this.lo = x - P.radius / 2; this.hi = x + P.radius / 2;
      this.X = [x]; this.Y = [y]; this.err = es; this.errsrc = es; this.dirty = true; this.born = t;
      this.flash = 0; this.ls = P.length_scale; this.since = 0; this.id = ++nextId; this.parent = 0;
      this.dormant = false; this.fail = 0; this.errRef = es; this.dormancies = 0; this.wakes = 0; this.lastActive = t;
    }
    grad(x) {                    // exact slope of the agent's GP mean at x
      this.fit(); let g = 0;
      for (let i = 0; i < this.n; i++) g += this.alpha[i] * kern(this.X[i], x, this.ls) * (this.X[i] - x) / (this.ls * this.ls);
      return g;
    }
    conf() { return Math.max(0, Math.min(1, 1 - Math.sqrt(this.err / Math.max(this.errsrc, 1e-12)))); }
    // hidden boundary (as agent.rs hidden_boundary): is the memory better explained by two GPs cut at a quantile?
    hiddenBoundary() {
      const n = this.n;
      if (n < 4 * P.n_min || this.hi - this.lo < 3 * this.ls || this.ls >= P.length_scale) return null;
      const whole = logML(this.X, this.Y, this.ls), xs = [...this.X].sort((a, b) => a - b); let best = null;
      for (const q of [0.2, 0.35, 0.5, 0.65, 0.8]) {
        const cut = xs[Math.floor((n - 1) * q)], L = [], R = [];
        this.X.forEach((v, i) => (v <= cut ? L : R).push(i));
        if (L.length < 2 * P.n_min || R.length < 2 * P.n_min) continue;
        const gain = (logML(L.map((i) => this.X[i]), L.map((i) => this.Y[i]), P.length_scale)
                    + logML(R.map((i) => this.X[i]), R.map((i) => this.Y[i]), P.length_scale) - whole) / n;
        if (!best || gain > best.gain) best = { cut, gain };
      }
      return best;
    }
    zoneToMemory() { const mn = Math.min(...this.X), mx = Math.max(...this.X), m = 0.05 * Math.max(mx - mn, 1e-9); this.lo = mn - m; this.hi = mx + m; }
    get n() { return this.X.length; }
    fit() {
      if (!this.dirty) return;
      const n = this.n, K = new Float64Array(n * n);
      this.mu = this.Y.reduce((a, b) => a + b, 0) / n;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = kern(this.X[i], this.X[j], this.ls) + (i === j ? P.noise : 0);
      this.alpha = cholSolve(K, n, this.Y.map((v) => v - this.mu));
      this.dirty = false;
    }
    f(x) {
      this.fit();
      let v = this.mu;
      for (let i = 0; i < this.n; i++) v += kern(this.X[i], x, this.ls) * this.alpha[i];
      return v;
    }
    add(x, y) {
      this.X.push(x); this.Y.push(y); this.since++;
      if (this.n > P.memory) { this.X.shift(); this.Y.shift(); }   // overflow 'forget'
      this.dirty = true;
      if (adaptOn && this.since >= P.adapt_every && this.n >= 2 * P.n_min) { this.since = 0; this.adapt(); this.adapted = true; }
    }
    // learned sensitivity (one input here: the agent's own length scale), as in reference._adapt:
    // gradient ascent on the log marginal likelihood of its memory w.r.t. log(ls).
    adapt() {
      const n = this.n, mu = this.Y.reduce((a, b) => a + b, 0) / n, y = this.Y.map((v) => v - mu);
      const lo = Math.log(P.length_scale / P.sensitivity_range), hi = Math.log(P.length_scale * P.sensitivity_range);
      let th = Math.log(this.ls);
      for (let s = 0; s < P.adapt_steps; s++) {
        const ls = Math.exp(th), Kf = new Float64Array(n * n), K = new Float64Array(n * n);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { Kf[i * n + j] = kern(this.X[i], this.X[j], ls); K[i * n + j] = Kf[i * n + j] + (i === j ? P.noise : 0); }
        const al = cholSolve(K, n, y), G = [];
        for (let j = 0; j < n; j++) { const e = new Float64Array(n); e[j] = 1; G.push(cholSolve(K, n, e)); }
        let g = 0;
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) g += (al[i] * al[j] - G[j][i]) * Kf[i * n + j] * (this.X[i] - this.X[j]) ** 2;
        g *= 0.5 / (ls * ls) / n;
        th = Math.min(hi, Math.max(lo, th + P.adapt_rate * g / Math.max(1, Math.abs(g))));
      }
      this.ls = Math.exp(th); this.dirty = true;   // the box does not follow (zone_follows=False): see demo.md
    }
    useful() { return !this.dormant && this.n >= P.n_min && this.err < this.errsrc; }
    crit() { return this.err / Math.max(this.errsrc, 1e-12); }
    inside(x, m) { return !this.dormant && this.lo - m <= x && x <= this.hi + m; }
  }

  // ------------------------------------------------------------------ the collective
  let agents, stats, t, neighboursPredict, nextId = 0;
  function addTo(a, x, y) {      // learn the example; after an adaptation, maybe cut at a hidden boundary (free slot only)
    a.add(x, y); a.lastActive = t;
    if (!splitOn || !a.adapted) return; a.adapted = false;
    if (agents.length >= P.capacity) return;
    const hb = a.hiddenBoundary();
    if (!hb || hb.gain <= P.boundary_split) return;
    const L = [], R = []; a.X.forEach((v, i) => (v <= hb.cut ? L : R).push(i));
    const b = new Agent(a.X[R[0]], a.Y[R[0]], a.err);
    b.X = R.map((i) => a.X[i]); b.Y = R.map((i) => a.Y[i]); b.lo = hb.cut; b.hi = a.hi; b.errsrc = a.errsrc; b.errRef = a.errRef;
    b.parent = a.id; b.dirty = true;
    a.X = L.map((i) => a.X[i]); a.Y = L.map((i) => a.Y[i]); a.hi = hb.cut; a.ls = P.length_scale; a.dirty = true;
    agents.push(b); stats.splits++; marks.push({ x: hb.cut, t, c: COL.split });
  }
  function predict(x, s) {
    for (const [status, m] of neighboursPredict ? [[0, 0], [1, P.neighbourhood]] : [[0, 0]]) {
      const U = agents.filter((a) => a.inside(x, m) && a.useful());
      if (U.length) {
        let num = 0, den = 0;
        for (const a of U) { const w = 1 / Math.max(a.err, 1e-12); num += w * a.f(x); den += w; }
        return [num / den, status];
      }
    }
    return [s, 2];
  }
  function learn(x, y, s) {
    const es = (y - s) ** 2, eta = P.ema, tau2 = P.tau ** 2;
    if (dormOn) {                                    // dormant agents listen to their zone, and wake if it fits again
      for (const a of agents) if (a.dormant && a.lo <= x && x <= a.hi) {
        const ind = (y - a.f(x)) ** 2 > tau2 * a.errRef ? 1 : 0;
        a.fail = (1 - P.conflict_rate) * a.fail + P.conflict_rate * ind;
        if (a.fail < P.wake) { a.dormant = false; a.fail = 0; a.wakes++; a.lastActive = t; stats.wakes++;
          a.flash = 1; a.flashCol = COL.wake; marks.push({ x, t, c: COL.wake }); }
      }
    }
    const cov = agents.filter((a) => a.inside(x, 0));
    if (cov.length) {
      let slept = 0;
      for (const a of cov) {
        const e2 = (y - a.f(x)) ** 2;
        if (dormOn && a.n >= P.n_min) {               // conflict criticality: share of recent examples it cannot explain
          const ind = e2 > tau2 * a.errRef ? 1 : 0;
          a.fail = (1 - P.conflict_rate) * a.fail + P.conflict_rate * ind;
          if (!ind) a.errRef = (1 - eta) * a.errRef + eta * e2;
          if (a.fail > P.conflict) {                  // lasting conflict: the regime changed here; keep it, step aside
            a.dormant = true; a.zoneToMemory(); a.fail = 1; a.dormancies++; slept++; stats.dormancies++;
            a.flash = 1; a.flashCol = COL.sleep; marks.push({ x, t, c: COL.sleep }); continue;
          }
        }
        const changing = dormOn && a.fail > 0.5 * P.conflict;   // a failure while conflict builds: a change, not a boundary
        if (a.n >= P.n_min && e2 > tau2 * a.err) {
          a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es;  // errors_on_failure
          if (!changing) retract(a, x);                                                   // inexactitude
        } else {
          a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es;
          if (!changing) addTo(a, x, y);              // while conflict builds, the memory stays its regime's
        }
      }
      if (slept && !agents.some((a) => a.inside(x, 0))) create(x, y, es);
    } else {                                                                              // incompetence
      let best = null, bq = Infinity;
      for (const a of agents) if (a.inside(x, P.neighbourhood)) { const q = (y - a.f(x)) ** 2; if (q < bq) { bq = q; best = a; } }
      if (best && bq <= P.tau ** 2 * best.err) {
        const m = 0.05 * (best.hi - best.lo);
        best.lo = Math.min(best.lo, x - m); best.hi = Math.max(best.hi, x + m);
        best.err = (1 - eta) * best.err + eta * bq; best.errsrc = (1 - eta) * best.errsrc + eta * es;
        addTo(best, x, y); stats.extended++;
      } else create(x, y, es);
    }
    const before = agents.length;                                                         // uselessness
    agents = agents.filter((a) => a.dormant || !(a.n >= 3 * P.n_min && a.crit() > P.destroy));
    stats.destroyed += before - agents.length;
  }
  function create(x, y, es) {
    if (agents.length >= P.capacity) {            // full: evict the agent dormant the longest, else the most critical
      const D = agents.filter((a) => a.dormant);
      let k;
      if (D.length) { const v = D.reduce((p, q) => (q.lastActive < p.lastActive ? q : p)); k = agents.indexOf(v); }
      else { k = 0; agents.forEach((a, i) => { if (!a.dormant && a.crit() > agents[k].crit()) k = i; }); }
      agents.splice(k, 1); stats.destroyed++;
    }
    const a = new Agent(x, y, es); a.flash = 1; a.flashCol = COL.create; agents.push(a); stats.created++;
    marks.push({ x, t, c: COL.create });
  }
  function retract(a, x) {
    const c = Math.max(a.hi - a.lo, 1e-9);
    if (x - a.lo <= a.hi - x) a.lo = x + 1e-6 * c; else a.hi = x - 1e-6 * c;
    a.flash = 1; a.flashCol = COL.retract; stats.retracted++;
    marks.push({ x, t, c: COL.retract });
    if (a.hi <= a.lo) { agents.splice(agents.indexOf(a), 1); stats.destroyed++; }
  }

  // ------------------------------------------------------------------ the sources and the comparator
  // source 'mean': running mean of y (the agents do everything);
  // source 'model': a model of the world as it was at the start (right until the world changes).
  let sourceKind, meanAcc, meanN;
  function source(x) {
    if (sourceKind === "model") return WORLDS[modelWorld](x);
    return meanN ? meanAcc / meanN : 0;
  }
  // comparator: one global GP refitted every 50 steps on the last WINDOW examples (150 of them, evenly spaced)
  let win, winFit;
  function winPredict(x) {
    if (!winFit) return 0;
    let v = winFit.mu;
    for (let i = 0; i < winFit.X.length; i++) v += kern(winFit.X[i], x, P.length_scale) * winFit.alpha[i];
    return v;
  }
  function winRefit() {
    const k = Math.max(1, Math.floor(win.length / 150)), X = [], Y = [];
    for (let i = win.length - 1; i >= 0 && X.length < 150; i -= k) { X.push(win[i][0]); Y.push(win[i][1]); }
    const n = X.length, K = new Float64Array(n * n), mu = Y.reduce((a, b) => a + b, 0) / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = kern(X[i], X[j], P.length_scale) + (i === j ? P.noise : 0);
    winFit = { X, mu, alpha: cholSolve(K, n, Y.map((v) => v - mu)) };
  }

  // ------------------------------------------------------------------ the stream
  let hist, roll, events, marks, recent;
  function step() {
    const x = rand(), y = truth(x) + NOISE_SD * gauss(), s = source(x);
    const [ya, st] = predict(x, s), yw = winPredict(x);
    roll.push([(ya - y) ** 2, (s - y) ** 2, (yw - y) ** 2, st]);
    if (roll.length > ROLL) roll.shift();
    learn(x, y, s);
    meanAcc += y; meanN++;
    win.push([x, y]); if (win.length > WINDOW) win.shift();
    if (t % 50 === 0) winRefit();
    recent.push([x, y, t]); if (recent.length > 150) recent.shift();
    if (t % 5 === 0) {
      const m = [0, 1, 2].map((k) => Math.sqrt(roll.reduce((a, r) => a + r[k], 0) / roll.length));
      hist.push([t, m[0], m[1], m[2]]); if (hist.length > HIST / 5) hist.shift();
    }
    for (const a of agents) a.flash *= 0.9;
    t++;
  }

  // ------------------------------------------------------------------ interface
  root.innerHTML = `
    <div class="ctxd-controls">
      <button data-a="play" class="md-button md-button--primary">Pause</button>
      <button data-a="reset" class="md-button">Reset</button>
      <button data-a="local" class="md-button" title="Add a bump somewhere at random">Local drift</button>
      <button data-a="global" class="md-button" title="Replace the whole function">Global drift</button>
      <label>World <select data-a="world"><option value="waves">waves</option><option value="steps">steps</option><option value="chirp">chirp</option></select></label>
      <label>Source <select data-a="source"><option value="mean">none (running mean)</option><option value="model">a model of the initial world</option></select></label>
      <label>Speed <select data-a="speed"><option value="2">slow</option><option value="8" selected>normal</option><option value="30">fast</option></select></label>
      <label><input type="checkbox" data-a="win" checked> global model on a window</label>
      <label title="Each agent learns its own length scale from its memory (adapt_every=10)"><input type="checkbox" data-a="adapt"> learned sensitivity</label>
      <label title="An agent whose memory is better explained by two models cut at one point splits there (boundary_split=0.05; needs learned sensitivity)"><input type="checkbox" data-a="split"> cut at hidden boundaries</label>
      <label title="An agent in lasting conflict with its zone goes dormant, keeps its knowledge, and wakes when its regime returns (dormancy=True)"><input type="checkbox" data-a="dorm"> dormancy</label>
      <button data-a="back" class="md-button" title="Go back to the previous world (a regime that returns)">Return to previous world</button>
    </div>
    <canvas class="ctxd-main" title="Click anywhere: the world bends towards your click there"></canvas>
    <div class="ctxd-legend">
      <span><i style="background:var(--md-default-fg-color--light)"></i>true function</span>
      <span><i style="background:${COL.agents}"></i>agents (+ source where none is useful)</span>
      <span><i style="background:${COL.source}"></i>source</span>
      <span class="ctxd-wl"><i style="background:${COL.window}"></i>global GP refitted on the last ${WINDOW} examples</span>
      <span><i style="background:${COL.retract}"></i>retraction</span>
      <span><i style="background:${COL.create}"></i>creation</span>
      <span><i style="background:${COL.split}"></i>cut</span>
      <span><i style="background:${COL.sleep}"></i>dormancy</span>
      <span><i style="background:${COL.wake}"></i>wake-up</span>
    </div>
    <div class="ctxd-explain"><i>Hover over the plot: the card shows who answers there, with which weight, which exact slope and which confidence.</i></div>
    <canvas class="ctxd-err"></canvas>
    <div class="ctxd-stats"></div>
    <details class="ctxd-rulebox" open><summary><b>Rules read from the organisation</b> (where the answering agent changes; colour = confidence)</summary><div class="ctxd-rules"></div></details>`;
  const cMain = root.querySelector(".ctxd-main"), cErr = root.querySelector(".ctxd-err"), statsEl = root.querySelector(".ctxd-stats");
  const explainEl = root.querySelector(".ctxd-explain"), rulesEl = root.querySelector(".ctxd-rules");
  let hoverX = null, prevWorlds = [];
  cMain.addEventListener("mousemove", (e) => { const r = cMain.getBoundingClientRect(), g = geom(cMain); const x = (e.clientX - r.left - g.l) / g.w; hoverX = x >= 0 && x <= 1 ? x : null; });
  cMain.addEventListener("mouseleave", () => { hoverX = null; });
  let playing = true, speed = 8, showWin = true;

  function reset() {
    seed = 7; world = root.querySelector('[data-a="world"]').value; modelWorld = world; bumps = [];
    agents = []; stats = { created: 0, retracted: 0, extended: 0, destroyed: 0, splits: 0, dormancies: 0, wakes: 0 }; t = 0; nextId = 0; prevWorlds = [];
    sourceKind = root.querySelector('[data-a="source"]').value; neighboursPredict = sourceKind === "mean";
    meanAcc = 0; meanN = 0; win = []; winFit = null; hist = []; roll = []; events = []; marks = []; recent = [];
  }
  function localDrift(x0, target) {
    const x = x0 ?? 0.1 + 0.8 * rand();
    const a = target === undefined ? (rand() < 0.5 ? -1 : 1) * (0.8 + 0.6 * rand()) : target - truth(x);
    prevWorlds.push({ world, bumps: bumps.slice() }); bumps = bumps.concat([{ x, a, w: 0.035 }]); events.push({ t, kind: "local", x });
  }
  function backDrift() {
    if (!prevWorlds.length) return;
    const w = prevWorlds.pop(); world = w.world; bumps = w.bumps;
    root.querySelector('[data-a="world"]').value = world; events.push({ t, kind: "return" });
  }
  function globalDrift() {
    prevWorlds.push({ world, bumps: bumps.slice() });
    world = ORDER[(ORDER.indexOf(world) + 1) % ORDER.length]; bumps = [];
    root.querySelector('[data-a="world"]').value = world; events.push({ t, kind: "global" });
  }
  root.addEventListener("click", (e) => {
    const a = e.target.dataset && e.target.dataset.a;
    if (a === "play") { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; }
    if (a === "reset") reset();
    if (a === "local") localDrift();
    if (a === "global") globalDrift();
    if (a === "back") backDrift();
  });
  root.addEventListener("change", (e) => {
    const a = e.target.dataset.a;
    if (a === "world") { prevWorlds.push({ world, bumps: bumps.slice() }); world = e.target.value; bumps = []; events.push({ t, kind: "global" }); }
    if (a === "split") { splitOn = e.target.checked; if (splitOn && !adaptOn) { const c = root.querySelector('[data-a="adapt"]'); c.checked = true; adaptOn = true; } }
    if (a === "dorm") { dormOn = e.target.checked; if (!dormOn) for (const ag of agents) { ag.dormant = false; ag.fail = 0; } }
    if (a === "source") reset();
    if (a === "speed") speed = +e.target.value;
    if (a === "adapt") { adaptOn = e.target.checked; if (!adaptOn) { for (const ag of agents) { ag.ls = P.length_scale; ag.dirty = true; }
      splitOn = false; root.querySelector('[data-a="split"]').checked = false; } }
    if (a === "win") { showWin = e.target.checked; root.querySelector(".ctxd-wl").style.opacity = showWin ? 1 : 0.35; }
  });
  cMain.addEventListener("click", (e) => {
    const r = cMain.getBoundingClientRect(), g = geom(cMain);
    const x = (e.clientX - r.left - g.l) / g.w, y = YMAX - ((e.clientY - r.top - g.t) / g.h) * (YMAX - YMIN);
    if (x >= 0 && x <= 1 && e.clientY - r.top < g.t + g.h) localDrift(x, Math.max(YMIN, Math.min(YMAX, y)));
  });

  // ------------------------------------------------------------------ drawing
  function css(v, d) { return getComputedStyle(root).getPropertyValue(v).trim() || d; }
  function sizeCanvas(c, h) {
    const w = c.clientWidth || root.clientWidth, dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    c.style.height = h + "px";
    const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return [ctx, w, h];
  }
  function geom(c) { const w = c.clientWidth; return { l: 34, t: 8, w: w - 44, h: 250 }; }

  function drawMain() {
    const [g, W, H] = sizeCanvas(cMain, 340), G = geom(cMain), fg = css("--md-default-fg-color", "#222"),
      fgl = css("--md-default-fg-color--lighter", "#aaa"), fgm = css("--md-default-fg-color--light", "#777");
    const X = (x) => G.l + x * G.w, Y = (y) => G.t + (YMAX - y) / (YMAX - YMIN) * G.h;
    g.clearRect(0, 0, W, H);
    g.strokeStyle = fgl; g.lineWidth = 1; g.font = "11px sans-serif"; g.fillStyle = fgm;
    for (const v of [-2, -1, 0, 1, 2]) { g.beginPath(); g.moveTo(G.l, Y(v)); g.lineTo(G.l + G.w, Y(v)); g.globalAlpha = 0.35; g.stroke(); g.globalAlpha = 1; g.fillText(v, 6, Y(v) + 4); }
    // recent examples
    g.fillStyle = fgm;
    for (const [x, y, tt] of recent) { g.globalAlpha = 0.15 + 0.6 * (1 - (t - tt) / 150); g.beginPath(); g.arc(X(x), Y(y), 1.8, 0, 7); g.fill(); }
    g.globalAlpha = 1;
    const curve = (fn, col, w, dash) => {
      g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash || []); g.beginPath();
      for (let i = 0; i <= GRID; i++) { const x = i / GRID, y = Math.max(YMIN - 1, Math.min(YMAX + 1, fn(x))); i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); }
      g.stroke(); g.setLineDash([]);
    };
    curve(truth, fg, 1.2, [4, 3]);
    curve(source, COL.source, 1.5);
    if (showWin) curve(winPredict, COL.window, 1.5);
    // the collective's answer, and who answers where
    const who = new Array(GRID + 1);
    curve((x) => { const [v, s] = predict(x, source(x)); who[Math.round(x * GRID)] = s; return v; }, COL.agents, 2.4);
    // explanation at the hovered point: the answering agents' own models over their boxes, and the exact tangent
    if (hoverX !== null) {
      const ex = explain(hoverX);
      g.strokeStyle = fgm; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(hoverX), G.t); g.lineTo(X(hoverX), G.t + G.h); g.stroke(); g.setLineDash([]);
      for (const c of ex.parts) {
        g.strokeStyle = COL.agents; g.globalAlpha = 0.25 + 0.6 * c.w; g.lineWidth = 1.2; g.beginPath();
        const a0 = Math.max(0, c.a.lo), a1 = Math.min(1, c.a.hi);
        for (let i = 0; i <= 40; i++) { const x = a0 + (a1 - a0) * i / 40, y = Math.max(YMIN, Math.min(YMAX, c.a.f(x))); i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); }
        g.stroke(); g.globalAlpha = 1;
      }
      if (ex.status < 2) {                          // tangent of the collective: exact slope (weighted agents' gradients)
        const d = 0.06; g.strokeStyle = COL.split; g.lineWidth = 1.5; g.beginPath();
        g.moveTo(X(hoverX - d), Y(ex.value - d * ex.slope)); g.lineTo(X(hoverX + d), Y(ex.value + d * ex.slope)); g.stroke();
        g.fillStyle = COL.split; g.beginPath(); g.arc(X(hoverX), Y(ex.value), 3, 0, 7); g.fill();
      }
      explainEl.innerHTML = card(ex);
    }
    // marks: retractions and creations of the last 120 steps
    for (const m of marks) { const a = 1 - (t - m.t) / 120; if (a <= 0) continue; g.globalAlpha = a; g.fillStyle = m.c; g.fillRect(X(m.x) - 1, G.t + G.h - 6, 2, 6); }
    g.globalAlpha = 1; marks = marks.filter((m) => t - m.t < 120);
    // strip: who answers
    const sy = G.t + G.h + 18;
    for (let i = 0; i < GRID; i++) { g.fillStyle = [COL.agents, COL.neighbour, COL.useless][who[i]]; g.fillRect(X(i / GRID), sy, G.w / GRID + 0.5, 6); }
    g.fillStyle = fgm; g.fillText("who answers (blue: agents, light blue: neighbours, grey: source)", G.l, sy - 4);
    // the agents' boxes, stacked in rows
    const rows = [], bys = sy + 24;
    for (const a of [...agents].filter((a) => !a.dormant).sort((p, q) => p.lo - q.lo)) {
      let r = rows.findIndex((end) => end < a.lo - 0.002); if (r < 0) { rows.push(0); r = rows.length - 1; } rows[r] = a.hi;
      if (r > 3) continue;
      const y = bys + r * 7;
      g.fillStyle = a.useful() ? COL.agents : COL.useless; g.globalAlpha = a.useful() ? 0.85 : 0.5;
      g.fillRect(X(Math.max(0, a.lo)), y, Math.max(1.5, (Math.min(1, a.hi) - Math.max(0, a.lo)) * G.w), 5);
      if (a.flash > 0.05) { g.globalAlpha = a.flash; g.strokeStyle = a.flashCol; g.lineWidth = 1.5; g.strokeRect(X(Math.max(0, a.lo)) - 1, y - 1, (Math.min(1, a.hi) - Math.max(0, a.lo)) * G.w + 2, 7); }
      g.globalAlpha = 1;
    }
    g.fillStyle = fgm; g.fillText("agents' boxes (blue: useful, grey: not better than the source; purple outline: dormant)", G.l, bys - 4);
    // dormant agents: their remembered zone, outlined, on one row below
    const dy = bys + 4 * 7 + 2;
    for (const a of agents) if (a.dormant) {
      g.strokeStyle = COL.sleep; g.lineWidth = 1; g.globalAlpha = 0.8;
      g.strokeRect(X(Math.max(0, a.lo)), dy, Math.max(1.5, (Math.min(1, a.hi) - Math.max(0, a.lo)) * G.w), 4); g.globalAlpha = 1;
    }
  }

  // ------------------------------------------------------------------ explanation (as Collective.explain) and rules
  function explain(x) {
    const s = source(x), [v, st] = predict(x, s);
    let U = st === 2 ? [] : agents.filter((a) => a.inside(x, st === 0 ? 0 : P.neighbourhood) && a.useful());
    const W = U.map((a) => 1 / Math.max(a.err, 1e-12)), sw = W.reduce((p, q) => p + q, 0);
    const parts = U.map((a, i) => ({ a, w: W[i] / sw, v: a.f(x), g: a.grad(x) })).sort((p, q) => q.w - p.w);
    return { x, value: v, status: st, source: s, parts, slope: parts.reduce((p, c) => p + c.w * c.g, 0) };
  }
  const shade = (c) => `rgba(47,111,223,${(0.15 + 0.75 * c).toFixed(2)})`;
  function card(ex) {
    const who = ["covering agents", "neighbours (no agent covers x)", "the source (no useful agent here)"][ex.status];
    let h = `<b>x = ${ex.x.toFixed(3)}</b>: prediction <b>${ex.value.toFixed(3)}</b>, answered by ${who}`;
    if (ex.status < 2) h += `; exact slope dy/dx = <b>${ex.slope.toFixed(2)}</b> (the weighted mean of the agents' slopes)`;
    h += `; the source alone would say ${ex.source.toFixed(3)}.`;
    if (ex.parts.length) {
      h += `<table class="ctxd-card"><tr><th>agent</th><th>weight</th><th>value</th><th>slope</th><th>confidence</th><th>typical error</th><th>memory</th><th>life</th></tr>`;
      for (const c of ex.parts.slice(0, 4)) {
        const a = c.a, life = `born t=${a.born}${a.parent ? `, cut from #${a.parent}` : ""}${a.wakes ? `, woke ${a.wakes}×` : ""}`;
        h += `<tr><td>#${a.id}</td><td>${(100 * c.w).toFixed(0)} %</td><td>${c.v.toFixed(3)}</td><td>${c.g.toFixed(2)}</td>
          <td><span class="ctxd-sw" style="background:${shade(a.conf())}"></span>${a.conf().toFixed(2)}</td><td>${Math.sqrt(a.err).toFixed(3)}</td>
          <td>${a.n} examples in [${a.lo.toFixed(2)}, ${a.hi.toFixed(2)}]</td><td>${life}</td></tr>`;
      }
      h += `</table>`;
    }
    return h;
  }
  function rules() {
    // segment [0, 1] by the agent that weighs most at each point; merge runs of the same agent
    const R = [];
    for (let i = 0; i <= GRID; i++) {
      const x = i / GRID, ex = explain(x), top = ex.parts.length ? ex.parts[0].a : null, key = top ? top.id : -ex.status - 1;
      const last = R[R.length - 1];
      if (last && last.key === key) { last.hi = x; last.slopes.push(ex.slope); last.vals.push(ex.value); }
      else R.push({ key, a: top, lo: x, hi: x, slopes: [ex.slope], vals: [ex.value], status: ex.status });
    }
    return R.filter((r) => r.hi - r.lo >= 0.01);
  }
  function drawRules() {
    const R = rules(), mean = (v) => v.reduce((p, q) => p + q, 0) / v.length;
    rulesEl.innerHTML = R.slice(0, 14).map((r) => {
      const range = `${r.lo.toFixed(2)} ≤ x < ${r.hi.toFixed(2)}`;
      if (!r.a) return `<div class="ctxd-rule" style="border-left-color:${COL.useless}">if ${range}: <i>no useful agent, the ${r.status === 1 ? "neighbours" : "source"} answer</i></div>`;
      const sl = mean(r.slopes), trend = Math.abs(sl) < 0.3 ? "about flat" : sl > 0 ? "rising" : "falling";
      return `<div class="ctxd-rule" style="border-left-color:${shade(r.a.conf())}">if ${range}: y ≈ ${mean(r.vals).toFixed(2)}, ${trend}
        (mean slope ${sl.toFixed(1)}) — agent #${r.a.id} | confidence <b>${r.a.conf().toFixed(2)}</b>, typical error ${Math.sqrt(r.a.err).toFixed(3)},
        ${r.a.n} examples${r.a.parent ? `, cut from #${r.a.parent}` : ""}${r.a.wakes ? `, woke ${r.a.wakes}×` : ""}</div>`;
    }).join("") + (R.length > 14 ? `<div class="ctxd-rule">… ${R.length - 14} more</div>` : "");
  }

  function drawErr() {
    const [g, W, H] = sizeCanvas(cErr, 170), l = 34, r = 10, tp = 10, h = H - 30, w = W - l - r,
      fgl = css("--md-default-fg-color--lighter", "#aaa"), fgm = css("--md-default-fg-color--light", "#777");
    g.clearRect(0, 0, W, H);
    if (hist.length < 2) return;
    const t0 = hist[0][0], t1 = Math.max(hist[hist.length - 1][0], t0 + 1);
    const ymax = 1.6, X = (tt) => l + (tt - t0) / (t1 - t0) * w, Y = (v) => tp + h - Math.min(v, ymax) / ymax * h;
    g.font = "11px sans-serif"; g.fillStyle = fgm; g.strokeStyle = fgl; g.lineWidth = 1;
    for (const v of [0, 0.5, 1, 1.5]) { g.globalAlpha = 0.35; g.beginPath(); g.moveTo(l, Y(v)); g.lineTo(l + w, Y(v)); g.stroke(); g.globalAlpha = 1; g.fillText(v.toFixed(1), 4, Y(v) + 4); }
    g.fillText(`rolling RMSE (last ${ROLL} examples), t = ${t}`, l + 4, H - 6);
    for (const ev of events) if (ev.t >= t0) {
      g.strokeStyle = ev.kind === "global" ? fgm : COL.retract; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(X(ev.t), tp); g.lineTo(X(ev.t), tp + h); g.stroke(); g.setLineDash([]);
      if (ev.kind === "return") g.strokeStyle = COL.wake;
      g.fillStyle = g.strokeStyle; g.fillText({ global: "global drift", local: "local drift", return: "return" }[ev.kind], X(ev.t) + 3, tp + 10);
    }
    const line = (k, col, lw) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); hist.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[k])) : g.moveTo(X(p[0]), Y(p[k])))); g.stroke(); };
    line(2, COL.source, 1.5); if (showWin) line(3, COL.window, 1.5); line(1, COL.agents, 2.4);
  }

  function drawStats() {
    const m = [0, 1, 2].map((k) => roll.length ? Math.sqrt(roll.reduce((a, r) => a + r[k], 0) / roll.length) : 0);
    const share = roll.length ? roll.filter((r) => r[3] < 2).length / roll.length : 0;
    const useful = agents.filter((a) => a.useful()).length;
    const lss = agents.map((a) => a.ls).sort((p, q) => p - q);
    const lsTxt = adaptOn && lss.length ? ` · length scales ${lss[0].toFixed(3)} to ${lss[lss.length - 1].toFixed(3)}` : "";
    statsEl.innerHTML = `<b>Last ${ROLL} examples, RMSE</b>: agents <b style="color:${COL.agents}">${m[0].toFixed(3)}</b> ·
      source <b style="color:${COL.source}">${m[1].toFixed(3)}</b>${showWin ? ` · window GP <b style="color:${COL.window}">${m[2].toFixed(3)}</b>` : ""}
      (noise ${NOISE_SD}) &nbsp;|&nbsp; agents answer ${(100 * share).toFixed(0)} % of the time &nbsp;|&nbsp;
      ${agents.length} agents (${useful} useful${dormOn ? `, ${agents.filter((a) => a.dormant).length} dormant` : ""}) · created ${stats.created}, retractions ${stats.retracted}, extensions ${stats.extended}, destroyed ${stats.destroyed}${splitOn ? `, cuts ${stats.splits}` : ""}${dormOn ? `, dormancies ${stats.dormancies}, wake-ups ${stats.wakes}` : ""}${lsTxt}`;
  }

  // ------------------------------------------------------------------ loop (pauses when off screen)
  let visible = true;
  if ("IntersectionObserver" in window) new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(root);
  function frame() {
    if (!document.body.contains(root)) return;
    if (playing && visible) for (let i = 0; i < speed; i++) step();
    if (visible) { drawMain(); drawErr(); drawStats(); if (t % 60 < speed) drawRules(); }
    requestAnimationFrame(frame);
  }
  root._agents = () => agents;                     // for inspection from the console
  reset();
  requestAnimationFrame(frame);
  }
  if (typeof document$ !== "undefined") document$.subscribe(start);   // Material instant navigation
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
