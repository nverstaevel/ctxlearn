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
  };
  let adaptOn = false;
  const WINDOW = 1500, NOISE_SD = 0.05, YMIN = -2.4, YMAX = 2.4, GRID = 300, HIST = 4000, ROLL = 200;
  const COL = { agents: "#2f6fdf", useless: "#9aa3ad", source: "#7a7f87", window: "#e08a1e",
                retract: "#d64545", create: "#2a9d5b", neighbour: "#8fb3f0" };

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
  const kern = (a, b, ls) => Math.exp(-0.5 * ((a - b) / ls) ** 2);

  // ------------------------------------------------------------------ one context agent
  class Agent {
    constructor(x, y, es) {
      this.lo = x - P.radius / 2; this.hi = x + P.radius / 2;
      this.X = [x]; this.Y = [y]; this.err = es; this.errsrc = es; this.dirty = true; this.born = t;
      this.flash = 0; this.ls = P.length_scale; this.since = 0;
    }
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
      if (adaptOn && this.since >= P.adapt_every && this.n >= 2 * P.n_min) { this.since = 0; this.adapt(); }
    }
    // learned sensitivity (one input here: the agent's own length scale), as in reference._adapt:
    // gradient ascent on the log marginal likelihood of its memory w.r.t. log(ls); the box follows.
    adapt() {
      const n = this.n, mu = this.Y.reduce((a, b) => a + b, 0) / n, y = this.Y.map((v) => v - mu);
      const lo = Math.log(P.length_scale / P.sensitivity_range), hi = Math.log(P.length_scale * P.sensitivity_range);
      let th = Math.log(this.ls); const old = this.ls;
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
      this.ls = Math.exp(th);
      const r = this.ls / old, mid = 0.5 * (this.lo + this.hi), h = 0.5 * (this.hi - this.lo) * r;   // zone_follows
      this.lo = mid - h; this.hi = mid + h; this.dirty = true;
    }
    useful() { return this.n >= P.n_min && this.err < this.errsrc; }
    crit() { return this.err / Math.max(this.errsrc, 1e-12); }
    inside(x, m) { return this.lo - m <= x && x <= this.hi + m; }
  }

  // ------------------------------------------------------------------ the collective
  let agents, stats, t, neighboursPredict;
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
    const es = (y - s) ** 2, eta = P.ema;
    const cov = agents.filter((a) => a.inside(x, 0));
    if (cov.length) {
      for (const a of cov) {
        const e2 = (y - a.f(x)) ** 2;
        a.err = (1 - eta) * a.err + eta * e2; a.errsrc = (1 - eta) * a.errsrc + eta * es;  // errors_on_failure
        if (a.n >= P.n_min && e2 > P.tau ** 2 * a.err) retract(a, x);                     // inexactitude
        else a.add(x, y);
      }
    } else {                                                                              // incompetence
      let best = null, bq = Infinity;
      for (const a of agents) if (a.inside(x, P.neighbourhood)) { const q = (y - a.f(x)) ** 2; if (q < bq) { bq = q; best = a; } }
      if (best && bq <= P.tau ** 2 * best.err) {
        const m = 0.05 * (best.hi - best.lo);
        best.lo = Math.min(best.lo, x - m); best.hi = Math.max(best.hi, x + m);
        best.err = (1 - eta) * best.err + eta * bq; best.errsrc = (1 - eta) * best.errsrc + eta * es;
        best.add(x, y); stats.extended++;
      } else {
        if (agents.length >= P.capacity) {
          let k = 0; agents.forEach((a, i) => { if (a.crit() > agents[k].crit()) k = i; });
          agents.splice(k, 1); stats.destroyed++;
        }
        const a = new Agent(x, y, es); a.flash = 1; a.flashCol = COL.create; agents.push(a); stats.created++;
        marks.push({ x, t, c: COL.create });
      }
    }
    const before = agents.length;                                                         // uselessness
    agents = agents.filter((a) => !(a.n >= 3 * P.n_min && a.crit() > P.destroy));
    stats.destroyed += before - agents.length;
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
    </div>
    <canvas class="ctxd-main" title="Click anywhere: the world bends towards your click there"></canvas>
    <div class="ctxd-legend">
      <span><i style="background:var(--md-default-fg-color--light)"></i>true function</span>
      <span><i style="background:${COL.agents}"></i>agents (+ source where none is useful)</span>
      <span><i style="background:${COL.source}"></i>source</span>
      <span class="ctxd-wl"><i style="background:${COL.window}"></i>global GP refitted on the last ${WINDOW} examples</span>
      <span><i style="background:${COL.retract}"></i>retraction</span>
      <span><i style="background:${COL.create}"></i>creation</span>
    </div>
    <canvas class="ctxd-err"></canvas>
    <div class="ctxd-stats"></div>`;
  const cMain = root.querySelector(".ctxd-main"), cErr = root.querySelector(".ctxd-err"), statsEl = root.querySelector(".ctxd-stats");
  let playing = true, speed = 8, showWin = true;

  function reset() {
    seed = 7; world = root.querySelector('[data-a="world"]').value; modelWorld = world; bumps = [];
    agents = []; stats = { created: 0, retracted: 0, extended: 0, destroyed: 0 }; t = 0;
    sourceKind = root.querySelector('[data-a="source"]').value; neighboursPredict = sourceKind === "mean";
    meanAcc = 0; meanN = 0; win = []; winFit = null; hist = []; roll = []; events = []; marks = []; recent = [];
  }
  function localDrift(x0, target) {
    const x = x0 ?? 0.1 + 0.8 * rand();
    const a = target === undefined ? (rand() < 0.5 ? -1 : 1) * (0.8 + 0.6 * rand()) : target - truth(x);
    bumps.push({ x, a, w: 0.035 }); events.push({ t, kind: "local", x });
  }
  function globalDrift() {
    world = ORDER[(ORDER.indexOf(world) + 1) % ORDER.length]; bumps = [];
    root.querySelector('[data-a="world"]').value = world; events.push({ t, kind: "global" });
  }
  root.addEventListener("click", (e) => {
    const a = e.target.dataset && e.target.dataset.a;
    if (a === "play") { playing = !playing; e.target.textContent = playing ? "Pause" : "Play"; }
    if (a === "reset") reset();
    if (a === "local") localDrift();
    if (a === "global") globalDrift();
  });
  root.addEventListener("change", (e) => {
    const a = e.target.dataset.a;
    if (a === "world") { world = e.target.value; bumps = []; events.push({ t, kind: "global" }); }
    if (a === "source") reset();
    if (a === "speed") speed = +e.target.value;
    if (a === "adapt") { adaptOn = e.target.checked; if (!adaptOn) for (const ag of agents) { ag.ls = P.length_scale; ag.dirty = true; } }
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
    // marks: retractions and creations of the last 120 steps
    for (const m of marks) { const a = 1 - (t - m.t) / 120; if (a <= 0) continue; g.globalAlpha = a; g.fillStyle = m.c; g.fillRect(X(m.x) - 1, G.t + G.h - 6, 2, 6); }
    g.globalAlpha = 1; marks = marks.filter((m) => t - m.t < 120);
    // strip: who answers
    const sy = G.t + G.h + 18;
    for (let i = 0; i < GRID; i++) { g.fillStyle = [COL.agents, COL.neighbour, COL.useless][who[i]]; g.fillRect(X(i / GRID), sy, G.w / GRID + 0.5, 6); }
    g.fillStyle = fgm; g.fillText("who answers (blue: agents, light blue: neighbours, grey: source)", G.l, sy - 4);
    // the agents' boxes, stacked in rows
    const rows = [], bys = sy + 24;
    for (const a of [...agents].sort((p, q) => p.lo - q.lo)) {
      let r = rows.findIndex((end) => end < a.lo - 0.002); if (r < 0) { rows.push(0); r = rows.length - 1; } rows[r] = a.hi;
      if (r > 4) continue;
      const y = bys + r * 7;
      g.fillStyle = a.useful() ? COL.agents : COL.useless; g.globalAlpha = a.useful() ? 0.85 : 0.5;
      g.fillRect(X(Math.max(0, a.lo)), y, Math.max(1.5, (Math.min(1, a.hi) - Math.max(0, a.lo)) * G.w), 5);
      if (a.flash > 0.05) { g.globalAlpha = a.flash; g.strokeStyle = a.flashCol; g.lineWidth = 1.5; g.strokeRect(X(Math.max(0, a.lo)) - 1, y - 1, (Math.min(1, a.hi) - Math.max(0, a.lo)) * G.w + 2, 7); }
      g.globalAlpha = 1;
    }
    g.fillStyle = fgm; g.fillText("agents' boxes (blue: useful, grey: not better than the source)", G.l, bys - 4);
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
      g.fillStyle = g.strokeStyle; g.fillText(ev.kind === "global" ? "global drift" : "local drift", X(ev.t) + 3, tp + 10);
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
      ${agents.length} agents, ${useful} useful · created ${stats.created}, retractions ${stats.retracted}, extensions ${stats.extended}, destroyed ${stats.destroyed}${lsTxt}`;
  }

  // ------------------------------------------------------------------ loop (pauses when off screen)
  let visible = true;
  if ("IntersectionObserver" in window) new IntersectionObserver((es) => { visible = es[0].isIntersecting; }).observe(root);
  function frame() {
    if (!document.body.contains(root)) return;
    if (playing && visible) for (let i = 0; i < speed; i++) step();
    if (visible) { drawMain(); drawErr(); drawStats(); }
    requestAnimationFrame(frame);
  }
  reset();
  requestAnimationFrame(frame);
  }
  if (typeof document$ !== "undefined") document$.subscribe(start);   // Material instant navigation
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
