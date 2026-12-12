"""Reading a collective: what the organisation says about the system it learned.

Two families of tools.

* Counterparts of post-hoc explainers (SHAP, LIME), read from the model itself, without sampling:
  `card` (one prediction: who answers, the zone as a rule, the exact gradient), `plot_card`,
  `plot_sensitivities` (summary over agents), `plot_effects` (piecewise effect of one input).
* Tools only an organisation allows: `rulebook` (one readable rule per agent), `families` and `plot_atlas`
  (agents grouped by sensitivity profile, i.e. regimes, and where they live), `History` with `plot_timeline`
  (where and when the organisation changed) and `plot_recurrence` (which agents are active when: returning regimes
  wake up dormant agents), `lineage` (who was split from whom).

Everything works on `Collective.snapshot()` dicts; plotting needs matplotlib (imported lazily).

    c = Collective(d, Params(...)); h = History()
    for chunk in stream:
        c.learn(*chunk); h.record(c)
    print(rulebook(c.snapshot(), names))
    plot_atlas(c.snapshot(), dims=(0, 3)); plot_timeline(h); plot_recurrence(h)
"""

from __future__ import annotations

import numpy as np

__all__ = ["relevance", "rule", "rulebook", "card", "families", "History", "lineage",
           "plot_card", "plot_map", "attributions", "plot_compare", "agreement", "distill_tree", "RuleTree", "plot_sensitivities", "plot_effects", "plot_atlas", "plot_timeline", "plot_recurrence"]


# ---------------------------------------------------------------- reading one snapshot

def _names(d, names):
    return list(names) if names is not None else [f"x{j}" for j in range(d)]


def _bounds(snap, bounds):
    if bounds is not None:
        lo, hi = bounds
        return np.asarray(lo, float), np.asarray(hi, float)
    return snap["lo"].min(0), snap["hi"].max(0)


def relevance(snap) -> np.ndarray:
    """Relevance of each input for each agent, 1 / length scale, shape (k, d)."""
    return 1.0 / snap["ls"]


def _row(snap, i):
    return int(np.flatnonzero(snap["id"] == i)[0])


def rule(snap, agent_id, names=None, bounds=None, rel=0.3, decimals=2) -> str:
    """One agent as a readable rule: its zone (only the sides that cut the domain), the inputs it depends on
    (relevance at least `rel` times its largest), its error against the source's, its age and activity."""
    k = _row(snap, agent_id)
    d = snap["lo"].shape[1]
    nm = _names(d, names)
    blo, bhi = _bounds(snap, bounds)
    eps = 1e-9 + 1e-3 * (bhi - blo)
    lo, hi = snap["lo"][k], snap["hi"][k]
    conds = []
    for j in range(d):
        a, b = lo[j] > blo[j] + eps[j], hi[j] < bhi[j] - eps[j]
        if a and b:
            conds.append(f"{lo[j]:.{decimals}f} <= {nm[j]} < {hi[j]:.{decimals}f}")
        elif a:
            conds.append(f"{nm[j]} >= {lo[j]:.{decimals}f}")
        elif b:
            conds.append(f"{nm[j]} < {hi[j]:.{decimals}f}")
    r = relevance(snap)[k]
    dep = [j for j in np.argsort(-r) if r[j] >= rel * r.max()]
    zone = " and ".join(conds) if conds else "everywhere"
    deps = ", ".join(f"{nm[j]} (l={snap['ls'][k, j]:.{decimals}f})" for j in dep)
    dormant = "dormant" in snap and snap["dormant"][k]
    # a dormant agent's current error counts the conflict that put it to sleep: show its competence in its regime
    err = np.sqrt(snap["err_ref"][k] if dormant else snap["err"][k])
    src = np.sqrt(snap["errsrc"][k])
    s = f"[{agent_id}] if {zone}: y depends on {deps}; error {err:.{decimals}f} (source {src:.{decimals}f})"
    if "born" in snap:
        s += f"; born t={int(snap['born'][k])}"
        if int(snap["parent"][k]):
            s += f" from [{int(snap['parent'][k])}]"
        s += f", learned {int(snap['seen'][k])}"
    if "dormant" in snap and snap["dormant"][k]:
        s += f"  (dormant since t={int(snap['last_active'][k])})"
    elif not snap["useful"][k]:
        s += "  (not useful yet)"
    return s


def rulebook(snap, names=None, bounds=None, rel=0.3, order="seen", useful_only=True, dormant=False) -> str:
    """All agents as rules, most active (or `order` = 'born', 'err') first. `dormant`: list the dormant agents
    (the remembered regimes) instead of the useful ones."""
    idx = np.arange(len(snap["id"]))
    if dormant:
        idx = idx[snap["dormant"]]
    elif useful_only:
        idx = idx[snap["useful"]]
    key = {"seen": -snap.get("seen", snap["n"]).astype(float), "born": snap.get("born", snap["id"]).astype(float),
           "err": snap["err"] / np.maximum(snap["errsrc"], 1e-12)}[order]
    idx = idx[np.argsort(key[idx], kind="stable")]
    return "\n".join(rule(snap, int(snap["id"][k]), names, bounds, rel) for k in idx)


def card(collective, x, names=None, bounds=None, rel=0.3) -> dict:
    """Local explanation of one prediction, read from the model: the answering agents with their weights, the
    prediction, its exact gradient (the counterpart of SHAP's local attribution), and each agent's rule."""
    x = np.asarray(x, float)
    e = collective.explain(x)
    snap = collective.snapshot()
    e["rules"] = [rule(snap, int(i), names, bounds, rel) for i in e["ids"]]
    e["x"] = x
    if len(e["ids"]):
        k = [_row(snap, int(i)) for i in e["ids"]]
        e["confidence"] = 1.0 - float(np.sqrt(snap["err"][k] / np.maximum(snap["errsrc"][k], 1e-12)) @ e["weights"])
        e["relevance"] = e["weights"] @ relevance(snap)[k]
    return e


# ---------------------------------------------------------------- families (regimes) of agents

def _kmeans(Z, k, seed, iters=100):
    r = np.random.default_rng(seed)
    C = Z[[r.integers(len(Z))]]
    for _ in range(1, k):                       # k-means++
        d2 = ((Z[:, None] - C[None]) ** 2).sum(-1).min(1)
        C = np.vstack([C, Z[r.choice(len(Z), p=d2 / d2.sum()) if d2.sum() > 0 else r.integers(len(Z))]])
    for _ in range(iters):
        lab = ((Z[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C2 = np.array([Z[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(k)])
        if np.allclose(C2, C):
            break
        C = C2
    return lab, C


def _silhouette(Z, lab):
    D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    s = np.zeros(len(Z))
    for i in range(len(Z)):
        same = lab == lab[i]
        if same.sum() <= 1:
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == c].mean() for c in set(lab.tolist()) if c != lab[i])
        s[i] = (b - a) / max(a, b, 1e-12)
    return s.mean()


def families(snap, k=None, kmax=8, seed=0, useful_only=True, features=None):
    """Group agents by sensitivity profile (log relevance, each agent's profile centred so that only the *shape*
    counts). Agents of one family respond to the same inputs: on a system with regimes, families are regimes.
    `k` None picks the number by silhouette. Returns (labels per agent, -1 for skipped agents; profiles (k, d))."""
    m = snap["useful"] if useful_only else np.ones(len(snap["id"]), bool)
    lab = -np.ones(len(snap["id"]), int)
    if features is not None:            # e.g. profile plus level (see distill_tree)
        Z = np.asarray(features, float)[m]
    else:
        Z = np.log(relevance(snap)[m])
        Z = Z - Z.mean(1, keepdims=True)
    if len(Z) < 3:
        lab[m] = 0
        return lab, Z.mean(0, keepdims=True)
    if k is None:
        best = None
        for kk in range(2, min(kmax, len(Z) - 1) + 1):
            l, C = _kmeans(Z, kk, seed)
            s = _silhouette(Z, l)
            if best is None or s > best[0]:
                best = (s, l, C)
        _, l, C = best
    else:
        l, C = _kmeans(Z, k, seed)
    lab[m] = l
    return lab, C


# ---------------------------------------------------------------- history of the organisation

class History:
    """Snapshots over time. `record(c)` after each chunk; `t` defaults to the collective's clock."""

    def __init__(self):
        self.snaps: list[dict] = []

    def record(self, collective, t=None):
        s = collective.snapshot()
        s["t"] = int(t if t is not None else s.get("t", len(self.snaps)))
        self.snaps.append(s)
        return s

    @property
    def times(self):
        return np.array([s["t"] for s in self.snaps])

    def agents(self) -> dict:
        """Per agent id: born, parent, first/last snapshot index where alive, and its examples-learned series."""
        out = {}
        for k, s in enumerate(self.snaps):
            for r, i in enumerate(s["id"]):
                i = int(i)
                a = out.setdefault(i, {"born": int(s["born"][r]) if "born" in s else s["t"],
                                       "parent": int(s["parent"][r]) if "parent" in s else 0,
                                       "first": k, "seen": {}, "centre": {}})
                a["last"] = k
                a["seen"][k] = int(s["seen"][r]) if "seen" in s else int(s["n"][r])
                a["centre"][k] = 0.5 * (s["lo"][r] + s["hi"][r])
        return out

    def activity(self):
        """Matrix (agents, snapshots) of examples learned between consecutive snapshots, and the agent ids."""
        A = self.agents()
        ids = sorted(A)
        M = np.zeros((len(ids), len(self.snaps)))
        for r, i in enumerate(ids):
            a = A[i]
            prev = 0
            for k in range(a["first"], a["last"] + 1):
                v = a["seen"].get(k, prev)
                M[r, k] = max(v - prev, 0)
                prev = v
        return M, ids


def lineage(history) -> dict:
    """Parent -> list of children (splits) over the whole history."""
    tree = {}
    for i, a in history.agents().items():
        if a["parent"]:
            tree.setdefault(a["parent"], []).append(i)
    return tree


def _regions_default(d, dim=0, n=10):
    return (lambda C: np.clip((C[:, dim] * n).astype(int), 0, n - 1)), n


def timeline(history, region=None, n_regions=None):
    """Per region (of agent centres) and per snapshot interval: births, deaths, retractions, extensions, and the
    mean criticality (err / errsrc) of the agents living there. `region(centres) -> int labels`."""
    if region is None:
        region, n_regions = _regions_default(history.snaps[0]["lo"].shape[1])
    S = history.snaps
    K = len(S)
    out = {k: np.zeros((n_regions, K)) for k in ("births", "deaths", "retractions", "extensions", "dormancies",
                                                 "wakes")}
    crit = np.full((n_regions, K), np.nan)
    for k in range(K):
        s = S[k]
        c = 0.5 * (s["lo"] + s["hi"])
        g = region(c) if len(c) else np.zeros(0, int)
        cr = s["err"] / np.maximum(s["errsrc"], 1e-12)
        awake = ~s["dormant"] if "dormant" in s else np.ones(len(cr), bool)
        for q in range(n_regions):
            if ((g == q) & awake).any():
                crit[q, k] = np.median(cr[(g == q) & awake])
        if k == 0:
            continue
        p = S[k - 1]
        before = dict(zip(p["id"].tolist(), range(len(p["id"]))))
        now = set(s["id"].tolist())
        for r, i in enumerate(s["id"].tolist()):
            if i not in before:
                out["births"][g[r], k] += 1
            else:
                out["retractions"][g[r], k] += s["retractions"][r] - p["retractions"][before[i]]
                out["extensions"][g[r], k] += s["extensions"][r] - p["extensions"][before[i]]
                if "dormancies" in s:
                    out["dormancies"][g[r], k] += s["dormancies"][r] - p["dormancies"][before[i]]
                    out["wakes"][g[r], k] += s["wakes"][r] - p["wakes"][before[i]]
        pc = 0.5 * (p["lo"] + p["hi"])
        pg = region(pc) if len(pc) else np.zeros(0, int)
        for r, i in enumerate(p["id"].tolist()):
            if i not in now:
                out["deaths"][pg[r], k] += 1
    out["criticality"] = crit
    out["t"] = history.times
    return out


# ---------------------------------------------------------------- plots

def _ax(ax, figsize=(6, 4)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_card(info, names=None, ax=None, truth=None):
    """Bar chart of the exact local gradient of the prediction (counterpart of a SHAP force/waterfall plot), with
    the answering agents' rules in the title. `truth`: optional true gradient, drawn as ticks."""
    ax = _ax(ax)
    if info["gradient"] is None:
        ax.set_title("the source answers here")
        return ax
    g = info["gradient"]
    nm = _names(len(g), names)
    y = np.arange(len(g))
    ax.barh(y, g, color=["#3b6fb6" if v >= 0 else "#c0504d" for v in g], height=0.6)
    if truth is not None:
        ax.scatter(truth, y, marker="|", s=200, color="k", label="true gradient")
        ax.legend(loc="lower right", frameon=False)
    ax.set_yticks(y, nm)
    ax.invert_yaxis()
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel("d prediction / d input (exact)")
    o = np.argsort(-info["weights"])
    ids = ", ".join(f"[{int(info['ids'][k])}] {info['weights'][k]:.0%}" for k in o[:3])
    more = f" +{len(o) - 3}" if len(o) > 3 else ""
    ax.set_title(f"prediction {info['value']:.2f} from {ids}{more}", fontsize=8)
    return ax


def plot_sensitivities(snap, names=None, ax=None, families_=None):
    """Summary over agents (counterpart of a SHAP summary plot): for each input, one dot per useful agent at its
    relevance (log scale), size by examples learned, colour by family."""
    ax = _ax(ax)
    m = snap["useful"]
    R = relevance(snap)[m]
    d = R.shape[1]
    nm = _names(d, names)
    w = snap.get("seen", snap["n"])[m].astype(float)
    lab = families_[m] if families_ is not None else np.zeros(m.sum(), int)
    r = np.random.default_rng(0)
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10")
    for j in range(d):
        jit = r.uniform(-0.25, 0.25, len(R))
        ax.scatter(R[:, j], j + jit, s=10 + 60 * w / max(w.max(), 1), c=[cmap(int(v) % 10) for v in lab],
                   alpha=0.7, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yticks(range(d), nm)
    ax.invert_yaxis()
    ax.set_xlabel("relevance 1 / length scale (per agent)")
    return ax


def plot_effects(collective, j, names=None, ax=None, n=40, families_=None):
    """Piecewise effect of input j (counterpart of a dependence plot): for each useful agent, its prediction along
    x_j across its own zone, the other inputs held at the zone centre. Breaks between pieces are the system's
    regime changes as the organisation sees them."""
    ax = _ax(ax)
    snap = collective.snapshot()
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab10")
    for k in np.flatnonzero(snap["useful"]):
        lo, hi = snap["lo"][k], snap["hi"][k]
        c = 0.5 * (lo + hi)
        Xq = np.tile(c, (n, 1))
        Xq[:, j] = np.linspace(lo[j], hi[j], n)
        yq = []
        for xq in Xq:                    # the agent's own curve, not the blend
            e = collective.explain(xq)
            sel = e["ids"] == snap["id"][k]
            yq.append(e["values"][sel][0] if sel.any() else np.nan)
        col = cmap(int(families_[k]) % 10) if families_ is not None else "0.3"
        ax.plot(Xq[:, j], yq, color=col, lw=1.5, alpha=0.8)
    ax.set_xlabel(_names(snap["lo"].shape[1], names)[j])
    ax.set_ylabel("agent prediction (zone centre elsewhere)")
    return ax


def plot_map(collective, dims=(0, 1), fixed=None, color="family", names=None, ax=None, bounds=None,
             families_=None, n=120, snap=None):
    """Who answers where, on a 2-D slice (the other inputs held at `fixed`, default the domain centre). Unlike
    `plot_atlas`, overlapping boxes do not hide each other: each pixel shows the answering agent's family
    ('family'), its id ('agent'), its criticality sqrt(err/errsrc) ('criticality'), or white where the source
    answers. Returns the image array of labels."""
    import matplotlib.pyplot as plt
    ax = _ax(ax, (5, 5))
    snap = snap if snap is not None else collective.snapshot()
    d = snap["lo"].shape[1]
    blo, bhi = _bounds(snap, bounds)
    x0 = 0.5 * (blo + bhi) if fixed is None else np.asarray(fixed, float)
    i, j = dims
    u = np.linspace(blo[i], bhi[i], n)
    v = np.linspace(blo[j], bhi[j], n)
    Q = np.tile(x0, (n * n, 1))
    Q[:, i] = np.repeat(u, n)
    Q[:, j] = np.tile(v, n)
    _, _, who = collective.predict(Q, np.zeros(len(Q)))
    row = {int(a): k for k, a in enumerate(snap["id"])}
    if color == "family":
        lab = families_ if families_ is not None else families(snap)[0]
        val = np.array([lab[row[int(w)]] if int(w) in row else -1 for w in who], float)
        cmap, vmin, vmax = plt.get_cmap("tab10"), 0, 9
    elif color == "agent":
        val = np.array([row.get(int(w), -1) for w in who], float)
        cmap, vmin, vmax = plt.get_cmap("tab20"), 0, 19
        val = np.where(val >= 0, val % 20, -1)
    else:
        cr = np.sqrt(snap["err"] / np.maximum(snap["errsrc"], 1e-12))
        val = np.array([cr[row[int(w)]] if int(w) in row else -1 for w in who], float)
        cmap, vmin, vmax = plt.get_cmap("viridis"), 0, 1
    img = np.ma.masked_less(val.reshape(n, n).T, 0)
    cmap = cmap.copy()
    cmap.set_bad("white")
    im = ax.imshow(img, origin="lower", extent=[blo[i], bhi[i], blo[j], bhi[j]], cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest", aspect="auto")
    if color == "criticality":
        ax.figure.colorbar(im, ax=ax, fraction=0.04, label="sqrt(err / errsrc)")
    nm = _names(d, names)
    ax.set_xlabel(nm[i])
    ax.set_ylabel(nm[j])
    return val.reshape(n, n).T


def plot_atlas(snap, dims=(0, 1), color="family", names=None, ax=None, bounds=None, families_=None,
               useful_only=True):
    """Zones projected on two inputs. `color`: 'family' (regimes), 'criticality' (err/errsrc), or 'dominant'
    (the agent's most relevant input)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ax = _ax(ax, (5, 5))
    i, j = dims
    nm = _names(snap["lo"].shape[1], names)
    idx = np.flatnonzero(snap["useful"]) if useful_only else np.arange(len(snap["id"]))
    if color == "family":
        lab = families_ if families_ is not None else families(snap)[0]
        cols = [plt.get_cmap("tab10")(int(lab[k]) % 10) for k in idx]
    elif color == "dominant":
        dom = relevance(snap).argmax(1)
        cols = [plt.get_cmap("tab10")(int(dom[k]) % 10) for k in idx]
    else:
        cr = np.sqrt(snap["err"] / np.maximum(snap["errsrc"], 1e-12))
        cols = [plt.get_cmap("viridis")(min(cr[k], 1.0)) for k in idx]
    order = idx[np.argsort(-(snap["hi"][idx] - snap["lo"][idx]).prod(1))]   # big boxes first
    pos = {k: n for n, k in enumerate(idx)}
    for k in order:
        lo, hi = snap["lo"][k], snap["hi"][k]
        ax.add_patch(Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], facecolor=cols[pos[k]], alpha=0.25,
                               edgecolor=cols[pos[k]], lw=1))
    blo, bhi = _bounds(snap, bounds)
    ax.set_xlim(blo[i], bhi[i])
    ax.set_ylim(blo[j], bhi[j])
    ax.set_xlabel(nm[i])
    ax.set_ylabel(nm[j])
    ax.set_aspect("equal", adjustable="box")
    return ax


def plot_timeline(history, region=None, n_regions=None, what="births", ax=None, events=None, region_names=None):
    """Heat map region x time of an organisational event ('births', 'deaths', 'retractions', 'extensions') or of
    'criticality': where and when the organisation changed. `events`: times to mark (e.g. known changes)."""
    ax = _ax(ax, (8, 3))
    tl = timeline(history, region, n_regions)
    M = tl[what]
    t = tl["t"]
    im = ax.imshow(M, aspect="auto", origin="lower", interpolation="nearest",
                   extent=[t[0], t[-1], -0.5, M.shape[0] - 0.5], cmap="magma_r" if what != "criticality" else "viridis")
    ax.figure.colorbar(im, ax=ax, label=what, fraction=0.03)
    for e in events or []:
        ax.axvline(e, color="c", lw=1, ls="--")
    if region_names is not None:
        ax.set_yticks(range(len(region_names)), region_names)
    ax.set_xlabel("t")
    ax.set_ylabel("region")
    return ax


def plot_recurrence(history, ax=None, order="born", families_of=None, events=None, top=None):
    """Activity of each agent over time (examples learned per interval; log colour). A regime that returns shows as
    old agents waking up instead of new ones being born. `families_of`: optional dict id -> family, to sort by."""
    import matplotlib.colors as mcolors
    ax = _ax(ax, (8, 4))
    M, ids = history.activity()
    A = history.agents()
    keys = np.array([A[i]["born"] for i in ids], float)
    if families_of is not None:
        keys = np.array([families_of.get(i, -1) * 1e12 + A[i]["born"] for i in ids], float)
    o = np.argsort(keys, kind="stable")
    M, ids = M[o], [ids[k] for k in o]
    if top is not None:
        keep = np.argsort(-M.sum(1))[:top]
        keep.sort()
        M, ids = M[keep], [ids[k] for k in keep]
    t = history.times
    im = ax.imshow(M + 1, aspect="auto", interpolation="nearest", norm=mcolors.LogNorm(),
                   extent=[t[0], t[-1], len(ids) - 0.5, -0.5], cmap="Greys")
    ax.figure.colorbar(im, ax=ax, label="examples learned + 1", fraction=0.03)
    for e in events or []:
        ax.axvline(e, color="c", lw=1, ls="--")
    ax.set_xlabel("t")
    ax.set_ylabel(f"agents (by {'family, ' if families_of else ''}birth)")
    return ax


# ---------------------------------------------------------------- side by side with post-hoc explainers

def attributions(collective, X, background, methods=("agents", "shap", "lime"), shap_samples=300,
                 lime_samples=1000, seed=0):
    """Local attributions of the collective's predictor at the rows of X, by:
      'agents' the exact gradient read from the answering agents (NaN rows where the source answers),
      'shap'   KernelSHAP on the same predictor (needs `shap`), background = `background`,
      'lime'   LIME tabular regression weights, without discretisation (needs `lime`), training data = background.
    Returns {method: (array (n, d), seconds per point)}. Magnitudes are not comparable across methods (a gradient,
    a contribution to the deviation from the mean, a slope on standardised inputs): compare rankings or
    row-normalised absolute values (see `plot_compare`)."""
    import time
    X = np.asarray(X, float)
    pred = lambda Z: collective.predict(np.ascontiguousarray(Z, float), np.zeros(len(Z)))[0]
    out = {}
    if "agents" in methods:
        t = time.perf_counter()
        A = np.full(X.shape, np.nan)
        for k, x in enumerate(X):
            e = collective.explain(x)
            if e["gradient"] is not None:
                A[k] = e["gradient"]
        out["agents"] = (A, (time.perf_counter() - t) / len(X))
    if "shap" in methods:
        import shap
        t = time.perf_counter()
        ex = shap.KernelExplainer(pred, np.asarray(background, float))
        A = np.asarray(ex.shap_values(X, nsamples=shap_samples, silent=True))
        out["shap"] = (A, (time.perf_counter() - t) / len(X))
    if "lime" in methods:
        from lime.lime_tabular import LimeTabularExplainer
        t = time.perf_counter()
        ex = LimeTabularExplainer(np.asarray(background, float), mode="regression", discretize_continuous=False,
                                  random_state=seed)
        A = np.zeros(X.shape)
        for k, x in enumerate(X):
            m = dict(ex.explain_instance(x, pred, num_features=X.shape[1], num_samples=lime_samples).as_map()[1])
            A[k] = [m.get(j, 0.0) for j in range(X.shape[1])]
        out["lime"] = (A, (time.perf_counter() - t) / len(X))
    return out


def _rownorm(A):
    B = np.abs(A)
    return B / np.maximum(np.nansum(B, 1, keepdims=True), 1e-12)


def plot_compare(attr, truth=None, groups=None, names=None, axs=None, relevant=None, titles=None):
    """Heat maps points x inputs of row-normalised |attribution|, one per method (and the truth first if given),
    points sorted by `groups` (e.g. true regime). `relevant`: optional boolean (n, d) of truly relevant inputs,
    outlined on every map. The method whose map looks like the truth's explains what the system does."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    mats = ([("truth", truth)] if truth is not None else []) + [(k, v[0]) for k, v in attr.items()]
    n, d = mats[0][1].shape
    o = np.argsort(groups, kind="stable") if groups is not None else np.arange(n)
    if axs is None:
        _, axs = plt.subplots(1, len(mats), figsize=(2.6 * len(mats), 5), sharey=True)
    nm = _names(d, names)
    for ax, (k, M) in zip(axs, mats):
        ax.imshow(_rownorm(M)[o], aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        if relevant is not None:          # one outline per run of consecutive rows with the same relevant inputs
            R = np.asarray(relevant)[o]
            for j in range(d):
                r = 0
                while r < n:
                    if R[r, j]:
                        e = r
                        while e + 1 < n and R[e + 1, j]:
                            e += 1
                        ax.add_patch(Rectangle((j - 0.5, r - 0.5), 1, e - r + 1, fill=False, edgecolor="#d9822b",
                                               lw=1.5))
                        r = e + 1
                    else:
                        r += 1
        ax.set_xticks(range(d), nm)
        sec = attr[k][1] if k in attr else None
        ax.set_title((titles or {}).get(k, k) + (f"\n{sec * 1e3:.1f} ms/point" if sec is not None else ""), fontsize=9)
        if groups is not None:
            g = np.asarray(groups)[o]
            for r in np.flatnonzero(g[1:] != g[:-1]):
                ax.axhline(r + 0.5, color="#3b6fb6", lw=0.8)
    axs[0].set_ylabel("points (sorted by group)")
    return axs


def agreement(attr, relevant):
    """Per method: mean over points of the AUC of |attribution| against the truly relevant inputs (1 = ranks the
    relevant inputs first, 0.5 = chance), on points where both classes exist."""
    from itertools import product
    out = {}
    for k, (A, _) in attr.items():
        s = []
        for a, r in zip(np.abs(A), relevant):
            if np.isnan(a).any() or r.all() or not r.any():
                continue
            pos, neg = a[r], a[~r]
            s.append(np.mean([(p > q) + 0.5 * (p == q) for p, q in product(pos, neg)]))
        out[k] = float(np.mean(s)) if s else float("nan")
    return out


# ---------------------------------------------------------------- a tree of rules, weighted by the agents' quality

def _confidence(snap, rows, weights):
    q = 1.0 - np.sqrt(snap["err"][rows] / np.maximum(snap["errsrc"][rows], 1e-12))
    return float(np.clip(q, 0, 1) @ weights)


class RuleTree:
    """A decision tree distilled from the organisation (see `distill_tree`). Each leaf is a rule: the path from the
    root (where), the inputs the output depends on there (what), and how far it can be trusted (uncertainty):

    - `confidence`: 1 - sqrt(err / err_source) of the answering agents, averaged over the leaf's points (0: no better
      than the source, 1: no error);
    - `error`: typical prediction error of those agents, sqrt(err), in output units;
    - `purity`: share of the leaf's (quality-weighted) points whose answering family is the leaf's family: how well
      one rule describes the leaf;
    - `source`: share of the leaf's points where no agent answers (unknown ground).
    """

    def __init__(self, tree, leaves, names, fidelity, n_families):
        self.tree, self.leaves, self.names, self.fidelity, self.n_families = tree, leaves, names, fidelity, n_families

    def leaf_of(self, X):
        return self.tree.apply(np.asarray(X, float))

    def text(self, decimals=2) -> str:
        out = [f"rule tree: {len(self.leaves)} leaves, fidelity {self.fidelity:.2f} "
               f"(quality-weighted share of points whose answering family is the leaf's)"]
        for L in sorted(self.leaves, key=lambda L: -L["share"]):
            cond = " and ".join(L["path"]) or "everywhere"
            dep = ", ".join(L["depends_on"]) if L["depends_on"] else "-"
            out.append(f"  if {cond}: y depends on {dep} | confidence {L['confidence']:.{decimals}f}, "
                       f"error {L['error']:.{decimals}f}, purity {L['purity']:.{decimals}f}, "
                       f"{L['share']:.0%} of points" + (f", source {L['source']:.0%}" if L["source"] > 0.005 else ""))
        return "\n".join(out)

    def plot(self, ax=None, fontsize=7):
        """The tree, leaves coloured by confidence (dark = trusted), with their rule and uncertainty."""
        import matplotlib.pyplot as plt
        t = self.tree.tree_
        ax = _ax(ax, (max(8, 1.9 * len(self.leaves)), 5))
        pos, depth = {}, {}
        order = []

        def walk(n, d):
            depth[n] = d
            if t.children_left[n] == -1:
                order.append(n)
                pos[n] = len(order) - 1
                return pos[n]
            a = walk(t.children_left[n], d + 1)
            b = walk(t.children_right[n], d + 1)
            pos[n] = 0.5 * (a + b)
            return pos[n]
        walk(0, 0)
        D = max(depth.values())
        by_node = {L["node"]: L for L in self.leaves}
        cmap = plt.get_cmap("Blues")
        norm = plt.Normalize(0, 1)
        for n in pos:
            x, y = pos[n], D - depth[n]
            for ch in (t.children_left[n], t.children_right[n]):
                if ch != -1:
                    ax.plot([x, pos[ch]], [y, D - depth[ch]], color="0.6", lw=0.8, zorder=0)
            if t.children_left[n] == -1:
                L = by_node[n]
                ax.text(x, y, f"{', '.join(L['depends_on'][:3]) or '-'}\nconf {L['confidence']:.2f}\n"
                              f"err {L['error']:.2f}\npur {L['purity']:.2f}\n{L['share']:.0%}",
                        ha="center", va="top", fontsize=fontsize,
                        color="white" if L["confidence"] > 0.6 else "black",
                        bbox=dict(boxstyle="round", fc=cmap(norm(L["confidence"])), ec="0.3",
                                  ls="--" if L["purity"] < 0.7 else "-"))
            else:
                ax.text(x, y, f"{self.names[t.feature[n]]} < {t.threshold[n]:.2f}", ha="center", va="center",
                        fontsize=fontsize + 1, bbox=dict(boxstyle="round", fc="white", ec="0.5"))
        ax.set_xlim(-0.8, len(order) - 0.2)
        ax.set_ylim(-1.3, D + 0.5)
        ax.axis("off")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        ax.figure.colorbar(sm, ax=ax, fraction=0.02, label="leaf confidence 1 - sqrt(err / err source)")
        ax.set_title(f"rule tree distilled from the organisation: {len(self.leaves)} leaves, fidelity "
                     f"{self.fidelity:.2f}; left branch: condition true; dashed leaf: purity < 0.7", fontsize=9)
        return ax


def distill_tree(collective, X, max_leaves=12, families_k=None, names=None, rel=0.5, weight="confidence",
                 with_level=True, seed=0):
    """Distill the organisation into a decision tree of readable rules, weighted by the agents' quality.

    Each row of X (e.g. recent inputs) is labelled by the family of the agent that answers there (`families`;
    with `with_level`, an agent's mean output joins its sensitivity profile, so that two regimes with the same
    inputs but different levels stay apart), and weighted by that agent's confidence 1 - sqrt(err/err_source)
    (`weight`='confidence'; 'none' for unweighted). Rows answered by the source get the label -1 and a small weight.
    A CART classifier with at most `max_leaves` leaves is fitted to these labels: its cuts are where the mechanism
    changes, as the organisation sees it, and reliable agents weigh more in where the cuts go.

    Each leaf then gets: its path, the inputs its agents depend on (relevance averaged over the leaf's points and
    answering agents, inputs above `rel` times the largest), and its uncertainty (see `RuleTree`)."""
    from sklearn.tree import DecisionTreeClassifier
    X = np.asarray(X, float)
    snap = collective.snapshot()
    d = X.shape[1]
    nm = _names(d, names)
    row = {int(a): k for k, a in enumerate(snap["id"])}
    m = snap["useful"]
    if with_level:
        lev = np.array([collective.memory(int(i))[1].mean() if m[k] else 0.0 for k, i in enumerate(snap["id"])])
        Z = np.log(relevance(snap))
        Z = Z - Z.mean(1, keepdims=True)
        sl = lev / max(lev[m].std(), 1e-12) if m.sum() > 1 else lev
        fam, _ = families(snap, k=families_k, kmax=12, seed=seed, features=np.c_[Z, sl])
    else:
        fam, _ = families(snap, k=families_k, kmax=12, seed=seed)
    lab = np.full(len(X), -1)
    conf = np.zeros(len(X))
    R = np.zeros((len(X), d))
    err = np.full(len(X), np.nan)
    for i, x in enumerate(X):
        e = collective.explain(x)
        if not len(e["ids"]):
            continue
        rows = [row[int(a)] for a in e["ids"]]
        top = rows[int(np.argmax(e["weights"]))]
        lab[i] = fam[top]
        conf[i] = _confidence(snap, rows, e["weights"])
        r = relevance(snap)[rows]
        R[i] = e["weights"] @ (r / r.sum(1, keepdims=True))
        err[i] = float(np.sqrt(snap["err"][rows]) @ e["weights"])
    w = (0.05 + conf) if weight == "confidence" else np.ones(len(X))
    tree = DecisionTreeClassifier(max_leaf_nodes=max_leaves, random_state=seed).fit(X, lab, sample_weight=w)
    leaf = tree.apply(X)
    pred = tree.predict(X)
    fidelity = float(np.sum(w * (pred == lab)) / np.sum(w))
    t = tree.tree_
    parent = {}
    for n in range(t.node_count):
        for side, ch in (("<", t.children_left[n]), (">=", t.children_right[n])):
            if ch != -1:
                parent[ch] = (n, side)
    leaves = []
    for n in np.unique(leaf):
        path, k = [], n
        while k in parent:
            p, side = parent[k]
            path.append((t.feature[p], side, t.threshold[p]))
            k = p
        # keep the tightest bound per (input, side), written root first
        lo, hi = {}, {}
        for j, side, th in path:
            if side == "<":
                hi[j] = min(hi.get(j, np.inf), th)
            else:
                lo[j] = max(lo.get(j, -np.inf), th)
        cond = []
        for j in sorted(set(lo) | set(hi)):
            if j in lo and j in hi:
                cond.append(f"{lo[j]:.2f} <= {nm[j]} < {hi[j]:.2f}")
            elif j in lo:
                cond.append(f"{nm[j]} >= {lo[j]:.2f}")
            else:
                cond.append(f"{nm[j]} < {hi[j]:.2f}")
        q = leaf == n
        known = q & (lab >= 0)
        wk = w[known]
        prof = (wk @ R[known]) / max(wk.sum(), 1e-12) if known.any() else np.zeros(d)
        dep = [nm[j] for j in np.argsort(-prof) if prof.max() > 0 and prof[j] >= rel * prof.max()]
        leaves.append(dict(node=int(n), path=cond, depends_on=dep, relevance=prof,
                           family=int(tree.classes_[np.argmax(t.value[n][0])]),
                           confidence=float(conf[q].mean()), error=float(np.nanmean(err[q])) if known.any() else np.nan,
                           purity=float(np.sum(w[q] * (lab[q] == pred[q])) / np.sum(w[q])),
                           share=float(q.mean()), source=float((lab[q] < 0).mean())))
    return RuleTree(tree, leaves, nm, fidelity, int(fam.max() + 1))
