//! # ctxlearn
//!
//! Self-organising kernel context agents (AMAS theory) for learning in changing environments and alongside
//! source models. Same semantics as the NumPy reference (`python/ctxlearn/reference.py`); see
//! `docs/algorithm.md`.
//!
//! ```
//! use ctxlearn::{Collective, Params};
//! let mut c = Collective::new(2, Params::default());
//! let (yhat, status) = c.predict_one(&[0.1, 0.2], 0.0); // status 2: no useful agent yet, the source answers
//! assert_eq!(status, 2);
//! c.learn_one(&[0.1, 0.2], 1.0, 0.0);
//! # let _ = yhat;
//! ```

pub mod agent;
mod linalg;

pub use agent::Agent;

const EPS: f64 = 1e-12;

/// What a full agent does with a new example.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overflow {
    /// Drop the oldest example (dynamic environments).
    Forget,
    /// Split at the median of the widest dimension (falls back to `Forget` when the collective is full).
    Split,
}

/// Hyper-parameters (same names and meaning as `ctxlearn.Params` in Python).
#[derive(Clone, Debug)]
pub struct Params {
    pub radius: f64,
    pub neighbourhood: f64,
    pub tau: f64,
    pub n_min: usize,
    pub destroy: f64,
    pub ema: f64,
    pub capacity: usize,
    pub memory: usize,
    pub length_scale: f64,
    pub noise: f64,
    pub overflow: Overflow,
    pub refresh: usize,
    /// A wrong agent still counts its error (no selection bias in the criticality).
    pub errors_on_failure: bool,
    /// Useful neighbours answer before the source when no useful agent covers the point.
    pub neighbours_predict: bool,
    /// 0: one length scale for all. k > 0: every k examples an agent adds, it adapts its length scale per
    /// dimension on its own memory (learned sensitivity).
    pub adapt_every: usize,
    pub adapt_steps: usize,
    pub adapt_rate: f64,
    pub sensitivity_range: f64,
    /// The box follows the learned sensitivity (stretched where the length scale grew).
    pub zone_follows: bool,
    /// Above 0: after each sensitivity adaptation, an agent whose memory is better explained by two models cut along
    /// one dimension than by one (gain in log marginal likelihood per example above this) splits there: a hidden
    /// boundary becomes a zone boundary. 0: off.
    pub boundary_split: f64,
    /// Agents in lasting conflict with their zone go dormant instead of relearning in place, and wake up when
    /// their model fits again (memory of regimes).
    pub dormancy: bool,
    /// Conflict criticality above which an agent goes dormant, its rate, and the level below which it wakes up.
    pub conflict: f64,
    pub conflict_rate: f64,
    pub wake: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            radius: 1.0,
            neighbourhood: 0.25,
            tau: 3.0,
            n_min: 10,
            destroy: 100.0,
            ema: 0.05,
            capacity: 256,
            memory: 300,
            length_scale: 1.0,
            noise: 0.01,
            overflow: Overflow::Forget,
            refresh: 1000,
            errors_on_failure: true,
            neighbours_predict: true,
            adapt_every: 0,
            adapt_steps: 5,
            adapt_rate: 0.3,
            sensitivity_range: 20.0,
            zone_follows: true,
            boundary_split: 0.0,
            dormancy: false,
            conflict: 0.3,
            conflict_rate: 0.02,
            wake: 0.1,
        }
    }
}

/// Run statistics.
#[derive(Clone, Debug, Default)]
pub struct Info {
    pub agents: usize,
    pub created: usize,
    pub destroyed: usize,
    pub splits: usize,
}

/// A collective of context agents living in `capacity` slots.
pub struct Collective {
    pub p: Params,
    pub d: usize,
    pub slots: Vec<Option<Agent>>,
    pub created: usize,
    pub destroyed: usize,
    pub splits: usize,
    pub boundary_splits: usize,
    /// Examples learned so far (the collective's clock, for introspection).
    pub t: usize,
    next_id: u64,
}

impl Collective {
    pub fn new(d: usize, p: Params) -> Self {
        let slots = (0..p.capacity).map(|_| None).collect();
        Collective {
            p,
            d,
            slots,
            created: 0,
            destroyed: 0,
            splits: 0,
            boundary_splits: 0,
            t: 0,
            next_id: 1,
        }
    }

    /// Id of the agent with the largest weight among those that would answer at `x` (covering useful agents,
    /// then useful neighbours if `neighbours_predict`), or 0 when the source answers. Introspection only.
    pub fn answering(&self, x: &[f64]) -> u64 {
        let stages: &[f64] = if self.p.neighbours_predict {
            &[0.0, self.p.neighbourhood]
        } else {
            &[0.0]
        };
        for &margin in stages {
            let mut best: Option<(u64, f64)> = None;
            for i in self.covering(x, margin) {
                let a = self.slots[i].as_ref().unwrap();
                if self.useful(a) && best.is_none_or(|(_, e)| a.err < e) {
                    best = Some((a.id, a.err));
                }
            }
            if let Some((id, _)) = best {
                return id;
            }
        }
        0
    }

    /// The agents that answer at `x`, as (id, weight, value, gradient): the prediction is the weighted mean of the
    /// values, so its gradient is the weighted mean of the gradients (weights are constant inside the boxes).
    /// Empty when the source answers. Same stages as `predict_one`.
    pub fn explain(&mut self, x: &[f64]) -> Vec<(u64, f64, f64, Vec<f64>)> {
        let stages: Vec<f64> = if self.p.neighbours_predict {
            vec![0.0, self.p.neighbourhood]
        } else {
            vec![0.0]
        };
        let p = self.p.clone();
        for margin in stages {
            let idx: Vec<usize> = self
                .covering(x, margin)
                .into_iter()
                .filter(|&i| self.useful(self.slots[i].as_ref().unwrap()))
                .collect();
            if !idx.is_empty() {
                let mut out: Vec<(u64, f64, f64, Vec<f64>)> = idx
                    .into_iter()
                    .map(|i| {
                        let a = self.slots[i].as_mut().unwrap();
                        let w = 1.0 / a.err.max(EPS);
                        (a.id, w, a.predict(x, &p), a.gradient(x, &p))
                    })
                    .collect();
                let tot: f64 = out.iter().map(|o| o.1).sum();
                for o in out.iter_mut() {
                    o.1 /= tot;
                }
                return out;
            }
        }
        Vec::new()
    }

    /// The living agent with this id, if any.
    pub fn agent(&self, id: u64) -> Option<&Agent> {
        self.slots.iter().flatten().find(|a| a.id == id)
    }

    /// Whether agent `a` is useful (has seen `n_min` examples and beats the source where it lives).
    pub fn is_useful(&self, a: &Agent) -> bool {
        self.useful(a)
    }

    fn covering(&self, x: &[f64], margin: f64) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                a.as_ref()
                    .filter(|a| !a.dormant && a.covers(x, margin))
                    .map(|_| i)
            })
            .collect()
    }

    fn covering_dormant(&self, x: &[f64]) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                a.as_ref()
                    .filter(|a| a.dormant && a.covers(x, 0.0))
                    .map(|_| i)
            })
            .collect()
    }

    /// A slot for a new agent: a free one, else (with dormancy) the one of the agent dormant for the longest time.
    fn free_slot(&mut self) -> Option<usize> {
        if let Some(k) = self.slots.iter().position(|a| a.is_none()) {
            return Some(k);
        }
        if self.p.dormancy {
            let k = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, a)| a.as_ref().filter(|a| a.dormant).map(|a| (i, a.last_active)))
                .min_by_key(|&(_, t)| t)
                .map(|(i, _)| i);
            if k.is_some() {
                self.destroyed += 1;
            }
            return k;
        }
        None
    }

    fn useful(&self, a: &Agent) -> bool {
        !a.dormant && a.n() >= self.p.n_min && a.err < a.errsrc
    }

    /// Prediction and status: 0 covering agents, 1 neighbours, 2 source (fallback).
    pub fn predict_one(&mut self, x: &[f64], s: f64) -> (f64, u8) {
        let stages: &[(u8, f64)] = if self.p.neighbours_predict {
            &[(0, 0.0), (1, self.p.neighbourhood)]
        } else {
            &[(0, 0.0)]
        };
        for &(status, margin) in stages {
            let idx: Vec<usize> = self
                .covering(x, margin)
                .into_iter()
                .filter(|&i| self.useful(self.slots[i].as_ref().unwrap()))
                .collect();
            if !idx.is_empty() {
                let (mut num, mut den) = (0.0, 0.0);
                for i in idx {
                    let a = self.slots[i].as_mut().unwrap();
                    let w = 1.0 / a.err.max(EPS);
                    num += w * a.predict(x, &self.p);
                    den += w;
                }
                return (num / den, status);
            }
        }
        (s, 2)
    }

    /// Learn one example; `s` is the source prediction at `x`, made before learning.
    pub fn learn_one(&mut self, x: &[f64], y: f64, s: f64) {
        let p = self.p.clone();
        self.t += 1;
        let es = (y - s) * (y - s);
        let eta = p.ema;
        let tau2 = p.tau * p.tau;
        if p.dormancy {
            // dormant agents listen to their zone; their conflict criticality decays when their model fits again
            for i in self.covering_dormant(x) {
                let t = self.t;
                let a = self.slots[i].as_mut().unwrap();
                let f = a.predict(x, &p);
                let ind = ((y - f) * (y - f) > tau2 * a.err_ref) as u8 as f64;
                a.fail = (1.0 - p.conflict_rate) * a.fail + p.conflict_rate * ind;
                if a.fail < p.wake {
                    a.dormant = false;
                    a.fail = 0.0;
                    a.wakes += 1;
                    a.last_active = t;
                }
            }
        }
        let cov = self.covering(x, 0.0);
        if !cov.is_empty() {
            let mut slept = 0;
            for &i in &cov {
                let a = self.slots[i].as_mut().unwrap();
                let f = a.predict(x, &p);
                let e2 = (y - f) * (y - f);
                if p.dormancy && a.n() >= p.n_min {
                    let ind = (e2 > tau2 * a.err_ref) as u8 as f64;
                    a.fail = (1.0 - p.conflict_rate) * a.fail + p.conflict_rate * ind;
                    if ind == 0.0 {
                        a.err_ref = (1.0 - eta) * a.err_ref + eta * e2;
                    }
                    if a.fail > p.conflict {
                        // lasting conflict: the regime here has changed; keep the knowledge, step aside
                        a.dormant = true;
                        a.zone_to_memory();
                        a.fail = 1.0;
                        a.dormancies += 1;
                        slept += 1;
                        continue;
                    }
                }
                // with dormancy, a failure while the conflict is building signals a change, not a boundary
                let changing = p.dormancy && a.fail > 0.5 * p.conflict;
                if a.n() >= p.n_min && e2 > tau2 * a.err && changing {
                    if p.errors_on_failure {
                        a.err = (1.0 - eta) * a.err + eta * e2;
                        a.errsrc = (1.0 - eta) * a.errsrc + eta * es;
                    }
                } else if a.n() >= p.n_min && e2 > tau2 * a.err {
                    if p.errors_on_failure {
                        a.err = (1.0 - eta) * a.err + eta * e2;
                        a.errsrc = (1.0 - eta) * a.errsrc + eta * es;
                    }
                    if a.retract(x) {
                        self.slots[i] = None;
                        self.destroyed += 1;
                    }
                } else {
                    a.err = (1.0 - eta) * a.err + eta * e2;
                    a.errsrc = (1.0 - eta) * a.errsrc + eta * es;
                    if !changing {
                        // while the conflict builds, the agent stops learning: its memory stays its regime's
                        self.add(i, x, y);
                    }
                }
            }
            if slept > 0 && self.covering(x, 0.0).is_empty() {
                self.create(x, y, es);
            }
        } else {
            let nb = self.covering(x, p.neighbourhood);
            let mut best: Option<(usize, f64)> = None;
            for &i in &nb {
                let a = self.slots[i].as_mut().unwrap();
                let f = a.predict(x, &p);
                let q = (y - f) * (y - f);
                if best.is_none_or(|(_, b)| q < b) {
                    best = Some((i, q));
                }
            }
            match best {
                Some((j, q)) if q <= tau2 * self.slots[j].as_ref().unwrap().err => {
                    let a = self.slots[j].as_mut().unwrap();
                    a.extend_to(x);
                    a.err = (1.0 - eta) * a.err + eta * q;
                    a.errsrc = (1.0 - eta) * a.errsrc + eta * es;
                    self.add(j, x, y);
                }
                _ => self.create(x, y, es),
            }
        }
        for i in 0..self.slots.len() {
            let kill = match &self.slots[i] {
                Some(a) => {
                    !a.dormant && a.n() >= 3 * p.n_min && a.err / a.errsrc.max(EPS) > p.destroy
                }
                None => false,
            };
            if kill {
                self.slots[i] = None;
                self.destroyed += 1;
            }
        }
    }

    fn add(&mut self, i: usize, x: &[f64], y: f64) {
        let t = self.t;
        self.slots[i].as_mut().unwrap().since += 1;
        self.slots[i].as_mut().unwrap().last_active = t;
        let full = self.slots[i].as_ref().unwrap().n() >= self.p.memory;
        let mut done = false;
        if full && self.p.overflow == Overflow::Split {
            if let Some(k) = self.slots.iter().position(|a| a.is_none()) {
                let a = self.slots[i].as_mut().unwrap();
                if let Some(mut b) = a.split_with(x, y, &self.p) {
                    b.parent = a.id;
                    b.born = self.t;
                    b.id = self.next_id;
                    self.next_id += 1;
                    self.slots[k] = Some(b);
                    self.splits += 1;
                    done = true;
                }
            }
        }
        let p = self.p.clone();
        let a = self.slots[i].as_mut().unwrap();
        if !done {
            a.insert(x, y, &p);
        }
        if p.adapt_every > 0 && a.since >= p.adapt_every && a.n() >= 2 * p.n_min {
            a.since = 0;
            a.adapt(&p);
            if p.boundary_split > 0.0 {
                if let Some((k, cut, gain)) = a.hidden_boundary(&p) {
                    if gain > p.boundary_split {
                        // a refinement only takes a free slot: it never evicts a remembered regime
                        if let Some(s) = self.slots.iter().position(|a| a.is_none()) {
                            if s != i {
                                let a = self.slots[i].as_mut().unwrap();
                                let mut b = a.split_at(k, cut, &p);
                                b.parent = a.id;
                                b.born = t;
                                b.last_active = t;
                                b.id = self.next_id;
                                self.next_id += 1;
                                self.slots[s] = Some(b);
                                self.splits += 1;
                                self.boundary_splits += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    fn create(&mut self, x: &[f64], y: f64, es: f64) {
        let k = match self.free_slot() {
            Some(k) => k,
            None => {
                let mut k = 0;
                let mut best = f64::NEG_INFINITY;
                for (i, a) in self.slots.iter().enumerate() {
                    let c = a
                        .as_ref()
                        .map_or(f64::NEG_INFINITY, |a| a.err / a.errsrc.max(EPS));
                    if c > best {
                        best = c;
                        k = i;
                    }
                }
                self.destroyed += 1;
                k
            }
        };
        let p = self.p.clone();
        let mut a = Agent::new(
            x,
            p.radius,
            es,
            self.d,
            p.memory,
            vec![p.length_scale; self.d],
        );
        a.insert(x, y, &p);
        a.born = self.t;
        a.last_active = self.t;
        a.id = self.next_id;
        self.next_id += 1;
        self.slots[k] = Some(a);
        self.created += 1;
    }

    pub fn info(&self) -> Info {
        Info {
            agents: self.slots.iter().filter(|a| a.is_some()).count(),
            created: self.created,
            destroyed: self.destroyed,
            splits: self.splits,
        }
    }
}

/// Prequential run on one stream: `xs` is row-major `(T, d)`; `s[t]` the source prediction for row `t`.
pub fn prequential(
    xs: &[f64],
    ys: &[f64],
    s: &[f64],
    d: usize,
    p: &Params,
) -> (Vec<f64>, Vec<u8>, Info) {
    let t_len = ys.len();
    assert_eq!(xs.len(), t_len * d);
    assert_eq!(s.len(), t_len);
    let mut c = Collective::new(d, p.clone());
    let mut yhat = Vec::with_capacity(t_len);
    let mut status = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let x = &xs[t * d..(t + 1) * d];
        let (v, st) = c.predict_one(x, s[t]);
        yhat.push(v);
        status.push(st);
        c.learn_one(x, ys[t], s[t]);
    }
    let info = c.info();
    (yhat, status, info)
}

/// Several independent streams in parallel (one thread per stream with the `parallel` feature).
#[cfg(feature = "parallel")]
pub fn prequential_many(
    streams: &[(Vec<f64>, Vec<f64>, Vec<f64>)],
    d: usize,
    p: &Params,
) -> Vec<(Vec<f64>, Vec<u8>, Info)> {
    use rayon::prelude::*;
    streams
        .par_iter()
        .map(|(x, y, s)| prequential(x, y, s, d, p))
        .collect()
}

/// Batch use: learn every training row once, in the given order, then predict the test rows without learning.
/// `xs`/`ys`/`s`: training rows and source predictions; `xt`/`st`: test rows and source predictions.
pub fn fit_predict(
    xs: &[f64],
    ys: &[f64],
    s: &[f64],
    xt: &[f64],
    st: &[f64],
    d: usize,
    p: &Params,
) -> (Vec<f64>, Vec<u8>, Info) {
    assert_eq!(xs.len(), ys.len() * d);
    assert_eq!(xt.len(), st.len() * d);
    let mut c = Collective::new(d, p.clone());
    for t in 0..ys.len() {
        c.learn_one(&xs[t * d..(t + 1) * d], ys[t], s[t]);
    }
    let mut yhat = Vec::with_capacity(st.len());
    let mut status = Vec::with_capacity(st.len());
    for t in 0..st.len() {
        let (v, k) = c.predict_one(&xt[t * d..(t + 1) * d], st[t]);
        yhat.push(v);
        status.push(k);
    }
    (yhat, status, c.info())
}
