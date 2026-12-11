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

mod agent;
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
        }
    }

    fn covering(&self, x: &[f64], margin: f64) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.as_ref().filter(|a| a.covers(x, margin)).map(|_| i))
            .collect()
    }

    fn useful(&self, a: &Agent) -> bool {
        a.n() >= self.p.n_min && a.err < a.errsrc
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
        let es = (y - s) * (y - s);
        let eta = p.ema;
        let tau2 = p.tau * p.tau;
        let cov = self.covering(x, 0.0);
        if !cov.is_empty() {
            for i in cov {
                let a = self.slots[i].as_mut().unwrap();
                let f = a.predict(x, &p);
                let e2 = (y - f) * (y - f);
                if a.n() >= p.n_min && e2 > tau2 * a.err {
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
                    self.add(i, x, y);
                }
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
                Some(a) => a.n() >= 3 * p.n_min && a.err / a.errsrc.max(EPS) > p.destroy,
                None => false,
            };
            if kill {
                self.slots[i] = None;
                self.destroyed += 1;
            }
        }
    }

    fn add(&mut self, i: usize, x: &[f64], y: f64) {
        self.slots[i].as_mut().unwrap().since += 1;
        let full = self.slots[i].as_ref().unwrap().n() >= self.p.memory;
        let mut done = false;
        if full && self.p.overflow == Overflow::Split {
            if let Some(k) = self.slots.iter().position(|a| a.is_none()) {
                let a = self.slots[i].as_mut().unwrap();
                if let Some(b) = a.split_with(x, y, &self.p) {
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
        }
    }

    fn create(&mut self, x: &[f64], y: f64, es: f64) {
        let k = match self.slots.iter().position(|a| a.is_none()) {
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
