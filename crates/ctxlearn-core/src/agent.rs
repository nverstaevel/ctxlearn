//! One context agent: a box, a memory of at most `memory` examples kept in slots, and the inverse
//! `G = (K + noise I)^-1` of its kernel matrix, masked on free slots (identity there), updated in O(M^2).

use crate::linalg::spd_inverse;
use crate::{Params, EPS};

pub struct Agent {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub err: f64,
    pub errsrc: f64,
    /// Length scale per input dimension: the agent's learned sensitivity.
    pub ls: Vec<f64>,
    /// Examples added since the last adaptation of `ls`.
    pub since: usize,
    d: usize,
    m: usize,
    xs: Vec<f64>,     // (m, d)
    ys: Vec<f64>,     // (m,)
    valid: Vec<bool>, // (m,)
    age: Vec<u64>,    // (m,)
    g: Vec<f64>,      // (m, m)
    n: usize,
    next_age: u64,
    since_exact: usize,
    alpha: Option<(f64, Vec<f64>)>, // cached (mu, G (y - mu))
}

fn kern(a: &[f64], b: &[f64], ls: &[f64]) -> f64 {
    let d2: f64 = a
        .iter()
        .zip(b)
        .zip(ls)
        .map(|((u, v), l)| {
            let z = (u - v) / l;
            z * z
        })
        .sum();
    (-0.5 * d2).exp()
}

impl Agent {
    pub fn new(x: &[f64], radius: f64, es: f64, d: usize, m: usize, ls: Vec<f64>) -> Self {
        let mut g = vec![0.0; m * m];
        for i in 0..m {
            g[i * m + i] = 1.0;
        }
        Agent {
            lo: x.iter().map(|v| v - radius / 2.0).collect(),
            hi: x.iter().map(|v| v + radius / 2.0).collect(),
            err: es,
            errsrc: es,
            ls,
            since: 0,
            d,
            m,
            xs: vec![0.0; m * d],
            ys: vec![0.0; m],
            valid: vec![false; m],
            age: vec![0; m],
            g,
            n: 0,
            next_age: 0,
            since_exact: 0,
            alpha: None,
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn covers(&self, x: &[f64], margin: f64) -> bool {
        x.iter()
            .zip(self.lo.iter().zip(&self.hi))
            .all(|(v, (l, h))| l - margin <= *v && *v <= h + margin)
    }

    fn xrow(&self, j: usize) -> &[f64] {
        &self.xs[j * self.d..(j + 1) * self.d]
    }

    /// Posterior mean at `x` (alpha cached between changes of the memory).
    pub fn predict(&mut self, x: &[f64], _p: &Params) -> f64 {
        if self.alpha.is_none() {
            let m = self.m;
            let mut mu = 0.0;
            for j in 0..m {
                if self.valid[j] {
                    mu += self.ys[j];
                }
            }
            mu /= self.n.max(1) as f64;
            let r: Vec<f64> = (0..m)
                .map(|j| if self.valid[j] { self.ys[j] - mu } else { 0.0 })
                .collect();
            let mut al = vec![0.0; m];
            for i in 0..m {
                if !self.valid[i] {
                    continue;
                }
                let row = &self.g[i * m..(i + 1) * m];
                al[i] = row.iter().zip(&r).map(|(a, b)| a * b).sum();
            }
            self.alpha = Some((mu, al));
        }
        let (mu, al) = self.alpha.as_ref().unwrap();
        let mut v = *mu;
        for j in 0..self.m {
            if self.valid[j] {
                v += kern(self.xrow(j), x, &self.ls) * al[j];
            }
        }
        v
    }

    /// Insert (x, y): first free slot, else replace the oldest example. O(M^2), exact recomputation every `refresh`.
    pub fn insert(&mut self, x: &[f64], y: f64, p: &Params) {
        let j = match self.valid.iter().position(|v| !v) {
            Some(j) => j,
            None => (0..self.m).min_by_key(|&j| self.age[j]).unwrap(),
        };
        self.replace_slot(j, x, y, p);
        self.since_exact += 1;
        if self.since_exact >= p.refresh {
            self.exact(p);
        }
    }

    fn replace_slot(&mut self, j: usize, x: &[f64], y: f64, p: &Params) {
        // Clearing slot j (Schur downdate, N2) and inserting (x, y) there (bordered inverse, N1), fused:
        //   g = G[:, j], r = k(memory without j, x), u = (G - g g^T / g_jj) r = G r - g (g.r) / g_jj,
        //   s = 1 + noise - r.u,  G' = G - g g^T / g_jj + u u^T / s,  row/column j of G' <- -u / s, (j, j) <- 1 / s.
        let m = self.m;
        if self.valid[j] {
            self.n -= 1;
        }
        self.valid[j] = false;
        let gjj = self.g[j * m + j];
        let g: Vec<f64> = self.g[j * m..(j + 1) * m].to_vec(); // row j = column j (symmetric)
        let r: Vec<f64> = (0..m)
            .map(|i| {
                if self.valid[i] {
                    kern(self.xrow(i), x, &self.ls)
                } else {
                    0.0
                }
            })
            .collect();
        let gr: f64 = g.iter().zip(&r).map(|(a, b)| a * b).sum();
        let mut u = vec![0.0; m];
        for i in 0..m {
            if self.valid[i] {
                let row = &self.g[i * m..(i + 1) * m];
                u[i] = row.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>() - g[i] * gr / gjj;
            }
        }
        let s = 1.0 + p.noise - r.iter().zip(&u).map(|(a, b)| a * b).sum::<f64>();
        for i in 0..m {
            let (gi, ui) = (g[i] / gjj, u[i] / s);
            if gi == 0.0 && ui == 0.0 {
                continue;
            }
            let row = &mut self.g[i * m..(i + 1) * m];
            for k in 0..m {
                row[k] += ui * u[k] - gi * g[k];
            }
        }
        for i in 0..m {
            self.g[i * m + j] = -u[i] / s;
            self.g[j * m + i] = -u[i] / s;
        }
        self.g[j * m + j] = 1.0 / s;
        self.xs[j * self.d..(j + 1) * self.d].copy_from_slice(x);
        self.ys[j] = y;
        self.valid[j] = true;
        self.age[j] = self.next_age;
        self.next_age += 1;
        self.n += 1;
        self.alpha = None;
    }

    /// Exact recomputation of G (Cholesky on the valid slots).
    fn exact(&mut self, p: &Params) {
        let m = self.m;
        let idx: Vec<usize> = (0..m).filter(|&j| self.valid[j]).collect();
        let k = idx.len();
        let mut a = vec![0.0; k * k];
        for (u, &i) in idx.iter().enumerate() {
            for (v, &j) in idx.iter().enumerate() {
                a[u * k + v] =
                    kern(self.xrow(i), self.xrow(j), &self.ls) + if u == v { p.noise } else { 0.0 };
            }
        }
        let inv = spd_inverse(&a, k);
        self.g.iter_mut().for_each(|v| *v = 0.0);
        for j in 0..m {
            self.g[j * m + j] = 1.0;
        }
        for (u, &i) in idx.iter().enumerate() {
            for (v, &j) in idx.iter().enumerate() {
                self.g[i * m + j] = inv[u * k + v];
            }
        }
        self.since_exact = 0;
        self.alpha = None;
    }

    /// Inexactitude: move the nearest face of the box just past `x`. Returns true if the box collapsed.
    pub fn retract(&mut self, x: &[f64]) -> bool {
        let mut best = (0usize, f64::INFINITY, true);
        for k in 0..self.d {
            let c = (self.hi[k] - self.lo[k]).max(1e-9);
            let dlo = (x[k] - self.lo[k]) / c;
            let dhi = (self.hi[k] - x[k]) / c;
            let v = dlo.min(dhi);
            if v < best.1 {
                best = (k, v, dlo <= dhi);
            }
        }
        let (k, _, low) = best;
        let c = (self.hi[k] - self.lo[k]).max(1e-9);
        if low {
            self.lo[k] = x[k] + 1e-6 * c;
        } else {
            self.hi[k] = x[k] - 1e-6 * c;
        }
        self.hi[k] <= self.lo[k]
    }

    /// Incompetence, extension: grow the box to `x` with a 5 % margin.
    pub fn extend_to(&mut self, x: &[f64]) {
        for k in 0..self.d {
            let m = 0.05 * (self.hi[k] - self.lo[k]);
            self.lo[k] = self.lo[k].min(x[k] - m);
            self.hi[k] = self.hi[k].max(x[k] + m);
        }
    }

    /// Overflow 'split': memory plus (x, y) cut at the median of the widest dimension; returns the new agent.
    pub fn split_with(&mut self, x: &[f64], y: f64, p: &Params) -> Option<Agent> {
        let mut order: Vec<usize> = (0..self.m).filter(|&j| self.valid[j]).collect();
        order.sort_by_key(|&j| self.age[j]);
        let mut pts: Vec<(Vec<f64>, f64)> = order
            .iter()
            .map(|&j| (self.xrow(j).to_vec(), self.ys[j]))
            .collect();
        pts.push((x.to_vec(), y));
        let mut widest = (0usize, f64::NEG_INFINITY);
        for k in 0..self.d {
            let (mn, mx) = pts
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| {
                    (a.min(q.0[k]), b.max(q.0[k]))
                });
            if mx - mn > widest.1 {
                widest = (k, mx - mn);
            }
        }
        let k = widest.0;
        let mut col: Vec<f64> = pts.iter().map(|q| q.0[k]).collect();
        col.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = col.len();
        let cut = if n % 2 == 1 {
            col[n / 2]
        } else {
            0.5 * (col[n / 2 - 1] + col[n / 2])
        };
        let left: Vec<_> = pts.iter().filter(|q| q.0[k] <= cut).cloned().collect();
        let right: Vec<_> = pts.iter().filter(|q| q.0[k] > cut).cloned().collect();
        if left.is_empty() || right.is_empty() {
            return None;
        }
        let mut b = Agent::new(x, 0.0, self.err, self.d, self.m, self.ls.clone());
        b.lo = self.lo.clone();
        b.hi = self.hi.clone();
        b.errsrc = self.errsrc;
        self.hi[k] = cut;
        b.lo[k] = cut;
        self.reset_memory(&left, p);
        b.reset_memory(&right, p);
        Some(b)
    }

    /// Sensitivity learning: `adapt_steps` steps of gradient ascent on the log marginal likelihood of the memory
    /// with respect to the log length scales, d/dθ_k = ½ tr((α αᵀ - K⁻¹) K ∘ Δ_k² / ℓ_k²), normalised by the
    /// memory size and by max(1, |g|∞), clipped to [ℓ₀ / range, ℓ₀ range]. Then (zone_follows) the box is rescaled
    /// about its centre by the same factor per dimension, and G is recomputed exactly.
    pub fn adapt(&mut self, p: &Params) {
        let (d, m) = (self.d, self.m);
        let mut idx: Vec<usize> = (0..m).filter(|&j| self.valid[j]).collect();
        idx.sort_by_key(|&j| self.age[j]);
        let k = idx.len();
        let mean = idx.iter().map(|&j| self.ys[j]).sum::<f64>() / k as f64;
        let y: Vec<f64> = idx.iter().map(|&j| self.ys[j] - mean).collect();
        let mut d2 = vec![0.0; k * k * d];
        for (u, &i) in idx.iter().enumerate() {
            for (v, &j) in idx.iter().enumerate() {
                for c in 0..d {
                    let t = self.xs[i * d + c] - self.xs[j * d + c];
                    d2[(u * k + v) * d + c] = t * t;
                }
            }
        }
        let (lo, hi) = (
            (p.length_scale / p.sensitivity_range).ln(),
            (p.length_scale * p.sensitivity_range).ln(),
        );
        let old = self.ls.clone();
        let mut th: Vec<f64> = self.ls.iter().map(|l| l.ln()).collect();
        let mut kf = vec![0.0; k * k];
        for _ in 0..p.adapt_steps {
            let ls: Vec<f64> = th.iter().map(|t| t.exp()).collect();
            let mut a = vec![0.0; k * k];
            for u in 0..k {
                for v in 0..k {
                    let q: f64 = (0..d)
                        .map(|c| d2[(u * k + v) * d + c] / (ls[c] * ls[c]))
                        .sum();
                    kf[u * k + v] = (-0.5 * q).exp();
                    a[u * k + v] = kf[u * k + v] + if u == v { p.noise } else { 0.0 };
                }
            }
            let g = spd_inverse(&a, k);
            let al: Vec<f64> = (0..k)
                .map(|u| (0..k).map(|v| g[u * k + v] * y[v]).sum())
                .collect();
            let mut grad = vec![0.0; d];
            for u in 0..k {
                for v in 0..k {
                    let w = (al[u] * al[v] - g[u * k + v]) * kf[u * k + v];
                    for c in 0..d {
                        grad[c] += w * d2[(u * k + v) * d + c];
                    }
                }
            }
            let mut gmax: f64 = 1.0;
            for c in 0..d {
                grad[c] *= 0.5 / (ls[c] * ls[c]) / k as f64;
                gmax = gmax.max(grad[c].abs());
            }
            for c in 0..d {
                th[c] = (th[c] + p.adapt_rate * grad[c] / gmax).clamp(lo, hi);
            }
        }
        self.ls = th.iter().map(|t| t.exp()).collect();
        if p.zone_follows {
            for c in 0..d {
                let r = self.ls[c] / old[c];
                let (mid, h) = (
                    0.5 * (self.lo[c] + self.hi[c]),
                    0.5 * (self.hi[c] - self.lo[c]) * r,
                );
                self.lo[c] = mid - h;
                self.hi[c] = mid + h;
            }
        }
        self.exact(p);
    }

    fn reset_memory(&mut self, pts: &[(Vec<f64>, f64)], p: &Params) {
        self.valid.iter_mut().for_each(|v| *v = false);
        self.n = 0;
        for (j, (x, y)) in pts.iter().enumerate() {
            self.xs[j * self.d..(j + 1) * self.d].copy_from_slice(x);
            self.ys[j] = *y;
            self.valid[j] = true;
            self.age[j] = self.next_age;
            self.next_age += 1;
            self.n += 1;
        }
        self.exact(p);
    }

    #[allow(dead_code)]
    pub(crate) fn sanity(&self) -> bool {
        self.err >= 0.0 && self.errsrc >= 0.0 && self.n <= self.m && EPS > 0.0
    }
}
