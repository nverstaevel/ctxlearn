//! Minimal dense linear algebra (no dependency): inverse of a symmetric positive definite matrix.

/// Log marginal likelihood of a zero-mean GP with kernel matrix `a` (row-major `n x n`, noise included) for `y`:
/// -1/2 y^T a^-1 y - sum log diag L - n/2 log 2 pi, with a = L L^T.
pub fn gp_log_ml(a: &[f64], y: &[f64], n: usize) -> f64 {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = s.max(1e-300).sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // solve L z = y; then y^T a^-1 y = |z|^2
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut s = y[i];
        for k in 0..i {
            s -= l[i * n + k] * z[k];
        }
        z[i] = s / l[i * n + i];
    }
    let quad: f64 = z.iter().map(|v| v * v).sum();
    let logdet: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    -0.5 * quad - logdet - 0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln()
}

/// Inverse of the SPD matrix `a` (row-major `n x n`) by Cholesky factorisation.
pub fn spd_inverse(a: &[f64], n: usize) -> Vec<f64> {
    // a = L L^T
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + i] = s.max(1e-300).sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    // L^-1 (lower triangular), row by row with contiguous accesses
    let mut li = vec![0.0; n * n];
    let mut acc = vec![0.0; n];
    for i in 0..n {
        acc[..=i].iter_mut().for_each(|v| *v = 0.0);
        for k in 0..i {
            let c = l[i * n + k];
            if c != 0.0 {
                let row = &li[k * n..k * n + k + 1];
                for (j, v) in row.iter().enumerate() {
                    acc[j] += c * v;
                }
            }
        }
        let d = 1.0 / l[i * n + i];
        for j in 0..i {
            li[i * n + j] = -acc[j] * d;
        }
        li[i * n + i] = d;
    }
    // a^-1 = L^-T L^-1 = sum_k (row k of L^-1)^T (row k of L^-1)
    let mut inv = vec![0.0; n * n];
    for k in 0..n {
        let row = &li[k * n..k * n + k + 1];
        for i in 0..=k {
            let ri = row[i];
            if ri == 0.0 {
                continue;
            }
            let out = &mut inv[i * n..i * n + k + 1];
            for (j, v) in row.iter().enumerate() {
                out[j] += ri * v;
            }
        }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_of_spd() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let inv = spd_inverse(&a, 3);
        for i in 0..3 {
            for j in 0..3 {
                let v: f64 = (0..3).map(|k| a[i * 3 + k] * inv[k * 3 + j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
