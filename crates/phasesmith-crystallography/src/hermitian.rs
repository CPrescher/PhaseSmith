//! Self-contained complex Hermitian eigensolver (`A = V Λ Vᴴ`) in pure safe Rust.

use std::ops::{Add, Mul, Sub};

/// Minimal `f64` complex number used internally by Hermitian and Bloch-wave kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct C64 {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl C64 {
    #[inline]
    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(crate) const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub(crate) fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(crate) fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub(crate) fn scale(self, factor: f64) -> Self {
        Self {
            re: self.re * factor,
            im: self.im * factor,
        }
    }

    #[inline]
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl Add for C64 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for C64 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for C64 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HermitianError {
    DimensionMismatch,
    NonFiniteInput,
    ConvergenceFailure,
}

#[derive(Clone, Debug)]
pub(crate) struct HermitianEigen {
    /// Ascending real eigenvalues `λ_0 <= λ_1 <= ... <= λ_{n-1}`.
    pub(crate) eigenvalues: Vec<f64>,
    /// Unitary eigenvector matrix `V` in **column-major** layout (`eigenvectors[col * n + row]`),
    /// satisfying `A * V[:, j] = eigenvalues[j] * V[:, j]`.
    pub(crate) eigenvectors_col_major: Vec<C64>,
}

/// Compute all eigenvalues and unitary eigenvectors of an `n × n` row-major Hermitian matrix.
pub(crate) fn hermitian_eigen(
    n: usize,
    matrix_row_major: &[C64],
) -> Result<HermitianEigen, HermitianError> {
    if matrix_row_major.len() != n.checked_mul(n).ok_or(HermitianError::DimensionMismatch)? {
        return Err(HermitianError::DimensionMismatch);
    }
    if matrix_row_major.iter().any(|value| !value.is_finite()) {
        return Err(HermitianError::NonFiniteInput);
    }
    if n == 0 {
        return Ok(HermitianEigen {
            eigenvalues: Vec::new(),
            eigenvectors_col_major: Vec::new(),
        });
    }
    if n == 1 {
        return Ok(HermitianEigen {
            eigenvalues: vec![matrix_row_major[0].re],
            eigenvectors_col_major: vec![C64::new(1.0, 0.0)],
        });
    }

    let (mut diag, mut offdiag, mut q_col_major) =
        reduce_hermitian_to_real_tridiagonal(n, matrix_row_major);
    implicit_ql_tridiagonal(n, &mut diag, &mut offdiag, &mut q_col_major)?;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]));
    let eigenvalues = order.iter().map(|&idx| diag[idx]).collect();
    let mut eigenvectors_col_major = vec![C64::default(); n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvectors_col_major[new_col * n..(new_col + 1) * n]
            .copy_from_slice(&q_col_major[old_col * n..(old_col + 1) * n]);
    }
    Ok(HermitianEigen {
        eigenvalues,
        eigenvectors_col_major,
    })
}

#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn reduce_hermitian_to_real_tridiagonal(
    n: usize,
    matrix_row_major: &[C64],
) -> (Vec<f64>, Vec<f64>, Vec<C64>) {
    let mut h = vec![C64::default(); n * n];
    for r in 0..n {
        h[r * n + r] = C64::new(matrix_row_major[r * n + r].re, 0.0);
        for c in (r + 1)..n {
            let avg = (matrix_row_major[r * n + c] + matrix_row_major[c * n + r].conj()).scale(0.5);
            h[r * n + c] = avg;
            h[c * n + r] = avg.conj();
        }
    }

    let mut q = vec![C64::default(); n * n];
    for i in 0..n {
        q[i * n + i] = C64::new(1.0, 0.0);
    }

    let mut v = vec![C64::default(); n];
    let mut p = vec![C64::default(); n];
    let mut w = vec![C64::default(); n];
    for k in 0..n.saturating_sub(2) {
        let m = n - 1 - k;
        let mut tail_scale = 0.0_f64;
        for j in 1..m {
            tail_scale = tail_scale.max(h[(k + 1 + j) * n + k].norm());
        }
        if tail_scale == 0.0 {
            continue;
        }
        let x0 = h[(k + 1) * n + k];
        let full_scale = tail_scale.max(x0.norm());
        let inv_scale = 1.0 / full_scale;
        let mut sum_sq = 0.0;
        for j in 0..m {
            let scaled = h[(k + 1 + j) * n + k].scale(inv_scale);
            sum_sq += scaled.norm_sqr();
        }
        let sigma_s = sum_sq.sqrt();
        let x0_s = x0.scale(inv_scale);
        let abs_x0_s = x0_s.norm();
        let phase = if abs_x0_s > 0.0 {
            x0_s.scale(1.0 / abs_x0_s)
        } else {
            C64::new(1.0, 0.0)
        };
        let subdiag = phase.scale(-full_scale * sigma_s);
        let u0_s = x0_s + phase.scale(sigma_s);
        let u0_s_inv = u0_s.conj().scale(1.0 / u0_s.norm_sqr());

        v[0] = C64::new(1.0, 0.0);
        let mut v_norm_sqr = 1.0;
        for (j, slot) in v.iter_mut().enumerate().take(m).skip(1) {
            let vj = h[(k + 1 + j) * n + k].scale(inv_scale) * u0_s_inv;
            *slot = vj;
            v_norm_sqr += vj.norm_sqr();
        }
        let tau = 2.0 / v_norm_sqr;

        for (a, p_slot) in p.iter_mut().enumerate().take(m) {
            let mut acc = C64::default();
            let row_offset = (k + 1 + a) * n + (k + 1);
            for (b, &vb) in v.iter().enumerate().take(m) {
                acc = acc + h[row_offset + b] * vb;
            }
            *p_slot = acc.scale(tau);
        }

        let v_dot_p_re: f64 = v[..m]
            .iter()
            .zip(&p[..m])
            .map(|(va, pa)| va.re * pa.re + va.im * pa.im)
            .sum();
        let alpha = 0.5 * tau * v_dot_p_re;
        for ((w_slot, &pa), &va) in w[..m].iter_mut().zip(&p[..m]).zip(&v[..m]) {
            *w_slot = pa - va.scale(alpha);
        }

        for a in 0..m {
            let ra = k + 1 + a;
            let diag = h[ra * n + ra].re - 2.0 * (v[a].re * w[a].re + v[a].im * w[a].im);
            h[ra * n + ra] = C64::new(diag, 0.0);
            for b in (a + 1)..m {
                let cb = k + 1 + b;
                let updated = h[ra * n + cb] - v[a] * w[b].conj() - w[a] * v[b].conj();
                h[ra * n + cb] = updated;
                h[cb * n + ra] = updated.conj();
            }
        }
        h[(k + 1) * n + k] = subdiag;
        h[k * n + (k + 1)] = subdiag.conj();

        let mut q_dot_v = vec![C64::default(); n];
        for (a, &va) in v.iter().enumerate().take(m) {
            let col_offset = (k + 1 + a) * n;
            for (r, acc) in q_dot_v.iter_mut().enumerate() {
                *acc = *acc + q[col_offset + r] * va;
            }
        }
        for (b, &vb) in v.iter().enumerate().take(m) {
            let col_offset = (k + 1 + b) * n;
            let factor = vb.conj().scale(tau);
            for (r, &qdv) in q_dot_v.iter().enumerate() {
                q[col_offset + r] = q[col_offset + r] - qdv * factor;
            }
        }
    }

    let mut d = (0..n).map(|i| h[i * n + i].re).collect::<Vec<_>>();
    let mut e = vec![0.0; n];
    let mut omega = C64::new(1.0, 0.0);
    for (k, ek) in e.iter_mut().enumerate().take(n - 1) {
        let ck = h[(k + 1) * n + k];
        let abs_ck = ck.norm();
        *ek = abs_ck;
        if abs_ck > 0.0 {
            omega = omega * ck.scale(1.0 / abs_ck);
            omega = omega.scale(1.0 / omega.norm());
        }
        let col_offset = (k + 1) * n;
        for r in 0..n {
            q[col_offset + r] = q[col_offset + r] * omega;
        }
    }
    if d.is_empty() {
        d.clear();
    }
    (d, e, q)
}

#[allow(clippy::many_single_char_names)]
fn implicit_ql_tridiagonal(
    n: usize,
    d: &mut [f64],
    e: &mut [f64],
    q: &mut [C64],
) -> Result<(), HermitianError> {
    for l in 0..n {
        let mut iter = 0_usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 64 {
                return Err(HermitianError::ConvergenceFailure);
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            let signed_r = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + signed_r);

            let mut s = 1.0;
            let mut c = 1.0;
            let mut p_shift = 0.0;
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_rot = f.hypot(g);
                e[i + 1] = r_rot;
                if r_rot == 0.0 {
                    d[i + 1] -= p_shift;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r_rot;
                c = g / r_rot;
                g = d[i + 1] - p_shift;
                let t = (d[i] - g) * s + 2.0 * c * b;
                p_shift = s * t;
                d[i + 1] = g + p_shift;
                g = c * t - b;

                let col_i = i * n;
                let col_i1 = (i + 1) * n;
                for row in 0..n {
                    let qi = q[col_i + row];
                    let qi1 = q[col_i1 + row];
                    q[col_i1 + row] = qi1.scale(c) + qi.scale(s);
                    q[col_i + row] = qi.scale(c) - qi1.scale(s);
                }
            }
            if !underflow {
                d[l] -= p_shift;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_hermitian_decomposition(n: usize, a: &[C64]) {
        let eigen = hermitian_eigen(n, a).expect("converges");
        assert_eq!(eigen.eigenvalues.len(), n);
        assert!(eigen.eigenvalues.windows(2).all(|w| w[0] <= w[1]));

        let mut a_norm = 0.0_f64;
        for value in a {
            a_norm += value.norm_sqr();
        }
        a_norm = a_norm.sqrt().max(1.0);

        for j in 0..n {
            for k in 0..n {
                let mut dot = C64::default();
                for r in 0..n {
                    dot = dot
                        + eigen.eigenvectors_col_major[j * n + r].conj()
                            * eigen.eigenvectors_col_major[k * n + r];
                }
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!(
                    (dot - C64::new(expected, 0.0)).norm() < 1.0e-12,
                    "unitarity failed at ({j}, {k}): {dot:?}"
                );
            }
            let lambda = eigen.eigenvalues[j];
            for r in 0..n {
                let mut av_r = C64::default();
                for c in 0..n {
                    av_r = av_r + a[r * n + c] * eigen.eigenvectors_col_major[j * n + c];
                }
                let lv_r = eigen.eigenvectors_col_major[j * n + r].scale(lambda);
                assert!(
                    (av_r - lv_r).norm() < 1.0e-12 * a_norm,
                    "residual failed at col {j}, row {r}: {av_r:?} vs {lv_r:?}"
                );
            }
        }
    }

    #[test]
    fn solves_complex_hermitian_and_degenerate_matrices() {
        let two = [
            C64::new(1.0, 0.0),
            C64::new(2.0, -3.0),
            C64::new(2.0, 3.0),
            C64::new(4.0, 0.0),
        ];
        assert_hermitian_decomposition(2, &two);

        let n = 12_u32;
        let nu = n as usize;
        let mut mat = vec![C64::default(); nu * nu];
        for i in 0..n {
            let iu = i as usize;
            mat[iu * nu + iu] = C64::new(f64::from(i % 4) * 1.5 - 2.0, 0.0);
            for j in (i + 1)..n {
                let ju = j as usize;
                let re = (f64::from(i * 7 + j * 3) * 0.37).cos() * 0.4;
                let im = (f64::from(i * 5 + j * 11) * 0.29).sin() * 0.4;
                let val = if (i + j).is_multiple_of(5) {
                    C64::default()
                } else {
                    C64::new(re, im)
                };
                mat[iu * nu + ju] = val;
                mat[ju * nu + iu] = val.conj();
            }
        }
        assert_hermitian_decomposition(nu, &mat);

        // Extreme underflow/overflow scaling guard (1e-160 and 1e155).
        for &scale in &[1.0e-160_f64, 1.0e155_f64] {
            let base = [
                C64::new(2.0, 0.0),
                C64::new(1.0, -0.5),
                C64::new(-0.7, 0.3),
                C64::new(1.0, 0.5),
                C64::new(-1.0, 0.0),
                C64::new(0.4, -0.8),
                C64::new(-0.7, -0.3),
                C64::new(0.4, 0.8),
                C64::new(0.5, 0.0),
            ];
            let scaled: Vec<C64> = base.iter().map(|c| c.scale(scale)).collect();
            let eig = hermitian_eigen(3, &scaled).unwrap();
            let unscaled = hermitian_eigen(3, &base).unwrap();
            for (got, want) in eig.eigenvalues.iter().zip(&unscaled.eigenvalues) {
                assert!(
                    ((got / scale) - want).abs() < 1.0e-12,
                    "scale={scale}: got {got}, want {}",
                    want * scale
                );
            }
        }
    }
}
