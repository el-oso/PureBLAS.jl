//! Residual checks of every exported wrapper, called through the C signatures the harness uses.
//! Run: `cargo test --release`.

use super::*;

type C = c64;

/// Deterministic values in [-1, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 52) as f64) - 1.0
    }
}

trait Elt: Copy {
    fn rnd(g: &mut Lcg) -> Self;
    fn c(self) -> C;
    fn from_c(z: C) -> Self;
}
impl Elt for f64 {
    fn rnd(g: &mut Lcg) -> Self {
        g.next()
    }
    fn c(self) -> C {
        C::new(self, 0.0)
    }
    fn from_c(z: C) -> Self {
        z.re
    }
}
impl Elt for C {
    fn rnd(g: &mut Lcg) -> Self {
        C::new(g.next(), g.next())
    }
    fn c(self) -> C {
        self
    }
    fn from_c(z: C) -> Self {
        z
    }
}

/// Column-major n x n matrix of complex values, for the check arithmetic.
#[derive(Clone)]
struct M {
    n: usize,
    a: Vec<C>,
}
impl M {
    fn zeros(n: usize) -> Self {
        Self { n, a: vec![C::new(0.0, 0.0); n * n] }
    }
    fn of<T: Elt>(n: usize, v: &[T]) -> Self {
        Self { n, a: v[..n * n].iter().map(|x| x.c()).collect() }
    }
    fn at(&self, i: usize, j: usize) -> C {
        self.a[i + j * self.n]
    }
    fn set(&mut self, i: usize, j: usize, x: C) {
        self.a[i + j * self.n] = x;
    }
    fn mul(&self, o: &M) -> M {
        let n = self.n;
        let mut r = M::zeros(n);
        for j in 0..n {
            for k in 0..n {
                let b = o.at(k, j);
                for i in 0..n {
                    r.a[i + j * n] += self.at(i, k) * b;
                }
            }
        }
        r
    }
    fn adj(&self) -> M {
        let n = self.n;
        let mut r = M::zeros(n);
        for j in 0..n {
            for i in 0..n {
                r.set(j, i, self.at(i, j).conj());
            }
        }
        r
    }
    /// Keeps entries with `keep(i, j)`, zeroes the rest.
    fn part(&self, keep: impl Fn(usize, usize) -> bool) -> M {
        let mut r = self.clone();
        for j in 0..self.n {
            for i in 0..self.n {
                if !keep(i, j) {
                    r.set(i, j, C::new(0.0, 0.0));
                }
            }
        }
        r
    }
    fn norm(&self) -> f64 {
        self.a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }
    /// Frobenius distance to `o`, relative to `o`.
    fn rel(&self, o: &M) -> f64 {
        let d: f64 = self.a.iter().zip(&o.a).map(|(x, y)| (x - y).norm_sqr()).sum::<f64>().sqrt();
        d / o.norm()
    }
}

fn rand<T: Elt>(n: usize, seed: u64) -> Vec<T> {
    let mut g = Lcg(seed);
    (0..n * n).map(|_| T::rnd(&mut g)).collect()
}

fn from<T: Elt>(m: &M) -> Vec<T> {
    m.a.iter().map(|z| T::from_c(*z)).collect()
}

fn eye(n: usize) -> M {
    let mut r = M::zeros(n);
    for i in 0..n {
        r.set(i, i, C::new(1.0, 0.0));
    }
    r
}

// Sizes straddle faer's unblocked/blocked and QR-iteration/divide-and-conquer switch points.
const SIZES: [usize; 5] = [1, 7, 33, 150, 300];
const TOL: f64 = 1e-11;

macro_rules! suite {
    ($name:ident, $T:ty, $gemm:ident, $trsm:ident, $potrf:ident, $getrf:ident, $geqrf:ident,
     $gesvd:ident, $syev:ident, $out:ident, $perm:ident) => {
        mod $name {
            use super::*;
            type T = $T;

            #[test]
            fn gemm() {
                for n in SIZES {
                    let (a, b) = (rand::<T>(n, 1), rand::<T>(n, 2));
                    let mut c = rand::<T>(n, 3);
                    unsafe { $gemm(c.as_mut_ptr(), a.as_ptr(), b.as_ptr(), n) };
                    let want = M::of(n, &a).mul(&M::of(n, &b));
                    assert!(M::of(n, &c).rel(&want) < TOL, "n={n}");
                }
            }

            #[test]
            fn trsm() {
                for n in SIZES {
                    // Same shape as the harness operand: small off-diagonal, diagonal >= 1.
                    let mut am = M::of(n, &rand::<T>(n, 4));
                    for j in 0..n {
                        for i in 0..n {
                            let x = am.at(i, j) / (2.0 * n as f64);
                            am.set(i, j, if i == j { C::new(1.0 + x.norm(), 0.0) } else { x });
                        }
                    }
                    let a: Vec<T> = from(&am);
                    let b0 = rand::<T>(n, 5);
                    let mut b = b0.clone();
                    unsafe { $trsm(a.as_ptr(), b.as_mut_ptr(), n) };
                    let back = am.part(|i, j| i <= j).mul(&M::of(n, &b));
                    assert!(back.rel(&M::of(n, &b0)) < TOL, "n={n}");
                }
            }

            fn hpd(n: usize) -> M {
                let g = M::of(n, &rand::<T>(n, 6));
                let mut a = g.mul(&g.adj());
                for i in 0..n {
                    let d = a.at(i, i) + n as f64;
                    a.set(i, i, d);
                }
                a
            }

            #[test]
            fn potrf() {
                for n in SIZES {
                    let am = hpd(n);
                    let mut a: Vec<T> = from(&am);
                    assert_eq!(unsafe { $potrf(a.as_mut_ptr(), n) }, 0);
                    let l = M::of(n, &a).part(|i, j| i >= j);
                    assert!(l.mul(&l.adj()).rel(&am) < TOL, "n={n}");
                }
            }

            #[test]
            fn potrf_reports_indefinite() {
                let n = 7;
                let mut am = hpd(n);
                am.set(3, 3, C::new(-1.0, 0.0));
                let mut a: Vec<T> = from(&am);
                assert_eq!(unsafe { $potrf(a.as_mut_ptr(), n) }, 1);
            }

            #[test]
            fn getrf() {
                for n in SIZES {
                    let a0 = rand::<T>(n, 7);
                    let mut a = a0.clone();
                    assert_eq!(unsafe { $getrf(a.as_mut_ptr(), n) }, 0);
                    let mut p = vec![0i64; n];
                    assert_eq!(unsafe { $perm(p.as_mut_ptr(), n) }, 0);
                    let f = M::of(n, &a);
                    let l = f.part(|i, j| i > j);
                    let mut lu = M::zeros(n);
                    let prod = l.mul(&f.part(|i, j| i <= j));
                    let u = f.part(|i, j| i <= j);
                    for j in 0..n {
                        for i in 0..n {
                            lu.set(i, j, prod.at(i, j) + u.at(i, j)); // (L + I) * U
                        }
                    }
                    let am = M::of(n, &a0);
                    let mut pa = M::zeros(n);
                    for j in 0..n {
                        for i in 0..n {
                            pa.set(i, j, am.at(p[i] as usize, j));
                        }
                    }
                    assert!(lu.rel(&pa) < TOL, "residual n={n}");
                    // Partial pivoting. faer picks the pivot by |re| + |im| (as LAPACK's izamax does),
                    // so a complex multiplier can reach sqrt(2) in modulus.
                    assert!(l.a.iter().all(|z| z.norm() <= 2f64.sqrt() + 1e-14), "multiplier n={n}");
                }
            }

            #[test]
            fn geqrf() {
                for n in SIZES {
                    let a0 = rand::<T>(n, 8);
                    let mut a = a0.clone();
                    assert_eq!(unsafe { $geqrf(a.as_mut_ptr(), n) }, 0);
                    // A = Q R with unitary Q, so R^H R = A^H A.
                    let r = M::of(n, &a).part(|i, j| i <= j);
                    let am = M::of(n, &a0);
                    assert!(r.adj().mul(&r).rel(&am.adj().mul(&am)) < TOL, "n={n}");
                }
            }

            fn out(which: i32, len: usize) -> Vec<T> {
                let mut v = rand::<T>(1, 0);
                v.resize(len, v[0]);
                assert_eq!(unsafe { $out(which, v.as_mut_ptr(), len) }, 0);
                v
            }

            #[test]
            fn gesvd() {
                for n in SIZES {
                    let a = rand::<T>(n, 9);
                    let keep = a.clone();
                    assert_eq!(unsafe { $gesvd(a.as_ptr(), n, 1) }, 0);
                    let (s, u, v) = (out(0, n), M::of(n, &out(2, n * n)), M::of(n, &out(3, n * n)));
                    let mut us = u.clone();
                    for j in 0..n {
                        for i in 0..n {
                            us.set(i, j, u.at(i, j) * s[j].c());
                        }
                    }
                    let am = M::of(n, &a);
                    assert!(us.mul(&v.adj()).rel(&am) < TOL, "n={n}");
                    assert!(u.adj().mul(&u).rel(&eye(n)) < TOL, "n={n}");
                    assert!(v.adj().mul(&v).rel(&eye(n)) < TOL, "n={n}");
                    assert!(s.windows(2).all(|w| w[0].c().re >= w[1].c().re), "n={n}");
                    assert!(s.iter().all(|x| x.c().im == 0.0 && x.c().re >= 0.0), "n={n}");
                    // Values only: same values, input untouched.
                    assert_eq!(unsafe { $gesvd(a.as_ptr(), n, 0) }, 0);
                    let s0 = out(0, n);
                    for i in 0..n {
                        assert!((s0[i].c() - s[i].c()).norm() <= TOL * s[0].c().re, "n={n}");
                    }
                    assert!(M::of(n, &a).rel(&M::of(n, &keep)) == 0.0);
                }
            }

            #[test]
            fn syev() {
                for n in SIZES {
                    let g = M::of(n, &rand::<T>(n, 10));
                    let mut am = M::zeros(n);
                    for j in 0..n {
                        for i in 0..n {
                            am.set(i, j, g.at(i, j) + g.at(j, i).conj());
                        }
                    }
                    // Only the lower triangle may be read: poison the strict upper one.
                    let mut low = am.clone();
                    for j in 0..n {
                        for i in 0..j {
                            low.set(i, j, C::new(f64::NAN, f64::NAN));
                        }
                    }
                    let a: Vec<T> = from(&low);
                    assert_eq!(unsafe { $syev(a.as_ptr(), n, 1) }, 0);
                    let (s, u) = (out(0, n), M::of(n, &out(2, n * n)));
                    let mut ul = u.clone();
                    for j in 0..n {
                        for i in 0..n {
                            ul.set(i, j, u.at(i, j) * s[j].c());
                        }
                    }
                    assert!(am.mul(&u).rel(&ul) < TOL, "n={n}");
                    assert!(u.adj().mul(&u).rel(&eye(n)) < TOL, "n={n}");
                    assert!(s.windows(2).all(|w| w[0].c().re <= w[1].c().re), "n={n}");
                    assert_eq!(unsafe { $syev(a.as_ptr(), n, 0) }, 0);
                    let s0 = out(0, n);
                    let scale = s[0].c().norm().max(s[n - 1].c().norm());
                    for i in 0..n {
                        assert!((s0[i].c() - s[i].c()).norm() <= TOL * scale, "n={n}");
                    }
                }
            }
        }
    };
}

suite!(d, f64, pbfaer_dgemm, pbfaer_dtrsm, pbfaer_dpotrf, pbfaer_dgetrf, pbfaer_dgeqrf,
       pbfaer_dgesvd, pbfaer_dsyev, pbfaer_dout, pbfaer_dperm);
suite!(z, C, pbfaer_zgemm, pbfaer_ztrsm, pbfaer_zpotrf, pbfaer_zgetrf, pbfaer_zgeqrf,
       pbfaer_zgesvd, pbfaer_zheev, pbfaer_zout, pbfaer_zperm);

/// Every computed eigenvalue `w` makes `A - w I` singular: its smallest singular value is ~0.
#[test]
fn dgeev_values() {
    for n in [1usize, 7, 33, 150] {
        let a = rand::<f64>(n, 11);
        assert_eq!(unsafe { pbfaer_dgeev(a.as_ptr(), n) }, 0);
        let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
        unsafe {
            assert_eq!(pbfaer_dout(0, re.as_mut_ptr(), n), 0);
            assert_eq!(pbfaer_dout(1, im.as_mut_ptr(), n), 0);
        }
        let am = M::of(n, &a);
        let tr: f64 = (0..n).map(|i| am.at(i, i).re).sum();
        assert!((re.iter().sum::<f64>() - tr).abs() < 1e-10 * n as f64, "n={n}");
        assert!(im.iter().sum::<f64>().abs() < 1e-10 * n as f64, "n={n}");
        let mut smax = vec![C::new(0.0, 0.0); n];
        assert_eq!(unsafe { pbfaer_zgesvd(from::<C>(&am).as_ptr(), n, 0) }, 0);
        unsafe { pbfaer_zout(0, smax.as_mut_ptr(), n) };
        for k in 0..n {
            let mut sh = am.clone();
            for i in 0..n {
                let d = sh.at(i, i) - C::new(re[k], im[k]);
                sh.set(i, i, d);
            }
            let z: Vec<C> = from(&sh);
            assert_eq!(unsafe { pbfaer_zgesvd(z.as_ptr(), n, 0) }, 0);
            let mut s = vec![C::new(0.0, 0.0); n];
            unsafe { pbfaer_zout(0, s.as_mut_ptr(), n) };
            assert!(s[n - 1].re < 1e-9 * smax[0].re, "n={n} k={k} smin={}", s[n - 1].re);
        }
    }
}

#[test]
fn simd_is_reported() {
    let b = pbfaer_simd_bits();
    assert!(b == 0 || b == 128 || b == 256 || b == 512);
    println!("pbfaer_simd_bits = {b}");
}

#[test]
fn build_info_names_the_pinned_faer() {
    let s = unsafe { core::ffi::CStr::from_ptr(pbfaer_build_info()) }.to_str().unwrap();
    println!("pbfaer_build_info = {s}");
    assert!(s.starts_with("faer-0.24.4/rustc-"), "{s}");
}
