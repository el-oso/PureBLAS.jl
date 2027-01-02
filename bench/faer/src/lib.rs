//! C wrappers around faer on column-major pointers, for the `faer` arm of `bench/plots.jl`.
//!
//! Every wrapper runs on one thread (`Par::Seq`) with faer's default parameters. Workspace
//! (`MemStack`) and output buffers live in a per-element-type state that only ever grows, so the
//! second call at a given size allocates nothing. The state is not synchronized: call from one
//! thread only.
//!
//! Matrices are square, `n x n`, with leading dimension `n`. A wrapper returns 0 on success and 1
//! when faer reports an error (non-positive pivot, no convergence).

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::evd::ComputeEigenvectors;
use faer::linalg::svd::ComputeSvdVectors;
use faer::linalg::{cholesky, evd, lu, matmul, qr, svd, triangular_solve};
use faer::traits::ComplexField;
use faer::{c64, diag::DiagMut, Accum, MatMut, MatRef, Par};

struct State<T> {
    stack: Vec<MaybeUninit<u8>>,
    perm: Vec<usize>,
    perm_inv: Vec<usize>,
    /// Block Householder factors of the last QR, `block_size x n`.
    h: Vec<T>,
    /// Singular values or eigenvalues of the last call (real parts for `geev`).
    s: Vec<T>,
    /// Imaginary parts of the eigenvalues of the last real `geev`.
    s_im: Vec<T>,
    u: Vec<T>,
    v: Vec<T>,
}

impl<T> State<T> {
    const fn new() -> Self {
        Self {
            stack: Vec::new(),
            perm: Vec::new(),
            perm_inv: Vec::new(),
            h: Vec::new(),
            s: Vec::new(),
            s_im: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
        }
    }
}

struct Global<T>(UnsafeCell<State<T>>);
// Single-threaded by contract (see the module comment).
unsafe impl<T> Sync for Global<T> {}

fn grow<X: Clone>(v: &mut Vec<X>, len: usize, fill: X) {
    if v.len() < len {
        v.resize(len, fill);
    }
}

fn stack(buf: &mut Vec<MaybeUninit<u8>>, req: StackReq) -> &mut MemStack {
    grow(buf, req.unaligned_bytes_required(), MaybeUninit::uninit());
    MemStack::new(buf)
}

unsafe fn mat<'a, T>(p: *const T, n: usize) -> MatRef<'a, T> {
    MatRef::from_raw_parts(p, n, n, 1, n as isize)
}

unsafe fn mat_mut<'a, T>(p: *mut T, n: usize) -> MatMut<'a, T> {
    MatMut::from_raw_parts_mut(p, n, n, 1, n as isize)
}

/// `C = A * B`.
unsafe fn gemm<T: ComplexField>(c: *mut T, a: *const T, b: *const T, n: usize) {
    matmul::matmul(mat_mut(c, n), Accum::Replace, mat(a, n), mat(b, n), T::one_impl(), Par::Seq);
}

/// `B = inv(triu(A)) * B`: BLAS `trsm` with side L, uplo U, no transpose, non-unit diagonal.
unsafe fn trsm<T: ComplexField>(a: *const T, b: *mut T, n: usize) {
    triangular_solve::solve_upper_triangular_in_place(mat(a, n), mat_mut(b, n), Par::Seq);
}

/// Cholesky `A = L * L^H` in the lower triangle of `A`.
unsafe fn potrf<T: ComplexField>(st: &mut State<T>, a: *mut T, n: usize) -> i64 {
    use cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    let req = cholesky_in_place_scratch::<T>(n, Par::Seq, Default::default());
    let r = cholesky_in_place(
        mat_mut(a, n),
        Default::default(),
        Par::Seq,
        stack(&mut st.stack, req),
        Default::default(),
    );
    r.is_err() as i64
}

/// LU with partial (row) pivoting, in place. The permutation stays in the state.
unsafe fn getrf<T: ComplexField>(st: &mut State<T>, a: *mut T, n: usize) -> i64 {
    use lu::partial_pivoting::factor::{lu_in_place, lu_in_place_scratch};
    grow(&mut st.perm, n, 0);
    grow(&mut st.perm_inv, n, 0);
    let req = lu_in_place_scratch::<usize, T>(n, n, Par::Seq, Default::default());
    lu_in_place(
        mat_mut(a, n),
        &mut st.perm[..n],
        &mut st.perm_inv[..n],
        Par::Seq,
        stack(&mut st.stack, req),
        Default::default(),
    );
    0
}

/// Householder QR, in place: R in the upper triangle, the essential parts of the reflectors
/// below it. The block Householder factors stay in the state.
unsafe fn geqrf<T: ComplexField>(st: &mut State<T>, a: *mut T, n: usize) -> i64 {
    use qr::no_pivoting::factor::{qr_in_place, qr_in_place_scratch, recommended_block_size};
    let bs = recommended_block_size::<T>(n, n);
    grow(&mut st.h, bs * n, T::zero_impl());
    let req = qr_in_place_scratch::<T>(n, n, bs, Par::Seq, Default::default());
    let h = MatMut::from_raw_parts_mut(st.h.as_mut_ptr(), bs, n, 1, bs as isize);
    qr_in_place(mat_mut(a, n), h, Par::Seq, stack(&mut st.stack, req), Default::default());
    0
}

/// SVD of `A` (not overwritten). Values go to the state; with `vectors != 0` so do the full
/// `U` and `V` (`A = U * S * V^H`).
unsafe fn gesvd<T: ComplexField>(st: &mut State<T>, a: *const T, n: usize, vectors: i32) -> i64 {
    let want = vectors != 0;
    let cv = if want { ComputeSvdVectors::Full } else { ComputeSvdVectors::No };
    grow(&mut st.s, n, T::zero_impl());
    if want {
        grow(&mut st.u, n * n, T::zero_impl());
        grow(&mut st.v, n * n, T::zero_impl());
    }
    let req = svd::svd_scratch::<T>(n, n, cv, cv, Par::Seq, Default::default());
    let s = DiagMut::from_raw_parts_mut(st.s.as_mut_ptr(), n, 1);
    let (u, v) = if want {
        (Some(mat_mut(st.u.as_mut_ptr(), n)), Some(mat_mut(st.v.as_mut_ptr(), n)))
    } else {
        (None, None)
    };
    let r = svd::svd(mat(a, n), s, u, v, Par::Seq, stack(&mut st.stack, req), Default::default());
    r.is_err() as i64
}

/// Eigenvalues (and with `vectors != 0` eigenvectors) of the self-adjoint matrix whose lower
/// triangle is in `A` (not overwritten). Results go to the state.
unsafe fn syev<T: ComplexField>(st: &mut State<T>, a: *const T, n: usize, vectors: i32) -> i64 {
    let want = vectors != 0;
    let cv = if want { ComputeEigenvectors::Yes } else { ComputeEigenvectors::No };
    grow(&mut st.s, n, T::zero_impl());
    if want {
        grow(&mut st.u, n * n, T::zero_impl());
    }
    let req = evd::self_adjoint_evd_scratch::<T>(n, cv, Par::Seq, Default::default());
    let s = DiagMut::from_raw_parts_mut(st.s.as_mut_ptr(), n, 1);
    let u = if want { Some(mat_mut(st.u.as_mut_ptr(), n)) } else { None };
    let r = evd::self_adjoint_evd(mat(a, n), s, u, Par::Seq, stack(&mut st.stack, req), Default::default());
    r.is_err() as i64
}

/// Eigenvalues of a general real matrix (not overwritten), no eigenvectors. Real and imaginary
/// parts go to the state.
unsafe fn geev_values(st: &mut State<f64>, a: *const f64, n: usize) -> i64 {
    grow(&mut st.s, n, 0.0);
    grow(&mut st.s_im, n, 0.0);
    let no = ComputeEigenvectors::No;
    let req = evd::evd_scratch::<f64>(n, no, no, Par::Seq, Default::default());
    let re = DiagMut::from_raw_parts_mut(st.s.as_mut_ptr(), n, 1);
    let im = DiagMut::from_raw_parts_mut(st.s_im.as_mut_ptr(), n, 1);
    let r = evd::evd_real(mat(a, n), re, im, None, None, Par::Seq, stack(&mut st.stack, req), Default::default());
    r.is_err() as i64
}

/// Copies one result buffer of the last call out of the state: 0 = values, 1 = imaginary parts
/// (`geev`), 2 = U, 3 = V. For the correctness check only. Returns 1 when `len` exceeds what the
/// buffer holds.
unsafe fn copy_out<T: Copy>(st: &State<T>, which: i32, dst: *mut T, len: usize) -> i64 {
    let src = match which {
        0 => &st.s,
        1 => &st.s_im,
        2 => &st.u,
        3 => &st.v,
        _ => return 1,
    };
    if len > src.len() {
        return 1;
    }
    core::ptr::copy_nonoverlapping(src.as_ptr(), dst, len);
    0
}

macro_rules! exports {
    ($T:ty, $ST:ident, $gemm:ident, $trsm:ident, $potrf:ident, $getrf:ident, $geqrf:ident,
     $gesvd:ident, $syev:ident, $out:ident, $perm:ident) => {
        static $ST: Global<$T> = Global(UnsafeCell::new(State::new()));

        #[no_mangle]
        pub unsafe extern "C" fn $gemm(c: *mut $T, a: *const $T, b: *const $T, n: usize) {
            gemm(c, a, b, n)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $trsm(a: *const $T, b: *mut $T, n: usize) {
            trsm(a, b, n)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $potrf(a: *mut $T, n: usize) -> i64 {
            potrf(&mut *$ST.0.get(), a, n)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $getrf(a: *mut $T, n: usize) -> i64 {
            getrf(&mut *$ST.0.get(), a, n)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $geqrf(a: *mut $T, n: usize) -> i64 {
            geqrf(&mut *$ST.0.get(), a, n)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $gesvd(a: *const $T, n: usize, vectors: i32) -> i64 {
            gesvd(&mut *$ST.0.get(), a, n, vectors)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $syev(a: *const $T, n: usize, vectors: i32) -> i64 {
            syev(&mut *$ST.0.get(), a, n, vectors)
        }
        #[no_mangle]
        pub unsafe extern "C" fn $out(which: i32, dst: *mut $T, len: usize) -> i64 {
            copy_out(&*$ST.0.get(), which, dst, len)
        }
        /// Row permutation of the last `getrf`, 0-based: row `i` of `L * U` is row `dst[i]`
        /// of the input.
        #[no_mangle]
        pub unsafe extern "C" fn $perm(dst: *mut i64, n: usize) -> i64 {
            let st = &*$ST.0.get();
            if n > st.perm.len() {
                return 1;
            }
            for i in 0..n {
                *dst.add(i) = st.perm[i] as i64;
            }
            0
        }
    };
}

exports!(f64, ST_D, pbfaer_dgemm, pbfaer_dtrsm, pbfaer_dpotrf, pbfaer_dgetrf, pbfaer_dgeqrf,
         pbfaer_dgesvd, pbfaer_dsyev, pbfaer_dout, pbfaer_dperm);
exports!(c64, ST_Z, pbfaer_zgemm, pbfaer_ztrsm, pbfaer_zpotrf, pbfaer_zgetrf, pbfaer_zgeqrf,
         pbfaer_zgesvd, pbfaer_zheev, pbfaer_zout, pbfaer_zperm);

#[no_mangle]
pub unsafe extern "C" fn pbfaer_dgeev(a: *const f64, n: usize) -> i64 {
    geev_values(&mut *ST_D.0.get(), a, n)
}

/// Widest vector width, in bits, that faer's runtime dispatch (pulp) selects on this machine in
/// this build: 512, 256, or 0 for the scalar fallback.
#[no_mangle]
pub extern "C" fn pbfaer_simd_bits() -> i32 {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if pulp::x86::V4::try_new().is_some() {
        return 512;
    }
    #[cfg(target_arch = "x86_64")]
    if pulp::x86::V3::try_new().is_some() {
        return 256;
    }
    #[cfg(target_arch = "aarch64")]
    return 128;
    #[allow(unreachable_code)]
    0
}


/// `faer-<version>/rustc-<version>` of this build, NUL-terminated (see build.rs).
#[no_mangle]
pub extern "C" fn pbfaer_build_info() -> *const core::ffi::c_char {
    concat!(env!("PBFAER_BUILD_INFO"), "\0").as_ptr().cast()
}

#[cfg(test)]
mod tests;
