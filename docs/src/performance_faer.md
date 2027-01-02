# Comparison with faer

[faer](https://codeberg.org/sarah-quinones/faer) is a linear algebra library written in Rust. This
page compares the single-threaded speed of PureBLAS and faer on the dense routines that both
provide.

It is a comparison only. The PureBLAS performance gate is defined against OpenBLAS and AOCL
(Accelerate on Apple silicon) and is reported on the [Benchmarks](performance.md) and
[Coverage](coverage.md) pages; faer is not part of the gate, and no number on this page enters a
gate table.

PureBLAS uses ideas and code from faer. Its Float64 Cholesky kernels and the unblocked panel of its QR
factorization are ports of the faer 0.24 kernels, and parts of its bidiagonalization and of its
nonsymmetric eigensolver follow faer's structure or constants. The license and the full list are in
[`THIRD_PARTY_NOTICES.md`](https://github.com/el-oso/PureBLAS.jl/blob/master/THIRD_PARTY_NOTICES.md).
On `potrf` and `geqrf` the comparison is in part between two implementations of the same algorithm.

In short: one machine, one thread, square matrices, `Float64` and `ComplexF64`. The cells where
PureBLAS is slower are listed first in the [results](#Results), and the points where the two
libraries do not do the same work are listed under
[Where the comparison is not like for like](#Where-the-comparison-is-not-like-for-like).

## What is compared

faer is called through a small C library, `bench/faer`, that wraps faer's low-level entry points on
column-major pointers. The benchmark harness, `bench/plots.jl`, times those wrappers through `ccall`
as one more arm, named `faer`, next to the PureBLAS arm:

- Both arms get the same operands, built by the same row of `bench/plots.jl`, restored from a
  pristine copy before every sample. The copy is outside the timed region.
- Both arms are timed by the same Chairmarks windows, in up to eight rounds. The reported ratio is
  faer's median time divided by PureBLAS's median time, each over all of its rounds.
- The faer times are measured once and kept. They are not measured again when PureBLAS changes, so
  most PureBLAS times come from a later run on the same machine, at the same locked clock, with the
  same Julia version. Each ratio uses the newest PureBLAS time of its cell, also where an older one
  is faster. The matrices are random and are drawn again in each run. As a check on comparing
  runs: 77 complex PureBLAS cells were timed in two runs, a few hours and some code changes apart.
  Their times differ by 0.5% in the median and by 6% at most.
- Both run on one thread. The wrappers pass `Par::Seq` to every faer call, and the library is built
  without faer's `rayon` feature, so it contains no thread pool.
- Both libraries run at a locked clock, the base clock of the machine with boost off, as for every
  other measurement in this documentation ([Methodology](methodology.md)).
- Before any timing, every wrapper is checked for correctness by a residual or against
  `LinearAlgebra` (`bench/faer_arm.jl`), and the run stops if a check fails. The Rust side has the
  same checks as unit tests (`cargo test --release` in `bench/faer`).

Sizes are the ones the gate benchmarks use: n = 8, 32, 50, 100, 128, 256, 512, 1000, 1024, 2048,
2100 and 4096 for square matrices, up to 2048 for the complex routines, the SVD and the symmetric
eigensolvers, and up to 1024 for the general eigensolver. The leading dimension equals n.

### Versions and build

| | |
|---|---|
| faer | 0.24.4, pinned exactly in `bench/faer/Cargo.toml`; all dependencies fixed by `Cargo.lock` |
| faer features | `std`, `linalg`, `nightly`; not `rayon` |
| build | `cargo build --release --locked`: `opt-level = 3`, fat LTO, one codegen unit |
| PureBLAS | the commit named with each measurement below |

faer chooses its SIMD level at run time. Its AVX-512 code paths are compiled only when its `nightly`
feature is enabled. The faer documentation says this feature needs a nightly Rust compiler; faer
0.24.4 also builds with it on stable Rust (1.96.1 was used here), so the wrappers enable it. Each
measurement records the faer version, the rustc version and the vector width that faer selected on
that machine (`simd512`, `simd256`), given as the build in the results.

## Routines

Each row names the PureBLAS call and the faer call that are timed against each other.

| row | PureBLAS | faer | result |
|---|---|---|---|
| `gemm`, `zgemm` | `gemm!(C, A, B)` | `matmul(C, Accum::Replace, A, B, 1, Par::Seq)` | `C = A·B` |
| `trsm`, `ztrsm` | `trsm!(B, A; side='L', uplo='U')` | `solve_upper_triangular_in_place` | `B = U⁻¹·B`, non-unit diagonal |
| `potrf`, `zpotrf` | `potrf!(A; uplo='L')` | `llt::factor::cholesky_in_place` | lower factor in place |
| `getrf`, `zgetrf` | `getrf!(A)` | `lu::partial_pivoting::factor::lu_in_place` | L and U in place, and the row order |
| `geqrf`, `zgeqrf` | `geqrf!(A)` | `qr::no_pivoting::factor::qr_in_place` | R and the reflectors in place |
| `gesvd` | `gesvd!(A; want_vectors=true)` | `svd::svd` with `U` and `V` | singular values and vectors |
| `gesvdN`, `zgesvd` | `gesvd!(A; want_vectors=false)` | `svd::svd` without vectors | singular values only |
| `syev`, `zheev` | `_syev!('V', 'L', A)`, `_heev!('V', 'L', A)` | `evd::self_adjoint_evd` with vectors | eigenvalues and eigenvectors |
| `syevN`, `zheevN` | `_syev!('N', 'L', A)`, `_heev!('N', 'L', A)` | `evd::self_adjoint_evd` without vectors | eigenvalues only |
| `geev` | `geev!('N', 'N', A)` | `evd::evd_real` without vectors | eigenvalues only |

faer's default parameters are used throughout, and its `recommended_block_size` for the QR.

## Where the comparison is not like for like

- **Interface.** faer is normally called from Rust. Here it runs behind a C function called from
  Julia, while PureBLAS is called directly from Julia. The wrapper adds the call and the computation
  of faer's workspace size to every faer call. This was not measured separately; it can matter only
  at the smallest sizes.
- **Workspace and results.** faer's workspace (`MemStack`, sized by its `*_scratch` functions) and
  the arrays for its results are allocated on the first call at a size and reused, so faer allocates
  nothing while it is timed. The PureBLAS calls above allocate their result arrays (pivots, `tau`,
  values, vectors) on every call, while they are timed. This favors faer, mostly at small sizes.
- **Input kept or overwritten.** The factorizations, the triangular solve and the product work in
  place in both libraries. For the SVD and the eigenvalue routines PureBLAS overwrites `A`, as LAPACK
  does, and faer keeps `A` and works on a copy, which it makes while it is timed.
- **Pivoting (`getrf`).** Both use partial pivoting by rows. PureBLAS returns LAPACK's list of row
  interchanges; faer returns the permutation and its inverse.
- **QR (`geqrf`).** faer also forms the triangular factor of each block of reflectors and returns it.
  PureBLAS returns one scalar per reflector, as LAPACK does, and that factor is built again when Q is
  applied. So faer does somewhat more work in this row, and a later product with Q does less.
- **Values or vectors.** `gesvd`, `syev` and `zheev` compute vectors in both libraries. `gesvdN`,
  `zgesvd`, `syevN`, `zheevN` and `geev` compute values only in both. The complex SVD with vectors and
  `geev` with vectors are not compared.
- **Balancing (`geev`).** PureBLAS balances the matrix first, as LAPACK does; faer does not. This is
  extra work for PureBLAS, of the order of n² operations against n³ for the whole routine.
- **Sizes that are powers of two.** In some routines faer loses more speed than PureBLAS there. Its
  `geev` takes 2.1 times as long at n = 1024 as at n = 1000, and its `getrf`, `trsm` and `gesvd` 1.3
  times as long, although the operation count grows by only 7%. For these routines the ratio at
  n = 1000 is a better guide to other sizes than the ratio at n = 1024.

Not compared:

- `trmm`: BLAS overwrites `B` with `A·B`. faer's triangular product writes to a separate
  destination, so matching it would need a copy that PureBLAS does not make.
- The upper Cholesky factor (`potrfU`): the faer routine factors the lower triangle only.
- Right-side and transposed triangular solves, rectangular matrices, `Float32`, more than one thread.
- Routines that faer does not provide in the same form, such as the banded and packed ones.

## How to reproduce

A recent stable Rust toolchain and the usual benchmark setup are needed; see
[Methodology](methodology.md) for the frequency lock and the core pinning.

```bash
# 1. build the wrappers and run their correctness tests
(cd bench/faer && cargo build --release --locked && cargo test --release --locked)

# 2. measure, one group at a time, pinned to one core with the frequency lock on
for g in L3 LP CL3 CLP; do
    taskset -c <core> julia --project=bench bench/plots.jl bench arms=pb,faer group=$g
done

# 3. rebuild the tables and figures on this page from the caches, and verify them
bench/publish_faer.sh
```

To time PureBLAS again and keep the faer times, use `arms=pb faer-rows` in step 2. PureBLAS times
from the gate cache of the same machine are used where they are newer. The argument
`pb=<cache>,<cache>` of `bench/publish_faer.sh` names other gate caches to read.

A run with `faer` in `arms=` measures only the rows listed above and writes
`bench/faer_data_<microarchitecture>_<host>.txt`. That file is separate from the gate caches, so a
comparison run cannot change a gate number.

## Results

<!-- BEGIN GENERATED by bench/gen_faer.jl (do not edit between the markers) -->
Each number is faer's time divided by PureBLAS's time for the same operation at the same size,
so a value above 1 means PureBLAS was faster and a value below 1 means faer was faster.
The full table, with the range over rounds and the commit and time of every cell, is
[`bench/faer_reference.tsv`](https://github.com/el-oso/PureBLAS.jl/blob/master/bench/faer_reference.tsv).

### Zen4 · AVX-512

AMD Ryzen 5 7640U w/ Radeon 760M Graphics, one thread on one pinned core, boost off, clock locked at 3501 MHz. The clock recorded with the cells is 3467 to 3468 MHz for both libraries. Julia 1.13.5.

faer was measured 2026-12-31 01:15 to 2026-12-31 02:12, from PureBLAS commit `166c17365`, build `faer-0.24.4/rustc-1.96.1/simd512`. The PureBLAS times are the newest measured on this machine:

| PureBLAS commit | measured | cells | routines |
|---|---|---|---|
| `166c17365` | 2026-12-31 01:36 to 2026-12-31 02:12 | 87 | `gesvdN`, `zgemm`, `ztrsm`, `zpotrf`, `zgeqrf` (n = 32, 50, 100, 128, 256, 512, 1000, 1024, 2048), `zgetrf`, `zgesvd` (n = 32, 100, 128, 256, 512, 1000, 1024, 2048), `zheev`, `zheevN` |
| `39c551b11` | 2026-12-31 07:39 to 2026-12-31 08:08 | 85 | `gemm` (n = 32, 50, 100, 128, 256, 512, 1000, 1024, 2048, 2100, 4096), `trsm`, `geqrf` (n = 8, 32, 50, 100, 128, 256, 512, 1000, 1024, 4096), `potrf`, `getrf` (n = 50, 100, 128, 256, 1000, 1024, 2048, 2100, 4096), `geev` (n = 32, 50, 100, 256, 512, 1000, 1024), `gesvd` (n = 32, 100, 128, 256, 512, 1024, 2048), `syev` (n = 32, 50, 128, 256, 512, 1024, 2048), `syevN` (n = 8, 32, 50, 100, 128, 256, 512, 1000, 1024), `zgeqrf` (n = 8) |
| `99bfe4798` | 2026-12-31 08:35 to 2026-12-31 09:24 | 12 | `gemm` (n = 8), `geqrf` (n = 2100), `geev` (n = 8, 128), `gesvd` (n = 50, 1000), `syev` (n = 8, 100, 1000), `syevN` (n = 2048), `zgesvd` (n = 8, 50) |
| `81bd2bdcf` | 2026-12-31 10:28 | 1 | `geqrf` (n = 2048) |
| `73192f653` | 2026-12-31 13:15 | 1 | `gesvd` (n = 8) |
| `c15176dcf` | 2026-12-31 16:02 | 3 | `getrf` (n = 8, 32, 512) |

#### Where PureBLAS is slower

Of 189 cells, PureBLAS is slower than faer in 6, faster in 181, and within 0.5% of it in 2.

PureBLAS is slower in these cells, the largest gap first. The last column divides the fastest round
of one library by the slowest round of the other, in both directions; where that range contains 1,
the difference is within the spread between rounds.

| routine | n | ratio | extra time of PureBLAS | range over rounds |
|---|---|---|---|---|
| `zpotrf` | 8 | 0.772 | 29.5% | 0.772 to 0.773 |
| `zgemm` | 50 | 0.952 | 5.0% | 0.948 to 0.958 |
| `zgemm` | 32 | 0.953 | 5.0% | 0.935 to 0.961 |
| `zheev` | 256 | 0.957 | 4.5% | 0.954 to 0.966 |
| `gemm` | 512 | 0.977 | 2.3% | 0.974 to 0.980 |
| `zgeqrf` | 1000 | 0.994 | 0.6% | 0.990 to 0.998 |

#### All cells

**Float64**

| routine | n=8 | n=32 | n=50 | n=100 | n=128 | n=256 | n=512 | n=1000 | n=1024 | n=2048 | n=2100 | n=4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemm` | 1.06 | 1.19 | 1.01 | 1.01 | 1.02 | 1.01 | 0.98 | 1.00 | 1.00 | 1.10 | 1.11 | 1.22 |
| `trsm` | 1.83 | 1.63 | 1.31 | 1.25 | 1.27 | 1.17 | 1.46 | 1.01 | 1.24 | 1.18 | 1.03 | 1.08 |
| `geqrf` | 1.53 | 2.30 | 2.03 | 1.99 | 1.87 | 1.46 | 1.16 | 1.08 | 1.06 | 1.08 | 1.07 | 1.01 |
| `potrf` | 2.68 | 1.07 | 1.22 | 1.34 | 1.27 | 1.22 | 1.20 | 1.10 | 1.11 | 1.11 | 1.10 | 1.19 |
| `getrf` | 1.27 | 1.20 | 1.13 | 1.06 | 1.07 | 1.07 | 1.36 | 1.01 | 1.18 | 1.11 | 1.03 | 1.09 |
| `geev` | 1.74 | 2.03 | 2.07 | 1.96 | 1.58 | 1.26 | 2.03 | 1.10 | 2.07 | – | – | – |
| `gesvd` | 1.44 | 1.36 | 1.45 | 1.86 | 1.66 | 1.77 | 1.65 | 1.30 | 1.50 | 1.70 | – | – |
| `gesvdN` | 1.76 | 1.83 | 1.92 | 1.95 | 2.39 | 2.38 | 2.30 | 1.49 | 1.95 | 2.39 | – | – |
| `syev` | 1.40 | 1.61 | 1.69 | 2.20 | 2.15 | 1.78 | 1.36 | 1.43 | 1.27 | 1.28 | – | – |
| `syevN` | 1.65 | 1.93 | 2.03 | 2.09 | 2.02 | 1.94 | 1.68 | 1.60 | 1.62 | 1.84 | – | – |

**ComplexF64**

| routine | n=8 | n=32 | n=50 | n=100 | n=128 | n=256 | n=512 | n=1000 | n=1024 | n=2048 |
|---|---|---|---|---|---|---|---|---|---|---|
| `zgemm` | 1.23 | 0.95 | 0.95 | 1.10 | 1.20 | 1.28 | 1.18 | 1.26 | 1.25 | 1.29 |
| `ztrsm` | 1.71 | 1.55 | 1.32 | 1.28 | 1.33 | 1.22 | 1.20 | 1.16 | 1.20 | 1.24 |
| `zpotrf` | 0.77 | 1.06 | 1.31 | 1.04 | 1.11 | 1.18 | 1.26 | 1.23 | 1.25 | 1.22 |
| `zgeqrf` | 2.25 | 1.76 | 1.85 | 1.52 | 1.40 | 1.26 | 1.05 | 0.99 | 1.01 | 1.04 |
| `zgetrf` | 1.19 | 1.20 | 1.45 | 1.18 | 1.13 | 1.24 | 1.20 | 1.15 | 1.15 | 1.22 |
| `zgesvd` | 1.77 | 1.57 | 1.71 | 1.61 | 1.93 | 1.89 | 1.78 | 1.45 | 1.64 | 2.11 |
| `zheev` | 1.08 | 1.08 | 1.02 | 1.11 | 1.11 | 0.96 | 1.05 | 1.05 | 1.06 | 1.25 |
| `zheevN` | 1.40 | 1.31 | 1.28 | 1.24 | 1.30 | 1.27 | 1.30 | 1.28 | 1.42 | 1.70 |

![Float64: faer time / PureBLAS time against n](assets/faer_real.svg)

![ComplexF64: faer time / PureBLAS time against n](assets/faer_complex.svg)

<!-- END GENERATED -->
