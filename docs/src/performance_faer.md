# Comparison with faer

[faer](https://codeberg.org/sarah-quinones/faer) is a linear algebra library written in Rust. This
page compares the single-threaded speed of PureBLAS and faer on the dense routines that both
provide.

It is a comparison only. The PureBLAS performance gate is defined against OpenBLAS and AOCL
(Accelerate on Apple silicon) and is reported on the [Benchmarks](performance.md) and
[Coverage](coverage.md) pages; faer is not part of the gate, and no number on this page enters a
gate table.

PureBLAS owes part of its speed to faer. Its Float64 lower Cholesky factorization, the unblocked
panel reduction of its QR factorization and its divide-and-conquer bidiagonal SVD solver are ports
of the corresponding faer 0.24 kernels (`src/lapack/lapack.jl`, `src/lapack/qr.jl`,
`src/lapack/svd_dc.jl`). On those routines the comparison is in part between two implementations of
the same algorithm.

## What is compared

faer is called through a small C library, `bench/faer`, that wraps faer's low-level entry points on
column-major pointers. The benchmark harness, `bench/plots.jl`, times those wrappers through `ccall`
as one more arm, named `faer`, next to the PureBLAS arm:

- Both arms get the same operands, built by the same row of `bench/plots.jl`, restored from a
  pristine copy before every sample. The copy is outside the timed region.
- Both arms are timed by the same Chairmarks windows, in rounds; the order of the arms rotates from
  round to round. The reported ratio is the median over rounds.
- Both run on one thread. The wrappers pass `Par::Seq` to every faer call, and the library is built
  without faer's `rayon` feature, so it contains no thread pool.
- The machine is pinned to its base clock with boost off, as for every other measurement in this
  documentation ([Methodology](methodology.md)).
- faer's workspace (`MemStack`, sized by faer's `*_scratch` functions) and the buffers for its
  results are allocated on the first call at a given size and reused afterwards, so faer allocates
  nothing inside the timed region. The PureBLAS entry points used here allocate their result arrays
  (pivots, `tau`, values, vectors) on every call, inside the timed region. This difference favors
  faer slightly at small sizes.
- Before any timing, every wrapper is checked for correctness by a residual or against
  `LinearAlgebra` (`bench/faer_arm.jl`), and the run stops if a check fails. The Rust side has the
  same checks as unit tests (`cargo test --release` in `bench/faer`).

Sizes are the ones the gate benchmarks use: n = 8, 32, 50, 100, 128, 256, 512, 1000, 1024, 2048,
2100 and 4096 for square matrices, up to 2048 for the complex routines, the SVD and the symmetric
eigensolvers, and up to 1024 for the general eigensolver.

### Versions and build

| | |
|---|---|
| faer | 0.24.4, pinned exactly in `bench/faer/Cargo.toml`; all dependencies fixed by `Cargo.lock` |
| faer features | `std`, `linalg`, `nightly`; not `rayon` |
| build | `cargo build --release --locked`: `opt-level = 3`, fat LTO, one codegen unit |
| PureBLAS | the commit named with each measurement below |

faer chooses its SIMD level at run time. Its AVX-512 code paths are compiled only when its `nightly`
feature is enabled. The faer documentation says this feature needs a nightly Rust compiler; with
faer 0.24.4 it also builds with stable Rust (1.96.1 was used here), so the wrappers enable it and
no nightly toolchain is involved. Each measurement records the faer version, the rustc version and
the vector width that faer's run-time detection selected on that machine (`simd512`, `simd256`),
shown below as the "faer build".

## Routines and known differences

Each row names the PureBLAS call and the faer call that are timed against each other, and what the
two do differently. All matrices are square.

| row | PureBLAS | faer | differences |
|---|---|---|---|
| `gemm`, `zgemm` | `gemm!(C, A, B)` | `matmul(C, Accum::Replace, A, B, 1, Par::Seq)` | none: `C = A·B` |
| `trsm`, `ztrsm` | `trsm!(B, A; side='L', uplo='U')` | `solve_upper_triangular_in_place` | none: `B = U⁻¹·B`, non-unit diagonal |
| `potrf`, `zpotrf` | `potrf!(A; uplo='L')` | `llt::factor::cholesky_in_place` | none: lower factor in place |
| `getrf`, `zgetrf` | `getrf!(A)` | `lu::partial_pivoting::factor::lu_in_place` | Both pivot by rows. LAPACK returns the row interchanges (`ipiv`); faer returns the permutation and its inverse. |
| `geqrf`, `zgeqrf` | `geqrf!(A)` | `qr::no_pivoting::factor::qr_in_place` | LAPACK returns one scalar `tau` per reflector. faer also forms the triangular factor of each block of reflectors, which LAPACK builds only later, when Q is applied; so faer does somewhat more work here. faer stores the inverse of LAPACK's `tau`. Block size: faer's `recommended_block_size`. |
| `gesvd` | `gesvd!(A; want_vectors=true)` | `svd::svd` with full `U` and `V` | PureBLAS returns `Vᵀ`, faer returns `V`. Both sort the values in descending order. faer does not overwrite `A`; it copies it into its workspace. |
| `gesvdN`, `zgesvd` | `gesvd!(A; want_vectors=false)` | `svd::svd` without vectors | values only on both sides |
| `syev`, `zheev` | `_syev!('V', 'L', A)`, `_heev!('V', 'L', A)` | `evd::self_adjoint_evd` with vectors | Both read the lower triangle and sort the values in ascending order. faer does not overwrite `A`. |
| `syevN`, `zheevN` | `_syev!('N', 'L', A)`, `_heev!('N', 'L', A)` | `evd::self_adjoint_evd` without vectors | values only on both sides |
| `geev` | `geev!('N', 'N', A)` | `evd::evd_real` without vectors | Values only. PureBLAS balances the matrix first, as LAPACK's `geev` does; faer does not balance. On the random matrices used here balancing costs O(n²) and changes little. |

faer's default parameters are used throughout.

Routines left out, because faer has no call that does the same thing:

- `trmm`: BLAS overwrites `B` with `A·B`. faer's triangular product writes to a separate
  destination, so matching it would need a copy that PureBLAS does not pay.
- The upper Cholesky (`potrfU`): faer factors the lower triangle only.
- Right-side and transposed triangular solves, rectangular shapes, and every routine faer does not
  provide (`symm`, `syrk`, banded and packed forms, pivoted Cholesky, least-squares drivers).
- Complex `gesvd` with vectors: PureBLAS does not provide it.
- Float32: `bench/plots.jl` has no Float32 rows, so there is nothing to time faer against.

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

A run with `faer` in `arms=` measures only the rows listed above and writes
`bench/faer_data_<microarchitecture>_<host>.txt`. That file is separate from the gate caches, so a
comparison run cannot change a gate number.

## Results

<!-- BEGIN GENERATED by bench/gen_faer.jl (do not edit between the markers) -->
No measurements have been published yet. The tables and figures appear here once a faer
cache has been measured and `bench/publish_faer.sh` has been run.
<!-- END GENERATED -->
