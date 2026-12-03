# Changelog

All notable changes to PureBLAS.jl are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project aims to follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Versioning

Pre-1.0, following Julia's convention that the **leading non-zero component** marks breaking changes:
for `0.x.y`, bumping `x` is breaking and bumping `y` is not.

**Performance work is a patch bump.** Optimizing a kernel does not change the API, so it is not
breaking, even though reordered summation can change results in the last bits, which is ordinary for
any BLAS. `0.2.0` is reserved for a genuine break, not spent on tuning.

**`1.0.0` means the gate is met**: every routine ≥ `max(OpenBLAS, AOCL)` at every measured size on
every microarchitecture in the fleet.

## [0.1.0] — Unreleased

First release: a pure-Julia BLAS/LAPACK, a drop-in replacement for the OpenBLAS that Julia ships by
default. Part of the **Pure Julia Ecosystem** (sibling of PureFFT.jl).

### Added

- **BLAS Levels 1–3, real and complex** (`s`/`d`/`c`/`z`). Real unit-stride dense kernels use
  `SIMD.jl` fast paths; complex, strided, and any other `T<:Number` (including `ForwardDiff.Dual`) run
  one generic kernel. `nrm2` uses LAPACK scaled accumulation (`lassq`), so intermediate squares do not
  overflow or underflow.
- **LAPACK.** Every LAPACK symbol that Julia's standard library calls goes to PureBLAS: Cholesky, LU,
  QR and SVD, the eigensolvers, Schur reordering, generalized SVD, expert drivers such as `gesvx`, and
  the banded and packed routines. A test walks every wrapped symbol and fails if one still reaches
  OpenBLAS.
- **Two ways to use it, sharing one set of kernels:**
  - *Native API* — `PureBLAS.axpy!`, `PureBLAS.gemm!`, `PureBLAS.getrf!`, … Direct Julia calls with no
    `ccall` boundary, so forward-mode automatic differentiation (`ForwardDiff.Dual`) runs through them.
  - *Whole-ecosystem reroute* — `PureBLAS.activate()` sends all of LinearAlgebra's BLAS/LAPACK to
    PureBLAS in the running process, through libblastrampoline. After it, `A*B`, `mul!`, `cholesky`,
    `qr`, `svd` and `LinearAlgebra.BLAS.*` use PureBLAS with no code change; `deactivate()` restores
    OpenBLAS.
- **`libpureblas.so` for non-Julia hosts.** `juliac --trim` builds the same ILP64 BLAS symbols into a
  shared library that C, C++ or Rust can link. CI builds it on every push and calls it from C.
- **Multithreading.** `PureBLAS.set_num_threads(n)` enables a worker pool for BLAS-2, BLAS-3,
  LAPACK, and the `dot`, `asum`, `nrm2` and `iamax` reductions ([Threading](docs/src/threading.md)). Threading is off
  until it is called. Results are bit-identical for every thread count on one machine.
- **Hardware-adaptive tuning.** Block sizes, base-case cutoffs, panel widths and unroll factors are
  derived when the package loads, from the detected CPU (cache sizes, vector width, vendor and
  microarchitecture), so PureBLAS sizes itself to machines it was never benchmarked on. `Preferences`
  can pin any of them. `PureBLAS.tune!()` measures the few that no formula predicts, and
  `PureBLAS.tuning_status()` reports what is set.
- **Allocation-free `!` entry points.** Scratch comes from a per-thread arena, so a mutating call does
  not allocate after its first use at a given size.
- **Quality gates.** Aqua.jl, StrictMode checks (type stability, no allocation, trim safety, no
  register spills), TypeContracts interface contracts, the `juliac --trim` build, and an OpenBLAS
  oracle suite over `s`/`d`/`c`/`z` with many sizes, strides and edge cases.

### Performance

The bar is `max(OpenBLAS, AOCL-BLIS)`: beating one and losing to the other counts as a loss. On
frequency-locked Zen3, Zen4 and Zen5 machines, single-threaded, 88% of benchmarked cells clear it.
The cells that do not are listed in the [Performance Notes](docs/src/notes.md).

### Known limitations

- Singular vectors work for `Float64` and complex only. The generic path raises an error when asked
  for vectors.
- `LinearAlgebra.BLAS.set_num_threads` does not control PureBLAS after `activate()`; use
  `PureBLAS.set_num_threads` (#143).
- Do not load `libpureblas.so` into a running Julia process. It embeds its own libjulia, which
  initializes twice and aborts. Inside Julia, use `PureBLAS.activate()`.
- `juliac --trim` is experimental, so the shared library is not yet for production use.
