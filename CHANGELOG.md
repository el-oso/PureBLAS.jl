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
- **LAPACK.** Nearly every LAPACK symbol that Julia's standard library calls goes to PureBLAS:
  Cholesky, LU, QR and SVD, the eigensolvers, Schur reordering, generalized SVD, expert drivers such as
  `gesvx`, and the banded and packed routines. A test reads the symbols from the installed standard
  library and fails if one is neither routed nor on the exception list in the README.
- **Two ways to use it, sharing one set of kernels:**
  - *Native API* — `PureBLAS.axpy!`, `PureBLAS.gemm!`, `PureBLAS.getrf!`, … Direct Julia calls with no
    `ccall` boundary, so forward-mode automatic differentiation (`ForwardDiff.Dual`) runs through them.
  - *Whole-ecosystem reroute* — `PureBLAS.activate()` sends all of LinearAlgebra's BLAS/LAPACK to
    PureBLAS in the running process, through libblastrampoline. After it, `A*B`, `mul!`, `cholesky`,
    `qr`, `svd` and `LinearAlgebra.BLAS.*` use PureBLAS with no code change; `deactivate()` reloads
    the libraries that were loaded before `activate()`. If `activate()` cannot set a forward it
    undoes the ones it set and throws.
- **`libpureblas.so` for non-Julia hosts.** `juliac --trim` builds the same ILP64 BLAS symbols into a
  shared library that C, C++ or Rust can link. CI builds it on every push and calls it from C.
- **Multithreading.** `PureBLAS.set_num_threads(n)` enables a worker pool for BLAS-2, BLAS-3,
  LAPACK, and the `dot`, `asum`, `nrm2` and `iamax` reductions ([Threading](docs/src/threading.md)). Threading is off
  until it is called. After `activate()`, `LinearAlgebra.BLAS.set_num_threads(n)` sets PureBLAS's
  thread count too. Results are bit-identical for every thread count on one machine.
- **Calls from many tasks.** Any number of tasks can call PureBLAS at the same time, also with an element
  type whose arithmetic switches tasks; no call uses workspace that another unfinished call holds.
- **Apple matrix unit (SME).** On Apple processors that have it, `Float64` level-2 and level-3 kernels
  and the factorizations built on them run on the matrix unit where that was measured to be faster.
- **Hardware-adaptive tuning.** Block sizes, base-case cutoffs, panel widths and unroll factors are
  derived when the package is precompiled, from the detected CPU (cache sizes, vector width, vendor and
  microarchitecture), so PureBLAS sizes itself to machines it was never benchmarked on. `Preferences`
  can pin any of them. `PureBLAS.tune!(level; routines)` measures the few that no formula predicts, at
  three levels (`:quick`, `:common`, `:full`) and optionally for chosen routines only, and
  `PureBLAS.tuning_status()` reports what is set.
- **Tuning at install.** Installing the package runs `tune!(:quick)` once: one to two minutes for the
  `pbtrf!` kernel switches (per element type) and the `geqp3!` entry area, whose built-in values are
  only good on the machines they were measured on. The results are kept per machine in the package's
  scratch space and are ignored when the hardware or the Julia version changes.
  `PUREBLAS_BUILD_TUNE=quick|common|full|skip` chooses the level. With `CI=true` nothing is measured, a
  busy machine keeps the built-in values, and the install succeeds in every case.
- **Performance reports.** `diagnostics/report.jl` compares PureBLAS with the BLAS that Julia ships on
  your machine, without a locked clock, and writes one file you can read and attach to an issue
  ([Guide](docs/src/guide.md)).
- **Allocation-free `!` entry points.** A `!` function that writes into the arrays you pass allocates
  nothing from the second call on, at a size not larger than one already seen, for the four BLAS types
  and for `ForwardDiff.Dual`; so do the C entries behind `activate()`. The first call in a new task, on
  a new thread or after a change of the thread count allocates workspace again. A form that returns new
  arrays, such as `getrf!(A)`, allocates those arrays only. Element types that are not fixed-size
  values, such as `BigFloat`, allocate on every call. See [Scratch arena](docs/src/arena.md).
- **Quality gates.** Aqua.jl, StrictMode checks (type stability, no allocation, trim safety, no
  register spills), TypeContracts interface contracts, the `juliac --trim` build, and an OpenBLAS
  oracle suite over `s`/`d`/`c`/`z` with many sizes, strides and edge cases.

### Behavior

Arguments and options:

- Option letters other than the documented ones are an `ArgumentError`. The C interface reads them in
  either case. In the Julia API, the level-3 routines other than `gemm!`, the banded solves and
  `potrf!`, `potrs!`, `trtrs!`, `getrs!`, `trtri!`, `potri!`, `trcon!`, `pocon!`, `gels!`, `ormqr!`,
  `ormlq!`, `ormql!`, `ormrq!`, `ormhr!` and `hseqr!` read either case; `gemm!` and the remaining
  routines require uppercase. Through the C interface a LAPACK routine checks its option letters,
  sizes and leading dimensions and stores the negative position of the first invalid one in `info`; an
  error that these checks do not anticipate stores `info = -1000` instead of raising a Julia exception
  in the calling program, and reaches the Julia caller after `activate()`. An
  invalid BLAS argument makes the call return without doing anything.
- Outputs that are too small throw `DimensionMismatch` before anything is written. `gbtrs!`, `pbtrs!`,
  `pttrs!`, `gttrs!`, `sytrs!`, `hetrs!`, `gghrd!`, `hgeqz!`, `tgevc!` and the in-place `ggev!`/`gges!`
  check their sizes; `pbtrf!`/`pbtrs!` reject `kd < 0`; `gtsv!`/`gttrf!` accept `n = 0`.
- With a BLAS-float output, level-3 operands of a narrower element type are promoted; an operand the
  output cannot hold (complex into real, `Float64` into `Float32`) is an `ArgumentError`. Mixed
  element types in `gemm` run the generic loop.

Failures:

- `gesvd!`, `gesvd_vals!`, `bdsqr!`, `bdsdc!`, `geev!`, `gees!`, `trexc!`, `trsen!`, `ggev!`, `gges!`,
  `tgsen!`, `ggsvd!`, `stein!`, `sygvd!` and `hegvd!` throw `LAPACKException(info)` when an iteration
  does not converge. The C entries store the same `info`.
- A C entry reports a failed factorization or solve (not positive definite, zero pivot, singular) through
  `info` without raising an exception inside, and allocates nothing when it does (not tested for `gels`).
- A NaN in the matrix of `geev`/`geevx` is reported as the position of that matrix in `info` by the C
  entries and as an `ArgumentError` by the Julia functions. `gebak!` throws an `ArgumentError` for a
  `scale` entry that is not a valid index.
- `gels!` with an all-zero `A` returns `X = 0`.

Special values and empty input:

- `axpy!` with alpha exactly zero and `ger!` with a zero coefficient leave the output untouched; in
  level 3, alpha exactly zero means `A` and `B` are not read. `gemv!` propagates NaN and Inf from a
  column whose `x[j]` is zero.
- `asum`/`iamax` return 0 for `incx < 1`; `scal` through the C interface does nothing for `incx ≤ 0`;
  `gemv`/`gbmv` through the C interface leave `y` untouched when `m` or `n` is zero; `gemm!` returns
  for an empty `C`; `gecon!`/`pocon!` return 1 for `n = 0`.
- `trsv!` divides when the reciprocal of a diagonal entry is not a normal number.
- Complex `gemm` and Strassen shapes can return NaN where the reference returns Inf when an
  intermediate overflows or an operand holds Inf.

Routines:

- After `activate()`, `dot` (the `cblas_` symbols), `axpby!`, complex `symv` and `laic1` run PureBLAS.
- `sytrd`, `hetrd`, `orgtr`, `ungtr`, `ormtr` and `unmtr` handle `uplo = 'U'` with LAPACK's storage, and
  `ormtr`/`unmtr` handle `side = 'R'`, so `hessenberg(Symmetric(A))` works after `activate()`.
- `gesdd` accepts `jobz = 'O'`. `syevr`, `heevr` and `stegr` do not write `isuppz` when `jobz = 'N'`.
  A workspace query is recognized from any of `lwork`, `lrwork`, `liwork` being -1.
- `gesvx!` uses `equed`, `R`, `C` only when `fact = 'F'`; its `rcond` norm follows `trans`. The default
  `pstrf!` tolerance and the `gesvx!`/`trrfs!` epsilon are LAPACK's `eps/2`. `pstrf!` leaves `A`
  untouched at rank 0.
- `gglse!` overwrites `c` with the residual form of `dgglse` and leaves `A` and `d` unchanged.
  `gelsd!` does not overwrite `A`. Native `geqp3!`/`gelsy!` treat `jpvt` as output only.
- Complex `bdsqr!` returns `(d, Vt, U, C)`. Generic real `gesvd_vals!`/`bdsqr!` run the `dbdsqr`
  iteration, and `gesvd_vals!` requires `length(S) ≥ min(m, n)`. Complex `hseqr!` returns a real
  `info`; `hseqr!` with job `'S'` clears the part below the Schur form.
- Dual numbers, real or complex, in `ggev!`, `gges!` and `hgeqz!`: the partials are first-order
  corrections of the generalized Schur form of the values, nested dual numbers included. A repeated
  eigenvalue without a derivative is a `LAPACKException`.
- Dual numbers: pivots are chosen by the values alone. A pivot whose value is zero is singular whatever its partials; `nrm2` handles zero and
  NaN values; `scal!`/`axpy!` with a dual alpha keep Inf values.
- `libpureblas.so` checks the processor when it is loaded. If the processor lacks an instruction set
  the library was built for, it prints one line naming the feature and aborts.

### Performance

The bar is `max(OpenBLAS, AOCL-BLIS)`: beating one and losing to the other counts as a loss. On
frequency-locked Zen3, Zen4 and Zen5 machines, single-threaded, 88% of benchmarked cells clear it.
The cells that do not are listed in the [Performance Notes](docs/src/notes.md).

### Known limitations

- Singular vectors work for `Float64` and complex only. The generic path raises an error when asked
  for vectors.
- Do not load `libpureblas.so` into a running Julia process. It embeds its own libjulia, which
  initializes twice and aborts. Inside Julia, use `PureBLAS.activate()`.
- `juliac --trim` is experimental, so the shared library is not yet for production use.
