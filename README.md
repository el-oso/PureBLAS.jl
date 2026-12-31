# PureBLAS.jl

A BLAS and LAPACK written entirely in Julia. No Fortran, no C, no assembly.

It replaces OpenBLAS or MKL inside Julia, and it also compiles to a shared library that C, C++ or Rust
can link — so the same kernels serve both worlds. It is part of the Pure Julia Ecosystem, a set of
pure-Julia replacements for Julia's non-Julia default libraries (sibling:
[PureFFT.jl](https://github.com/el-oso/PureFFT.jl)).

Requires Julia 1.13. MIT licensed; ported parts are credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Why bother

OpenBLAS and AOCL ship kernels that were hand-written for each microarchitecture and baked in when
those libraries were compiled. Run them on a CPU nobody benchmarked and they are guessing. PureBLAS
reads the cache sizes, vector width and register count when it is precompiled, and works its block
sizes out from those. It adapts to the machine instead of recognizing it. The values are stored in the
precompiled package, so a package depot shared between different machines keeps the values of the
machine that precompiled it.

That is also why it is roughly 68k lines of code, against a few hundred thousand lines of x86 kernels
in OpenBLAS alone — one generic kernel does the job of a table of hand-written ones.

And it is all ordinary Julia, so you can read it, step through it in the debugger, and change it. A
block size is a formula you can follow rather than a number someone measured once.

## Two ways to use it

### Call it directly

```julia
using PureBLAS

x = randn(1000); y = randn(1000)
PureBLAS.axpy!(y, 2.0, x)     # y .+= 2.0 .* x
PureBLAS.nrm2(x)              # Euclidean norm, overflow-safe

A = randn(256, 256); B = randn(256, 256); C = zeros(256, 256)
PureBLAS.gemm!(C, A, B)       # C = A·B
PureBLAS.potrf!(A*A' + 256I; uplo='L')   # Cholesky, in place
```

These are ordinary Julia functions, so there is no `ccall` boundary in the way.

### Reroute the whole ecosystem

One call, and everything LinearAlgebra sends to BLAS or LAPACK goes to PureBLAS instead. No code
changes.

```julia
using PureBLAS, LinearAlgebra
PureBLAS.activate()

C = randn(512, 512) |> A -> A * A'   # gemm  → PureBLAS
cholesky(C)                          # potrf → PureBLAS
svd(C)                               # gesdd → PureBLAS

PureBLAS.deactivate()                # back to the libraries loaded before activate()
```

`activate()` registers function pointers with libblastrampoline in the running process, so there is
nothing to build or load. This route goes through the C ABI, so `Dual` numbers cannot pass through it —
if you need to differentiate, call `PureBLAS.*` directly and read the section below first.

## What works

Nearly every BLAS and LAPACK symbol Julia's standard library calls goes to PureBLAS: the
factorizations, the eigensolvers, Schur reordering, generalized SVD, expert drivers like `gesvx`, and
the banded and packed routines. A test reads the symbols out of the installed standard library and
fails if one is neither routed nor on the list below.

These symbols stay on the library that was loaded before `activate()` (OpenBLAS by default);
`PureBLAS.status()` prints the same list:

- `gemmt` (`s`/`d`/`c`/`z`)
- `syr` (`s`/`d`/`c`/`z`) and `her` (`c`/`z`)
- `rot` (`s`/`d`/`c`/`z`, `csrot`, `zdrot`)
- `geqrt3` (`s`/`d`/`c`/`z`)
- `ilaver`

A few options of routed routines are not implemented. Through the C interface they return `info < 0`
for the option's argument, which LinearAlgebra reports as an `ArgumentError`:

- left eigenvectors: `geev`/`geevx` and `ggev` with `jobvl = 'V'`; `trevc` with `side = 'L'` or `'B'`,
  or with `howmny = 'S'`
- sorted Schur forms: `gees` and `gges` with `sort = 'S'`
- `tgsen` with `ijob ≠ 0` (condition estimates)
- `gebrd` with fewer rows than columns
- real `bdsqr` with `ncc ≠ 0`, and `bdsdc` with `compq = 'P'`
- `syconv` with `way = 'R'`

The C interface reads option letters in either case (`'u'` means `'U'`). Before computing, a LAPACK
routine checks its option letters, its sizes and the leading dimensions of its matrices, and stores
the negative position of the first invalid one in `info`, with LAPACK's numbering; nothing is
computed then. Workspace lengths are not checked (PureBLAS uses its own workspace; a length of -1 is
answered as a query), nor are the scale factors passed to `gesvx`. `gelsd` is the exception: it does
not check its arguments. No Julia exception leaves a LAPACK routine other than `gelsd`: an error
inside the computation that these checks do not anticipate stores `info = -1000`. In the Julia API
an unknown letter is an `ArgumentError`; uppercase always works, and lowercase is accepted by some
routines only (the CHANGELOG lists them). An invalid argument to a BLAS routine through the C
interface makes the call return without doing anything (the reference library would call `xerbla`).

For speed the bar is `max(OpenBLAS, AOCL-BLIS)`, so beating one of them and losing to the other counts
as a loss. About 88% of benchmarked cells clear it, single-threaded, on frequency-locked Zen3, Zen4 and
Zen5 machines. The ones that do not are listed in [Performance Notes](docs/src/notes.md). To report
how PureBLAS performs on your machine, run `julia path/to/PureBLAS/diagnostics/report.jl` and paste
its output into the "Performance report" issue form; see
[Sending a performance report](docs/src/guide.md).

Threading is off until you call `PureBLAS.set_num_threads(n)`, which turns on a worker pool for
BLAS-2, BLAS-3, LAPACK and the `dot`, `asum`, `nrm2` and `iamax` reductions. Results are bit-identical
for every thread count on one machine. See [Threading](docs/src/threading.md).

BLAS levels 1–3 work for any `T<:Number`, so `Float32`, `Float64` and complex are all covered. Of the
factorizations, Cholesky, LU, QR and SVD singular values take any real element type; singular *vectors*
are Float64 and complex only.

## Automatic differentiation

Forward mode works. The kernels are generic, so a `ForwardDiff.Dual` passes straight through them, and
the test suite differentiates `gemm`, `gemv`, `ger`, `trmm`, `trsm`, `trmv`, `trsv`, `symv`, `nrm2`,
`asum`, `dot` and `potrf` against known derivatives.

With ForwardDiff loaded, `Dual{Tag,V,1}` (one partial, `V` of `Float32` or `Float64`) runs on SIMD kernels:
a dense vector of them is an interleaved (value, partial) buffer, like complex. That covers BLAS-1
(`copy`, `swap`, `scal`, `axpy`, `dot`, `nrm2`, `asum`, `iamax`), `gemv`, `ger`, `trmv`, `trsv`, `gemm`,
`trmm`, `trsm`, `syrk`, `herk`, and the symmetric eigensolver and Householder QR/SVD steps that call them. Vectors
need unit stride; matrices may be strided views. Everything else takes the generic scalar loops: more than
one partial, nested duals, other element types, non-unit-stride vectors and the remaining BLAS routines
(`symv`, packed and banded storage, …). Those give the right answer at nothing like BLAS speed. Reverse
mode does not work: there are no ChainRules or Enzyme rules. See
[Dual Numbers](docs/src/dual.md).

Where we want to end up is differentiation that runs at full BLAS speed, and the way to get there is
reverse-mode rules rather than pushing `Dual` numbers through the kernels. An `rrule` can call the
ordinary `Float64` kernel at full speed and write the adjoint as a couple more BLAS calls, which are
also full speed — no element-by-element differentiation anywhere. That is the payoff for the kernels
being Julia the compiler can see into instead of an opaque `ccall`, and it is why the project cares
about AD in the first place.

None of that is written yet. It is milestone M6 in [`ROADMAP.md`](ROADMAP.md).

## A shared library other languages can link

Something we are deliberately aiming at, rather than a side effect: a BLAS written in Julia that any
language can use. A C program, a Rust crate or a Python extension links `libpureblas.so` and never
has to care what it was written in.

```bash
julia juliac/build.jl        # builds libpureblas.so
```

It exports the ILP64 Fortran names with the `64_` suffix (`dgemm_64_`), and starts its own embedded
runtime. It has no LP64 names, no unsuffixed names (`dgemm_`), no `cblas_` interface apart from the dot
family, no `xerbla` and no call to set a thread count: it runs on one thread. Its block sizes are
those of the machine that built it. CI builds it on every push and then calls into it from C, because a library
that compiles but does not actually work would otherwise sail through. See
[`juliac/ctest.c`](juliac/ctest.c).

It builds and it works, but `juliac --trim` is experimental, so this is promising rather than
something to put in production. The same `@ccallable` symbols serve both the
shared library and the in-process reroute above, which keeps the C entry points exercised instead of
quietly rotting.

Build the library on the machine that will run it. When it is loaded on a processor that lacks an
instruction set it was built for, it prints one line naming the missing feature and aborts; see
[Building the shared library](docs/src/guide.md).

> Do not load this `.so` into a running Julia process. It embeds its own libjulia, which double-initializes
> and aborts. Inside Julia, use `PureBLAS.activate()` instead — it needs no shared library at all.

## Tuning to the machine

Most tuning values are computed from the detected CPU when the package is precompiled. A few cannot
be, so installing PureBLAS measures them once, which takes about two minutes on an idle machine. Set
`PUREBLAS_BUILD_TUNE=skip` to leave that out (CI, containers), or run it later:

```julia
PureBLAS.tune!()                               # the quick level, as at install
PureBLAS.tune!(:common; routines = [:pbtrf])   # more careful, and only what pbtrf needs
```

[Tuning Constants](docs/src/tuning.md) has the levels and where the values are kept.

## Limitations

Singular vectors only work for Float64 and complex. Ask the generic path for vectors and it raises an
error rather than quietly handing back less than you asked for.

Precompiling PureBLAS peaks at about 16 GB of memory. With `JULIA_IMAGE_THREADS=1` and
`JULIA_HEAP_SIZE_HINT=2G` set, it peaks at about 7 GB and takes about twice as long; see "Installing on a
machine with little memory" in the guide.

After `activate()`, `LinearAlgebra.BLAS.set_num_threads` does not control PureBLAS; use
`PureBLAS.set_num_threads` instead ([#143](https://github.com/el-oso/PureBLAS.jl/issues/143)).

## Developing

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["Aqua"])'   # one item
```

The suite checks results against OpenBLAS across every type, size and stride, differentiates the native
kernels with ForwardDiff, and runs Aqua for package quality. StrictMode enforces a set of guarantees on
the hot paths — type stability, no allocation, no register spills, and that everything still compiles
under `juliac --trim`. A lint fails the build if someone hardcodes a hardware-tuning constant instead of
deriving it from detected CPU features.

[`ROADMAP.md`](ROADMAP.md) has the current status and what is planned. [`CLAUDE.md`](CLAUDE.md) has the
rules the project holds itself to.
