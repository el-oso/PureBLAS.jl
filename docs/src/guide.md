# Guide

## Calling PureBLAS directly

The BLAS-1 calls take any `AbstractVector{T}` where `T<:Number` — the four BLAS types
(`Float32`, `Float64`, `ComplexF32`, `ComplexF64`) and others besides, `ForwardDiff.Dual` among them.

| Call | Meaning |
|------|---------|
| `PureBLAS.axpy!(y, a, x)` | `y .+= a .* x` |
| `PureBLAS.scal!(a, x)` | `x .*= a` |
| `PureBLAS.blascopy!(y, x)` | `y .= x` |
| `PureBLAS.swap!(x, y)` | swap contents |
| `PureBLAS.dot(x, y)` | conjugated inner product `conj(x)·y` (matches `LinearAlgebra.dot`) |
| `PureBLAS.dotu(x, y)` | unconjugated inner product `x·y` |
| `PureBLAS.nrm2(x)` | Euclidean norm, safe against overflow and underflow (LAPACK lassq) |
| `PureBLAS.asum(x)` | `Σ|xᵢ|` (complex: `Σ|Re|+|Im|`) |
| `PureBLAS.iamax(x)` | 1-based index of `argmax|xᵢ|` |

Levels 2 and 3 follow the same pattern — `gemv!`, `ger!`, `trmm!`, `trsm!`, `gemm!` and the rest — as
do the LAPACK entry points, `potrf!`, `getrf!`, `geqrf!`, `gesvd!` and friends.

Unit-stride dense inputs take a SIMD.jl fast path, real and complex alike; the complex kernels use
portable interleaved `Vec` operations rather than anything x86-specific. Strided inputs and unusual
element types fall to a generic scalar loop, which is slower but is also what lets `Dual` numbers
through.

### Options, element types and special values

- `gemm!` takes `transA`/`transB` as uppercase `'N'`, `'T'` or `'C'`; anything else is an
  `ArgumentError`.
- `trmm!`, `trsm!`, `syrk!`, `herk!`, `syr2k!`, `her2k!`, `symm!` and `hemm!` read their option letters
  in either case; anything else is an `ArgumentError`. Complex `syrk!`/`syr2k!` accept `'N'` and `'T'`
  only, and complex `herk!`/`her2k!` accept `'N'` and `'C'` only.
- When the output has a BLAS float element type, level-3 operands of a narrower element type are
  promoted through arena scratch, which allocates only when it grows to a new largest size. An operand the output
  cannot hold (complex into real, `Float64` into `Float32`) is an `ArgumentError`.
- With alpha exactly zero, level 3 does not read `A` (or `B`): `trsm!`/`trmm!` set `B` to zero, and the
  rank-k routines and `symm!`/`hemm!` compute `C := beta*C`.
- Complex `gemm!` and the Strassen shapes can return NaN where the reference returns Inf, when an
  intermediate overflows or an operand holds Inf.
- The LAPACK drivers throw `LinearAlgebra.LAPACKException(info)` when an iteration does not converge,
  `DimensionMismatch` for an output that is too small, and `ArgumentError` for an unknown option.
  `stein!` needs its eigenvalues in block order (`stebz!` with `order = 'B'`).

### Differentiating

```julia
using PureBLAS, ForwardDiff
x = randn(128); v = randn(128)
ForwardDiff.derivative(t -> PureBLAS.nrm2(x .+ t .* v), 0.0)
```

This works because the kernels are ordinary Julia. A `Dual` is not one of the types the SIMD kernels
handle, so it runs on the scalar path. Reverse mode is not supported.

## Handing the whole ecosystem over

`PureBLAS.activate()` reroutes LinearAlgebra's BLAS and LAPACK calls to PureBLAS inside the running
process, MKL.jl-style. After it, `A*B`, `mul!`, `\`, `cholesky`, `qr`, `svd`, `eigen` and
`LinearAlgebra.BLAS.*` all go to PureBLAS. `deactivate()` reloads the libraries that were loaded when
`activate()` was called; without a preceding `activate()` it does nothing.

Nearly every BLAS and LAPACK symbol `LinearAlgebra` can `ccall` is covered. The symbols that are not
(`gemmt`, `syr`, `her`, `rot`, `geqrt3`, `ilaver`) stay on the previous library, and a test fails if
the standard library calls a symbol that is neither routed nor on that list. The README lists them
together with the options that are not implemented.

```julia
using LinearAlgebra, PureBLAS
PureBLAS.activate()
PureBLAS.is_active()          # true
PureBLAS.status()             # how many symbols route to PureBLAS, plus notes
A = randn(1000, 1000); A = A'A + 1000I
cholesky!(copy(A))            # → PureBLAS potrf
PureBLAS.deactivate()
```

`BLAS.get_config()` still lists `libopenblas` after `activate()`. `activate()` overlays per-symbol `@cfunction` forwards on top of the loaded OpenBLAS rather
than swapping the loaded library. `get_config()` also lists PureBLAS's package image under its
cache-file name, loaded so that `BLAS.set_num_threads` reaches PureBLAS, but it reports libraries,
not which one handles a call.
Use `PureBLAS.is_active()` or `PureBLAS.status()` to check, or compare `BLAS.lbt_get_forward(sym, …)`
before and after — a changed pointer means PureBLAS is handling it.

## Installing on a machine with little memory

Precompiling PureBLAS peaks at about 4 GB of memory, measured with Julia 1.13 on an Apple arm64 machine.
The peak comes in the last step, when Julia compiles the saved code to machine code. Two things keep it
low:

- PureBLAS asks for one thread in that step, because every further thread holds its own part of the code
  in memory.
- The LAPACK entries that `activate()` registers are compiled in two further processes, the package
  extensions `PureBLASLapack1Ext` and `PureBLASLapack2Ext`. Julia runs them one after the other, after
  PureBLAS itself, and loads them with PureBLAS; there is nothing to install or to set.

On a machine with enough memory, more threads make the precompilation faster. Set the number before the
first `using PureBLAS` after an install or an update:

```bash
export JULIA_IMAGE_THREADS=8
julia -e 'using PureBLAS'
```

On the machine above, 8 threads take 80 s instead of 150 s, and the peak is about 11 GB. A value that is
already set is kept. Later sessions load the saved result and need neither the memory nor the setting.

## Tuning at install

Installing PureBLAS measures a few switch points on the machine, which takes one to two minutes and
needs the machine to be idle. `PUREBLAS_BUILD_TUNE` controls it:

```bash
export PUREBLAS_BUILD_TUNE=skip     # measure nothing (containers)
export PUREBLAS_BUILD_TUNE=common   # measure in three processes and keep what two agree on
```

Where `CI=true` is set, as on CI services, nothing is measured unless `PUREBLAS_BUILD_TUNE` is set too.

If the step was skipped, or the machine was busy, PureBLAS uses built-in values, which can be a little
slower for `pbtrf!` and `geqp3!`. Measure later with

```julia
using PureBLAS
PureBLAS.tune!()
```

[Tuning Constants](tuning.md) describes the levels, the `routines` filter and where the values are kept.

## Building the shared library

```bash
julia juliac/build.jl     # -> juliac/build/libpureblas.so, exporting daxpy_64_, ddot_64_, ...
```

This is for calling PureBLAS from C, C++ or Rust; `juliac/ctest.c` is a worked example. Inside a live Julia
process use `activate()`; see [Design](design.md).

### Build it on the machine that will run it

The library is compiled for one processor target and uses that target's instruction-set extensions
(AVX2, FMA and AVX-512 on x86; SVE and SME on ARM). Build it on the machine that will run it, or on one
with the same extensions. Set `JULIA_CPU_TARGET` before the build to choose another target, for
example `x86-64-v3` for a library that runs on any x86 processor with AVX2 and FMA.

When the library is loaded it compares the extensions it was built for with those of the running
processor. If one is missing it prints a line like this to standard error and calls `abort()`:

```
libpureblas: this processor does not support AVX-512F, which this library was built to use. The library was built for another processor; rebuild it on this machine with `julia juliac/build.jl`.
```

The fix is to rebuild on that machine. The program is stopped because a BLAS routine cannot return
this error, and the first kernel would otherwise end in an "illegal instruction" signal with no
message. A different cache size or processor model is not an error: the library runs, possibly with
block sizes that suit the build machine better.

The check covers x86 (with GCC or Clang) and AArch64 on Linux and macOS. Elsewhere nothing is checked.
When the target is a processor name other than `native`, `generic` or `x86-64-v2`/`v3`/`v4`, only
the features the target string adds with `+` are checked; the build log says so.

## Testing

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
# a single item:
julia --project=. -e 'using Pkg; Pkg.test(test_args=["Level-1 contiguous vs OpenBLAS"])'
```

## Large matrices: huge pages

BLAS-2 reads several columns of a matrix at once, `lda * sizeof(T)` bytes apart. On the default
4 KiB pages that means every inner iteration touches one page per concurrent column stream, and once
the matrix is too big for L3 the resulting TLB-walk rate is what limits the routine — not bandwidth,
and not the kernel. Measured on Zen4 at n = 4096, the same kernels on 2 MiB pages:

| routine | gain |
|---|---|
| `symv!` | +38.6% |
| `gemv!`, `trans='T'` | +18.5% |
| `gemv!`, `trans='N'` | +17.2% |
| `ger!` | +9.7% |
| `gemm!`, `syrk!` | 0% |

BLAS-3 gains nothing because it packs its operands into contiguous panels, so it already has the
locality huge pages would buy.

Allocate such matrices with `PureBLAS.alloc` and they are backed by 2 MiB pages:

```julia
A = PureBLAS.alloc(Float64, 4096, 4096)
rand!(A)                       # faults straight into huge pages
PureBLAS.symv!(y, A, x)
```

`MADV_HUGEPAGE` decides how pages are backed **when they fault**, so the advice has to come before the
first write. A matrix that is already filled keeps its 4 KiB pages apart from the kernel's partial
background collapse, which is worth about an eighth of the gain. PureBLAS requests the promotion at
its BLAS-2 entry points for matrices above L3.

`PureBLAS.hugepages_enabled()` reports whether the system can honour it: Linux with transparent huge
pages in `madvise` or `always` mode. Elsewhere `alloc` is exactly `Array{T}(undef, …)`, so it is
always safe to call. Setting `transparent_hugepage=always` system-wide gets the same benefit for
matrices you allocate by other means. The entry-point advice has no switch of its own: it follows
the system setting, and is a no-op where transparent huge pages are set to `never`.

## Sending a performance report

A report shows how PureBLAS performs on a processor we may not own. It is useful whether PureBLAS is
slow or fast there. Close other programs, connect a laptop to its charger, and run

```bash
julia path/to/PureBLAS/diagnostics/report.jl
```

It runs in a temporary environment. On an Apple M6 it takes about four to five minutes, most of it for
building PureBLAS; a slower processor takes longer. It writes `pureblas_report_<date>.txt` in the current directory.
Read the file, then attach it to a GitHub issue using the "Performance report" issue form. Nothing is
sent automatically.

The file holds:
- the CPU model, its instruction-set extensions, the number of cores and the operating system;
- the versions of Julia and PureBLAS, and the name of the BLAS library it was compared with;
- the cache sizes PureBLAS detected and the block sizes it derived or that were tuned;
- a table that compares the single-threaded Float64 speed of `gemm`, `gemv`, `syrk`, `trsm`, `trmm`,
  `potrf` and `getrf` with the BLAS that Julia ships, at three sizes.

It contains no hostname, username or file paths.

The processor's clock does not have to be locked. The script measures the clock before, between and
after the two libraries in every round, and compares cycles instead of seconds. A round in which the
clock moves by more than 3 % is discarded and does not enter the ratio. Each row of the table is based on
12 rounds; when fewer than 6 of them are clean, up to 6 more follow. The columns are:

| column | meaning |
|---|---|
| `ratio` | time of the reference library divided by the time of PureBLAS, in clock cycles: the median over the clean rounds. Above 1, PureBLAS is faster |
| `q1`, `q3` | quartiles of the ratio over the clean rounds |
| `clean`, `rounds` | number of clean rounds, and of all rounds |
| `drift` | largest clock change in any round, the discarded ones included |
| `correct` | whether both libraries give the same result, up to rounding |
| `usable`, `reason` | `false` with a reason when the results differ, fewer than 6 rounds are clean, or `q1` and `q3` are more than 5 % of the ratio apart |

A few unusable rows are normal; if most rows are unusable, run the script again when the machine is
idle. A usable row is not exact either: another run on the same machine can give a ratio that differs by
more than `q1` and `q3` suggest, so a single report does not settle a difference of a few percent.
