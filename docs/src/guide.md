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
`LinearAlgebra.BLAS.*` all go to PureBLAS. `deactivate()` puts the original backend back.

Every LAPACK symbol `LinearAlgebra` can `ccall` is covered — see [Coverage](coverage.md), which a
ratchet test keeps honest by failing if anything falls through to OpenBLAS.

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
than swapping the loaded library, and `get_config()` reports libraries, so it cannot show PureBLAS.
Use `PureBLAS.is_active()` or `PureBLAS.status()` to check, or compare `BLAS.lbt_get_forward(sym, …)`
before and after — a changed pointer means PureBLAS is handling it.

## Installing on a machine with little memory

Precompiling PureBLAS peaks at about 16 GB of memory, in its last step, when Julia compiles the saved
code to machine code on several threads at once. Two environment variables lower the peak to about 7 GB,
at the cost of a precompilation about twice as long (12 minutes instead of 6):

```bash
export JULIA_IMAGE_THREADS=1      # compile the saved code on one thread
export JULIA_HEAP_SIZE_HINT=2G    # collect garbage earlier
julia -e 'using PureBLAS'
```

Set them before the first `using PureBLAS` after an install or an update; later sessions load the saved
result and do not need them. These figures were measured with Julia 1.13 on an x86-64 machine with
AVX-512.

## Building the shared library

```bash
julia juliac/build.jl     # -> juliac/build/libpureblas.so, exporting daxpy_64_, ddot_64_, ...
```

This is for calling PureBLAS from C, C++ or Rust; `juliac/ctest.c` is a worked example. Inside a live Julia
process use `activate()`; see [Design](design.md).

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

If PureBLAS is slower than expected on your machine, run

```bash
julia path/to/PureBLAS/diagnostics/report.jl
```

It runs in a temporary environment, takes a few minutes at most, and writes `pureblas_report_<date>.txt` in
the current directory. The file holds your Julia and PureBLAS versions, the CPU model, the cache sizes
and block sizes PureBLAS derived for it, and a table of single-threaded Float64 timings of `gemm`,
`gemv`, `syrk`, `trsm`, `trmm`, `potrf` and `getrf` against OpenBLAS. It contains no hostname,
username or file paths. Attach it to a GitHub issue using the "Performance report" issue form.
