# Apple Silicon

Results on Apple Silicon (arm64), comparing PureBLAS against **OpenBLAS** and **Accelerate** (Apple's
own vecLib BLAS/LAPACK, forwarded via `libblastrampoline`'s ILP64 `$NEWLAPACK$ILP64` interface — see
[Methodology](methodology.md#accelerate-on-apple-silicon)). This architecture is not part of the
[main fleet](performance.md), which stays AMD-only.

**SME**, the Scalable Matrix Extension, is a published Arm extension implemented on M4 and later. On
this machine it carries Float64 `gemm`, `gemv` in both the untransposed and transposed forms, and —
through them — `symm`, `syrk`, `syr2k`, `trmm`, `trsm`, `trmv`, `symv` and the LAPACK
factorizations. Float32 `gemm` has a second route to the unit, gated on its own feature constant,
its own register tile and its own published entry pointer: the 32-bit outer product is base SME
where the 64-bit one is an extension, so neither precision implies the other and neither arm may
stand in for the other. Anything the eligibility predicates decline runs on NEON, whose Float64
vector is 2 lanes wide. Those two paths differ by roughly an order of magnitude, so the ratios
below split by size rather than averaging into one figure.

**Scope:** BLAS-1, BLAS-2, BLAS-3 and the four core LAPACK factorizations (`potrf`, `getrf`, `geqrf`,
`gesvd`), Float64 only. Complex, ForwardDiff-dual and the rest of LAPACK are not covered here.

**Machine:** Apple M6 (`_vwidth(Float64)=2`, `sme_max_svl_b=64` ⇒ 8 FP64 lanes in a ZA tile), unlocked
clock. Provenance: [`provenance.md`](assets/apple/provenance.md).

## Headline

**The median and the worst cell tell opposite stories here, and the gate reports the worst cell.**
On the median PureBLAS beats Accelerate on `nrm2` (2.32x), `trsvLT` (1.73x), `symv` (1.61x), `getrf`
(1.45x), `gesvd` (1.38x), `trsvLN` (1.30x), `iamax` (1.22x), `axpy` and `dot` (1.18x), `geqrf`
(1.09x), `trsv` (1.08x), `gemm` and `spmv` (1.05x), `gemvT` (1.03x) and `asum` (1.01x), and beats
OpenBLAS on the median of every BLAS-3 and LAPACK op measured. Only `dot` and `nrm2` pass the gate;
every other op has at least one size where it does not.

Where the remaining gap lives, by op family:

| family | shape of the gap |
|---|---|
| BLAS-3 `gemm`-fed | ahead from n = 2048 (1.07-1.11); the loss sits at n = 50-1000, 0.88-0.97 |
| `syrk` / `syr2k` | the largest open gap: `syrk` is 0.18 at n = 50 and 0.59 on the median |
| `trmm` / `trmmR` | both bottom at n = 100 — 0.21 side L, 0.18 side R — on medians of 0.42 and 0.47 |
| BLAS-2 | the losses sit at n = 64-128 (`gemvN` 0.50 at n = 64, `gemvT` 0.34 at n = 128), at `trmv`'s hand-off to `gemv` (0.39-0.47 at n = 512-1024), and in banded `gbmvN` and `sbmv` at most sizes |
| BLAS-1 | at or above OpenBLAS except `iamax` (0.57-0.79); against Accelerate the loss sits at n = 1e5 — `axpy` 0.71, `asum` 0.55, `scal` 0.41 — and is within 6% by n = 1e6 |

`gemm` against Accelerate across the ladder:

| n | 8 | 32 | 50 | 100 | 128 | 256 | 512 | 1000 | 2048 | 2100 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ratio | 2.41 | 1.28 | 0.95 | **0.88** | 0.97 | 1.04 | 0.97 | 0.96 | 1.07 | 1.11 | 1.09 |

n = 100 is the binding cell and is what the `gemm` gate figure reports. From n = 2048 up PureBLAS
leads by 7-11%.

## What reaches SME, and when

Eligibility is governed by TILE OCCUPANCY, not size alone, and the two floors differ because the
costs differ. A shape that divides the 16-row panel exactly pays no remainder panel at all and
qualifies from **two whole tiles, n = 32**. A shape with a remainder must also amortize the padded
block, and qualifies from **n = 48**. So `_sme_tile_ok(32,32)` and `(48,48)` and `(49,49)` are true
while `(33,33)` and `(40,40)` are false; n = 33 and n = 40 measure 0.66x and 0.93x of the NEON path
they stay on.

The Float32 twin `_sme_tile_ok32` admits **one** whole register tile each way where the Float64 path
requires two, over a 32-row tile rather than a 16-row one: it takes `min(m,n) ≥ 32`, passes any
shape dividing 32 exactly, and otherwise asks `max(m,n) ≥ 96`. Which multiple that ragged floor
lands on is set separately from the Float64 arm. Every ratio on this page is Float64.

The routines that reach the unit through `gemm` do so by declining their own private packed paths:
`syrk` and `syr2k` both hand off from n = 96, and `trmm` side-R declines its packed kernel wherever
the panel gemms it would replace are themselves eligible — the predicate asks `_sme_eligible` with
those gemms' own operands and shape rather than restating part of it. Above k = 1792 that packed
kernel is also what makes a threaded call bit-reproducible against a serial one, because the flat
panel loop keys its kernel choice on the band's own row count; so the same predicate declines the
thread pool, and a banded flat loop is never reachable. The side-R recursion bottoms out two SME
tiles down rather than at `_L3_NB`, and `trmm!`'s tiny fast path carries the same base so the two
cannot disagree about which calls it may answer directly.

`gemv`, `ger` and `trmv` share one floor: a call goes to the unit when the elements it moves (`m·n` for
`gemv`, `2·m·n` for `ger`, `n·n/2` for `trmv`) reach half of L1. With 128 KiB of L1 that is order 91, 64
and 128. The preference `sme_gemv_minwork` sets this number. The transposed `gemv` asks for **m alone**
(`sme_gemvt_minm` rows),
because its per-column-group fold is O(1) against O(m) of streamed column and does not care how many
columns follow. `trmv` hands its off-diagonal scatter to `gemv` from n = 512; `symv` splits its
off-diagonal into a `gemv`-N and a `gemv`-T from n = 384, reading that block twice in exchange for
the bandwidth.

What a small call to the unit costs depends on the code around it (measured on an M6, one thread):

- **Calls back to back overlap.** A call returns while the unit is still storing its result. Code that
  reads the result at once waits for it, and so does every call through the C interface, which ends
  with a release store.
- **A call that follows core work is slower.** A 64 x 64 `gemv!` takes about 0.13 µs in a tight loop and
  0.6 to 0.9 µs when the core works for a microsecond between the calls. The shared floor above is set
  for such callers, so a tight loop runs some small orders on the core although the unit would be faster.
- **The core itself runs about 17 % slower for some 35 µs after it first uses the unit.** A program that
  mixes many tiny calls with its own computation can be faster without the unit. Setting the preference
  `sme_f64 = false` for PureBLAS and restarting Julia keeps every `Float64` call on the core;
  `sme_f32 = false` does the same for `Float32`.

Three properties of the SME routes that a caller can observe:

- The SME `scal!` and `axpy!` kernels store `+0.0` where the other kernels store `-0.0`.
- The SME kernels do not follow the lazy-save protocol of the SME ABI (`TPIDR2_EL0` is not read). A
  non-Julia program that keeps ZA live across a call into `libpureblas` loses its contents.
- The `sme_min` preference changes no routing: no route reads it.

## Two harness properties this page depends on

Both are part of how the numbers are produced; a reproduction needs both.

**BLAS-1 at large n is measured `cold`.** `bench/plots.jl`'s `_L1REP(s) = clamp(8_000_000 ÷ s, 30,
20000)` amortizes per-call timer overhead by running `reps` calls back-to-back **on the same operand
buffer** inside one timed window. At n=1e6 that buffer is 16 MB — small enough to stay resident in
L2/SLC across all 30 calls, so the window measures repeated access to a warm buffer rather than
DRAM streaming. With genuinely cold, freshly allocated arrays far too large for any cache (10M-50M
elements, 240 MB-1.2 GB), Accelerate's real `axpy` advantage over OpenBLAS is **1.06-1.36x** — a
modest per-core DRAM-bandwidth edge, not the ~4.3x the reps-amortized form implies. The `cold` flag
forces `reps=1` and is used for every L1 figure on this page. It is opt-in and changes nothing for
the AMD fleet.

**Accelerate is held to one thread by an environment variable, not by LBT.**
`LinearAlgebra.BLAS.set_num_threads(1)` constrains OpenBLAS, AOCL and MKL. It does **not** constrain
vecLib, which reads `VECLIB_MAXIMUM_THREADS` at its own first use, independently of LBT's knob. Left
unset, a `dgemm` at n=4000 pins process CPU at a sustained ~190-200% despite the call. `plots.jl`
therefore sets `ENV["VECLIB_MAXIMUM_THREADS"]` at load time, before Accelerate can be forwarded;
the same workload then holds ~99-100%. The single-thread `dgemm` figure this yields is ~469
GFLOP/s — the second thread buys only ~16%, consistent with SME being one unit per cluster rather
than a per-core datapath. LAPACK is unaffected: `potrf` at n=2048 sampled clean single-threaded
either way, so vecLib appears to auto-parallelize only certain BLAS-3 routines at this size.

## Tuning: `tune!()` and its limits

`PureBLAS.tune!(:full; dryrun=true, unlocked=true)` is the on-host auto-calibrator (`src/tune.jl`) at its
widest level. It checks gemv tile shape, `gemvT` routing, `ger` panel width, `potrf`'s upper-direct cutoff,
`sytrf`, banded LU, the `pbtrf` kernel switches and the `geqp3` entry area.
`gemm`'s microkernel tile shape (`_MR`x`_NR`) is derived from `_ILP_TARGET=16` and is not calibrated by
`tune!()`.

## vs OpenBLAS and Accelerate, per op

Ratio is PB / reference, **median (worst cell)** across the measured size ladder — BLAS-2 and BLAS-3
reach n = 4096, LAPACK caps at n = 2048, and BLAS-1 runs the full 1e3..1e6 measured `cold` (see
above). Gate is PB / max(OpenBLAS, Accelerate) — the same two-significant-digit rounding rule as
the [main fleet](methodology.md#the-gate) (`bench/gatecrit.jl`). The gate is a **worst-cell** figure, so a
FAIL can still have a winning median — true below for every op except `gbmvN`.

| level | op | vs OpenBLAS | vs Accelerate | gate | verdict |
|---|---|---|---|---|---|
| L1 | `axpy` | **1.10** (1.00) | **1.18** (0.71) | 0.713 | FAIL |
| L1 | `dot` | **1.18** (1.00) | **1.18** (1.02) | 1.000 | **PASS** |
| L1 | `nrm2` | **10.00** (9.78) | **2.32** (2.01) | 2.012 | **PASS** |
| L1 | `asum` | **1.18** (1.00) | **1.01** (0.55) | 0.550 | FAIL |
| L1 | `scal` | **1.03** (1.00) | 0.97 (0.41) | 0.406 | FAIL |
| L1 | `iamax` | 0.66 (0.57) | **1.22** (1.00) | 0.574 | FAIL |
| L2 | `gemvN` | **7.49** (1.93) | 0.90 (0.50) | 0.499 | FAIL |
| L2 | `gemvT` | **2.16** (1.80) | **1.03** (0.35) | 0.346 | FAIL |
| L2 | `ger` | **2.54** (1.03) | 0.96 (0.66) | 0.657 | FAIL |
| L2 | `symv` | **1.27** (0.74) | **1.61** (0.94) | 0.741 | FAIL |
| L2 | `trmv` | **2.25** (1.65) | 0.75 (0.39) | 0.394 | FAIL |
| L2 | `trsv` | **1.79** (1.49) | **1.08** (0.74) | 0.744 | FAIL |
| L2 | `trsvLN` | **1.92** (1.43) | **1.30** (0.84) | 0.838 | FAIL |
| L2 | `trsvLT` | **2.66** (1.46) | **1.73** (0.85) | 0.846 | FAIL |
| L2 | `spmv` | **1.59** (1.05) | **1.05** (0.68) | 0.677 | FAIL |
| L2 | `gbmvN` | 0.80 (0.77) | 0.77 (0.65) | 0.654 | FAIL |
| L2 | `sbmv` | **3.07** (3.02) | 0.77 (0.68) | 0.684 | FAIL |
| L3 | `gemm` | **7.44** (2.39) | **1.05** (0.88) | 0.884 | FAIL |
| L3 | `symm` | **5.01** (1.17) | 0.79 (0.40) | 0.400 | FAIL |
| L3 | `syrk` | **3.90** (0.97) | 0.59 (0.17) | 0.175 | FAIL |
| L3 | `syr2k` | **5.04** (1.45) | 0.78 (0.38) | 0.376 | FAIL |
| L3 | `trmm` | **1.91** (0.69) | 0.42 (0.21) | 0.207 | FAIL |
| L3 | `trmmR` | **3.00** (0.63) | 0.47 (0.18) | 0.181 | FAIL |
| L3 | `trsm` | **2.33** (1.21) | 0.58 (0.36) | 0.360 | FAIL |
| L3 | `trsmR` | **3.05** (1.44) | 0.75 (0.49) | 0.490 | FAIL |
| LP | `potrf` | **2.22** (1.71) | 0.61 (0.42) | 0.420 | FAIL |
| LP | `getrf` | **2.10** (1.16) | **1.45** (0.74) | 0.737 | FAIL |
| LP | `geqrf` | **1.35** (1.18) | **1.09** (0.29) | 0.285 | FAIL |
| LP | `gesvd` | **1.98** (1.07) | **1.38** (0.93) | 0.932 | FAIL |

167 of 281 measured cells sit below the gate. The worst are `syrk` at n = 32-100 (0.18-0.26),
`trmmR` at n = 50-100 (0.18-0.23) and `trmm` at n = 50-128 (0.21-0.30). In the two binding cells
PureBLAS's own q10-q90 sample spread is 1.00x (`syrk` at n = 50) and 1.01x (`trmmR` at n = 100),
while their Accelerate arms spread 1.15x and 1.10x.

Full machine-readable tables: [`gen_table.md`](assets/apple/gen_table.md) (vs OpenBLAS),
[`gen_table_accelerate.md`](assets/apple/gen_table_accelerate.md) (vs Accelerate).

## Plots

Ratio-vs-size, same style as the [main fleet pages](performance.md) (dashed line = parity, band = q10-q90
spread). "gate" divides by whichever reference is faster at each point.

![BLAS-1 vs gate](assets/apple/perf_l1_gate.svg)
![BLAS-2 vs gate](assets/apple/perf_l2_gate.svg)
![BLAS-3 vs gate](assets/apple/perf_l3_gate.svg)
![LAPACK vs gate](assets/apple/perf_lapack_gate.svg)
![BLAS-1 vs OpenBLAS](assets/apple/perf_l1.svg)
![BLAS-2 vs OpenBLAS](assets/apple/perf_l2.svg)
![BLAS-3 vs OpenBLAS](assets/apple/perf_l3.svg)
![LAPACK vs OpenBLAS](assets/apple/perf_lapack.svg)
![BLAS-1 vs Accelerate](assets/apple/perf_l1_accelerate.svg)
![BLAS-2 vs Accelerate](assets/apple/perf_l2_accelerate.svg)
![BLAS-3 vs Accelerate](assets/apple/perf_l3_accelerate.svg)
![LAPACK vs Accelerate](assets/apple/perf_lapack_accelerate.svg)

## Reproduce

```
julia --project=bench bench/plots.jl bench group=L1 arms=pb,openblas,accelerate cold nodraw
julia --project=bench bench/plots.jl bench group=L2 arms=pb,openblas,accelerate nodraw
julia --project=bench bench/plots.jl bench group=L3 arms=pb,openblas,accelerate nodraw
julia --project=bench bench/plots.jl bench op=potrf arms=pb,openblas,accelerate maxsize=2048 nodraw
julia --project=bench bench/plots.jl bench op=getrf arms=pb,openblas,accelerate maxsize=2048 nodraw
julia --project=bench bench/plots.jl bench op=geqrf arms=pb,openblas,accelerate maxsize=2048 nodraw
julia --project=bench bench/plots.jl bench op=gesvd arms=pb,openblas,accelerate maxsize=2048 nodraw
julia --project=bench bench/plots.jl outdir=docs/src/assets/apple
```

To refresh only the PureBLAS arm over the cached reference arms (L1 needs `cold` to match how its
reference arms were measured):

```
julia --project=bench bench/plots.jl bench group=L1 arms=pb cold nodraw
for g in L2 L3 LP CL1 CL2 CL3 CLP; do
    julia --project=bench bench/plots.jl bench group=$g arms=pb nodraw
done
for g in DL1 DL2 DL3 DLP; do
    julia --project=bench bench/plots.jl bench group=$g arms=pb,generic nodraw
done
julia --project=bench bench/plots.jl outdir=docs/src/assets/apple
```

`group=` and `op=` runs MERGE per arm per cell; a `bench` run without either REPLACES the cache
whole, so the same command without `group=` would drop both reference arms and `plots.jl` refuses
it. `outdir=` is required: the default render writes into `docs/src/assets`, which holds the fleet
figures.

`bench/Project.toml` is the one bench environment on every box, Apple included. Accelerate needs no
package at all — it is an OS framework, forwarded by raw dylib path exactly like OpenBLAS — and
`AOCL_jll` resolves everywhere, reporting `is_available() == false` where AMD ships no artifact, so
the `aocl` arm simply is not offered on Apple silicon.
