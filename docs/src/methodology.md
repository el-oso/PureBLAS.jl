# Methodology & provenance

How every published number on [Performance](performance.md) and [Coverage](coverage.md) is produced,
where it comes from, and how to read a cell.

## The gate

PureBLAS must be at least as fast as `max(OpenBLAS, AOCL)` for every combination of operation, size and
machine, single-threaded. A ratio above 1.0 means PureBLAS is faster. Both references are always
measured, because a routine can beat one comfortably and lose to the other, and the gate takes the
faster of the two at each individual cell.

The comparison uses the ratio rounded to two significant digits, so `0.995` rounds to `1.0` and gates
while `0.9949` rounds to `0.99` and does not. The threshold is still 1.00; what is specified is the
precision. The tables print the rounded value, and the verdict always agrees with the number on the
page. The criterion lives in one file, `bench/gatecrit.jl`, and every tool that prints a verdict,
colours a cell or counts a miss calls into it.

Verdicts are per microarchitecture. Every table carries one column per box, each from that box's own
`bench/plots.jl` sweep.

The dev fleet, gated independently (tuning for one µarch does not transfer):

| µarch | ISA | role |
|---|---|---|
| Zen4 | double-pumped AVX-512 | primary tuning target |
| Zen3 | AVX2, 16 ymm registers | hardest target |
| Zen5 | native 512-bit AVX-512 | disjoint residual profile |

## Measurement

`bench/plots.jl`, single-thread (`BLAS.set_num_threads(1)`), native PureBLAS API vs
`LinearAlgebra.BLAS`, Float64 plus the full ComplexF64 surface. Each (op, size) is measured over
repeated rounds of ABBA-alternated windows with every arm (PureBLAS, OpenBLAS, AOCL) interleaved inside
one run; per-round ratios are pooled and the **median** is the reported number (never a mean, never a
minimum). Runs are made at locked frequency. Reproduce:

```
sudo bench/fleet_freqlock.sh lock       # passive governor, boost off, pin to base clock
taskset -c N julia --project=bench bench/plots.jl bench
```

The published artifacts are a pure function of the caches on disk and are rebuilt in one command
(`bench/publish.sh`); `bench/check_artifacts_current.sh` re-renders into a temp dir and byte-compares.

## Provenance

Per-box CPU, host, code commit and measurement timestamp for the caches behind every published number:
[`bench/provenance.md`](https://github.com/el-oso/PureBLAS.jl/blob/master/bench/provenance.md).
Cells are stamped individually, and the cache records the stamp per arm. Nothing in the tables is
hand-transcribed: `bench/coverage_ops.jl` and `bench/coverage_routing.jl`
compute each verdict from the stored quantile vectors.

Both reference views (OpenBLAS and AOCL) are rendered from that one cache set in a single invocation, so
their provenance is identical by construction and they cannot disagree about the same fleet. The µarch
labels are stamped authoritatively into each cache header (`uarch=`).

## How to read a cell

- **Colour bands** in the per-routine tables band the shortfall (**gates, i.e. ≥ 1.0 to two significant
  digits** · **≥ 0.99** ·
  **≥ 0.95** · **≥ 0.85** · **below 0.85**). The number is the verdict; colour only bands it, so the
  table reads correctly in monochrome and for a colourblind reader. A failing gate is printed at three
  digits and **floored**, so a miss can never round up to a reassuring `1.0`.
- **Round-to-round spread.** `bench/gate_gaps.jl` prints each cell's round-to-round spread and marks
  any shortfall smaller than its own spread `within spread`.
- **Off-lock cells.** A cell measured while the frequency lock was floating is excluded;
  `bench/coverage_ops.jl` drops it, reports it on stderr, and marks the routine's cell `off-lock (n)`.
- **Reference implementations differ.** AOCL's packed Cholesky is about 6× slower than OpenBLAS's, and
  AOCL-libFLAME has heavy per-call overhead at tiny n. A cell far above one reference and below the
  other reflects the reference, and the gate takes `max(OpenBLAS, AOCL)`.

## The AOCL baseline

OpenBLAS is the default oracle; AOCL (AOCL-BLIS for BLAS, AOCL-libFLAME for LAPACK) is the second,
AMD-tuned baseline, hand-tuned for these exact Zen chips. Everything is single-threaded (BLIS pinned to
one thread), boost-locked, same methodology; the AOCL
artifacts carry an `_aocl` suffix and never mix with the OpenBLAS ones. The AOCL plots cover exactly the
same ground as the OpenBLAS plots — same ops, panels, size sweep and µarchs — because both views come
from the same cache.

The AOCL binary is an optimized build: AOCL-BLIS `dgemm` matches OpenBLAS and AOCL-libFLAME
`potrf`/`geqrf` meet or beat it, while its `getrf` trails it.

## Accelerate on Apple Silicon

AOCL is AMD-only, so on arm64 [`bench/plots.jl`](performance_apple.md) uses Apple's Accelerate framework
(vecLib) as the second reference instead — the platform's own vendor BLAS/LAPACK, the same role AOCL
plays on the AMD fleet. Accelerate ships two calling interfaces in one binary: the legacy LP64 (32-bit
int) symbols `lbt_forward` finds by default, and a newer ILP64 interface Apple added in macOS 13.3, whose
symbols are suffixed `$NEWLAPACK$ILP64` (e.g. `dgemm$NEWLAPACK$ILP64` — no trailing underscore before the
`$`, unlike classic Fortran mangling). Julia's BLAS entry points are ILP64
(`dgemm_64_`), matching PureBLAS's own ABI, so the LP64 default is the wrong interface — it leaves the
ILP64 forwarding slots empty and every call errors `no BLAS/LAPACK library loaded for dgemm_64_()`.

The working forward needs a `suffix_hint` carrying a leading `\x1a` (ASCII SUB, 0x1A) byte before the
suffix text, matching `JuliaLinearAlgebra/AppleAccelerate.jl`'s own `load_accelerate`:

```julia
LinearAlgebra.BLAS.lbt_forward(
    "/System/Library/Frameworks/Accelerate.framework/Accelerate";
    clear = true, suffix_hint = "\x1a\$NEWLAPACK\$ILP64",
)
```

One forward call covers both BLAS and LAPACK (Accelerate ships them in the same umbrella binary, as
AOCL does in `libaocl64`). After the forward, `LinearAlgebra.BLAS.lbt_get_config()` reports
`[ILP64] Accelerate`.

**Threading.** `LinearAlgebra.BLAS.set_num_threads(1)`, which pins OpenBLAS, AOCL and MKL to one
thread, does not constrain Accelerate. vecLib reads `VECLIB_MAXIMUM_THREADS` at its first-use
initialization, independent of LBT's thread knob, so it must be set before Accelerate is first used.
`bench/plots.jl` sets `ENV["VECLIB_MAXIMUM_THREADS"] = "1"` at file load, mirroring the
`BLIS_NUM_THREADS`/`OMP_NUM_THREADS` pattern used for AOCL.
