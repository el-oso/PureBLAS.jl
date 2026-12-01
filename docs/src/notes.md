# Performance notes

Per-routine analysis behind the numbers on [Performance](performance.md) and
[Coverage](coverage.md). Those pages hold the current numbers; this page describes the
mechanisms behind them. How the measurements are produced and how to read a cell:
[Methodology](methodology.md).

## Real BLAS

**BLAS-1** is bandwidth-bound and at parity fleet-wide (worst sizes ≥ 0.98, except `iamax`
on AVX2 at 0.95). `nrm2` runs 7–10× because OpenBLAS uses the always-scaled LAPACK
algorithm, while PureBLAS scales only on overflow or underflow.

**BLAS-2** gates fleet-wide with two exceptions, both on Zen5: `gemvN` (mid-n native-512
residual, worst 0.90) and `trmv`/`trsv` at large n (DRAM regime, worst 0.98–0.99). `spmv`
is flat at 1.9–2.2 across the fleet from an AP-residency packed panel, and `ger` sits at
gate on all three boxes (worst 0.97–1.06) with a per-µarch-calibrated write-stream count.

**BLAS-3.** `gemm` gates at every size on all three boxes, with Strassen–Winograd running
1.2–1.4× at large n. The triangular and symmetric ops gate on AVX-512; on AVX2 the worst
size of `trmm` is 0.84, while `trsm` gates against OpenBLAS at every size on
both available boxes (AVX2 worst 1.14).

### Complex `gemv`-T/C is an ISA split

Past L2 these route to a column-block whose width comes from a Measure-tier knob bounded by
the register file: `regs = (2·NC + 2)·(HALF ? 1 : 2)`. On AVX-512 that admits `NC = 8`
narrow accumulators — eight concurrent column streams, matching what AOCL's fused `zdotxf`
runs — and `zgemvT` gates at every size on Zen4. On AVX2 the same formula wants 18 vector
registers against the 16 available, so Zen3 keeps `NC = 4`: `zgemvT` 0.95–0.98 and `zgemvC`
0.94–0.96 vs AOCL at n=512…2048. This is a register-file limit.

Below L2 the choice is derived: while A is L2-resident the loop is FMA-latency-bound and
prefers fewer, wider accumulators (n=256: 1.15 wide against 1.04 narrow), so the wide arm
is used there on both ISAs.

### The BLAS-3 conversion gap

`gemm` pulls further ahead as `n` grows on all three boxes, while the routines built on the
same engine sit near AOCL at the sizes where `gemm` wins most:

| vs max(OpenBLAS, AOCL) | n=2048 | n=4096 |
|---|---|---|
| `gemm` — Zen4 / Zen3 / Zen5 | 1.150 / 1.150 / 1.168 | **1.252 / 1.280 / 1.308** |
| `syrk` | 0.955 / 0.963 / 0.978 | **0.937 / 0.968 / 0.953** |
| `syr2k` | 0.976 / 0.974 / 0.977 | 0.966 / 0.983 / 0.957 |

`syrk`, `syr2k`, `symm`, `trmm` and `trsm` all route their trailing updates through the same
`_gemm_core!` / `_microkernel_db!` engine, which is 25–31% faster than AOCL at n=4096. The
spread between the engine and the routines built on it appears on all three
microarchitectures.

`trsm` at mid-`n` is 0.941 on Zen4 at n=128. Fitting the leaf's rate as `1/GF = α + β/KC`
gives an asymptotic microkernel rate of 44.4 GF, above PureBLAS's own dgemm at 43.75. The
remainder is an 18.6% per-slab fixed cost at KC=128: scalar addressing is about 22% of the
slab's opcodes and vector moves about 24%, against ~3.2% of total leaf time for the two 8×8
transposes and ~2.8% for the back-substitution arithmetic.

`syrk`/`syr2k` at n=4096 show the same pattern on all three microarchitectures; `symm` ≥ 256
and `trsmR` ≥ 2048 miss on Zen4 and Zen3 but gate on Zen5.

`trmm`'s crossover between recursion-over-`gemm!` and the packed routine is derived as
`5·_GEMM_UNPACK_MAX ÷ 2`, separate from gemm's own unpacked/blocked cut.

## Real LAPACK

`potrf`/`geqrf`/`getrf`/`gesvd` gate on all three boxes, with geomeans of 1.25–1.52. The
small-n `potrf` work — block-small Cholesky plus a fused 12-accumulator `trsm`-R that does
the downdate and triangular solve in one register pass, in both the small-n and NB=128 panel
drivers — brings AVX2 `potrf` to BLASFEO parity, the MKL proxy: 0.91–1.04× its column-major
`dpotrf` at n≤224, 0.87–0.91× at n≥256, and 1.5–2.2× against OpenBLAS fleet-wide.

### Cholesky, upper triangle

`potrf` gates for both triangles. The upper path is a different route rather than a mirror
image: transpose into a padded scratch, factor with the gating lower kernels, transpose
back. The transpose reads the contiguous side of `A` and writes the strided side into the
non-power-of-two scratch, which avoids the L1 set aliasing that a raw power-of-two `lda`
(`lda·sizeof(T) % 4096 == 0`) causes when reading across a row.

The upper path clears both references at every size on Zen4 (worst 1.11 vs OpenBLAS, 1.03
vs AOCL) and on Zen3 (worst 1.06). The single residual is Zen5 n=2048 at 0.970.

Complex `zpotrfU` sits at 0.95 for `n ≥ 1024` on Zen4 and gates on Zen3. The two transposes
account for the gap; factoring the upper triangle natively is slower than the transpose
route at every size and type.

The base kernel stages its block through a contiguous scratch only when the leading
dimension is at the L1 way-stride (the byte-scaled test the padding helper derives), since
staging is an aliasing remedy: it is worth 2× at `lda` = 512 or 1024 and costs 1.6× at
`lda` = 520. The upper route hands it a view of a padded scratch whose leading dimension is
off the way-stride, so it does not stage there.

### Triangular solves and the narrow-B `trsm`

The gating band on the `getrs`/`potrs`/`trtrs` rows is for the factorizations. The solves
pass OpenBLAS and are below AOCL: `getrs` 0.93 geomean / 0.85 worst, `potrsL` 0.94 / 0.78,
`potrsU` 1.13 / 0.91, `trtrs` 1.07 / 0.88. `trsm` itself passes OpenBLAS (worst 1.18) and
reaches 0.90 worst against AOCL.

Three mechanisms shape `trsm` for narrow right-hand sides, such as `A \ b`:

1. The blocked setup, a triangular inverse of the diagonal blocks, costs `O(k·nb²)` and is
   amortized over B's columns, so it is not repaid for narrow B (at k=1024, 1123 µs at
   `nrhs=1` against 1197 µs at `nrhs=8`). Narrow B sweeps `trsv` per column, 2.9× faster
   than OpenBLAS's `trsm` on that shape. The blocked cost is `setup + nrhs·b` and the sweep
   cost is `nrhs·v`; all three terms scale as `k²`, so the crossover is independent of `k`.
2. `trsm` does not copy A into an odd-`ld` scratch when `stride(A,2)` is a power of two. The
   copy is `O(k²)` work, charged even to a single-column B, and across all sixteen
   combinations of side × uplo × transA × B-width it cost between 3% and 357% with no win.
3. The kernel processes B's columns in `W`-wide lanes, so a partial lane costs a full one:
   at k=512, `nrhs` = 1…7 cost 96/180/278/381/464/543/675 µs while `nrhs=8` costs 94 µs.
   A ragged B is widened into scratch before the solve, 2.9–6.8× faster at k=512.

`nrhs = 8` falls between the per-column sweep and the ragged-tail widening, and on Zen3
(`W=4`) is already two full lanes.

### Tridiagonal

`gtsv`, `gttrf`, `gttrs`, `pttrf`, `pttrs` and `ptsv` gate against `max(OpenBLAS, AOCL)` on
all three µarchs, every result bit-identical to the reference. Worst case vs AOCL: `gtsv`
1.20–1.22, `gttrf` 1.51–1.54, `gttrs` 1.03–1.06, `pttrf` 1.11–1.12, `ptsv` 1.04–1.05. Against
OpenBLAS the same ops run 1.31–1.57, and `pttrs` 1.67–1.73.

These are `O(n)` serial three-term recurrences, so the limit is a divide→multiply→subtract
latency chain (about 19.5 cyc/elem on Zen4) rather than flops. The kernels avoid four
costs, about 10 cyc/elem each: a live `fadd x, 0.0` on the real path of a complex-shaped
expression (LLVM folds it only under `nsz`, since `x + 0.0` is not an identity for
`x = -0.0`); re-reading a recurrence variable the previous iteration just stored; a
per-element inner loop with a runtime trip count; and an extra store stream, which is
instead done in a bulk pass. These are properties of the generated code and hold across
µarchs.

`pttrs` is 0.99 vs AOCL. Both libraries run at about 12.2 cyc/elem, the analytic bound: the
forward sweep's recurrence is multiply+subtract at roughly 6 cyc, and the backward sweep's
divide sits off the chain, since `B[i]/D[i]` does not depend on `B[i+1]`.

### Pivoted QR (`geqp3`)

Blocked, and gating on all three boxes (1.11 Zen3 / 1.02 Zen4 / 1.03 Zen5). The cost is
the panel's own per-column BLAS-2 calls rather than the trailing gemm. `src/lapack/laqps.jl`
(wired from `geqp3.jl`) reaches the kernels pointer-direct, uses a SIMD downdate in the
unblocked remainder, and routes the `laqps` gemv-T through the blocked kernel. See §5 of
[Tuning](tuning.md).

### Bunch–Kaufman (`sytrf`/`hetrf`)

All four variants are blocked: real-symmetric and complex-symmetric through a `dlasyf` port,
Hermitian through a separate `zlahef` port, both `uplo`. `zlahef` is deliberately not
`dlasyf` plus a few conjugations — it realifies the diagonal at points that have no symmetric
counterpart, and its 2×2 inverse is asymmetric in the conjugates, with the asymmetry flipping
between triangles.

Against AOCL on Zen4 the gate sweep reads 1.40 geomean / 0.99 worst (n=2048). On Zen3 both
references clear (1.34 / 1.04 vs OpenBLAS, 1.49 / 1.17 vs AOCL).

The panel width is `8·⌈√n/8⌉` clamped to [16,96] for real, a formula over the problem
size, times a measured multiplier for complex, because the complex optimum depends on the
microarchitecture (Zen4 selects 1, Zen3 selects 3) where the real one does not.

### Banded LU (`gbtrf`)

Blocked, as a port of `dgbtrf`, with the two corner blocks (A13/A31, whose parts fall outside
the stored `ldab` window) staged dense the way the reference does. Zen4 vs OpenBLAS at
`kl = ku = n/8` reads 1.49 geomean / 0.93 worst, and 1.19 / 0.72 vs AOCL; Zen3 clears
OpenBLAS outright at 1.41 / 1.16.

The single miss is n=128, i.e. `kl`=16. OpenBLAS is also unblocked at that width (its
ILAENV `nb`=64 exceeds `kl`, so `dgbtrf` takes the `dgbtf2` branch), so the cell compares
`_gbtf2!`'s rank-1 band update against `dger`; no `nb` in 2…16 lifts it past about 0.93.

Two knobs apply. The panel width is a formula over `kl` (`8·(1 + kl÷128)`), fitted to the
measured optimum at fourteen band widths on Zen4. The blocked-vs-unblocked floor is a
measured knob (Zen4 selects 16, Zen3 selects 24): at `kl`=16 blocking wins on Zen4 (0.93
against 0.796 unblocked) but loses on Zen3 (0.91 against ~1.18).

### Pivoted Cholesky (`pstrf`)

`pstrf` clears AOCL completely on both Zen4 and Zen5, both triangles, every size (Zen5 worst
1.20 for `uplo='L'`, 1.19 for `uplo='U'`). Against OpenBLAS it clears everywhere except a
narrow window: Zen4 n=48 at 0.943 and n=64 at 0.921. On Zen5 the window sits at small n:
`pstrfU` n=32 at 0.905, `pstrf` n=8 at 0.876 and `pstrfU` n=8 at 0.930.

The large-n wins come from batching the pivot row swaps per panel; the stride-`lda` swaps
are about 47% of the runtime.

### Packed Cholesky (`pptrf`)

Neither triangle clears both references, and they fail against different ones. `uplo='L'`
clears OpenBLAS on the Zen4 gate sweep (geomean 1.11, worst 1.04) but misses AOCL (1.17 /
0.93). `uplo='U'` is the mirror image: 3.30 / 1.43 vs AOCL, but 1.07 / 0.92 vs OpenBLAS.

AOCL's `dpptrf` `uplo='U'` is 6.0× slower than OpenBLAS's at n=1024 (175 281 µs against
29 297 µs), while on `dpotrf` the two are within 20%. The gate is `max(OpenBLAS, AOCL)`, so
for `uplo='U'` it equals OpenBLAS.

The `spr!` kernel ties or beats AOCL at every order; the lower path's deficit is per-call
overhead (the public entry plus a `SubArray` built per column). See §5.3 of
[Tuning](tuning.md).

### Banded Cholesky (`pbtrf`)

`pbtrf` gates fully on Zen4 (Float64, `kd` = 32…384, n ∈ {1024, 4096}, both triangles:
1.02–3.28× AOCL, 1.49–2.00× OpenBLAS) and beats OpenBLAS on all three µarchs, but does not
yet clear AOCL fleet-wide. The residuals are `uplo='U'` at mid bandwidth: Zen5 `kd`=128
and 256 at 0.989/0.969, and Zen3 `kd`=128/160/192 at 0.881–0.984, plus `uplo='L'` `kd`=160
and 192 at 0.959–0.995.

`uplo='U'` dispatches between two kernels at a measured bandwidth crossover: a
conj-transpose re-pack onto the much faster lower kernel for narrow bands, and a native
upper-storage port once the re-pack's diagonal walk starts to dominate. The panel width
likewise has two measured regimes; for narrow bands it is not clamped to `kd`, which would
collapse the in-band panel. See §5.2 and §5.3 of [Tuning](tuning.md).

### Symmetric / Hermitian eigensolver

With eigenvectors (`jobz='V'`) it clears both references on the Zen4 sweep: 1.32 / 1.25 vs
OpenBLAS, 1.36 / 1.19 vs AOCL. Values-only (`jobz='N'`) does not — 1.13 / 0.98 vs OpenBLAS,
though 1.31 / 1.14 vs AOCL — so the coverage row is below 1.0 on the strict worst-case rule,
driven by a single size.

Three Level-3 pieces get the vectors path there: the two-sided reduction (`sytrd`/`hetrd`)
is blocked `dlatrd` + `syr2k`/`her2k`; the eigenvector back-transform (`ormtr`/`unmtr`) uses
compact-WY block reflectors; and the divide-and-conquer solver (`stedc`) assembles
eigenvectors once, with no per-merge column copies, and combines survivors with the `dlaed3`
COLTYP two half-height gemms — exploiting the block-diagonal zero structure for roughly half
the combine flops, matching libFLAME.

## Complex

The complex surface is SIMD across all levels, in portable SIMD.jl kernels with no x86
intrinsics; the generic scalar path remains for AD.

**CL1** is at parity or better fleet-wide. `dznrm2` is 7–9× (the same scaled-accumulation
story as real `nrm2`) and `izamax` 1.2–1.8×. Residuals: `zaxpy` at the L3 edge (0.94–0.96)
and `zdotc`/`zdotu` on Zen5 at DRAM sizes (0.89–0.94, bandwidth).

**CL2** gates broadly on all three boxes. Remaining residuals cluster at n=1024 on the
AVX-512 boxes: `ztrsv` (0.948 Zen4, 0.936 Zen5) and `ztrmv` (0.948 Zen4), a coupled
upper/lower-triangular tradeoff, alongside the complex gemv trio `zgemvN`/`zgemvT`/`zgemvC`
(0.848–0.877 Zen4, 0.935–0.951 Zen5). `zgeru` dips at mid/large n (0.817 Zen4 at n=1024,
0.857 Zen5 at n=4096), and `zhemv` misses only on Zen3 at large n (0.919 at n=2048, near the
DRAM roofline) while gating 1.9–2.5× on both AVX-512 boxes.

**CL3.** `zgemm` beats OpenBLAS fleet-wide (geomean 1.26–1.40, Karatsuba 3M at mid/large n),
and the rank-k ops gate within a few percent.

### `ztrsmR` — codegen, not blocking

The register-tile leaf negates the B vector once per step rather than the scalar coefficient
between its load and its splat. Negating the scalar blocks both the `vfnmadd` opcode and
AVX-512's embedded broadcast `(mem){1to8}`, so LLVM emits `vmovsd` + `vxorpd` +
`vbroadcastsd` per coefficient: 96 instructions of coefficient preparation against 64 useful
FMAs. Negating B is exact, since `nswap(-v) == -nswap(v)`, and gives 1.96 instructions per
useful FMA against 2.95.

The cell fits `1/GF = α + β/n` with an 83.5 GF asymptote, a 14% per-call fixed cost. The
complex side-L slab compiles to the same code either way, since LLVM already chooses
`vfnmadd` there. Current residuals: Zen3 n=128 at 0.926 and Zen4 n≥512 at about 0.99.

### Complex `trmm` small-n

`bench/gate_gaps.jl` reports each cell's shortfall against its own round-to-round spread.
Small-n cells:

- `ztrmmR` n=32 on Zen3: 0.839 (16.3% gap, 0.047 spread).
- `ztrmm` n=128 on Zen3 vs AOCL: 0.917 (spread 0.003), on the packed path.
- `ztrmm` n=32 on Zen3: 9.5% shortfall against a 0.115 spread.
- `ztrsm` 0.89 at n=128, and a `zsymm`/`zhemm`/rank-2k small-n dip from
  materialize-plus-microkernel overhead on the small-n complex-L3 path.

Holding `k` at 32 and varying the number of columns of `B` separates per-call from
per-column cost, by fitting `1/GF = a·(1/c) + b`. At the gate shape `ztrmm` carries 15.9%
fixed per-call cost, while `zgemm` at the same `k` carries 0.7% and holds its rate flat to
within 0.8% across its sweep. The fixed cost of `trmm` is the O(k²) triangle materialize.

With the triangle amortized away, `trmm` costs 0.1535 µs per column against `gemm`'s 0.2037
for half the multiply-accumulates, 66% efficiency, set by the granularity of the K-TRIM
tiling in steady state.

### The 3M routing constant

Complex `gemm` and the rank-k routines use a Karatsuba-3M route on every SIMD width: three
real products on the split real/imaginary parts, 25% fewer flops than the direct four-FMA
complex kernel. The split/combine overhead is O(n²) against O(n²·k) of product, and the
size window bounds it.

The rank-k window's lower edge is an empirical bound: the crossover depends on the ratio of
the two complex microkernels' rates (latency-bound on AVX2, throughput-bound on AVX-512), so
no cache or ISA constant predicts it. The third Karatsuba panel is derived from the packed
panels (the complex pack already deinterleaves into two real panels and the third is one
add), and the combine happens per micro-tile into a small scratch instead of via n×n
buffers. The pack is O(n·k) and 3M packs three panels where the direct kernel packs two.
The crossover is about 112 on Zen3 and below 64 on Zen4; the shipped value is 128, where
fused-vs-packed measures 0.886/0.887 on Zen4 and 0.956/0.963 on Zen3.

At n = 32 and below, outside the window on every machine: `zsyr2k` 0.910 and `zher2k`
0.906 on Zen4, `zgemm` 0.902, and `ztrmm` 0.972. Complex rank-2k also has a second fence on
AVX2 (Zen3's `zsyr2k@128`) that a window change does not move.

### Complex `symm`/`hemm`

On Zen4 `zhemm` gates at every size from 32 up (1.004–1.012) and `zsymm`'s three remaining
shortfalls are each smaller than that cell's own round-to-round spread; on Zen3 both gate
across 128–2048 at 1.18–1.28. Complex `symm` and `hemm` run through the complex gemm packing
path with its overwrite-C (β=0) and α=1 store specializations and make no dense copy of the
symmetric operand; wrapper cost against a bare gemm of the same shape is
1.026/1.017/1.004/1.002 at n=128/256/512/1024.

Tiny n (n=8 and n=32, below the packing cut) uses a copy path, and real `symm` at n≥256
does not fold β=0 in its packed path.

### Complex LAPACK

`zpotrf` and `zgetrf` gate fleet-wide. `zgetrf`'s only residual is Zen3 n=256 at 0.94,
localized to PB's complex gemm at the trailing 208×208×48 shape — a gemm-kernel gap rather
than a getrf-structure one.

`zgeqrf` gates at every size fleet-wide (1.07–1.83). The complex trailing update mirrors the
real path (`herk` for VᴴV at half the flops, plus `trmm` for TᴴW), the reflector norm moved
from per-element `hypot` to SIMD `_nrm2`, the unblocked rank-2 panel runs while the matrix is
L3-resident, and the AVX2 trailing update is chunked to bound the Karatsuba-3M scratch below
½L3. The benchmark shape is square.

`zgesvd` — singular values only, against `zgesdd('N')` — gates at every size for real and
ComplexF64. It uses a blocked complex bidiagonalization (`zlabrd`/`zgebrd` port) and the
sqrt-free dqds recurrence (`dlasq1–6`) for the values path, as OpenBLAS's `gesdd('N')` does;
n=32 is about 1.07 for real and complex alike, since the bidiagonal is real. ComplexF32
small-n (n=32/48 ≈ 0.9) is below gate, a `cgebrd` limit.

## Per microarchitecture

Residuals differ per box, so the gate is per-machine rather than pooled. Current ratios are
in the generated tables.

**Zen4 (AVX-512, double-pumped).** Real BLAS-1/2 gate essentially
everywhere, and the residuals are the BLAS-3 set above: `trsm` at mid-n, `syrk` at n=4096,
`trmm` and `symm`. The complex residuals are the shared LAPACK gaps plus a handful of BLAS-2
cells — `zgeru`, `zgemvN` and `ztrsv`, all against AOCL rather than OpenBLAS.

**Zen5 (AVX-512, native 512-bit).** Residuals: `gemvN`, the deepest BLAS-2 miss on the
fleet, `ger`, and the complex pair `zgemvN`/`zgeru`, all at large n.

**Zen3 (AVX2).** 16 ymm registers against AVX-512's 32 zmm. The real
surface gates except the `trmm`/`trsm` worst sizes; complex carries the widest residual set
(`zdot`, `ztrmm` both sides, `ztrsm`, `zgetrf`). The `potrf` small-n work reaches BLASFEO
column-major parity at n≤224 (0.91–1.04×), and 1.5–2.2× vs OpenBLAS.

### Zen5's partial complex-L3 transfer

With 3M routing, the `symm`/`hemm`/`trsmR` family on Zen5 reaches the Zen4 level
(`zsymm` 1.170 against Zen4's 1.146; `zhemm` 1.153; `ztrsmR` 1.047), while `zgemm` and
`zsyrk` reach 0.996 and 0.969, against Zen4's 1.213 and 1.133.

The difference is not FMA throughput: using OpenBLAS's classical gemm as the throughput
probe (Strassen–Winograd makes `2n³/t` overstate the hardware FMA rate for PureBLAS), all
three boxes sustain 6.84, 7.48 and 6.89 F64 FMA lanes per cycle on Zen3, Zen4 and Zen5, an
8-lane ceiling. Zen5 has the same lanes per cycle at a lower clock, giving it the lowest
F64 peak (31.7 GF against Zen4's 44.9 and Zen3's 58.9).

## vs AOCL — the residuals

PureBLAS matches or beats AMD's own library on gemm and every LAPACK factorization, real and
complex, by 5–80%. PB/AOCL at mid/large n (>1 means PureBLAS is faster; Zen4,
single-thread), with PB/OpenBLAS alongside for context:

| op | PB / OpenBLAS | PB / AOCL |
|---|---|---|
| gemm    | 1.05–1.11 | 1.08–1.24 |
| potrf   | 1.16–1.28 | 1.12–1.20 |
| geqrf   | 1.63–1.80 | 1.53–1.70 |
| getrf   | 1.14–2.24 | 1.59–1.78 |
| gtsv    | 1.41–1.43 | 1.20–1.22 |
| gttrf   | 1.53–1.57 | 1.51–1.54 |
| pttrf   | 1.11–1.13 | 1.11–1.12 |
| ptsv    | 1.31–1.33 | 1.04–1.05 |
| **pttrs** | 1.67–1.73 | **0.99** (shared chain bound) |
| **trsm** (side-L)  | 1.13–2.73 | **0.93–1.07** |
| **trsmR** (side-R) | 1.03–2.29 | 0.97–1.73     |

Against AOCL, side-L `trsm` at mid-n has worst size 0.92–0.97. The fused back-substitution's
latency chain runs at about 2 IPC where BLIS's hand-scheduled assembly hides it; AOCL's own
packed-triangle structure in portable SIMD.jl reaches the same ~0.95.

Side-R `trsmR`, the potrf/getrf panel shape, routes both `transA` through the fused leaf via
the reflection identity Ã = J·Aᵀ·J. Its AVX2 worst cell is 0.917. At `transA='T'` the
reflection branch does not fire, so A reaches the leaf verbatim at the caller's `lda`; for a
power-of-two square operand at k=128 the 1024-byte column stride is a quarter L1 way period.
Padding A into an odd-`ld` scratch recovers 11.5–15.1% at the leaf. The pad is applied only
when the leaf re-reads A, that is, when it spills (AVX2's 16 ymm, not AVX-512's 32 zmm);
without spilling the pad is null at n≥512 and 4.9% slower at n=128. Zen4 therefore never
pads; its worst size is about 0.95 at n=2048.

## Where the misses are

36 of the 83 measured rows clear `≥ max(OpenBLAS, AOCL)` at every size. The rest miss
somewhere, usually narrowly — 0.9–0.99 at one or two sizes, often the smallest, where
per-call overhead dominates and the measurement is least stable.

The per-routine worst cells are in
[`bench/gen_table.md`](https://github.com/el-oso/PureBLAS.jl/blob/master/bench/gen_table.md)
and
[`bench/gen_table_aocl.md`](https://github.com/el-oso/PureBLAS.jl/blob/master/bench/gen_table_aocl.md),
and `bench/gate_gaps.jl` prints each shortfall against that cell's own round-to-round
spread.

