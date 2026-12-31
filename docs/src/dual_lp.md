# Dual numbers: LAPACK

Companion to [`dual.md`](dual.md) (BLAS-1), [`dual_l2.md`](dual_l2.md) and [`dual_l3.md`](dual_l3.md).

Each LAPACK kernel is one implementation generic over `T<:Number`, and a LAPACK routine is mostly a
driver over BLAS-2/BLAS-3 calls, so the factorizations use the dual L2/L3 kernels without dual-specific
code.

## 1. Correctness

`bench/probes/dual_lapack_triage.jl`, n=32, `Dual{Nothing,Float64,1}`, compared against
LinearAlgebra's generic factorization on **both value and partial** — a routine that is right on the
value alone has lost the derivative, which is the entire point.

| routine | status | max |Δvalue| | max |Δpartial| |
|---|---|---|---|
| `potrf` | OK | 0.0 | 0.0 |
| `getrf` | OK | 0.0 | 2.2e-16 |
| `geqrf` | OK | 3.6e-15 | 2.8e-14 |
| `getrs` | OK | 6.9e-18 | 2.8e-17 |
| `potrs` | OK | 1.7e-17 | 1.9e-17 |
| `trtrs` | OK | 1.4e-17 | 5.6e-17 |
| `trtri` | OK | 1.7e-18 | 1.1e-18 |
| `potri` | OK | 1.4e-17 | 5.2e-18 |
| `sytrf` | runs | no generic oracle compared |
| `pstrf` | OK | — |
| `gesvd` (values) | OK | returns `Vector{Dual}` |
| `_syev!` | OK | eigenvalues 1.7e-13, **derivatives 1.7e-12** vs `ForwardDiff.derivative` |
| `gesvd` (vectors) | **ArgumentError** | gated to Float64/complex by design (`svd.jl:1656`) |
| `geqp3` | **MethodError** | genuinely gated: both methods are `where {T <: BlasFloat}` |

Signatures: `pstrf!` is `(A, piv, tol::Real; uplo)` with no type restriction, `_syev!` is
`(jobz::Char, uplo::Char, A)`, and `geqp3!` is the one type gate (`where {T <: BlasFloat}` on both methods).

`getrf`'s partial at 2.2e-16 is the one to notice: **pivoting already selects on |value|**, because
`_l1v` (`core.jl`) exists precisely so `iamax` does not break value ties on the derivative. Had it
compared `_l1` on duals, ForwardDiff's lexicographic `isless` would have made the pivot sequence
depend on the seed direction.

## 2. Performance

`bench/probes/dual_lapack_perf.jl`. Reference = LinearAlgebra's generic factorization (what a
ForwardDiff user gets without PureBLAS), Chairmarks median, fresh operand per sample. PB / generic at
n=64 and n=256: potrf 2.00 / 5.46, getrf 1.93 / 5.15, geqrf 1.65 / 2.73, trtri 9.40 / 17.9, potri 7.44 / 17.0.
All five ratios rise with n, as a blocked BLAS-3 trailing update amortizes.

## 3. Unsupported

| gap | note |
|---|---|
| `geqp3` on `Dual` | type gate: both methods are `where {T <: BlasFloat}` |
| `gesvd` singular **vectors** | needs generic `orgbr` + vector-carrying `bdsqr`; values work |

## 4. Seed independence

`<` on a `Dual` compares lexicographically on (value, partial). Every routine that **branches on a
comparison** can therefore take a different branch depending on the seed direction, producing a
factorization that is correct-looking and whose derivative is wrong — and no ordinary correctness
test detects it, because any single seed is self-consistent.

`sytrf`/`hetrf`, `gbtrf`, `gttrf` and `gtsv` choose pivots from the magnitudes of the values alone, so
their pivoting cannot depend on the seed. A pivot whose value is zero is reported as singular (`sytrf`
and `gbtrf` through `info`, `gtsv`/`gttrf` by `SingularException`) and as not positive definite by
`pbtrf`, `pptrf` and `pttrf`, whatever its partials.

`bench/probes/dual_seed_independence.jl` holds the value plane fixed, varies only the partial plane,
and asserts the value part of the output is bit-identical. It is clean for everything that dispatches:

| routine | |
|---|---|
| `potrf` `getrf` `geqrf` `trtri` `potri` `sytrf` | seed-independent |
| `getrf` **pivot sequence** (`ipiv`) | bit-identical across seeds |
| **`pstrf`** — rank, pivots AND values | bit-identical across seeds (`dual_seed_pstrf.jl`) |
| **`gesvd`** singular values | bit-identical across seeds |
| **`_syev!`** eigenvalues | bit-identical across seeds (`syev_dual_verify.jl`) |
| `geqp3` | untestable: it does not accept duals |

`pstrf` terminates on a rank criterion: rank 48 vs 48, pivots and values are identical under two
unrelated seed directions. `_syev!` is the one iterative routine on dual dispatch; its convergence
test is seed-independent because the value plane is bit-identical.

## 5. `geqrf`

The Float64 blocked compact-WY driver is the one `geqrf!` for every `T<:Real` (`qr.jl`): `one(T)`/`zero(T)`,
the panel width from `_qr_nb(T, m, n)` — the L2-residency ramp with the byte term `sizeof(T)`, so a
16-byte `Dual` spills at half the m·n a Float64 does — the skinny unpacked `W = Vᵀ·C` gated on
`T <: BlasReal` with its criterion spelled in bytes (`2·pb·mp·sizeof(T) ≤ L2`), and a per-call
workspace for the non-Float64 reals beside the owned Float64 pool. On a `Dual` the trailing
`syrk!`/`trmm!`/`gemm!` are the planar compositions of `dual_l3.md`; the panel is the generic dgeqr2
(`_larfg!` + `_house_left!`, which has a pair arm on the tagged dot/axpy). Float32 and BigFloat use the
same driver.

Zen3 (core 6, freq-locked), `bench/probes/dual_geqrf_check.jl`, Chairmarks median of 24, fresh operand
per sample, PB / LinearAlgebra generic:

| n | PB / generic |
|---|---|
| 64 | **1.67** |
| 128 | **2.56** |
| 256 | **2.75** |

The Float64 control is 2.04×. Seed independence (`dual_seed_independence.jl`, N=48, above
`_QR_UNBLK_MAX`) holds on the blocked path. With the tagged panel, unblocked beats blocked to n≈48–56 on
Zen3 (n=32 panel 13.8 µs), past the shared `_QR_UNBLK_MAX = 32`.

`geqrf!` returns the stored reflectors and `τ` (on a `Dual`, their partials `v̇_k`, `τ̇_k`), which depend
on the partially reduced matrix `H_{k-1}⋯H_1 A`, so they come from the forward recursion rather than a
closed form for `Ṙ` and `Q̇`. The `ormqr` term of a closed-form route (the unblocked dorm2r, ~2× the flops
of the QR itself) makes it 0.88× to 0.99× of the forward recursion before any reflector recovery:

| n | (a) dual geqrf | = panel + trailing | (b) bound: F64 qr + ormqr + trsm + trmm | (a)/(b) |
|---|---|---|---|---|
| 128 | 539 µs | 204 (38 %) + 335 (62 %) | 113 + 324 + 54 + 55 = 546 µs | 0.99 |
| 256 | 3626 µs | 1615 (45 %) + 2011 (55 %) | 689 + 2621 + 440 + 386 = 4136 µs | **0.88** |

(`bench/probes/dual_qr_b_accounting.jl`, Zen3, median of 24.)

## 6. `_syev!`

`_sytrd_lower!` and `_syev!` are `where {T <: Real}` and generic throughout. The scratch `_trdws` has a
const owned pool per `BlasFloat` and a generic `_TRDWork{T, real(T)}()` fallback for other types.

Verified (n=32, `Dual{Nothing,Float64,1}`):

| | |
|---|---|
| eigenvalues vs `eigvals` | 1.7e-13 |
| **derivatives vs `ForwardDiff.derivative`** | **1.7e-12** (against a derivative magnitude of 2.14, so not vacuous) |
| seed-independent | yes |

`_sytrd_nb(::Type{T}, n) = _qr_nb(T, n, n)` sizes the panel by `sizeof(T)`; the 2-arg form is kept for
existing callers. The complex `_hetrd!` call site uses the Float64-sized width
`clamp(8 · cld(m·n·sizeof(T), L2), 8, 32)`; sizing it by `sizeof(T)` would change the width at 23 of 74
sizes from n=272 up (n=32:16:1200, Zen4).

### 6.1 Reference

DLP `dsyev1` reference time (µs, Zen3, `bench/probes/dual_syev_decomp.jl`, Chairmarks median of 10, fresh
SPD operand per sample, one call per sample). The reference `eigvals(Symmetric{Dual})` dispatches to
ForwardDiff's own `_eigvals`: `eigen` of the VALUE plane through LAPACK, then `diag(Q' * A_p * Q)` as
two full gemms.

| n | path | ref | `_syev!` | `_sytrd_lower!` | `_sytd2_lower!` | `_sterf!` | n × `symv!` |
|---|---|---|---|---|---|---|---|
| 32 | unblocked (nb=16, nx=32) | 102 | 48 | 21 | 21 | 25 | 10 |
| 128 | blocked | 1724 | 1713 | 1373 | 1069 | 326 | 512 |
| 256 | blocked | 8246 | 12077 | **10837** | 8556 | 1232 | 4105 |

This is the dual-arithmetic route; the planar route below replaces it.

### 6.2 Planar `_syev!`

**Planar `_syev!` for pair types** (`_syev_pair!`, eigen.jl; routed from `_syev!` on `_pairT(T) && _strided1(A)`):
split A into (A_v, A_p); `_syev!('V', uplo, A_v)` on the real driver; `B = A_p·Q` by one real `symm!` (reads
only the `uplo` triangle — the same contract A has); `λ_p[i] = q_iᵀ b_i` (n dots). For `'V'`, `C = Qᵀ B`,
`S_ij = C_ij/(λ_j − λ_i)`, `Q_p = Q·S` (two more real gemms). **Degenerate clusters** — eigenvalues closer than
`n·eps·max|λ|`, the value-plane solver's own resolution — take the projected block: `M = Q_cᵀ A_p Q_c`, its
ascending eigenvalues are the derivatives of the ascending branches (degenerate perturbation theory, verified
against a one-sided finite difference to 1e-6), and for `'V'` the cluster's columns of Q are rotated onto M's
eigenvectors with S zero inside the cluster. The test covers the cluster case against the block formula. Simple eigenvalues match ForwardDiff to
1e-13 (values and partials), eigenvector partials to 1e-12–1e-10.

`_house_left!` (svd.jl) has a pair arm on `_dot_pair_simd` / `_axpy_pair_simd!`, the same dot+axpy shape
as the BlasReal arm. `bench/probes/dual_qr32.jl`: unblocked 3.1 / 7.2 / 13.8 / 23.1 / 36.6 / 79.4 µs vs
blocked 28.3 / 39.1 / 73.7 at n=40/48/64.

### 6.3 Ratios (Zen3, core 6, freq-locked; `bench/probes/dual_lp_ratios.jl`, both arms same run)

| n | `dsyev1` | `dgeqrf1` |
|---|---|---|
| 32 | **1.89** | **2.10** |
| 50 | **1.84** | **1.90** |
| 100 | **1.81** | **2.96** |
| 128 | **1.77** | **3.47** |
| 256 | **1.96** | **4.14** |

`dsyev1` is flat at ~1.8; the ratio is PB's real `syev 'V'` + `symm` against OpenBLAS's `syevr` + two
gemms. For `jobz='V'` (`dual_syev_v_ratio.jl`, vs ForwardDiff's `eigen(Symmetric{Dual})`): **1.77 / 1.64 /
1.29 / 1.63 / 1.43** at n=32/50/100/128/256.

### 6.4 The `!` contract

`test/noalloc_table.jl` measures every public `!` function on dual numbers with one and three partials
(second and third call, n = 5, 40 and 150): all that accept them read 0 B. `geqrf!` runs the blocked loop `_geqrf_wy!` over a
supplied workspace: Float64 uses the owned pool, every other `T` borrows inside a `@scope`. In
`_sytrd_lower!` non-BlasReal reals borrow `W`/`tmp` (`_sytrd_blocked!`). Both `_sytd2_lower!` and
`_hetd2_lower!` borrow their `v`/`w` scratch from the arena inside the leaf: 0 B on Float64, ComplexF64
and Dual, spectrum residual ≤ 3.3e-15, `syev` speed unchanged (published 1.41 → 1.40 / 1.46 → 1.46 /
1.34 → 1.34).

`dual_qr_native.jl` and `dual_syev_native.jl` give byte-identical or same-count, same-multiset code for
every instantiation of the edited functions; the large drivers' frame layout varies per process.

## 7. Fleet result

### 7.1 The DLP/DL3 gate

Measured on the fleet under a verified lock (2794 / 3674 / 1972 MHz achieved under load), `arms=pb,generic`
so both arms are recorded in the same run. Geomean (worst cell):

| row | Zen3 | Zen4 | Zen5 |
|---|---|---|---|
| `dsyev1` | 1.15 (0.67) → **1.85 (1.69)** | 1.12 (0.66) → **1.92 (1.75)** | 1.13 (0.69) → **1.97 (1.72)** |
| `dgeqrf1` | 2.08 (0.87) → **3.11 (2.09)** | 2.16 (0.82) → **2.69 (1.82)** | 2.24 (0.79) → **2.78 (1.77)** |
| `dgemm1` | 8.21 (1.85) → 8.29 (1.87) | 8.13 (2.33) → 8.33 (2.31) | 7.61 (2.32) → 7.70 (2.49) |

`dsyev1` per cell is flat in n on every box: 1.88/1.86/1.85/1.80/1.69 (Zen3), 1.96/1.90/1.96/1.92/1.75
(Zen4), 2.00/1.97/2.03/1.88/1.72 (Zen5) at n = 32/50/100/128/256. No dual cell on any box is below gate.

### 7.2 Dual `gemm!` allocation

Dual `gemm!` allocates 0 B per call at steady state. The Strassen scratch (`_str_like`) matches the
operand container: `Matrix` operands give `Matrix` quadrants and `PtrMatrix` planes give `PtrMatrix`
quadrants, so one signature serves every recursion level. (`_gemm_dual3!` passes `PtrMatrix` planes.)
Mixing the two costs 448 B per plane product at n=512 and 1792 B at n=1024:

| n | `_strassen_depth` | Matrix handles | PtrMatrix handles |
|---|---|---|---|
| 512 | 2 | 0 B | 448 B |
| 1024 | 3 | 0 B | 1792 B |

Dual gemm time on Zen3, PB arm only:

| n | time |
|---|---|
| 256 | 2.003 ms |
| 512 | 14.936 ms |
| 1024 | 114.997 ms |
| 2048 | 830.27 ms |

The Float64 `_strassen_rec!` for `Matrix` arguments is 18478 instructions with the same opcode multiset.

`gemm!`, `syrk!` and `trmm!` do not carry a static `@test_noalloc` on any element type: AllocCheck
counts the lazily sized `Vector{Matrix}` pool of `_strassen_lvl_scratch` even where it is runtime-dead.
Their allocation test is a warmed runtime assertion.
