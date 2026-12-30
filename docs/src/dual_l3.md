# Dual numbers: BLAS-3

Companion to `dual.md` and `dual_l2.md`. Citations are into `src/gemm.jl` and `src/level3.jl`.

## 1. The shape of the level: ride the REAL kernels through planar splits

For a dual product `(A_v + A_p ε)(B_v + B_p ε)`:

```
C_v = A_v·B_v                 C_p = A_v·B_p + A_p·B_v          (A_p·B_p is ε² and is never formed)
```

Three real products of the value/partial **planes**. This is exactly the structure PureBLAS already has for
complex "3M" (`_gemm_3m!` `gemm.jl:2649`): split each operand into planes with one O(n²) pass
(`_split3!` `:2549`), run three real gemms through `_gemm_real_dims!` (`:2629`, the real
unpacked/blocked dispatch on `PtrMatrix` views of a persistent pool, `_gemm_3m_scratch` `workspace.jl:164`),
and recombine (`_combine3!` `:2595`). The differences for dual are all simplifications:

| | complex Karatsuba-3M | dual |
|---|---|---|
| split outputs per operand | 3 planes (re, im, re+im) | **2** (value, partial) |
| real products | 3 (`Ar·Br`, `Ai·Bi`, `(Ar+Ai)(Br+Bi)`) | **3** (`Av·Bv`, `Av·Bp`, `Ap·Bv`) |
| combine | `Cr = P1−P2`, `Ci = P3−P1−P2` — **cancellation**, the reason 3M is windowed | `Cv = P1`, `Cp = P2 + P3` — a plain sum, no cancellation |
| scratch | 9 buffers | 6 (or 5, accumulating `P3` into `P2` with β=1) |

So dual gemm does the same three real products as the complex twin's 3M route, with less O(n²) traffic and
no numerical reason for a window. Complex gemm is 4 real products (non-3M) or 3 (3M); dual is 3.

There is no dual microkernel and there are no pair pack buffers. Tagging the complex microkernel
(`_cmplx_kernel_body`, `gemm.jl:1640`, which packs planar and holds two accumulators per cell) would keep
the same tile and drop one of the four FMAs, but would put dual on the complex blocked driver and off
Strassen.

## 2. Per-op decisions

### 2.1 gemm — rides the real gemm; three products, one split, one combine

```
split:   A → (A_v, A_p)    B → (B_v, B_p)                 raw pair reads, planar writes; `_split2!`, mirror of `_split3!` minus the sum plane
P1 = A_v·B_v                                               _gemm_real_dims!(tA, tB, …, 1, 0, A_v, B_v, P1)
P2 = A_v·B_p ;  P2 += A_p·B_v                              second call with β = 1 (accumulate in gemm's own epilogue)
combine: C_v = α_v P1 + β_v C_v
         C_p = α_v P2 + α_p P1 + β_v C_p + β_p C_v(old)    elementwise pass over interleaved C, β=0 ⇒ overwrite; mirror of `_combine3!`
```

Routing: a new branch in `_gemm_core!` (`gemm.jl:2841`) between the complex branch (`:2924`) and the generic
fallback (`:2971`): `_pairT(T) && _strided1(C) && _strided1(A) && _strided1(B)` → `_gemm_dual3!`. `tA/tB`
pass through to the real sub-gemms exactly as 3M does; `cA/cB` are dropped (conjugation is the identity on
`Dual <: Real`, `dual_l2.md` §4.2). The existing α==0 quick-return is deliberately **not** widened to dual
(`:2848-2852` explains why: `Dual(0, p)` has `iszero == true` and a live derivative) — the combine multiplies
by both parts, so `α = Dual(0, p)` is correct by construction. Scratch: the same `_gemm_3m_scratch` pool,
indices 1,2,4,5,7,8. Nothing complex is touched; **complex byte-identity is trivially satisfied**.

There is no upper window (the complex `_CGEMM_3M_MAX = 2048`, `:1488`, exists relative to the 4-product
kernel; dual has none). The route is taken above `_fh_cgemm_tiny()` (= 6), the complex floor. The
split/combine is O(n²) against O(n³): 6% of the FMA count at n=32 and 1.5% at n=128. There is no k floor.

### 2.2 syrk / herk — real syrk + real syr2k

`C = α·A·Aᵀ + β·C` with `A = A_v + A_p ε`: value `A_v A_vᵀ`, partial `A_v A_pᵀ + A_p A_vᵀ` — the second
is **exactly `syr2k(A_v, A_p)`**. So: `P1 = syrk(A_v)`, `S2 = syr2k(A_v, A_p)` (both real, both triangular,
`syrk!` `level3.jl:6283`, `syr2k!` `:7042`), then the triangular combine
`C_v = α_v P1 + β_v C_v`, `C_p = α_v S2 + α_p P1 + β_v C_p + β_p C_v(old)` over the stored triangle (mirror of
`_combine3_tri!` `:5512`). `trans='T'` passes through. `herk` on dual collapses to syrk (α, β real by its
contract; conjugation identity) — same reasoning as hemv → symv. One half-product more than a real syrk and
the same three half-products as the complex 3M syrk (`_ctrk_3m_ok` `:5505`).

### 2.3 trmm — three real trmms

`B := α·op(A)·B`, A triangular, `B = B_v + B_p ε`:

```
B_p ← trmm(A_v, B_p) + trmm(A_p°, B_v(old))      A_p° = A_p with its diagonal zeroed when diag='U'; non-unit uses A_p's diagonal as is
B_v ← trmm(A_v, B_v)                              computed AFTER B_p, which needs the old B_v
```

Three real trmms on planar scratch (the second is `diag='N'` on `A_p°`, since the partial of a unit diagonal
is 0 — the only subtlety on this op, and it is handled by zeroing a diagonal in a private plane). `side`,
`uplo`, `transA` pass through to the real `_trmm!` (`level3.jl:1020`). α applied in the combine, as gemm.
The complex twin's own tiny-k arms (`_trmm_cmplx_small_L!` `:395` etc.) are irrelevant here.

### 2.4 trsm — two real trsms and one real trmm; **no dual division**

Solve `op(A)·X = B` (side L; side R is the mirror). `(A_v + A_p ε)(X_v + X_p ε) = B_v + B_p ε` gives

```
A_v X_v = B_v                  →  X_v = trsm(A_v, B_v)
A_v X_p = B_p − A_p X_v        →  R   = B_p − trmm(A_p°, X_v);   X_p = trsm(A_v, R)
```

This lands entirely on real kernels: the division
by the dual diagonal is never performed — it is replaced by a second real solve with the same `A_v`. Cost:
2 real trsms + 1 real trmm (+ α combine), against the complex twin's 4 real-equivalent products in its
recursive/gemm-blocked split (`level3.jl:4048`). `diag='U'` is not a special case here either. Numerically
the partial inherits the real trsm's conditioning twice (the second solve's right-hand side is a residual of
the first) — the same as ForwardDiff's own `\` on a dual matrix, which does exactly this.

### 2.5 symm / hemm / syr2k / her2k — same pattern, listed for completeness, after the four above

* symm: `_split3_sym!` (`gemm.jl:2569`, `herm=false`) already reflects a stored triangle into full planes; dual
  symm is three real gemms on (`A_v`, `A_p`) × (`B_v`, `B_p`), the mirror of `_hemm_3m_L!` (`:2681`).
  hemm collapses to symm.
* syr2k: `C = α(ABᵀ + BAᵀ)`: value `syr2k(A_v, B_v)`, partial `syr2k(A_v, B_p) + syr2k(A_p, B_v)`. her2k
  collapses.

### 2.6 What every L3 op shares

One `_split2!` (raw pair → two planes, r×c, column stride honoured; `_split3!` minus the sum stream, ~10
lines), one interleaved `_combine_dual!` per shape class (full, triangular; dual α, β applied through
`_parts`), scratch from the existing per-real-type pool. Zero new SIMD code. Zero complex code touched.

## 3. The design questions, explicitly

* **Do the pack buffers hold pairs? What happens to register blocking?** They do not: the split happens
  *before* the real gemm, whose pack buffers, `_MR×_NR` tile and accumulators are untouched and real. There
  is no pair in any register on the L3 path. (For the record, the rejected tagged-complex alternative would
  also be planar — `_pack_A_cmplx!` splits re/im — and would keep complex's 2 accumulators per cell, so it
  would not spill *more* than complex; it would just be on the slower driver.)
* **trsm division:** §2.4 — eliminated, not vectorised.
* **hemm / herk / her2k on dual:** collapse to the symmetric op (identity conjugation; `dual_l2.md` §4.2).

## 4. Notes on the route

* **Conjugation.** `gemm!(…, transA='C')` on duals gives the transpose; `cA/cB` are ignored.
* **Thin k.** The split moves `2(mk + kn)` elements and the combine `2mn`, so at small k the O(n²) passes
  are of the same order as the work. There is no k floor.
* **Strassen.** The sub-gemms run the classical route (`_STR_OFF`) on one thread; they do not take
  Strassen.
* **Small n.** The complex twins' tiny-k trmm/trsm arms (`_trmm_cmplx_small_L!` `:395`, the gemmtrsm leaf
  `:4048`) have no dual counterpart at n ≤ 48.
* **Correctness tests.** Dual gemm/syrk/trmm/trsm against the generic loop on awkward `(m, n, k)`, all
  `trans`/`side`/`uplo`/`diag`, dual α with zero value, β = 0/1/dual; `ForwardDiff.jacobian` of `A*B`,
  `A\B`; the ε²-leak test (`A_p`, `B_p ~ 1e155`: `A_p·B_p` never forms, so the value is exactly the real
  product and the partial finite).

## Measured

### gemm (Zen3, median of 4 rounds, plots.jl's CL3 regime)

zgemm ÷ dual on identical bytes, with dgemm for scale:

| n | dual ms | zgemm ms | dgemm ms | zgemm/dual | dual/(3·dgemm) |
|---|---|---|---|---|---|
| 8 | 0.0004 | 0.0001 | 0.0001 | 0.35 | 1.39 |
| 16 | 0.001 | 0.001 | 0.000 | 0.70 | 1.31 |
| 32 | 0.006 | 0.006 | 0.002 | 0.96 | 1.15 |
| 48 | 0.015 | 0.016 | 0.004 | 1.05 | 1.19 |
| 128 | 0.265 | 0.268 | 0.080 | 1.01 | 1.11 |
| 512 | 16.6 | 16.0 | 5.10 | 0.96 | 1.09 |
| 1024 | 117.9 | 124.3 | 37.3 | 1.05 | 1.06 |
| 2048 | 834 | 977 | 272 | **1.17** | 1.02 |

Dual is at or above zgemm from n = 48. The table was measured when the dual sub-gemms took Strassen at
n = 2048; they now run classically, so the 2048 row has to be measured again. The `dual/(3·dgemm)` column is the O(n²) overhead share:
2–15 %, shrinking with n.

Thin k, m = n = 1024: dual beats the generic loop at every k (1.5× at k = 1, 7.7× at k = 32) and beats
zgemm from k = 16; below that the O(n²) planes are not amortised (0.44 at k = 1).

### Scratch

Peak scratch is 6 planes: `A_v, A_p` (m×k), `B_v, B_p` (k×n), `P1, P2` (m×n) — for square n exactly `6n²`
reals, twice the byte size of the three dual operands, from the same grow-only pool as complex 3M (slots
1,2 / 4,5 / 7,8 of `_gemm_3m_scratch`). At n = 4096 Float64 that is 805 MB. The pool never shrinks, and
the split is not paneled.

### The compositions (Zen3, complex twin ÷ dual, side L, median of 6)

| op | n=32 | n=128 | n=512 | n=1024 |
|---|---|---|---|---|
| syrk (real syrk + real syr2k) | 0.88 | 1.17 | 1.14 | 1.17 |
| trmm (three real trmms) | 0.81 | 0.98 | 1.04 | 1.00 |
| trsm (two real trsms + one trmm; no dual division) | 0.82 | 1.07 | 1.06 | 1.04 |

At n = 32 the complex twins' tiny-k arms (`_trmm_cmplx_small_*`, the gemmtrsm leaf) have no dual counterpart
and the three entries cost more than the work. From 128 the compositions sit at or above
the twin. `herk` routes to `syrk` on a Dual (identity conjugation; `trans='C'` → `'T'`), the same decision as
`hemv → symv` and `dotc == dotu`. Correctness: `bench/probes/dual_l3_check.jl` — every uplo/trans/side/diag,
n ∈ {1,3,8,17,64,129,257} × k ∈ {1,5,32,130}, both real types, dual α and a zero-value β, plus a
`ForwardDiff.derivative` through `trsm!` against `−L⁻¹ dL L⁻¹ B`; the same in
`test/dual_tests.jl` ("Dual L3: syrk/herk/trmm/trsm compositions …").

### What the L3 route never touches

No complex function changed on L3. The additions are `_split2!`, `_combine_dual!`, `_combine_dual_tri!`,
`_zero_diag!`, `_copy_plane!`, the four drivers (`_gemm_dual3!`, `_syrk_dual!`, `_trmm_dual!`, `_trsm_dual!`)
and one branch in each of `gemm!`, `syrk!`, `herk!`, `trmm!`, `trsm!` behind `_pairT`, which is `false` for
every type in the main env — so the branches fold away without ForwardDiff and the `--trim` build is unaffected.
