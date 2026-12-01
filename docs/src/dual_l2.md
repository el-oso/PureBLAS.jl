# Dual numbers: BLAS-2

Companion to `dual.md` (BLAS-1) and `dual_l3.md`. Line citations are into `src/level2.jl` and
`src/simd_kernels.jl`.

## 1. The one decision that shapes the level: interleaved tags, not planar splits

BLAS-3 (see `dual_l3.md`) rides the real kernels by splitting each operand into value/partial planes once
(O(n²)) and running three real products (O(n³)). That does **not** transfer to BLAS-2: a gemv reads A once,
16 B per element, and is bandwidth-bound; a planar split reads 16 B and writes 16 B per element, and the three
real gemvs then read 8 B each — 56 B per element against 16. So BLAS-2 keeps the operands interleaved and
**tags the complex kernels**, exactly as
`dot`/`axpy`/`scal` were tagged in BLAS-1 (`_pair_shuf`/`_pair_sgn`, `simd_kernels.jl:65-67`).

The dual multiply in interleaved form, with `a = [a_v, a_p]` a vector of pairs and `c = c_v + c_p ε` a scalar:

```
(c·a)_v = c_v·a_v                 (c·a)_p = c_v·a_p + c_p·a_v
```

which is `muladd(a, [c_v,c_v,…], ·)` (both lanes) followed by `muladd(dupEven(a), [0, c_p, …], ·)`, the same two
FMAs and one shuffle as complex — differing only in the shuffle pattern and the sign/zero vector. Every L2 body
below is one of three shapes: an **axpy** (ger, gemvN's inner update, trmv/trsv columns), a **dot** (gemvT,
trmv/trsv transposed columns), or a **fused dot+axpy** (hemv). The first two are already-solved tags.

## 2. Per-op decisions

| op | decision | complex scaffolding it rides | what is algebra-specific |
|---|---|---|---|
| gemvN | **tagged** | `_gemv_n_ri_panel!` `level2.jl:1404`, drivers `:1532/:1604/:1619` | hoisted scalar `cr`; one in-loop shuffle (new pattern, §2.1) |
| gemvT | **tagged, epilogue only** | `_gemv_tc_block_cmplx!` `:1728`, drivers `:1812/:1837` | the fold (as `_dot_pair_simd`, `simd_kernels.jl:755-765`) |
| gemvC | **routes to gemvT** | — | conj is the identity on `Dual <: Real` (§4.2) |
| ger / geru / gerc | **tagged** | `_ger_panel_cmplx!` `:2211`, per-column arm `:2364` (already-tagged axpy bodies) | `_pair_shuf`/`_pair_sgn`, the scalar tail |
| trmv | **rides the tagged gemv/axpy/dot** | drivers `_trmv_cmplx!` `:3917`, `_trmv_cmplx_blk!` `:4040` | nothing in SIMD; diagonal product is scalar generic `*` |
| trsv | **rides the tagged gemv/axpy/dot + own scalar reciprocal** | `_trsv_cmplx!` `:3971`, `_trsv_cmplx_blk!` `:4080` | the diagonal reciprocal (§4.1); no SIMD division anywhere |
| symv | **generic scalar loop** (`_symv!`; no SIMD arm on a pair) | — | — |
| hemv | **routes to symv** | — | §4.2 |
| spmv/tpmv/gbmv/… | **nothing** (out of scope; generic) | — | — |

### 2.1 gemvN — the tag needs one new shuffle form

`_gemv_n_ri_panel!` (`:1404-1470`) is column-outer: per column `cr = V2(αr·xr − αi·xi)`,
`ci = V2(αr·xi + αi·xr)·altv` with `altv = [+1,−1,…]` (the sign pre-folded so the epilogue is a plain add,
`:1409-1413`), then per row-vector `Pv = Σ av·cr`, `Qv = Σ av·ci`, `y += Pv + swap(Qv)`.

For dual: `cr = V2(αv·xv)` (the `−αi·xi` term is the ε² one and is dropped — a hoisted scalar, outside the
loop), `ci = V2(αv·xp + αp·xv)` unchanged, and the epilogue must add `a_v·ci` to the **partial** lane and
nothing to the value lane. Working through the lane algebra:

| form | `altv` | shuffle | value lane receives | hazard |
|---|---|---|---|---|
| complex | `[+1,−1]` | swap | `−a_i·ci` ✓ | — |
| dual, swap | `[+1, 0]` | swap | `0·(a_p·ci)` | **`0·Inf = NaN` on the value** when a partial is infinite (the hazard `dual.md` §dupEven exists to avoid) |
| dual, dupEven | `[0,+1]` | dupEven | `0` | partial lane gets `0·…` — wrong lane, ✗ |
| **dual, zero-unpack** | none | `shufflevector(zero(V2), Qv, (0,2W+0, 2,2W+2, …))` | exact `0` | none: no lane is ever multiplied by zero |

The zero-unpack is one two-source shuffle (`vunpcklpd ymm, zero, Qv` on AVX2 — same port class as the swap's
`vpermilpd`), and `altv` disappears for dual. It is a third pattern beyond `_pair_shuf`/`_pair_sgn`, so it
becomes `_pair_oddsel(ALG, V2, q)`: `:cplx` → `shufflevector(q, swp)`; `:dual` →
`shufflevector(zero, q, zpat)`. The masked half-width tail (`:1440-1462`) takes the same substitution.

The dual loop histogram equals the complex one modulo the shuffle mnemonic. On the `NC = 3W/2 = 6` AVX2
arm the zero register is rematerialised inside the loop as one `vxorpd` (a zeroing idiom, no execution uop
on Zen3).

### 2.2 gemvT — epilogue-only, the dot precedent

`_gemv_tc_block_cmplx!` (`:1728-1810`) accumulates `p_c = Σ a·x`, `q_c = Σ a·swap(x)` for NC columns and
folds `sr = pf[1] ∓ pf[2]`, `si = qf[1] ± qf[2]`. The loop is algebra-agnostic — this is exactly
`_dot_pair_simd`'s shape, whose tag is confined to the fold (`simd_kernels.jl:755-765`). Dual fold:
`value = pf[1]` (the `pf[2] = Σ a_p x_p` lane is ε² and is **not touched**, not even multiplied by zero),
`partial = qf[1] + qf[2]`. `CJ` is ignored for dual. The masked tail (`:1770-1783`) is unchanged.

Signature: the block takes `Ptr{Complex{T}}` and `α::Complex{T}` (`:1729-1731`); the tagged form takes the
pair type `P` (`Ptr{P}`, `α::P`) with the real type read at generation time (`fieldtype(P, 1)`, compile-time
per the trim rules). The epilogue `s = Complex(sr, si); α*s; muladd(β, yj, α*s)` becomes
`s = _mkpair(P, sr, si)` and generic scalar `*`/`+` on `P` — ForwardDiff's own scalar rules, so the dual
alpha/beta multiply is correct by construction.

### 2.3 ger — the axpy tag, verbatim

`A[:,j] += (α·y[j])·x`. Surviving lane products of `α·x_i·y_j` under ε² = 0: value `α_v x_v y_v`; partial
`α_v(x_v y_p + x_p y_v) + α_p x_v y_v` — three of the four scalar products, and `x_p·y_p` never forms. In the
panel kernel this is: hoisted `ay = α·y[j]` (scalar pair multiply, generic on `P`), then per element the
axpy `A += ay·x`, which `_ger_panel_cmplx!` already writes as `t = muladd(xv, V2(re ay), A);
A = muladd(swap(xv), [−im,+im,…], t)` (`:2237-2240`). The dual arm is `_pair_shuf` + `_pair_sgn`
(`simd_kernels.jl:65-67`) — identical constants to `_axpy_pair_wide!`. The scalar tail (`:2242-2252`) is
per-algebra. The per-column arm (`_ger_cmplx_percol!` `:2364`, and the `< np` remainder in `_ger_pdc_cj!`
`:2300-2307`) calls `_axpy_cmplx_simd!`/`_axpy_cmplx_cold!`, which are already forwarders to the tagged
bodies (`simd_kernels.jl:642, 683`) — they only need the tag threaded through. The residency ladder
(`_cger_cold_den`, `_ger_paneldrv_np`) transfers unchanged: identical bytes, identical streams.

### 2.4 trmv — nothing special

`_trmv_cmplx!` (`:3917-3968`) is a driver: column axpys (`_axpy_cmplx_simd!`) for `N`, column dots
(`_dot_cmplx_disp` `:3914`) for `T/C`, and one scalar diagonal product `xj * A[j,j]` per column. The blocked
form (`:4040`) adds `_tri_scat_cmplx!` = the gemvN ri driver (`:4031`) and `_tri_scatT_cmplx!` = the gemvT
driver (`:4033`). With gemvN/gemvT/axpy/dot tagged, trmv is the same driver over the pair type: the only
algebra-specific step is the scalar diagonal product, which is ForwardDiff's `*`. A dual diagonal changes
nothing structurally — it is one pair multiply per column, off the vector path.

### 2.5 trsv — division, answered

See §4.1. Structurally identical to trmv's driver plus one scalar reciprocal per column.

### 2.6 symv / hemv

Dual `symv` and `hemv` run the generic scalar loop (`_symv!`); complex `zsymv` runs it too. There is no
SIMD symv kernel for either algebra.

## 3. Routing and the extension surface

* A type-level predicate is needed: `_pairalg` (`simd_kernels.jl:49`) is value-based on `DenseArray`, so a
  `view(A, I, J)` of a `Matrix{Dual}` misses it; the complex L2 predicates accept any `_strided1` matrix
  (`_l2c_ok` `:1297`). Add `_pairT(::Type)` (ext: `true` for `Dual{Tag,V<:BlasReal,1}`) and build
  `_l2pair_ok(A, x, y, incx, incy) = incx == incy == 1 && _pairT(eltype(A)) && eltype(x) === eltype(y) ===
  eltype(A) && _strided1(A) && _dense1(x) && _dense1(y)` — the exact mirror of `_l2c_ok`. Two more one-liners
  in the extension: `_palg(::Type{P})` (`Val(:cplx)` / `Val(:dual)`) and `_parts`/`_mkpair` methods for
  `Complex` so the generalised drivers read `αr, αi = _parts(α)` for both algebras.
* Entries gain one branch each, after the complex one: `_gemv!` (`:1904-1912`, `:1935-1939`), `_ger!`
  (`:2389`), `_trmv!` (`:4124`), `_trsv!` (`:4172`). In the main env `_pairT`
  is `false` for every type, so the branch is dead code and `--trim` never sees it — the BLAS-1 arrangement.
* No `reinterpret` anywhere. Pointers are taken as `Ptr{V}(pointer(A))` (raw pair buffer, layout asserted by
  the extension at load), never through a `Complex` type.

## 4. The design questions, explicitly

### 4.1 trsv: division by a dual

`(a + bε)/(c + dε) = a/c + (b/c − ad/c²)ε`. Where it occurs in the complex driver: **only on the diagonal**,
one scalar per column — `x[j] /= A[j,j]` at `:3996/:4003` (`N` forms) and `s / djj(j)` at `:4012/:4019`
(`T` forms); every off-diagonal step is an axpy or a dot. The complex driver hoists those divisions off the
substitution's dependency chain by precomputing reciprocals into `_TRSV_RCP64` (`:3960-3966`, 512 entries,
`_crecip` `:3967`) and then multiplying. Dual does the same with the dual reciprocal
`1/(c + dε) = (1/c) − (d/c²)ε`: `r = inv(c); _mkpair(P, r, −d·r·r)` — one real division, two multiplies —
then `x[j] *= rcp[j]` is the ordinary pair multiply. So:

* **Is there a clean SIMD form?** Not needed and not wanted: it is n scalar reciprocals in an O(n²) op, each
  independent (they pipeline), and the only thing on the critical path is the multiply, which is already the
  tagged scalar pair product. A vectorised reciprocal would save nothing measurable.
* **Hoisted per diagonal element?** Yes, exactly as complex: precomputed once per solve into the reciprocal
  buffer. The buffer is typed `ComplexF64`; for dual it is used as raw pair storage through `_parts`/`_mkpair`
  (two reals in, two reals out — no complex arithmetic touches it), or a `Ptr{V}` view of it. The `n > 512`
  fallthrough divides in place with ForwardDiff's `/`, which implements the rule above.
* **Is unit-diagonal the only case worth doing?** No. Non-unit costs one hoisted scalar reciprocal per column
  on top of unit, off the chain; both ride the same driver. There is no reason to ship only `diag='U'`.
* **trsm** avoids dual division entirely — see `dual_l3.md` §2.4 (`X_p = A_v⁻¹(B_p − A_p X_v)`).

### 4.2 hemv vs symv (and gemvC, gerc)

`Dual <: Real`, ForwardDiff defines no `conj`, so `conj(::Dual)` is Base's `conj(x::Real) = x`, and
`real(d) = d`. The generic `_hemv!` loop on a `Matrix{Dual}` therefore **already computes symv** — the
`conj(aij)` at `:2878` and `real(A[j,j])` at `:2880` are identities. Routing dual `hemv` onto the dual symv
kernel is the same decision as `dotc == dotu` in BLAS-1: the involution `a − bε` is wrong for AD (it would
zero `d‖x‖²/dx`), the identity is the only conjugation consistent with `Dual <: Real`, and erroring would
break code that is correct today. Same for `gemv(trans='C')` → the `T` path with `CJ=false`, and `gerc` →
`geru`. Julia's own `BLAS.hemv!` is only defined for complex element types; a real `Hermitian` is handled as
`Symmetric`. Dual `hemv` collapses to `symv` rather than erroring.

### 4.3 ger: which lane products survive

Answered in §2.3: three of four (`x_p·y_p` is ε²). The complex scaffolding tags because its inner update is
the axpy form (`:2237-2240`), whose dual constants already exist.

### 4.4 trmv with a dual diagonal

Answered in §2.4: rides the tagged gemv/axpy/dot; the diagonal is one scalar pair product per column.

## 5. Tests that detect a wrong tag

1. The ε²-leak test on gemv/ger/trmv/trsv: partials ~1e155 so any `x_p·y_p`/`a_p·x_p` product overflows;
   the value stays finite and the partial equals the generic loop.
2. Infinite-partial hygiene (the `0·Inf` case above) on gemvN.
3. `ForwardDiff.jacobian` of `A*x`, `x*y'`, `A\x` against the generic path at awkward `m,n`.

The trsv reciprocal buffer (`_TRSV_RCP64`, `:3960`) is a global, the same as in the complex driver.

## Implemented ops

gemvN, gemvT (and 'C' → 'T'), ger (gerc → geru), trmv and trsv are tagged. symv and hemv run the generic loop.

### Measured (Zen3, plots.jl CL2 regime, Chairmarks median of 6 rounds)

Complex-twin time ÷ dual time on identical bytes (1.0 = parity), Probe `bench/probes/dual_l23_triage.jl`:

| op | n=32 | n=128 | n=512 | n=1024 | n=2048 | n=4096 | before (generic loop) |
|---|---|---|---|---|---|---|---|
| gemvN | 1.05 | 1.01 | 1.00 | 1.01 | 1.01 | 1.00 | 0.25 … 0.47 |
| gemvT | 1.00 | 1.01 | 0.99 | 1.00 | 1.01 | 1.02 | 0.31 … 0.47 |
| ger | 1.24 | 1.09 | 1.03 | 1.00 | 1.01 | 1.02 | 0.43 … 0.83 |
| trmv | 0.98 | 0.98 | 1.01 | 1.00 | 1.02 | 1.02 | 0.69 … 0.47 |
| trsv | 0.90 | 0.93 | 1.00 | 1.00 | 1.01 | 1.01 | 0.71 … 0.46 |

The ops run at the complex twin's time for gemvN/gemvT/trmv at every n and for ger everywhere (ger is
faster in cache: the hoisted `α·y[j]` is one scalar multiply cheaper per column). trsv is 10 % / 7 %
behind at n = 32 / 128 and at parity from 512: the scalar diagonal step (one real division plus a pair
multiply per column) is a larger share of a small solve.

### Gate: complex byte-identity

`bench/probes/dual_l23_native.jl` diffs the normalised `code_native` of every complex body, driver and
entry (100 specs, 2 real types) against the untagged build. Every **body** — gemvN panel (nc 1/4/6, pf
on/off), gemvT block (4 arms × CJ), ger panel (np 2/4/8 × CJ × HALF) — and every driver and entry
(`_gemv_n_ri_run!`, `_gemv_n_ri_cmplx!`, `_gemv_tc_run!`, `_gemv_tc_cmplx!`, `_ger_pdc_cj!`,
`_ger_cmplx_percol!`, `_ger_cmplx!`, `_trmv_cmplx!`, `_trsv_cmplx!`, `_gemv!`, `_ger!`) is
byte-identical for both types. The drivers are generic over the pair type `P` (they read `_parts(α)`,
tag the kernels with `_palg(P)`, build results with `_mkpair`).

`_trmv_cmplx_blk!`, `_trsv_cmplx_blk!`, `_trmv!` and `_trsv!` (× 2 types) have the same instruction count
and opcode multiset; they differ only in stack-slot offsets and register names, because LLVM's frame
layout of these large inlined drivers is not stable across processes
(`bench/probes/dual_l23_regnorm.jl`). The probe folds callee serials (`j__f_1234`) on both sides.

### Histograms, complex vs dual main loop

* gemvN nc1 / nc4: equal modulo shuffle class (`vshufpd` → `vunpcklpd`; F32 `vshufps` → `vpshufb`); the
  zero-unpack lowers to one instruction. nc6 (F64, the AVX2 past-L3/2 arm) and nc12 (F32): the dual loop
  carries one extra `vxorpd` / `vmovdqa`, the zero register rematerialised inside the loop. It is a zeroing
  idiom (no execution uop on Zen3) and the n = 2048/4096 cells, which run that arm, sit at 1.00–1.01.
* gemvT: the loop is algebra-agnostic in source; the per-algebra epilogue changes register allocation and the
  loop shows ±`vmovapd` moves (F64 nc4 full-width: one fewer for dual; F32 nc4 full: +6, nc8 half: −16).
  The default arms on both ISAs (nc4 half, nc8 half F64, nc2) are equal.
* ger: equal modulo shuffle class on all 12 arms (`vshufpd`/`vshufps` → `vmovddup`/`vmovsldup`).

### gemvN lane algebra

`Pv = Σ a·[c_v,c_v]` delivers `a_v·c_v` (value lane) and `a_p·c_v` (partial lane) in one FMA; the only
cross-lane term is `a_v·c_p` → partial lane. Accumulating `Qv = Σ a·[c_p,c_p]` and moving its even lanes
once per row-iteration costs one shuffle regardless of NC, the same count the complex kernel pays.
Applying `dupEven` to A would cost one shuffle per A-vector. The two-source zero-unpack is that one
shuffle with no lane ever multiplied by zero (an Inf in the discarded `Σ a_p·c_p` lane cannot reach the
value); LLVM picks the ISA form from the one `shufflevector(zero, q, pat)` source, `vunpcklpd` on AVX2.

### trsv reciprocal

`1/(c + dε) = 1/c − (d/c²)ε` is stored as the two reals `(r, −d·r²)` in a `Complex` slot of the
512-entry buffer (`_pair_rcp`) and read back with `_mkpair` (`_rcp_mul`); no complex arithmetic touches
it. Complex `_trsv_cmplx!` is byte-identical.

### Tests

`test/dual_tests.jl`: "Dual L2: gemv N/T/C, ger, trmv, trsv match the plane formulas" (15 shapes × 2 types,
every uplo/trans/diag, dual α and a zero-value β), "ε²-leak and infinite-partial hygiene + ForwardDiff
derivatives through the entries", and the `:checks` item "BLAS-2 dual strict contract" (`@test_noalloc` /
`@test_typestable` on the five entries).
