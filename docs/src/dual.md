# Dual numbers: BLAS-1 for forward-mode AD

`ForwardDiff.Dual{Tag,V,1}` and `Complex{V}` have **byte-identical memory layout**, so PureBLAS can
serve forward-mode AD from the same SIMD machinery it uses for complex. Nothing else in the Julia
ecosystem ships a BLAS optimised for array-of-structs dual numbers; ForwardDiff users currently fall
through to scalar loops because `Dual` is not a `BlasFloat`.

## The layout fact this rests on

On Julia 1.13 with ForwardDiff:

```julia
sizeof(Dual{Nothing,Float64,1}) == 16 == sizeof(ComplexF64)
reinterpret(Float64, [Dual{Nothing}(1.0,2.0), Dual{Nothing}(3.0,4.0)]) == [1.0, 2.0, 3.0, 4.0]
```

Same as `reinterpret(Float64, ComplexF64[1+2im, 3+4im])`. `Dual` is `value::V` +
`partials::Partials{N,V}` wrapping an `NTuple{N,V}`, so at `N = 1` it is exactly an interleaved pair.
Every load, store, stride, alignment and in-lane shuffle transfers unchanged.

The extension asserts this at load time (`sizeof == 16 && fieldoffset(..., 2) == 8`), so a future
ForwardDiff layout change becomes a load error rather than silent garbage.

## The trap the layout creates

Because the layouts are bit-identical it is tempting to `reinterpret` a `Vector{Dual}` to
`Vector{ComplexF64}` and call the complex kernel. **That is wrong wherever two elements multiply.**

| | product | real part / value |
|---|---|---|
| complex | `(a+bi)(c+di)` | `ac − bd` |
| dual | `(a+bε)(c+dε)` | `ac`  (ε² = 0) |

Reinterpreting silently subtracts `bd` from the value. It is only valid where no element × element
product occurs: `copy`, `swap`, `axpy` with a **real** alpha, `scal` by a **real** alpha.

The ε²-leak test exists to catch exactly this: run `dot(x,x)` with partials ~`1e155` so `Σ x_p²`
overflows. The value must stay finite and the partial must equal `2 Σ x_v x_p`. A reinterpreted
complex kernel fails it.

## Dual and complex cost the same in SIMD

Scalar dual multiply is `ac`, `ad + bc`; complex is `ac − bd`, `ad + bc`. In the interleaved
swap-adjacent form both algebras are the same two FMAs and one shuffle:

```julia
muladd(shuffle(x), sgn, muladd(x, arv, y))
```

with `sgn = [−b, +b, …]` for complex and `[0, +b, …]` for dual. The second FMA runs over the whole
vector either way, so the dual advantage is a scalar-op-count fact, not a kernel fact. The dual arm
pairs `[0, +b, …]` with the **duplicate-even** shuffle rather than the swap: same op count, and it
keeps the `0·` off the partial lane (see the NaN note under `dupEven`).

## The `dupEven` formulation

Rather than the swap-adjacent shuffle, dual reductions use an **in-lane duplicate-even** shuffle
`(0,0,2,2,…)`, so `dupEven(v) = [x_v, x_v]` per pair. Same cost class as the swap, and it lands the
useful quantity in both lanes:

| op | body | parity fold gives |
|---|---|---|
| nrm2 | `acc = muladd(v, dupEven(v), acc)` | `[Σ x_v², Σ x_v·x_p]` — one FMA, no wasted lanes |
| asum | `acc += flipsign(v, dupEven(v))` | `[Σ\|x_v\|, Σ sign(x_v)·x_p]` — no blend |
| iamax | magnitude `= abs(dupEven(v))` | value magnitude broadcast to both lanes |

`flipsign` uses the sign **bit**, matching ForwardDiff's `abs` derivative
(`signbit(x) ? -1 : 1`) bit-for-bit at ±0.0.

`dupEven` also removes a NaN hazard. With `sgn = [0, b, …]` the even lane computes `t + 0·x_p`, so an
infinite partial makes `0·Inf = NaN` poison the **value**. Putting the `0·` on the value lane instead
means it only misbehaves when the value is already `Inf`, where the scalar result is `Inf` too.

## Per-op decisions

| op | dual implementation | semantics |
|---|---|---|
| copy, swap | route to `_copy_simd!`/`_swap_simd!` over 2n reals | no arithmetic |
| axpy, scal | shared tagged body; real-alpha bypass to the real kernel over 2n | — |
| dotu | shared body, per-algebra epilogue | value `= Σ x_v y_v`; the `Σ x_p y_p` lane is the ε² term and is **discarded** |
| dotc | identical to dotu | `Dual <: Real` and ForwardDiff defines no `conj`, so `conj(::Real) = x`. **The ring involution `a − bε` is wrong for AD**: `dot(x,x)` would give `Σa²` with a zero partial, i.e. `d‖x‖²/dx = 0` |
| nrm2 | standalone; `dupEven` body, not the complex `_sumsq_simd` | `√(Σx_v²) + (Σ x_v x_p / ‖x_v‖) ε`. Fast path guards `isfinite(ss) && !iszero(ss) && isfinite(sp)`; falls back to the existing Dual lassq loop only on overflow |
| asum | standalone; `dupEven` + `flipsign` | value `Σ\|x_v\|`, partial `Σ flipsign(x_p, x_v)` |
| iamax | magnitude functor on the existing argmax scaffold | **argmax of `\|value\|`, first occurrence on ties** — see below |

`N ≠ 1`, nested duals, and non-`BlasReal` `V` miss the routing predicate and take the generic scalar
loop unchanged. Generalising to `N > 1` is a different layout (stride `N+1`, not a pair) and is out of
scope.

### iamax: a deliberate, user-visible semantics change

`abs(::Dual)` returns a **Dual**, and ForwardDiff's `isless` is lexicographic — value first, then
partials. So when two elements have equal magnitude, the current generic loop breaks the tie **on the
derivative**:

```julia
x = [Dual(3.0, -5.0), Dual(3.0, 1.0)]   # identical magnitude 3.0
argmax(abs.(x))              # 2  — decided by the partial
argmax(abs.(value.(x)))      # 1  — first occurrence, real-BLAS semantics
```

A partial is an infinitesimal and carries no magnitude information, so letting it decide means the
answer depends on the seed direction. It matters because **`iamax` is the pivot-selection primitive in
`getrf`**: a pivot chosen by perturbation direction can make the LU pivot sequence differ between the
primal and the AD run on identical input, and forward-mode derivatives of a pivoted factorisation
assume the sequence is locally constant. Nothing is lost by ignoring partials — the return type is an
`Int`.

`iamax` is value-only, first occurrence, matching real BLAS. `_l1v` makes the scalar and SIMD paths
agree.

## Performance bar

Per-vector op counts:

| op | dual | complex |
|---|---|---|
| nrm2 | shuffle + FMA | FMA |
| asum | shuffle + flipsign + add | abs + add |
| iamax | shuffle + abs | abs + shuffle + add |
| dot, axpy, scal | identical | identical |

Complex `asum` is `Σ\|Re\|+\|Im\|` (`core.jl:217-218`) — **not** the modulus — so it is already the
minimal real kernel over 2n reals, and dual cannot beat it: dual must move data across the lane pair
and complex need not. The bar is therefore:

* **equal** to the twin at every n for dot/axpy/scal/copy/swap;
* **strictly greater in L1/L2** for iamax (dual drops one op; `simd_kernels.jl:1043-1050` measured one
  deleted op as +21% at n=1e3);
* **equal past L2** for nrm2/asum, and in-cache within the cost of the extra op.

## Architecture

There is no pair-algebra type hierarchy: nrm2 shares nothing with complex. A codegen-time
**multiply-rule tag** sits on the generated bodies where dual and complex differ only by constants or
epilogue — `_dot_cmplx_simd`, `_axpy_cmplx_{phase,wide}!`, `_scal_cmplx_simd!`.

The tag keeps the complex body byte-identical and gives dual every complex arm for free. A separate
copy would miss both.

The tag and its singletons live in **PureBLAS, not the extension**: a `@generated` body runs at the
world age of its own definition, so a codegen hook defined later in an extension would be invisible
inside the generator. The tag needs no ForwardDiff knowledge — it is `Val(:cplx)` / `Val(:dual)`, the
same form the iamax scaffold uses, and it resolves to two codegen constants (`_pair_shuf`, the in-lane
shuffle: swap-adjacent vs duplicate-even; `_pair_sgn`, the lane multiplier: `[−b, +b, …]` vs
`[0, +b, …]`) plus, for dot, the epilogue. The complex entry names (`_dot_cmplx_simd`,
`_axpy_cmplx_{simd,phase,wide}!`, `_scal_cmplx_simd!`) survive as `@inline` forwarders to the `:cplx`
instantiation, so no complex caller changed.

`Expr(:meta, :inline)` stays inside returned generator bodies; `@inline` does not propagate into
`@generated` CodeInfo.

## The extension and the public protocol

```
[weakdeps]  ForwardDiff = "..."
[extensions] PureBLASForwardDiffExt = "ForwardDiff"
```

The extension holds no kernels. It implements four methods, `pair_eltype`, `pair_nplanes`, `pair_parts` and
`pair_make`, plus an `_l1v` override that makes `iamax` compare `|value|` for every `Dual`. PureBLAS derives
all routing from those four, so ForwardDiff never enters `[deps]`, the `--trim` build never loads it, and
`libpureblas.so` is unaffected.

`Tag` is never inspected. The only Duals the fast path constructs carry `x`'s own tag, exactly as the
scalar path does today via `convert`; a mixed-tag alpha fails in `convert` identically on both paths.

### Public protocol

A number type other than `ForwardDiff.Dual` can use the same fast paths by implementing the public
protocol (docstrings: `PureBLAS.pair_eltype`, `pair_nplanes`, `pair_parts`, `pair_make`):

```julia
struct D2{V} <: Real; v::V; p::V; end                       # value, then partial: sizeof(D2) == 2sizeof(V)
PureBLAS.pair_eltype(::Type{D2{V}}) where {V <: Union{Float32, Float64}} = V
PureBLAS.pair_parts(d::D2) = (d.v, d.p)
PureBLAS.pair_make(::Type{D2{V}}, parts::NTuple{2}) where {V} = D2{V}(parts...)
```

`pair_nplanes` defaults to 2. Define the methods on concrete types. The type must be an isbits struct of
two fields, a `V` value and a partial made only of `V`, with plane `k` at offset `k*sizeof(V)`; it must
multiply as `(a + bε)(c + dε) = ac + (ad + bc)ε` and support ordinary scalar arithmetic and `convert`,
because the scalar loops remain the path for everything the fast paths do not take. The layout is checked
on first use. Only two planes of `Float32` or `Float64` are supported: any other `pair_nplanes` or
`pair_eltype` throws an `ArgumentError`, it never falls back to scalar loops silently. Which operations take the fast path is the table in "Per-op decisions" above.
`gemv` with `trans = 'T'` or `'C'` applies α and β to each output element in scalar arithmetic after the
pair-kernel dot product, which is O(n) scalar operations against the O(mn) kernel.

## Dual throughput relative to the complex twin

axpy and scal have two regimes. A **real** alpha is routed to the real kernel over 2n reals; a
**dual** alpha (nonzero partial) takes the tagged complex-layout kernel. Dual GB/s ÷ complex twin on
identical bytes (Zen4, Chairmarks median of 6 rounds, plots.jl regime, `bench/probes/dual_twins.jl`),
axpy at n=1e3 / 1e4:

| alpha | dual GB/s | complex GB/s | D/C |
|---|---|---|---|
| real (`Dual(1.7, 0.0)`) — bypass applies | 117.1 / 129.8 | 117.1 / 130.2 | **1.00 / 1.00** |

| op | n=1e3 | n=1e4 | n=1e5 | n=1e6 | generic loop |
|---|---|---|---|---|---|
| axpy (real α) | 1.00 | 1.01 | 1.01 | 1.02 | — |
| scal (real α) | 1.00 | 1.00 | 1.01 | 1.01 | — |
| copy | 1.00 | 1.03 | 1.01 | 1.01 | — |
| swap | 1.00 | 1.05 | 0.99 | 1.02 | — |
| asum | 0.60 | 0.99 | 0.98 | 1.01 | 0.21 0.18 0.23 0.61 |
| iamax | 1.17 | 1.20 | 1.20 | 1.18 | 0.37 0.29 0.29 0.36 |
| nrm2 | 0.73 | 1.00 | 1.00 | 0.97 | 0.07 0.06 0.08 0.20 |

`dupEven` emits `vmovddup` (in-lane, one per vector, no cross-lane shuffle); nrm2 is `vmovddup` + FMA.
`flipsign` is written as `v ⊻ (dupEven(v) & signmask)` (`_flipsign_bits`), which is one `vpternlogq`.
In L1, nrm2 and asum sit at the cost of the extra shuffle op.

nrm2's overflow path is `_nrm2_dual_scaled`: real lassq over the values, partial
`Σ (x_v/scale)·x_p / √ssq`. The generic scalar loop is used for `N ≠ 1` and nested duals.
Dividing Duals in lassq is not used because ForwardDiff's quotient rule squares the ~1e200
denominator and the partial is wrong at that scale. The test oracle at extreme scale is the analytic
partial.

The phase-kernel `U` parameterisation is byte-identical at `U=4`. The real-alpha zaxpy bypass wins
8.7% with a real alpha. The scalar complex copy/swap loops are routed onto the real kernels: copy
1.9× in L1 and level from L2, swap 2.4–3.1× everywhere. The complex iamax scaffold takes the
magnitude as a codegen parameter and is byte-identical.

## Tagged bodies

The tagged dot, axpy and scal bodies are each gated by `bench/probes/dual_step3_native.jl`: the
complex instantiation's normalised `code_native` is identical to the untagged body (five bodies ×
F64/F32 × `Vector`/`Ptr` carrier), and the opcode histogram of the **main SIMD loop** of the complex
and dual instantiations matches.

| body | complex code_native, before = after (F64 vec / ptr; F32 vec / ptr) | main-loop histogram, complex vs dual |
|---|---|---|
| `_dot_pair_simd` dotu / dotc | 201 = 201 / 199 = 199 ; 219 = 219 / 217 = 217 (dotc 232 / 230 ; 219 / 217) | 46 = 46 (F64), 45 = 45 (F32), raw-equal |
| `_axpy_pair_phase!` | 213 = 213 / 209 = 209 ; 238 = 238 / 234 = 234 | 46 = 46 / 45 = 45, equal modulo 8 `vshufpd` ↔ 8 `vmovddup` |
| `_axpy_pair_wide!` | 226 = 226 / 222 = 222 ; 251 = 251 / 247 = 247 | 54 = 54 / 53 = 53, same |
| `_scal_pair_simd!` | 292 = 292 / 289 = 289 ; 257 = 257 / 254 = 254 | 46 = 46 / 45 = 45, same |

The histogram is taken over the loop, not the whole function, because the epilogue is per-algebra
(dot drops the ε² lane; the scalar tails differ). The loop histogram is also a `@testitem`
(`DualNative`).

With a **dual alpha** (`bench/probes/dual_twins3.jl`: axpy `Dual(1.7, 0.3)` vs `1.7 + 0.3im`, scal
`Dual(1.0000001, 1e‑7)` vs `1.0000001 + 1e‑7im`, so both arms run the tagged complex-layout kernel
and neither takes the real-alpha bypass; Chairmarks median of 6 rounds, Zen4), dual GB/s ÷ complex
twin:

| op | n=1e3 | n=1e4 | n=1e5 | n=1e6 | before (generic loop) |
|---|---|---|---|---|---|
| axpy (dual α) | 0.98–0.99 (188.6 vs 191.8 GB/s) | 1.00 | 1.00–1.01 | 1.00–1.02 | 0.61 0.80 0.93 1.03 |
| scal (dual α) | 0.99 (166.5 vs 168.2) | 1.00 | 1.01 | 0.99 | 0.62 0.64 0.72 0.83 |
| dot | 1.00 (152.5 vs 152.4) | 1.00 | 1.01 | 1.00 | 0.20 0.34 0.40 0.58 |

The only residual is ~1% at n=1e3 on axpy/scal, where the loop differs by one mnemonic (`vmovddup`
for duplicate-even vs `vshufpd` for the swap). At n=1e3 the real-alpha bypass (real axpy over 2n
reals, 117 GB/s) is slower than the complex wide arm on the same bytes (192 GB/s).

For axpy/scal the tag resolves to a shuffle pattern and a sign vector and nothing else in the loop
changes. For dot the loop is shared and the epilogue is per-algebra (value = `pfld[1]` alone; the
discarded `Σ x_p y_p` lane is never multiplied by zero, since it may be `Inf`). The dual dot returns
the bare `(value, partial)` tuple and `_dotu`/`_dotc` wrap it with `_mkpair`, so the kernel never
sees a Dual type; `_pairv(x)` gives the real type under a pair vector. Duplicate-even is the dual
shuffle because with the swap an infinite partial would put `0·Inf` on the value lane, which the
generic loop keeps finite.
