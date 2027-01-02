# SIMD.jl fast paths for the bandwidth-bound Level-1 kernels over unit-stride dense memory: real
# (`Float32`/`Float64`), complex over the interleaved `[re im …]` buffer, and pair types (dual numbers
# with one partial) over `[value partial …]`. Everything else falls back to the generic scalar loops in
# level1.jl. Pointer-based `vload`/`vstore` over `GC.@preserve`d buffers; vector remainders: binary pieces for read-modify-write kernels, masked loads for reductions.

using SIMD: Vec, vload, vstore, vifelse, shufflevector

# Store lanes `1:r` of `v` (`0 <= r <= W`) at `p` as binary pieces (see `_tail_pieces`); lanes past `r` are
# not written. One compile-time case per `r`, so every piece reads a fixed lane range of `v`.
@generated function _vstore_r(v::Vec{W, T}, p::Ptr{T}, r::Int) where {W, T}
    sz = sizeof(T)
    ex = :(nothing)
    for rr in (W - 1):-1:1
        stmts = Any[]; off = 0; h = W >> 1
        while h >= 1
            if (rr & h) != 0
                push!(
                    stmts, h == 1 ? :(unsafe_store!(p, v[$(off + 1)], $(off + 1))) :
                        :(vstore(shufflevector(v, Val($(ntuple(k -> off + k - 1, h)))), p + $(off * sz)))
                )
                off += h
            end
            h >>= 1
        end
        ex = Expr(:if, :(r == $rr), Expr(:block, stmts...), ex)
    end
    return quote
        $(Expr(:meta, :inline))
        r >= $W ? vstore(v, p) : $ex
        return nothing
    end
end

# Store the first `kt` of the `W` row vectors in `rows` at `dst + (pp - 1) * mrstride` elements, lanes `1:cs`
# of each (`1 <= cs <= W`), as binary pieces. The lane count `cs` is dispatched once, so every row store is
# a fixed-shape access.
@generated function _vstore_rows!(rows::NTuple{W, Vec{W, T}}, dst::Ptr{T}, mrstride::Int, kt::Int, cs::Int) where {W, T}
    sz = sizeof(T)
    function rowstores(rr)
        out = Any[]
        for pp in 1:W
            stmts = Any[]; off = 0; h = W >> 1
            if rr >= W
                push!(stmts, :(vstore(rows[$pp], dst + ($(pp - 1)) * mrstride * $sz)))
            else
                while h >= 1
                    if (rr & h) != 0
                        push!(
                            stmts, h == 1 ? :(unsafe_store!(dst + ($(pp - 1)) * mrstride * $sz, rows[$pp][$(off + 1)], $(off + 1))) :
                                :(vstore(shufflevector(rows[$pp], Val($(ntuple(k -> off + k - 1, h)))), dst + (($(pp - 1)) * mrstride + $off) * $sz))
                        )
                        off += h
                    end
                    h >>= 1
                end
            end
            push!(out, :($pp <= kt && $(Expr(:block, stmts...))))
        end
        return Expr(:block, out...)
    end
    ex = rowstores(W)
    for rr in (W - 1):-1:1
        ex = Expr(:if, :(cs == $rr), rowstores(rr), ex)
    end
    return quote
        $(Expr(:meta, :inline))
        $ex
        return nothing
    end
end

# Vec type for element `T` at the detected register width (folds to a concrete type — see cpuinfo.jl).
@inline _vec(::Type{T}) where {T} = Vec{_vwidth(T), T}

# Eligibility: unit-stride + dense + real. `Ptr` inputs come from the C ABI (already raw); dense
# arrays expose a pointer. Complex and pair element types have their own predicates below
# (`_cplx_re`/`_cplx2`, `_pairalg`/`_pair2`). Any mix of the three carriers is accepted, so every
# kernel and threaded wrapper reached through these predicates must take all of them.
const _RealArg{T} = Union{Ptr{T}, PtrVector{T}, DenseArray{T}}
@inline _simd1(::_RealArg{T}) where {T <: BlasReal} = true
@inline _simd1(@nospecialize(_)) = false
@inline _simd2(::_RealArg{T}, ::_RealArg{T}) where {T <: BlasReal} = true
@inline _simd2(@nospecialize(_), @nospecialize(_)) = false

# Complex unit-stride dense/Ptr → the underlying interleaved [re im re im …] buffer IS a contiguous
# 2n-real array. For the two reductions that are grouping-invariant — nrm2 (Σ|xᵢ|² = Σ over 2n reals r² )
# and asum (dzasum = Σ|Re|+|Im| = Σ over 2n reals |r|) — a complex op reduces EXACTLY to the real SIMD
# kernel over that reinterpreted buffer. `_reptr` gives the real Ptr (caller GC.@preserves the array).
const _CplxArg{T} = Union{Ptr{Complex{T}}, PtrVector{Complex{T}}, DenseArray{Complex{T}}}
@inline _cplx_re(::_CplxArg{T}) where {T <: BlasReal} = true
@inline _cplx_re(@nospecialize(_)) = false
@inline _reptr(x::Ptr{Complex{T}}) where {T <: BlasReal} = Ptr{T}(x)
@inline _reptr(x::Union{PtrVector{Complex{T}}, DenseArray{Complex{T}}}) where {T <: BlasReal} = Ptr{T}(pointer(x))
@inline _cplx2(::_CplxArg{T}, ::_CplxArg{T}) where {T <: BlasReal} = true      # both complex, same real T
@inline _cplx2(@nospecialize(_), @nospecialize(_)) = false

# ── PAIR ALGEBRAS: dual numbers ride the complex layout ─────────────────────────────────────────────
# `ForwardDiff.Dual{Tag,V,1}` is byte-identical to `Complex{V}` — `value` then one partial, 16 B for
# Float64 — so a dense unit-stride Dual vector IS a contiguous 2n-real buffer exactly as a complex one is.
# Where NO element×element product occurs (copy, swap, axpy/scal by a REAL alpha) the real kernel over 2n
# reals serves both algebras unchanged; the reductions get their own `dupEven` kernels below. Where a
# product DOES occur the two algebras differ (complex `ac − bd`, dual `ac`), which is why a Dual vector
# must never be reinterpreted as Complex and handed to a complex arithmetic kernel. Design and the trap:
# docs/src/dual.md.
#
# The PUBLIC protocol is the methods `pair_eltype`, `pair_nplanes`, `pair_parts`, `pair_make` per number type
# (docstrings below; docs/src/dual.md). Everything else here is derived from them, so no kernel names a Dual
# type. The ForwardDiff extension (ext/PureBLASForwardDiffExt.jl) is the reference implementation. With no
# pair type defined every `_pairT`/`_pairalg` is `false`, so the dual branches const-fold away and the --trim
# build never sees them.
#   _pairalg(x)         true iff `x` is a dense unit-stride pair-type vector (or Ptr)
#   _pairreal(x)        Ptr{V} onto the interleaved [v p v p …] buffer (Complex too: `_reptr`)
#   _parts(d)           (value, partial) of one pair element
#   _mkpair(D, v, p)    build a `D` (the vector's own eltype, so its Tag) from value + partial
#   _l1v(d)             |value| — iamax's magnitude, see core.jl
"""
    PureBLAS.pair_eltype(::Type{D})

Declare that the number type `D` stores its value and derivative coefficients as `pair_nplanes(D)` planes of
a real type, and return that real type `V <: Union{Float32, Float64}`. The default method returns `nothing`,
meaning "not a pair type"; any other return value throws an `ArgumentError`. Define the method on concrete
types. Dense unit-stride arrays of such a `D` (and, for BLAS-2/3, strided matrix views) then take PureBLAS's
SIMD pair kernels in place of the scalar loops (see the Dual page of the manual for the operations covered).

Layout contract, checked on first use (an `ArgumentError` is thrown if it fails): `D` is an `isbitstype`
struct of two fields, a `V` value then a partial made only of `V` (a `V`, or a wrapper such as `NTuple{1,V}`),
with plane `k` (0-based) at byte offset `k*sizeof(V)` and `sizeof(D) == pair_nplanes(D)*sizeof(V)`, so an
array of `D` is the interleaved buffer `[v₁ p₁ v₂ p₂ …]`.
Arithmetic contract: `D` supports ordinary scalar arithmetic and `convert` (the scalar loops remain the path
for every input the fast paths do not take), and multiplication is the truncated product
`(a + bε)(c + dε) = ac + (ad + bc)ε`, ε² = 0. A type with other multiplication rules must not implement this
protocol.

Also implement `pair_parts` and `pair_make`; `pair_nplanes` has a default.
"""
pair_eltype(::Type) = nothing
"""
    PureBLAS.pair_nplanes(::Type{D}) -> Int

The number of real planes of the pair type `D` (see `pair_eltype`). Defaults to `2`, one value and one
partial. The SIMD pair paths support only `2`; any other value makes them throw an `ArgumentError` instead of
falling back to scalar loops.
"""
pair_nplanes(::Type) = 2
"""
    PureBLAS.pair_parts(d::D) -> NTuple{pair_nplanes(D), pair_eltype(D)}

The planes of one element of a pair type `D`, value first.
"""
function pair_parts end
"""
    PureBLAS.pair_make(::Type{D}, parts::NTuple{pair_nplanes(D), pair_eltype(D)}) -> D

Build a `D` from its planes, value first. Any further type parameter of `D` (such as a ForwardDiff tag) is
taken from the `D` argument.
"""
function pair_make end
@inline _pairalg(x::Union{Ptr, DenseArray}) = _pairT(_et(x))
@inline _pairalg(@nospecialize(_)) = false
@inline _pairreal(x::Ptr) = Ptr{_pairvT(_et(x))}(x)
@inline _pairreal(x::DenseArray) = Ptr{_pairvT(eltype(x))}(pointer(x))
@inline _pairreal(x::_CplxArg) = _reptr(x)
# TYPE-level twins for the L2/L3 routing (docs/src/dual_l2.md §3, dual_l3.md §2.1): a strided VIEW of a
# `Matrix{Dual}` is not a `DenseArray`, so the value predicate above misses it while `_strided1` accepts the
# complex equivalent. Pair types get these from the public protocol; `Complex` gets the same accessors so a driver
# generalised over the pair type reads `_parts(α)` / `_mkpair(P, v, p)` for BOTH algebras.
#   _pairT(P)           true iff `P` implements the pair protocol with a BlasReal `pair_eltype`
#   _pairvT(P)          the real type V under a pair type
@inline _pairT(::Type{P}) where {P} = _pair_ok(P, pair_eltype(P))
# The element types whose level-3 routines run on the real or complex kernels, so that a blocked LAPACK
# driver pays: the four BLAS types and the pair types. The driver itself must be generic in `T`.
@inline _blas_or_pair(::Type{T}) where {T} = T <: BlasFloat || _pairT(T)
@inline _pair_ok(::Type, ::Nothing) = false
@inline _pair_ok(::Type{P}, @nospecialize(V)) where {P} =
    throw(ArgumentError(lazy"pair_eltype($P) = $V, but the SIMD pair paths support only Float32 and Float64 planes"))
# THE LAYOUT FACT every pair kernel rests on, checked per type at the point of use (const-folded).
@inline function _pair_ok(::Type{P}, ::Type{V}) where {P, V <: BlasReal}
    # A non-concrete eltype (e.g. a `Vector{D{V,K} where K}`) stores boxed elements: no interleaved buffer exists.
    isconcretetype(P) || return false
    np = pair_nplanes(P)
    np == 2 || throw(ArgumentError(lazy"pair_nplanes($P) = $np, but the SIMD pair paths support only 2 planes (a value and one partial)"))
    (
        isbitstype(P) && fieldcount(P) == 2 && sizeof(P) == np * sizeof(V) && fieldoffset(P, 2) == sizeof(V) &&
            fieldtype(P, 1) === V && _planes_of(fieldtype(P, 2), V)
    ) ||
        throw(ArgumentError(lazy"pair_eltype($P) = $V, but $P is not an isbits struct of two fields, a $V value and a partial built only from $V (such as `$V` or `NTuple{1,$V}`), at byte offsets 0 and sizeof($V)"))
    return true
end
# `T` holds nothing but `V`s: `V` itself, or an isbits wrapper (ForwardDiff's `Partials{1,V}`) of such fields.
Base.@assume_effects :foldable _planes_of(@nospecialize(T), @nospecialize(V)) =
    T === V || (isbitstype(T) && fieldcount(T) >= 1 && all(i -> _planes_of(fieldtype(T, i), V), 1:fieldcount(T)))
@inline _pairvT(::Type{Complex{T}}) where {T} = T
@inline _pairvT(::Type{P}) where {P} = pair_eltype(P)
@inline _parts(z::Complex) = (real(z), imag(z))
@inline _parts(d) = pair_parts(d)
@inline _mkpair(::Type{Complex{T}}, v, p) where {T} = Complex{T}(v, p)
@inline _mkpair(::Type{P}, v, p) where {P} = pair_make(P, (v, p))
@inline _pairv(x) = eltype(_pairreal(x))     # the real type V under a pair vector (static; the pointer is dead)
# Both operands of a two-vector op must be the SAME pair type — same algebra, same real type, same tag.
@inline _pair2(x, y) = _pairalg(x) && _pairalg(y) && _et(x) === _et(y)
# CODEGEN CONSTANTS OF THE MULTIPLY RULE — the tag the shared axpy/scal bodies take (`ALG` ∈ :cplx, :dual;
# docs/src/dual.md step 3). Over the interleaved buffer, with `ar`/`ai` the scalar's two parts,
#     muladd(cross(x), sgn, x·ar)  ==  (ar + i·ai)·x   :cplx  cross = swap-adjacent,   sgn = [−ai, +ai, …]
#                                  ==  (ar + ε·ai)·x   :dual  cross = [0, x_v, 0, x_v, …], sgn = [−0, +ai, …]
# so the two algebras differ ONLY in these two constants; the complex instantiation is the byte-identical body
# it always was (guarded by bench/probes/dual_step3_native.jl). `cross` is `_pair_oddsel` below. For :dual
# its value lane is a ZERO, not a copy of x_v, and `sgn`'s value lane is −0: the lane adds `0·(−0) = −0` to
# `x_v·ar`, which changes no bit of it — not for an infinite x_v or partial, and not for a `−0.0` product.
#
# `_pair_shuf` is the single-source shuffle: swap-adjacent for :cplx, duplicate-even `[x_v, x_v, …]` for
# :dual. A kernel that multiplies the duplicated value lane by a zero gets NaN where x_v is Inf.
_pair_shuf(ALG, N) = Expr(:tuple, (ALG === :cplx ? (isodd(l) ? l - 1 : l + 1) : 2 * (l ÷ 2) for l in 0:(N - 1))...)
_pair_sgn(ALG, N, V, ::Type{T}) where {T} =
    :($V($(Expr(:tuple, (iseven(l) ? (ALG === :cplx ? :(-ali) : -zero(T)) : :ali for l in 0:(N - 1))...))))
# THE ODD-LANE SELECT (gemv-N, docs/src/dual_l2.md §2.1): the cross-lane term of an accumulator `q = Σ a·c`
# must land on the odd lane. :cplx has the sign pre-folded into `c` and swaps; :dual takes q's EVEN lanes onto
# the odd lanes and ZERO onto the even lanes through a two-source shuffle — one shuffle-class op either way, and
# no lane is multiplied by 0, so an Inf in q's discarded odd lane (`Σ a_p·c_p`, the ε² term) cannot poison the
# value. `N` is the lane count of `V`; out lane l ← l (zero source) for even l, `N + l − 1` (q's lane l−1) for odd.
_pair_oddsel(ALG, V, N, q) = ALG === :cplx ?
    :(shufflevector($q, Val($(Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(N - 1))...))))) :
    :(shufflevector(zero($V), $q, Val($(Expr(:tuple, (iseven(l) ? l : N + l - 1 for l in 0:(N - 1))...)))))
# The tag of a pair TYPE, for drivers generic over `P`: `:cplx` for `Complex`, `:dual` for every pair type.
@inline _palg(::Type{Complex{T}}) where {T} = Val(:cplx)
@inline _palg(::Type) = Val(:dual)

@inline _ptr(p::Ptr) = p
@inline _ptr(a) = pointer(a)

# Elementwise kernels are 4-way unrolled (4 vectors / iteration) to keep load/store ports busy and
# give the prefetcher a longer stride — a single vector/iteration is throughput-starved in the
# L2-resident regime. `_UNROLL` is defined with the reductions below. Pattern: unrolled body, then
# a W-at-a-time pass, then binary pieces (`_axpy_tail!`) for the remaining fewer than W elements.
# `pf` = software-prefetch distance (elements ahead) for the OUTPUT stream `y`. Default 0 → the whole
# prefetch block const-folds away, so the L1 `axpy` path (and every other 4-arg caller) is byte-identical.
# `ger` passes `pf>0`: its `y` is a full A column, so at large m the sequential read-modify-write is
# memory-latency-bound on high-latency memory (e.g. LPDDR5x) — one prefetch PER CACHE LINE across the
# unrolled step (the HW prefetcher can't be relied on there) hides it (measured: Zen5 ger n=4096
# 0.88→~1.0). The prefetch may reach up to `pf` elements past the column end; `llvm.prefetch` lowers to a
# non-faulting `prefetcht0`, so that's safe. Distance `pf` is a derived const (see `_GER_PF_BYTES`).
# `y[i+1:i+r] += a * x[i+1:i+r]` for the `r < W` remaining elements, as binary pieces of widths `h`, `h/2`, …, 1
# (the bits of `r`, widest first; see `_tail_pieces`). `yc` is the checked-store carrier.
@inline function _axpy_tail!(yc, px::Ptr{T}, py::Ptr{T}, a, i::Int, r::Int, ::Val{h}) where {T, h}
    if r & h != 0
        Vh = Vec{h, T}
        _vstcb!(yc, 0, py, i, h, muladd(Vh(a), vload(Vh, px + i * sizeof(T)), vload(Vh, py + i * sizeof(T))))
        i += h
    end
    return _axpy_tail!(yc, px, py, a, i, r, Val(h >> 1))
end
@inline _axpy_tail!(yc, px::Ptr, py::Ptr, a, i::Int, r::Int, ::Val{0}) = nothing

# The unrolled body, U vectors per iteration. `U` is a `Val` so each arm is its own straight-line code.
@generated function _axpy_unrolled!(::Val{U}, n::Int, a::T, x, y, pf::Int) where {U, T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    # Stores go through the checked accessor with `yc` as carrier. `yc` is `y` itself when the caller
    # handed over an array, and `nothing` when it handed over a raw Ptr segment (nothing to check
    # against) or when this is a release build — either way it specializes to a singleton and costs
    # no register. Offsets here are ELEMENT counts from `py`, and `py` is `y`'s own base whenever
    # `yc` is non-nothing, so base 0 is correct.
    body = [
        :(
            _vstcb!(
                yc, 0, py, i + $(j * W), $W,
                muladd(va, vload($V, px + o + $(j * W * sz)), vload($V, py + o + $(j * W * sz)))
            )
        )
            for j in 0:(U - 1)
    ]
    return quote
        $(Expr(:meta, :inline))
        px = _ptr(x); py = _ptr(y); sz = $sz; step = $(U * W)
        yc = _carrier_arr(y)
        GC.@preserve x y begin
            va = $V(a)
            i = 0
            while i + step <= n
                o = i * sz
                if pf > 0                             # const-folds OFF when pf==0 (default / axpy)
                    pb = py + (i + pf) * sz
                    for c in 0:_CACHELINE:(step * sz - 1)
                        _prefetch(pb + c)
                    end
                end
                $(body...)
                i += step
            end
            while i + $W <= n
                o = i * sz
                _vstcb!(yc, 0, py, i, $W, muladd(va, vload($V, px + o), vload($V, py + o)))
                i += $W
            end
            if i < n                                  # remainder: binary pieces, nothing outside x[1:n], y[1:n] is touched
                _axpy_tail!(yc, px, py, a, i, n - i, Val($(W >> 1)))
            end
        end
        return y
    end
end

# PHASE-SEPARATED body: all U loads+FMAs issued, THEN all U stores. `L` is the lane count, so `L = W`
# is full width and `L = W÷2` is the narrow (256-bit) variant.
#
# THIS IS THE SHAPE OF THE BINDING KERNEL. AOCL's `bli_daxpyv_zen_int_avx512` (objdump, libblis-mt.so
# +0xac030) runs 8 zmm per iteration as a rolling two-half-block pipeline: x-loads issued ahead, y folded
# into the FMA memory operands, and the STORES BATCHED AT THE BLOCK TAIL. Our shipped body interleaves
# load/FMA/store per vector, which caps how far ahead the load stream can run. Batching the stores raises
# outstanding-load MLP WITHOUT adding write streams — which is exactly the trade Zen5 wants (it is the
# one box whose measured `ger_np` is 1, i.e. fewest write streams) and it explains why every WIDTH change
# there did nothing while this structural one does. Same lesson as the iamax max-tree: on this fleet Zen5
# responds to scheduling structure, not to how many vectors are in flight.
@generated function _axpy_phase!(::Val{U}, ::Val{L}, n::Int, a::T, x, y) where {U, L, T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; VL = Vec{L, T}; sz = sizeof(T)
    xs = [Symbol(:xv, j) for j in 0:(U - 1)]
    ys = [Symbol(:yv, j) for j in 0:(U - 1)]
    lds = [:($(xs[j + 1]) = vload($VL, px + o + $(j * L * sz))) for j in 0:(U - 1)]
    fms = [:($(ys[j + 1]) = muladd(va, $(xs[j + 1]), vload($VL, py + o + $(j * L * sz)))) for j in 0:(U - 1)]
    # Stores stay BATCHED at the block tail — that batching is the whole point of this kernel (raises
    # outstanding-load MLP without adding write streams). `_vstcb!` is a store, so the batch shape is
    # preserved; in release it lowers to the identical `vstore`.
    sts = [:(_vstcb!(yc, 0, py, i + $(j * L), $L, $(ys[j + 1]))) for j in 0:(U - 1)]
    return quote
        $(Expr(:meta, :inline))
        px = _ptr(x); py = _ptr(y); yc = _carrier_arr(y)
        GC.@preserve x y begin
            va = $VL(a); vaw = $V(a)
            i = 0; step = $(U * L)
            while i + step <= n
                o = i * $sz
                $(lds...)                             # all loads + FMAs first
                $(fms...)
                $(sts...)                             # then all stores, batched at the block tail
                i += step
            end
            while i + $W <= n
                o = i * $sz
                _vstcb!(yc, 0, py, i, $W, muladd(vaw, vload($V, px + o), vload($V, py + o)))
                i += $W
            end
            if i < n                                  # remainder: binary pieces, nothing outside x[1:n], y[1:n] is touched
                _axpy_tail!(yc, px, py, a, i, n - i, Val($(W >> 1)))
            end
        end
        return y
    end
end

# AXPY UNROLL — PDM **Measure** tier, and the fleet is what proves it cannot be Derived.
#
# The optimum number of vectors in flight for a streaming read-modify-write is a property of the memory
# path, and on THIS fleet the analogous knob inverts end to end: `ger_np`, the concurrent write-stream
# count measured per host, resolves to 8 on Zen4, 4 on Zen3 and 1 on Zen5. Same physical question, three
# different answers — the req#8b tell that no formula over the detected consts predicts it.
#
# The fleet also says the shipped literal 4 is wrong somewhere. Per-size gate ratios (2026-08-05):
#     Zen3  1.049 1.013 1.002 1.000 0.995 0.988 1.005   isolated dip at 1e5-3e5
#     Zen4  1.095 1.025 1.007 1.002 1.009 1.007 0.986   fine until 1e6
#     Zen5  1.040 1.057 0.997 0.992 0.991 0.979 0.979   MONOTONE decline from the first size past L1
# Zen5 degrades from n=1e4 onward — its L1d is 48 KiB/core, so 1e4 (160 KB working set) is the first
# size that leaves L1 — and it is also the box that wants ONE write stream. A fixed 4-wide unroll is the
# widest streaming shape we ship, on the box that measurably prefers the narrowest.
#
# CANDIDATE SET is Derived: {2, 4, 8} vectors, bounded by the register file (`_NVREG`), spanning the
# range the fleet demonstrates is needed — `asum` wanted WIDER (4->8 closed dzasum on Zen4), Zen5's axpy
# slope points NARROWER. PROBE REGIME is Derived from where the misses actually start: just past L1,
# which is the first failing size on the worst box (the sytrf lesson — probe where the gate is decided,
# not at a convenient size).
# PRE-BUILT `Val` SINGLETONS for the measure closures. `Val(W)` / `Val(W ÷ 2)` with `W` a LOCAL does not
# const-fold once it is captured by a `_tune_one` closure: trim reported
#   unresolved call ... _axpy_phase!(Val{8}(), %new()::Val{_A} where _A, ...)  (simd_kernels.jl:194)
# i.e. the second Val was still being CONSTRUCTED at run time, which is an unresolved call under
# `juliac --trim` and took 10 C-ABI symbols with it (daxpy/dgesvd/dgbtrf/dgeqp3/dgels/dgehrd/dgecon/
# dorghr/dpocon/dtrcon — everything reaching `_axpy_simd!`). A module-level const IS its concrete type,
# so passing it introduces no construction at all. This is the boring fix; it needs no new dependency
# and no type-level machinery beyond what is already here.
const _AXPY_VW_F64 = Val(_vwidth(Float64))          # full width, F64 probe
const _AXPY_VHW_F64 = Val(_vwidth(Float64) ÷ 2)     # narrow (half) width, F64 probe

# DERIVE (2026-08-19), replacing the OncePerProcess duel: `_at_axpy_band` (cpuinfo.jl) keys on the
# datapath — see there for the mechanism, the fleet table, and the one unresolved probe disagreement.
# BEHAVIOUR-NEUTRAL BY CONSTRUCTION: the formula reproduces what the duel already resolved on each box
# (Zen4 208, Zen3 4), so this buys determinism, not a new arm. That matters because the ENTIRE BLAS-1
# gate ladder is governed by THIS knob on every fleet box — `2·n·8 ≤ 16 MB < L3` at n ≤ 1e6 — so an
# unforced change here lands directly on gate cells, including the n=1e6 cell that 208 exists to close.
# PDM: Derived — formula over detected consts: `_at_axpy_band(_HW)`
const _AXPY_BAND = @load_preference("axpy_unroll", _at_axpy_band(_HW))::Int
@inline _axpy_band() = (f = _FKR_axpy_unroll[]; f >= 0 ? f : _AXPY_BAND)

# SECOND KNOB, DRAM REGIME — ITS OWN PREFERENCE AND ITS OWN GATE. It previously lived inside the
# `axpy_unroll` block and fell back to `_AXPY_UNROLL_PREF`, which (a) silently collapsed two
# independently-measured knobs onto one value as soon as either was pinned, and (b) left NO
# `axpy_dram` preference to set, so the trim/.so build could not pin it — and req#8b requires every
# Measure-tier knob to be pinned there, since a runtime benchmark is not trim-safe. That is exactly
# what made `daxpy_64_` fail trim checking.
# DERIVE (2026-08-19), replacing the OncePerProcess duel: `_at_axpy_dram` (cpuinfo.jl) keys on the
# datapath, which is this knob's actual physical criterion — see there for the mechanism and the
# measured fleet table. The duel it replaces resolved the 17%-SLOWER arm on Zen4 in 7 of 9
# fresh processes and flipped in the other 2, so the shipped kernel was both wrong and per-process
# non-deterministic. Validated offline against the fleet descriptors in test/autotune_tests.jl.
# PDM: Derived — narrow 256-bit arm iff the datapath double-pumps; +17% Zen4, loses on Zen3. | tune: n/a
const _AXPY_DRAM = @load_preference("axpy_dram", _at_axpy_dram(_HW))::Int
@inline _axpy_dram() = (f = _FKR_axpy_dram[]; f >= 0 ? f : _AXPY_DRAM)

# Static ladder: runtime knob -> compile-time `Val`, one branch, each arm statically dispatched (no
# dynamic `Val(u)` in the hot path, so this stays allocation-free and StrictMode-clean).
# `nroute` — THE ROUTE WIDTH, when a caller has split this axpy across workers. Defaults to `-1`,
# meaning "route from `n`", which is every serial call and keeps them byte-identical to before.
#
# WHY IT IS NEEDED HERE AT ALL, and it is req#11 and not an optimisation. Every arm below writes
# `muladd(a, x[i], y[i])` per element — vector body, W-wide loop and tail pieces alike — so the arms
# carry no cross-element accumulation and agree bitwise AS LONG AS `muladd` contracts the same way in
# each. That proviso is the gap: `muladd` is licensed to fuse or not at LLVM's discretion, and the arms
# move which elements land in a full vector and which in the tail pieces, so a length-dependent arm
# choice puts the guarantee in the compiler's hands rather than the source's. req#11 does not allow
# that — any size-keyed branch a chunk body can reach takes its size from the route, not from the
# slice. So a partitioned caller passes the WHOLE problem's length and computes on its slice, and
# test/level1_tests.jl pins the result bitwise at several thread counts and several tail shapes.
@inline function _axpy_simd!(n::Int, a::T, x, y, pf::Int = 0, nroute::Int = -1) where {T <: BlasReal}
    nrt = nroute < 0 ? n : nroute
    # THE KNOB ONLY GOVERNS WHERE IT WAS MEASURED. `_measure_axpy_unroll` probes past L1, so its answer
    # applies past L1 and nowhere else — the probe-regime rule, and here it is not academic. Measured on
    # Zen4 (freq-locked, plots.jl) with the tuned value applied at EVERY size, against the fixed 4:
    #     1k 1.095->1.046 | 3k 1.025->1.012 | 10k 1.007->0.997 | 30k 1.002->1.000
    #     100k 1.009->1.015 | 300k 1.007->1.018 | 1e6 0.986->0.993
    # Narrow wins past L2 and LOSES inside it: applying one value everywhere traded the n=1e6 miss for a
    # new n=1e4 miss. The optimum is size-dependent as well as machine-dependent, so the residency split
    # is part of the knob, not a detail.
    # Short calls (complex `ger` per column, tails) also skip the OncePerProcess lookup entirely.
    (nrt < 4 * _UNROLL * _vwidth(T) || nrt * sizeof(T) <= _L1_BYTES) &&
        return _axpy_unrolled!(Val(_UNROLL), n, a, x, y, pf)
    # `pf > 0` (ger's prefetching caller) stays on the interleaved body: its prefetch distance is tuned
    # against that step, and the phase bodies do not carry the prefetch block.
    pf > 0 && return _axpy_unrolled!(Val(_UNROLL), n, a, x, y, pf)
    # THREE REGIMES, each governed by a probe measured IN that regime. Applying one knob across the whole
    # range above L1 regressed Zen4 twice: first the tuned DEPTH broke n=1e4, then the tuned SHAPE broke
    # n=1e5/3e5 (1.018 -> 0.986 and 1.020 -> 0.981) while helping only past L3. Cache-resident streaming
    # and DRAM streaming are different problems and get different knobs.
    # ⚠ RESIDENCY COUNTS EVERY LIVE STREAM, AND axpy HAS TWO — `y` is read-modified-written and `x` is
    # read, so the working set is 2·n·sizeof(T), not n·sizeof(T). This tested ONE stream and therefore
    # mis-routed a whole regime on any box where 2n·sizeof(T) straddles L3.
    #
    # It was expensive. Zen4 (L3 = 16 MB): n=1e6 is a 16 MB working set — physically far-memory —
    # but 8 MB > 16 MB is false, so the cell was governed by `_axpy_band`, whose probe sits at a 4 MB
    # working set where the candidates are a 1-2% coin toss. Measured in the gate regime at that cell,
    # the phase-narrow arm beats the band incumbent by 5.6-10%; that is the long-standing n=1e6 miss.
    #
    # ⚠ THIS DOES NOT EXPLAIN THE CROSS-µARCH SPLIT, and it was briefly claimed that it did. Measured
    # L3/W on 2026-08-07: Zen4 16 MB / W=8, Zen5 16 MB / W=8, Zen3
    # 32 MB / W=4. Zen4 and Zen5 are IDENTICAL in L3, vector width and therefore regime at every n — and
    # they still want opposite kernels: at ws=L3 and at ws=4·L3, phase-narrow beats the incumbent by
    # 5.6-10% on Zen4 and LOSES by 0.6-1.4% on Zen5 (noise floors 0.04-0.71%, so both are resolvable).
    # Only Zen3's boundary moves with its larger L3. So the shape knob is genuinely Measure tier: the
    # optimum inverts between two µarchs on which every detected const is equal, which is precisely the
    # req#8b tell for "not predictable from a detected const". The residency fix below is still correct
    # on its own terms — a two-stream op has a two-stream working set — it just is not the explanation.
    #
    # `>=` not `>`: a working set equal to the entire L3 leaves room for nothing else and behaves as
    # non-resident, which is exactly what the 1.155 measurement at that cell shows.
    # PDM: DERIVE tier — a residency criterion over a detected const, no new knob.
    # (Line ~324's L1 cutoff has the same one-stream shape. Left alone deliberately: every cell it
    # governs gates ≥ 1.0, so changing it would be an unmeasured edit to working code.)
    u = 2 * nrt * sizeof(T) >= _L3_BYTES ? _axpy_dram() : _axpy_band()
    W = _vwidth(T)
    return u == 2 ? _axpy_unrolled!(Val(2), n, a, x, y, 0) :  # req8-ok: candidate arm, literal required for specialization
        u == 8 ? _axpy_unrolled!(Val(8), n, a, x, y, 0) :  # req8-ok: candidate arm, literal required for specialization
        u == 104 ? _axpy_phase!(Val(4), Val(W), n, a, x, y) :  # req8-ok: candidate arm, literal required for specialization
        u == 108 ? _axpy_phase!(Val(8), Val(W), n, a, x, y) :  # req8-ok: candidate arm, literal required for specialization
        u == 208 ? _axpy_phase!(Val(8), Val(W ÷ 2), n, a, x, y) :  # req8-ok: candidate arm, literal required for specialization
        _axpy_unrolled!(Val(4), n, a, x, y, 0)  # req8-ok: candidate arm, literal required for specialization
end

# `nroute` — THE ROUTE WIDTH, as on `_axpy_simd!` above and for the same req#11 reason: the L1-residency
# predicate below is size-keyed, so a worker routing from its own slice length can take the hand-unrolled
# arm where the unsplit call takes the `@simd ivdep` one. Both arms write one `a * x[i]` per element, with
# no cross-element accumulation, so they agree bitwise; but which elements land in a full vector and which
# in the tail pieces moves between them, and that is the compiler's rounding to decide once `muladd`-class
# contraction is in play. Route from the whole, compute on the slice. Defaults to `-1` = "route from `n`",
# which is every serial call.
@inline function _scal_simd!(n::Int, a::T, x, nroute::Int = -1) where {T <: BlasReal}
    nrt = nroute < 0 ? n : nroute
    px = _ptr(x); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    xc = _carrier_arr(x)   # `x` itself when the caller passed an array; nothing for a Ptr segment
    GC.@preserve x begin
        va = V(a)
        i = 0
        # Beyond L1, HAND-UNROLLING LOSES TO `@simd ivdep`. Measured 2026-07-30, Zen4 freq-locked,
        # one process, back-to-back, plots.jl's own L1 regime (`_L1REP` reps on the same vector) — GB/s of
        # this kernel vs the identical pointer loop written as `@simd ivdep for i in 1:n`:
        #     n=1e3  0.99   n=3e3  0.98   n=1e4  1.01   n=3e4  1.00
        #     n=1e5  1.04   n=3e5  1.03   n=1e6  1.08
        # The crossover is L1 residency: 3e3·8 = 24 KB fits a 32 KB L1 (manual unroll wins), 1e4·8 = 80 KB
        # does not (ivdep wins). So keep the explicit 4× unroll while resident — it pipelines a short loop
        # better — and hand the rest to LLVM, which picks its own unroll/addressing and does better.
        # This is also the ACTUAL scal gate gap, and it is NOT a memory-parallelism story: at n=1e6 (8 MB
        # in a 16 MB L3) a plain Julia `x[i] *= a` loop reaches 152.8 GB/s where this kernel reached 141.6
        # — PB/raw = 0.927 against the gate's PB/AOCL = 0.923, i.e. AOCL is simply achieving what the naive
        # loop achieves. The genuine DRAM regime (n=4e6, 32 MB) sits at 76-79 GB/s with PB/raw = 0.973.
        # PDM: DERIVE tier (L1 residency over a detected const), no new knob.
        # OPEN CELL (2026-08-06, Zen4/Zen4 freq-locked): this branch reads ~0.993 vs OpenBLAS in
        # the L2 band — gate scal n=30000 0.992-0.993 over two independent runs. It is a FLAT ~0.6%
        # bandwidth difference, not a per-call cost: PB 174.2-174.9 GB/s vs OB 175.3-176.1 GB/s across
        # n=2e4/3e4/4e4, where every cell moves the same total bytes (plots.jl's reps ∝ 1/n). Zen3 does
        # NOT show it (1.006 at the same sizes), and n≤1e4 and n≥1e5 gate on both boxes.
        # FALSIFIED for this cell — do not re-chase (all measured, bench/probes/scal_live.jl in the live
        # rep-loop regime unless noted):
        #   · the public entry frame — fixed in 989ade4, and the BARE ivdep loop still reads 0.9951 here;
        #   · loop shape — ivdep 0.9956, 2× 0.9959, 4× 0.9919, and a flat-1× shape is the WORST of the
        #     four at 0.9814. ⚠ That 1× arm is INDEX-SCALED (`px + i*sz`), so it is not OpenBLAS's loop:
        #     `dscal_k_COOPERLAKE` is pointer-bumped against a precomputed end. Nobody disassembled what
        #     LLVM emitted for the arm either, and LLVM rewrites addressing and may re-unroll. Read this
        #     line as "a 1× source shape loses", NOT as "OB's loop transcribed loses";
        #   · the `_axpy_band`/`_axpy_dram` knob lookup (+0.6 ns) and the `::AbstractVector` return
        #     annotation on the backend entry (0.27%, identical with/without/`::typeof(x)`);
        #   · the harness's unused SECOND array (plots.jl's L1 maker is `(randn(s), randn(s))` but scal
        #     touches only c[1]) — dropping it moves neither arm (ob1 1.002, pb1 0.9946);
        #   · unroll DEPTH and NON-TEMPORAL stores — falsified earlier, see the note below;
        #   · INLINING into the caller's loop (the last structural difference from OpenBLAS, which
        #     enters via an opaque ccall per call): forcing it back out of line reads 0.9912 against
        #     0.9924 inlined — no change.
        #   · the LOAD/STORE GROUPING. Disassembled 2026-08-06: LLVM's 4× unroll of the ivdep branch
        #     below issues ALL FOUR loads and only then all four stores (`vector.body40`: 4×vmulpd into
        #     zmm2-5, then 4×vmovupd), where OB alternates 1:1 and bumps a pointer against a precomputed
        #     end. Grouping four loads ahead of four stores is the textbook anti-pattern for a
        #     store-bound stream, so an arm was written with our depth, OB's interleave AND OB's
        #     pointer-bump addressing (the one combination `v1`/`v4` did not cover). It is not faster:
        #     0.996 at n=3e4, 0.990 at n=1e5, 0.954 at n=3e5. The grouping is not the mechanism.
        # THE SHAPE OF THE CELL, which is the best clue it has: the miss is a NOTCH. n=1e4 (80 KB) and
        # n≥1e5 (800 KB) both GATE, and both run the IDENTICAL ivdep branch below — only 160-320 KB
        # misses. Identical code either side means the mechanism is working-set-dependent µarch behaviour
        # (L2 prefetch pacing / replacement / store-drain), not instruction selection. That n=1e4 gates
        # is also the real argument that the deficit is per-BYTE not per-CALL, and it is much stronger
        # than the "flat across 2e4/3e4/4e4" line above: n=1e4 runs 3× the reps, so any per-rep cost
        # would miss 3× harder there. It does not.
        # Note the opaque-ccall asymmetry runs the OTHER way — OB pays ~266 LBT trampoline entries per
        # sample INSIDE its timed window and PB pays none, so OB's raw kernel beats our best loop by
        # somewhat MORE than the ratio says.
        #
        # ALIGNMENT IS DEAD FOR THE GATE REGIME — do not write the offset-pointer probe this comment
        # used to recommend. Measured 2026-08-06: the harness's arrays are unconditionally 64-byte
        # aligned, 1600/1600 across n=1e4..3e5 (allocator property of Julia's large-Memory path, not a
        # call-context one). An offset sweep would probe a regime the gate never generates. This is
        # scoped to the harness: a user-supplied misaligned view in production is a separate question.
        #
        # THE NEXT INSTRUMENT IS `perf stat`, and the plan is written out here because building it is
        # ~40 min and picking it up cold is where this cell keeps stalling. Native CLI, so rule-safe.
        #   · ISOLATE BY SUBTRACTION, not by delay flags. The maker (`randn(n)`×2 per sample) writes the
        #     whole working set and is 60-85% of wall time — its L2 traffic would swamp a 0.7% signal.
        #     Add a `count` mode to the probe: `scal_live.jl count <pb|ob|setup> <n> <S>` doing S
        #     iterations of "fresh pair + the live rep loop", where `setup` omits only the rep loop (but
        #     still calls its arm ONCE, so compilation is equalized). Subtract the setup run.
        #     The `ob` arm is a JUSTIFIED exception to never-re-measure-references: the v3 cache holds
        #     OpenBLAS's TIMES, not its COUNTERS. Keep its numbers out of every timing table.
        #   · S=20000 at n=3e4, S=40000 at n=1e4 (~30 s each); 3 repeats. Counters are exact, so the
        #     3× spread of the differences IS the error bar.
        #   · Two groups of 6 (Zen4 has 6 general counters — more would multiplex):
        #     traffic:  ls_dmnd_fills_from_sys.local_l2, ls_hw_pf_dc_fills.local_l2,
        #               l2_request_g1.rd_blk_l, l2_request_g1.l2_hw_pf, l2_pf_hit_l2.all,
        #               l2_pf_miss_l2_hit_l3.all
        #     occupancy: instructions, cycles, ls_dispatch.store_dispatch, ls_dispatch.ld_dispatch,
        #               de_no_dispatch_per_slot.backend_stalls, ls_stlf
        #   · NORMALIZE PER LINE PER PASS (lines L=n/8, passes P=S·_L1REP(n)); per-byte and per-rep both
        #     hide the ~1-fill-per-line-per-pass structure. Signal is the difference of differences:
        #         G = [r_pb(3e4) − r_ob(3e4)] − [r_pb(1e4) − r_ob(1e4)]
        #     i.e. the miss minus the cell that gates on the SAME code path.
        #   · SANITY-CHECK BEFORE READING ANYTHING: (1) demand+prefetch fills ≈ 1.0 line/line/pass for
        #     both arms at both n (both working sets exceed L1, so every line refetches each pass) — if
        #     not, the subtraction is broken; (2) cycles_pb/cycles_ob at 3e4 must reproduce ~1.007 — if
        #     the counted workload does not reproduce the gate gap it is not in the gate regime and
        #     nothing else in the run is admissible.
        #   · DECIDE: traffic G ≳ 0.007 lines/line/pass (the size of the bandwidth gap), spread under
        #     half that ⇒ PB induces more L2 traffic; then re-run with the `l2_pf_hit_l2.*` sub-masks to
        #     name the prefetcher. Traffic G ≲ 0.002 while cycles G ≈ +0.7% ⇒ same bytes, worse
        #     occupancy ⇒ read `backend_stalls`/`store_dispatch`. G ≈ 0 at BOTH n contradicts the notch
        #     and reopens the "n=1e4 gates" premise — stop rather than force an interpretation.
        #   · ONLY IF the verdict is "same traffic, worse occupancy" is an exact-asm arm worth writing,
        #     and it then needs `llvmcall`/inline asm — you cannot make LLVM emit OB's five-instruction
        #     loop from Julia source, and trying reproduces the source-vs-emitted mismatch struck above.
        #
        # ⚠ RESOLUTION IS CONFIGURATION-BOUND, and the earlier note here overstated it. Duplicating an
        # arm in one run gave 0.02% / 0.7% / 6.5% at n=3e4/1e5/3e5 — but `samples=400 seconds=0.15`
        # does NOT deliver 400 samples: the `seconds` budget includes the maker, and two `randn(n)`
        # calls dominate it at large n. Measured actual counts: 80 / 80 / 41. So the 6.5% is mostly
        # low-N sampling error in a starved window, NOT a property of the machine — raising `seconds`
        # shrinks it roughly as 1/√N. The n=3e4 floor (0.02%, and there the window is not starved) is
        # what makes the falsifications above trustworthy; the n≥1e5 entries are the weak ones.
        # And the 6.5% is NOT ordinary sampling error either: within-window spread at n=3e5 is ~5%
        # p10-p90, so a median over 41 samples has SE ≈ 0.4% and two duplicates should differ by ~0.55%
        # RMS. Seeing 6.5% — an order of magnitude more — means the per-sample distribution is SHIFTING
        # or BIMODAL between windows (page-placement/allocator modes on fresh 2.4 MB mmaps) and the
        # median hops modes. So raising `seconds` alone will NOT reliably get under 1%; the arms have to
        # be POOLED OVER ROTATED ROUNDS so each samples the same mode mixture. Do not extrapolate a
        # floor from √N — measure it with the duplicate, every time.
        # Prescription for a probe at these sizes: `seconds` 0.7 / 1.0 / 2.0 at n=3e4 / 1e5 / 3e5, with
        # 2 / 2 / 4 rounds; keep `evals=1` (the gate uses it, and >1 would average away exactly the
        # per-context variance being characterised); keep `reps` at `_L1REP` — raising it amortises
        # setup but changes the warmup-vs-steady-state split INSIDE the timed region, which is a
        # probe-regime violation with extra steps. Print the per-round medians (as plots.jl:267 does):
        # monotone across rounds = drift, jumping = the mode-hopping above.
        # Two rules for any future scal probe: duplicate the ANCHOR arm (`pb`, the one every ratio is
        # formed against), and ROTATE arm order per round like the gate does (plots.jl:252-255) rather
        # than merely putting the duplicate last. First-in-last-slot bounds only maximal-separation
        # drift — conservative, and its failure mode is calling a resolvable cell unresolvable.
        if nrt * sizeof(T) > _L1_BYTES   # `nrt`, not `n`: route from the whole problem (see the header)
            # `@simd ivdep` must stay: hand-unrolling was measured WORSE past L1 (see above). `_stcb!`
            # is a plain store in release, so the vectorizer sees the same loop.
            # The loop covers a multiple of `step` elements, so the vectorizer needs no scalar epilogue; the
            # remaining fewer than `step` elements go through `_scal_rest!`.
            m = n & -step
            @inbounds @simd ivdep for j in 1:m
                _stcb!(xc, 0, px, j, a * unsafe_load(px, j))
            end
            _scal_rest!(xc, px, a, m, n)
            return x
        end
        # FALSIFIED 2026-07-30 (Zen4, freq-locked, plots.jl op=scal): scal misses AOCL ONLY at
        # n=1e6 (8 MB against a 16 MB L3, doubled by RMW read + dirty-writeback) and gates everywhere
        # smaller. Deepening the unroll to 8 for that regime — i.e. 8 cache lines in flight instead of
        # 4 — moved it 0.91 → 0.92, noise. So lines-in-flight is NOT the mechanism; do not re-try depth.
        # Also do not re-try NON-TEMPORAL stores: this is a load+store to the SAME address (an RMW), the
        # line is already resident from the load so there is no RFO to skip, and NT on the identical
        # structure was measured at ger n=1024 0.99 → 0.45 (see kb pureblas-zen5-ger).
        # Note `_UNROLL = 4`'s upstream justification ("reductions use 4 independent accumulators so the
        # FMA/add latency is hidden") does NOT apply here — `_scal_simd!` has no accumulator — but the
        # measurement above says the value is not what is costing us, so it stays.
        while i + step <= n
            o = i * sz
            _vstcb!(xc, 0, px, i, W, va * vload(V, px + o))
            _vstcb!(xc, 0, px, i + W, W, va * vload(V, px + o + W * sz))
            _vstcb!(xc, 0, px, i + 2W, W, va * vload(V, px + o + 2W * sz))
            _vstcb!(xc, 0, px, i + 3W, W, va * vload(V, px + o + 3W * sz))
            i += step
        end
        _scal_rest!(xc, px, a, i, n)
    end
    return x
end

# `x[i+1:n] .*= a` for the elements left after the unrolled loop: whole vectors, then the fewer than W
# remaining as binary pieces (nothing outside x[1:n] is touched).
@inline function _scal_rest!(xc, px::Ptr{T}, a, i::Int, n::Int) where {T}
    V = _vec(T); W = _vwidth(T); sz = sizeof(T); va = V(a)
    while i + W <= n
        _vstcb!(xc, 0, px, i, W, va * vload(V, px + i * sz))
        i += W
    end
    if i < n
        _tail_pieces(i, n - i, Val(W)) do vh, j
            Vh = Vec{_pw(vh), T}
            _vstcb!(xc, 0, px, j, _pw(vh), Vh(a) * vload(Vh, px + j * sz))
        end
    end
    return nothing
end

# Complex scal: x .*= (alr + i·ali). Bandwidth-bound (read-modify-write), so minimise the shuffle chain:
# for a SCALAR multiplier, one swap-adjacent-pairs shuffle suffices — result = v·alr + swap(v)·[−ali,+ali…]
# (= [r·alr − i·ali, i·alr + r·ali, …] on the interleaved [r i r i…] buffer). One shuffle/vector (vs 3 for
# deinterleave+interleave), 4× unrolled to saturate memory bandwidth. `n` counts COMPLEX elements.
#
# With vectors of a whole cache line and x within L2, a step loads its 8 lines first and stores them
# last. Measured on Zen4, time with 2 lines per step over time with 8: 1.015 at n = 1000, 1.019 at
# 3000, 1.022 at 10000 and 30000. 4 lines per step equal 2, 12 and 16 lines are within 1 % of 8, 24
# lines are 0.93 of 2. Past L2 (n = 1000000) 8 lines are 0.98 of 2, so the pairwise loop stays there.
# PDM: Literal — 8 lines per step, measured as above; applied only where 8 lines are 8 registers.
# That step holds one register per line, not `Vec{2W}` pairs: LLVM splits a pair into two loads and
# emits the loads of a step out of address order, which costs 2 % at n = 3000 to 30000 on Zen4.
# `ALG` is the multiply-rule tag (`_pair_shuf`/`_pair_sgn`): the same body serves the dual scal
# x .*= (ar + ε·ai) — only the shuffle, the sign vector and the scalar tail's `− ai·x_i` term change.
@inline _scal_cmplx_simd!(n::Int, alr::T, ali::T, x) where {T <: BlasReal} = _scal_pair_simd!(Val(:cplx), n, alr, ali, x)
@generated function _scal_pair_simd!(::Val{ALG}, n::Int, alr::T, ali::T, x) where {ALG, T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T); Wc = 2 * W          # reals per Vec = 2W; W complex
    crs = _pair_oddsel(ALG, V2, 2W, :v); sgn = _pair_sgn(ALG, 2W, V2, T)  # swap-adjacent·[−ali,ali,…] / [0,x_v,…]·[−0,ali,…]
    tr = ALG === :cplx ? :(alr * re - ali * im) : :(alr * re)
    V1 = Vec{W, T}; vs = [Symbol(:v, u) for u in 0:7]                    # one register per vector
    ld = [:($(vs[u + 1]) = vload($V1, px + o + $(u * W * sz))) for u in 0:7]
    cp = [:($(vs[u + 1]) = muladd($(_pair_oddsel(ALG, V1, W, vs[u + 1])), sv1, $(vs[u + 1]) * arv1)) for u in 0:7]
    st = [:(vstore($(vs[u + 1]), px + o + $(u * W * sz))) for u in 0:7]
    return quote
        px = _pairreal(x); arv = $V2(alr); sv = $sgn; step = 4 * $W       # 4 vectors = 4W complex/step
        GC.@preserve x begin
            i = 0
            if $(_SIMD_BYTES == _CACHELINE) && n * 2 * $sz <= _L2_BYTES
                arv1 = $V1(alr); sv1 = $(_pair_sgn(ALG, W, V1, T))
                while i + step <= n
                    o = i * 2 * $sz
                    $(ld...)
                    $(cp...)
                    $(st...)
                    i += step
                end
            end
            while i + step <= n
                @inbounds for u in 0:3
                    o = (i + u * $W) * 2 * $sz; v = vload($V2, px + o)
                    vstore(muladd($crs, sv, v * arv), px + o)
                end
                i += step
            end
            while i + $W <= n
                o = i * 2 * $sz; v = vload($V2, px + o)
                vstore(muladd($crs, sv, v * arv), px + o)
                i += $W
            end
            while i < n
                j = i + 1; re = unsafe_load(px, 2j - 1); im = unsafe_load(px, 2j)
                unsafe_store!(px, $tr, 2j - 1); unsafe_store!(px, alr * im + ali * re, 2j)
                i += 1
            end
        end
        return x
    end
end

# Complex axpy: y .+= (alr + i·ali)·x. Swap-pairs complex-multiply of x, fused straight into y.
# DECOMPOSITION (Zen3/AVX2, n=1M ≈ 32MB footprint = L3 edge, the worst point): the complex kernel
# under-extracted bandwidth with NO register spills and no prefetch/unroll sensitivity (all falsified) — so
# the residual was the compute critical path at the L3→DRAM transition, not memory. The old body was 4 vector
# ops/lane (mul xv·arv, shuffle, FMA, then a standalone `y + ax` add). Folding the y-load into the FIRST FMA
# as its addend drops it to 1 shuffle + 2 FMAs = 3 ops/lane (−25%), identical numerics, shorter dep chain
# (yv feeds the FMA directly): t = yv + xv·arv ; result = t + swap(xv)·sv. ISA-neutral. Controlled same-process
# A/B @1M: 96.5→99.1 GB/s, PB/OB 0.937→0.958 (5/5 trials). Residual vs OB is complex-specific L3-edge
# scheduling (shuffle+2FMA density limits bandwidth for OB's complex too: real 111 vs complex-OB 104 GB/s at
# matched 32MB/bytes). 4× unrolled (bandwidth-bound: reads x+y, writes y). `n` counts COMPLEX elements.
# PAST-L2 VARIANT: 256-bit vectors, and the iteration PHASE-SEPARATED (all x loads, all y loads, all
# compute, all stores) — the shape OpenBLAS's zaxpy_kernel_4 uses (verified by disassembly: it is a ymm
# kernel even under the Cooperlake dispatch, with all loads issued up front and the stores batched).
#
# BOTH halves are required, and only past L2. Measured Zen4, freq-locked (GB/s, shipped / narrow+phase /
# native+phase / OpenBLAS):
#   n=1e3   129.7 /  78.6 /  77.3 / 119.7      n=1e5  108.0 / 111.9 / 106.7 / 112.5
#   n=4096  130.0 / 113.4 / 112.8 / 129.2      n=3e5  105.0 / 110.5 / 103.2 / 109.9
#   n=1e4   128.8 / 117.4 / 118.6 / 126.4      n=1e6   69.5 /  69.9 /  69.2 /  70.7
#   n=3e4   114.2 / 106.9 / 107.8 / 111.8
# The n=1e3 column of this table is not reproducible with the current `@generated`/`@inline` bodies (the
# two arms tie there; see the residency note above `_axpy_cmplx_simd!`, which is the rule that selects the
# arm). The narrow width pays once a stream leaves L2.
#
# `U` = vector groups per block, a `Val` so each arm is straight-line code (same as real `_axpy_phase!`).
# It was a hardcoded 4 here while the real kernel ships a U=8 band arm (`_axpy_simd!`'s 208 case), so the
# complex kernel could never hold as many loads in flight as its real twin. `_ZAXPY_PHASE_U` derives it.
#
# `ALG` is the multiply-rule tag (`_pair_shuf`/`_pair_sgn` above): the same body serves the dual axpy
# y .+= (ar + ε·ai)·x — only the shuffle, the sign vector and the scalar tail's `− ai·x_i` term change.
@inline _axpy_cmplx_phase!(l::Val, u::Val, n::Int, alr::T, ali::T, x, y) where {T <: BlasReal} =
    _axpy_pair_phase!(Val(:cplx), l, u, n, alr, ali, x, y)
@generated function _axpy_pair_phase!(::Val{ALG}, ::Val{LANES}, ::Val{U}, n::Int, alr::T, ali::T, x, y) where {ALG, LANES, U, T <: BlasReal}
    V = Vec{LANES, T}; sz = sizeof(T); cpx = LANES ÷ 2
    crs = _pair_oddsel(ALG, V, LANES, :xv); sgn = _pair_sgn(ALG, LANES, V, T)
    tr = ALG === :cplx ? :(unsafe_load(py, 2j - 1) + alr * xr - ali * xi) : :(unsafe_load(py, 2j - 1) + alr * xr)
    lx = [:($(Symbol(:xv, u)) = vload($V, px + (i + $u * $cpx) * 2 * $sz)) for u in 0:(U - 1)]
    ly = [:($(Symbol(:yv, u)) = vload($V, py + (i + $u * $cpx) * 2 * $sz)) for u in 0:(U - 1)]
    cp = [
        :(
            $(Symbol(:rv, u)) = muladd(
                $(_pair_oddsel(ALG, V, LANES, Symbol(:xv, u))), sv,
                muladd($(Symbol(:xv, u)), arv, $(Symbol(:yv, u)))
            )
        ) for u in 0:(U - 1)
    ]
    st = [:(vstore($(Symbol(:rv, u)), py + (i + $u * $cpx) * 2 * $sz)) for u in 0:(U - 1)]
    return quote
        $(Expr(:meta, :inline))
        px = _pairreal(x); py = _pairreal(y); arv = $V(alr); sv = $sgn; step = $U * $cpx
        GC.@preserve x y begin
            i = 0
            @inbounds while i + step <= n
                $(lx...)                       # phase 1: x stream
                $(ly...)                       # phase 2: y stream
                $(cp...)                       # phase 3: compute
                $(st...)                       # phase 4: stores batched
                i += step
            end
            @inbounds while i + $cpx <= n
                o = i * 2 * $sz; xv = vload($V, px + o)
                t = muladd(xv, arv, vload($V, py + o))
                vstore(muladd($crs, sv, t), py + o); i += $cpx
            end
            @inbounds while i < n
                j = i + 1; xr = unsafe_load(px, 2j - 1); xi = unsafe_load(px, 2j)
                unsafe_store!(py, $tr, 2j - 1)
                unsafe_store!(py, unsafe_load(py, 2j) + alr * xi + ali * xr, 2j)
                i += 1
            end
        end
        return y
    end
end

# Is the past-L2 variant actually faster HERE? PDM **DERIVE** tier as of 2026-08-19 — `_at_zaxpy_narrow`
# (cpuinfo.jl) = `_datapath_bytes(hw) <= 32`, with the measured fleet table there. The WINDOW is
# likewise Derived: one stream leaving L2.
#
# THIS COMMENT USED TO SAY "Measure tier ... which no formula over the detected consts predicts — the
# req#8b tell", and then named the mechanism in the same breath: "it is a datapath property (Zen4
# double-pumps 512-bit ops over a 256-bit path, so the wide vector buys no bandwidth on a memory-bound
# kernel; a true 512-bit datapath can flip the sign)". That mechanism IS a formula over detected
# consts — `_datapath_bytes` folds the double-pump fact in and already existed. The tell was misread:
# not-predictable-from-simd-width is not the same as not-predictable-from-any-const. Same misreading
# retired the real-axpy pair the same day.
#
# The naive guess `_double_pumped` is WRONG here and the measurement says so: it would give Zen3 the
# wide arm, and Zen3 resolves narrow in 6 of 6 fresh processes. Only the datapath WIDTH separates the
# three microarchitectures correctly. Zen5 is the one arm the formula changes and is UNMEASURED.
@inline _zaxpy_narrow_lanes(::Type{T}) where {T} = 32 ÷ sizeof(T)      # 256 bits
# PHASE-KERNEL UNROLL — PDM **Derive** tier, criterion = REGISTER BUDGET. Each group of the phase body
# keeps its x, y and result vectors live across the block (that is what phase separation means: all loads
# land before any store), so a group costs 3 registers; `arv`, `sv` and the two FMA temporaries reserve
# 4 more. `U = (nvreg − 4) ÷ 3` is the widest block that fits, capped at 8 — the real kernel's widest
# shipped arm (`_axpy_simd!` 208), so the two twins never diverge in shape.
#   AVX2 (16 regs)   → (16−4)÷3 = 4  — the value that was hardcoded here, so AVX2 code is UNCHANGED.
#   AVX-512 (32 regs) → (32−4)÷3 = 9 → 8.
# `_ZAXPY_PHASE_UV` is the pre-built `Val` for the same trim reason as `_AXPY_VW_F64`: a `Val(u)` built
# from a const inside the ladder is fine, but a module-level singleton makes the "no construction at all"
# property explicit and shared by all three call sites.
# PDM: Derived — formula over `_NVREG`; the fleet table is in bench/probes/zaxpy_phase_u.jl (Zen4).
const _ZAXPY_PHASE_U = min(8, (_NVREG - 4) ÷ 3)
const _ZAXPY_PHASE_UV = Val(_ZAXPY_PHASE_U)
# PDM: Derived — the criterion IS the datapath: narrow arm iff _datapath_bytes <= 32. | tune: n/a
const _ZAXPY_NARROW_PREF = @load_preference("zaxpy_narrow", nothing)
@static if isnothing(_ZAXPY_NARROW_PREF)
    # Seeded with the derived value; `PUREBLAS_FORCE_zaxpy_narrow` may override it in `__init__`
    # (`_init_force_knobs!`, level2.jl). Ref rather than const so that hook survives the conversion —
    # a Derive-tier knob with no override costs a source edit + commit + fleet_sync to A/B, measured.
    const _ZAXPY_NARROW_REF = Ref{Bool}(_at_zaxpy_narrow(_HW))
    @inline _zaxpy_narrow() = _ZAXPY_NARROW_REF[]
else
    @inline _zaxpy_narrow() = _ZAXPY_NARROW_PREF::Bool
end

# The size test comes FIRST so short calls (complex `ger`, per column) never even reach the
# OncePerProcess lookup and run byte-identical code to before.
# THE L1..L2 BAND — PDM **Derive** tier, criterion = WORKING-SET RESIDENCY IN L1.
#
# `bytes` counts ONE complex array, but axpy touches TWO streams (x read, y read-modify-write), so the
# footprint is `2*bytes`. The measured crossover is exactly where that footprint stops fitting in L1:
# while both streams are L1-resident the interleaved body's shorter dependency chain wins; once they are
# not, the phase-separated body's batched loads (more outstanding misses) win. Hence `2*bytes <= _L1`.
#
# Measured, all three µarchs, freq-locked, Chairmarks median, vs the live OpenBLAS (bench/probes/
# zaxpy_arms.jl). "wide" = interleaved incumbent, "ph" = 256-bit phase; ratios are PB/OB:
#            Zen5 (L1 48K)          Zen4 (L1 32K)          Zen3 (L1 32K)
#   n=1000   1.386 / 1.222  wide    1.094 / 1.092  tie     (L1-resident, wide kept)
#   n=2000   0.905 / 1.024  PH      1.014 / 1.011  tie
#   n=3000   0.919 / 1.037  PH      1.002 / 1.009  PH
#   n=6000   0.891 / 1.025  PH      0.875 / 0.998  PH
#   n=1e4    0.871 / 1.011  PH      0.999 / 1.003  PH      0.999 / 1.011  PH
#   n=2e4    1.005 / 1.004  tie     0.988 / 1.004  PH
#   n=6e4    0.996 / 0.988  tie     0.955 / 1.014  PH
# The rule predicts every point: Zen5 n=1000 is 32K ≤ 48K L1 ⇒ wide (1.386, and phase would cost 12pp);
# Zen5 n=2000 is 64K > 48K ⇒ phase (0.905 → 1.024). It also repairs Zen4 cells this campaign was not
# even chasing (n=6000 0.875 → 0.998, n=6e4 0.955 → 1.014).
#
# WHY DERIVE AND NOT MEASURE: an on-host `OncePerProcess` A/B here read 2,2,0,0,2,2,1,2 across eight
# fresh processes on ONE box — the arm times differ by less than the run-to-run noise of a ~5 µs call, so
# the knob selected on noise and landed on the WRONG arm (code 2, ~0.89) while the true winner was +15%.
# A residency criterion is const-folded, trim-safe, and identical every load. This is the req#8b "Yes ⇒
# Derive" branch: the optimum IS predictable from a detected const.
#
# The old "phase is CATASTROPHIC while resident (78.6 vs 129.7 at n=1e3)" note is NOT reproducible and is
# retired: that measurement predates the `@generated`/`@inline` meta fix, which is exactly the bug that
# made `Vec` args pass BY POINTER and demoted the caller's accumulators. At n=1000 the two now tie on
# Zen4 (184.6 vs 184.9). Zen5 still prefers wide deep in L1, which the residency cut already honours.
@inline _axpy_cmplx_simd!(n::Int, alr::T, ali::T, x, y) where {T <: BlasReal} = _axpy_pair_simd!(Val(:cplx), n, alr, ali, x, y)
# `alg` is the multiply-rule tag (`_pair_shuf`); the dual axpy takes the SAME residency ladder — the arms
# are a scheduling choice over identical bytes, nothing in them is algebra-dependent.
@inline function _axpy_pair_simd!(alg::Val, n::Int, alr::T, ali::T, x, y) where {T <: BlasReal}
    bytes = n * 2 * sizeof(T)                       # ONE array; the footprint is 2*bytes
    # Past L2 keeps its own **Measure** knob untouched — it is a datapath question (see `_zaxpy_narrow`),
    # it was measured in its own regime, and those sizes gate today.
    bytes > _L2_BYTES && return _zaxpy_narrow() ?
        _axpy_pair_phase!(alg, Val(_zaxpy_narrow_lanes(T)), _ZAXPY_PHASE_UV, n, alr, ali, x, y) :
        _axpy_pair_wide!(alg, n, alr, ali, x, y)
    # Derived band rule. Narrow lanes (256-bit) — NOT full width: at n=1e4 on Zen5 the full-width phase
    # arm measured 0.890 against the narrow arm's 1.011, so the win is the SCHEDULING STRUCTURE, not the
    # vector width. Same conclusion as real axpy, reached independently here.
    return 2 * bytes > _L1_BYTES ?
        _axpy_pair_phase!(alg, Val(_zaxpy_narrow_lanes(T)), _ZAXPY_PHASE_UV, n, alr, ali, x, y) :
        _axpy_pair_wide!(alg, n, alr, ali, x, y)
end

# PDM: Derived — 4 cache lines of y per block at full vector width, at most the 8 groups whose x, cross
# product and result fit 16 registers when the y loads fold into the multiply-adds. 4 groups on AVX-512,
# 8 on AVX2.
const _ZAXPY_COLD_U = min(8, 4 * _CACHELINE ÷ _SIMD_BYTES)

"""
    _axpy_cmplx_cold!(n, alr, ali, x, y)

`_axpy_cmplx_simd!` for a column of a sweep in which `x` is cache-resident and `y` is not (complex and
dual `ger`: every column is a new `y`). The caller decides, because residency follows from the footprint
of the whole sweep and not from the length of one column.

All misses are lines of `y`, so the arm keeps as many of them in flight as it can: full-width vectors
need half the reorder-buffer and store-queue entries per line of 256-bit ones on a 512-bit machine. In
an axpy whose `x` misses as well, the 256-bit arm of `_axpy_cmplx_simd!` is as fast or faster.
"""
@inline _axpy_cmplx_cold!(n::Int, alr::T, ali::T, x, y) where {T <: BlasReal} = _axpy_pair_cold!(Val(:cplx), n, alr, ali, x, y)
@inline _axpy_pair_cold!(alg::Val, n::Int, alr::T, ali::T, x, y) where {T <: BlasReal} =   # the dual ger takes it too
    _axpy_pair_phase!(alg, Val(_vwidth(T)), Val(_ZAXPY_COLD_U), n, alr, ali, x, y)

@inline _axpy_cmplx_wide!(n::Int, alr::T, ali::T, x, y) where {T <: BlasReal} = _axpy_pair_wide!(Val(:cplx), n, alr, ali, x, y)
@generated function _axpy_pair_wide!(::Val{ALG}, n::Int, alr::T, ali::T, x, y) where {ALG, T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    crs = _pair_oddsel(ALG, V2, 2W, :xv); sgn = _pair_sgn(ALG, 2W, V2, T)  # the multiply-rule tag, see `_pair_sgn`
    tr = ALG === :cplx ? :(unsafe_load(py, 2j - 1) + alr * xr - ali * xi) : :(unsafe_load(py, 2j - 1) + alr * xr)
    return quote
        px = _pairreal(x); py = _pairreal(y); arv = $V2(alr); sv = $sgn; step = 4 * $W
        GC.@preserve x y begin
            i = 0
            while i + step <= n
                @inbounds for u in 0:3
                    o = (i + u * $W) * 2 * $sz; xv = vload($V2, px + o)
                    t = muladd(xv, arv, vload($V2, py + o))                      # y + arv·x
                    vstore(muladd($crs, sv, t), py + o)                          # + cross(x)·sv
                end
                i += step
            end
            while i + $W <= n
                o = i * 2 * $sz; xv = vload($V2, px + o)
                t = muladd(xv, arv, vload($V2, py + o))
                vstore(muladd($crs, sv, t), py + o); i += $W
            end
            while i < n
                j = i + 1; xr = unsafe_load(px, 2j - 1); xi = unsafe_load(px, 2j)
                unsafe_store!(py, $tr, 2j - 1)
                unsafe_store!(py, unsafe_load(py, 2j) + alr * xi + ali * xr, 2j)
                i += 1
            end
        end
        return y
    end
end

# Complex dot: Σ (CJ ? conj(xᵢ) : xᵢ)·yᵢ. NO per-iteration deinterleave (too many shuffles on AVX2 — cost
# dotu 0.70 there). Instead accumulate two INTERLEAVED products: p = Σ x·y = [Σxr·yr, Σxi·yi, …] and
# q = Σ x·swap(y) = [Σxr·yi, Σxi·yr, …] — ONE shuffle (swap y) + 2 FMAs/iter, identical for dotu/dotc.
# Deinterleave only the 2 accumulators ONCE at the end; CJ flips two combine signs. 4× unrolled for the
# FMA-reduction latency. Returns Complex{T}. `n` counts COMPLEX elements.
#
# THE SAME BODY SERVES THE DUAL DOT (docs/src/dual.md, step 3): the loop is algebra-agnostic — p = Σ x·y =
# [Σ x_v·y_v, Σ x_p·y_p] and q = Σ x·swap(y) = [Σ x_v·y_p, Σ x_p·y_v] — and only the EPILOGUE knows the
# multiply rule. `ALG` selects it at codegen time: `:cplx` is the body above, byte-identical (guarded by
# bench/probes/dual_step3_native.jl); `:dual` takes value = Σ x_v·y_v and partial = Σ (x_v·y_p + x_p·y_v),
# DISCARDING the Σ x_p·y_p lane — that is the ε² term, and it may legitimately overflow (the ε²-leak test)
# while the value stays finite, which is why it must never be folded in, not even multiplied by zero. `CJ`
# is ignored for `:dual` (no conjugation on a Real; dotc == dotu). The dual instantiation returns the bare
# `(value, partial)` pair; the caller wraps it with `_mkpair`, so nothing here knows the Dual type.
@inline _dot_cmplx_simd(n::Int, x, y, ::Type{T}, cj::Val) where {T <: BlasReal} = _dot_pair_simd(Val(:cplx), n, x, y, T, cj)
@generated function _dot_pair_simd(::Val{ALG}, n::Int, x, y, ::Type{T}, ::Val{CJ}) where {ALG, T <: BlasReal, CJ}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    # Unroll from the REGISTER BUDGET (req#8), not a literal: the 2·UNR `Vec{2W}` accumulators each take 2
    # physical vector registers, so keep 4·UNR ≤ Nregs−RESERVE, where RESERVE covers the live x/y/swap
    # values. AVX2 has 16 vector regs, AVX-512 has 32 — a hardcoded 4× put all 16 YMM into accumulators on
    # AVX2 and spilled (dotc/dotu small-n 0.75×).
    #
    # RESERVE IS 4, MEASURED — it was 6, which is one register-pair too conservative on AVX2. Zen3 (# AVX2), plots.jl's L1-sweep regime, 40 samples, GB/s median, standalone kernels differing only in UNR:
    #     n=1000   UNR 1/2/3/4 = 117.7 / 158.5 / 169.9 / 129.4     (shipped UNR=2 measured 155.5)
    #     n=3000               = 116.4 / 116.7 / 116.7 / 116.3
    #     n=10000              = 114.3 / 114.4 / 114.9 / 113.6
    # UNR=3 is +9.3% at n=1000 — two 16 KB vectors exactly fill the 32 KB L1, the one size where the
    # accumulator chain is not hidden behind memory — and is neutral above it. UNR=4 collapsing to 129.4 is
    # the spill the old comment describes, so the ceiling is real; the reserve was simply set one pair high.
    # AVX-512 clamps to 4 under BOTH forms ((32−6)÷4 = 6 and (32−4)÷4 = 7 both clamp), so Zen4/Zen5 are
    # unchanged by construction and this is an AVX2-only correction.
    UNR = clamp(((_SIMD_BYTES == 64 ? 32 : 16) - 4) ÷ 4, 1, 4)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    ps = [Symbol(:p, u) for u in 0:(UNR - 1)]; qs = [Symbol(:q, u) for u in 0:(UNR - 1)]
    init = Expr(:block, (:($(ps[u + 1]) = zero($V2); $(qs[u + 1]) = zero($V2)) for u in 0:(UNR - 1))...)
    psum = foldl((a, b) -> :($a + $b), ps); qsum = foldl((a, b) -> :($a + $b), qs)
    body = Expr(:block)
    for u in 0:(UNR - 1)
        o = :((i + $u * $W) * 2 * $sz)
        push!(
            body.args, quote
                xv = vload($V2, px + $o); yv = vload($V2, py + $o)
                $(ps[u + 1]) = muladd(xv, yv, $(ps[u + 1])); $(qs[u + 1]) = muladd(xv, shufflevector(yv, Val($swp)), $(qs[u + 1]))
            end
        )
    end
    # Per-algebra epilogue (codegen constants). dotu: real=Σxr·yr−Σxi·yi, imag=Σxr·yi+Σxi·yr; dotc (conj x):
    # signs of the xi terms flip. dual: value=Σxv·yv, partial=Σxv·yp+Σxp·yv; the Σxp·yp lane is dropped.
    if ALG === :cplx
        fold = quote
            sr = pfld[1] + $(CJ ? :(pfld[2]) : :(-pfld[2]))
            si = qfld[1] + $(CJ ? :(-qfld[2]) : :(qfld[2]))
        end
        tail = :(sr += xr * yr + $(CJ ? :(xi * yi) : :(-xi * yi)); si += xr * yi + $(CJ ? :(-xi * yr) : :(xi * yr)))
        ret = :(Complex{$T}(sr, si))
    else
        fold = :(sr = pfld[1]; si = qfld[1] + qfld[2])
        tail = :(sr += xr * yr; si += xr * yi + xi * yr)
        ret = :((sr, si))
    end
    return quote
        px = _pairreal(x); py = _pairreal(y); step = $UNR * $W
        $init
        GC.@preserve x y begin
            i = 0
            while i + step <= n
                @inbounds begin
                    $body
                end
                i += step
            end
            while i + $W <= n
                @inbounds begin
                    xv = vload($V2, px + i * 2 * $sz); yv = vload($V2, py + i * 2 * $sz)
                    p0 = muladd(xv, yv, p0); q0 = muladd(xv, shufflevector(yv, Val($swp)), q0)
                end
                i += $W
            end
            # Parity-preserving fold → [Σeven, Σodd] instead of deint + two full horizontal sums (see gemm.jl).
            pfld = _fold2_cmplx($psum)         # [Σxr·yr, Σxi·yi]  (unique names: $psum reads p0..p_{UNR-1})
            qfld = _fold2_cmplx($qsum)         # [Σxr·yi, Σxi·yr]
            $fold
            @inbounds while i < n
                j = i + 1; xr = unsafe_load(px, 2j - 1); xi = unsafe_load(px, 2j); yr = unsafe_load(py, 2j - 1); yi = unsafe_load(py, 2j)
                $tail
                i += 1
            end
            return $ret
        end
    end
end

# Fused rank-2 complex conj-dot for the QR panel: returns (Σ conj(v0)·c, Σ conj(v1)·c) in ONE pass over
# c — the two reflectors share the c-load (halves the panel's level-2 read traffic vs two _dot_cmplx_simd
# calls). Same interleaved swap-adjacent idiom as _dot_cmplx_simd (CJ=true). `n` counts COMPLEX elements.
@generated function _qr_dot2c_cmplx(n::Int, v0, v1, c, ::Type{T}) where {T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    return quote
        pv0 = _reptr(v0); pv1 = _reptr(v1); pc = _reptr(c)
        p0 = zero($V2); q0 = zero($V2); p1 = zero($V2); q1 = zero($V2); i = 0
        GC.@preserve v0 v1 c begin
            while i + $W <= n
                @inbounds begin
                    o = i * 2 * $sz
                    cv = vload($V2, pc + o); cs = shufflevector(cv, Val($swp))
                    a0 = vload($V2, pv0 + o); a1 = vload($V2, pv1 + o)
                    p0 = muladd(a0, cv, p0); q0 = muladd(a0, cs, q0)
                    p1 = muladd(a1, cv, p1); q1 = muladd(a1, cs, q1)
                end
                i += $W
            end
            pf0 = _fold2_cmplx(p0); qf0 = _fold2_cmplx(q0); pf1 = _fold2_cmplx(p1); qf1 = _fold2_cmplx(q1)
            d0r = pf0[1] + pf0[2]; d0i = qf0[1] - qf0[2]; d1r = pf1[1] + pf1[2]; d1i = qf1[1] - qf1[2]
            @inbounds while i < n
                j = i + 1
                v0r = unsafe_load(pv0, 2j - 1); v0i = unsafe_load(pv0, 2j)
                v1r = unsafe_load(pv1, 2j - 1); v1i = unsafe_load(pv1, 2j)
                cr = unsafe_load(pc, 2j - 1); ci = unsafe_load(pc, 2j)
                d0r += v0r * cr + v0i * ci; d0i += v0r * ci - v0i * cr
                d1r += v1r * cr + v1i * ci; d1i += v1r * ci - v1i * cr
                i += 1
            end
            return (Complex{$T}(d0r, d0i), Complex{$T}(d1r, d1i))
        end
    end
end

# Fused rank-2 complex axpy for the QR panel: c .+= k0·v0 + k1·v1 in ONE pass over c (shares the c
# read/write across both reflectors). Swap-pairs complex-multiply, same idiom as _axpy_cmplx_simd.
@generated function _qr_axpy2_cmplx!(n::Int, k0r::T, k0i::T, k1r::T, k1i::T, v0, v1, c) where {T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    # Tail predicate: interleaved complex, so real lane l (1-based) carries complex element (l+1)>>1 and
    # the mask is `<= (n - i)` remaining COMPLEX elements. Generation-time literal — an `ntuple` closure
    # inside the returned quote breaks @generated purity.
    clane = Expr(:tuple, ((l + 1) >> 1 for l in 1:(2W))...)
    sgn0 = :($V2($(Expr(:tuple, (iseven(l) ? :(-k0i) : :k0i for l in 0:(2W - 1))...))))
    sgn1 = :($V2($(Expr(:tuple, (iseven(l) ? :(-k1i) : :k1i for l in 0:(2W - 1))...))))
    return quote
        pv0 = _reptr(v0); pv1 = _reptr(v1); pc = _reptr(c)
        ar0 = $V2(k0r); ar1 = $V2(k1r); s0 = $sgn0; s1 = $sgn1; i = 0
        GC.@preserve v0 v1 c begin
            while i + $W <= n
                @inbounds begin
                    o = i * 2 * $sz
                    a0 = vload($V2, pv0 + o); a1 = vload($V2, pv1 + o); t = vload($V2, pc + o)
                    t = muladd(a0, ar0, t); t = muladd(shufflevector(a0, Val($swp)), s0, t)
                    t = muladd(a1, ar1, t); t = muladd(shufflevector(a1, Val($swp)), s1, t)
                    vstore(t, pc + o)
                end
                i += $W
            end
            # Masked tail — ONE predicated iteration instead of a per-element scalar loop. This kernel is
            # called ~480 times per zgetrf(50) panel on vectors only 18-48 long, so the tail is paid
            # constantly and its cost scales with the STEP, which is W COMPLEX (up to 7 leftover elements
            # on AVX-512 vs 3 on AVX2). Streaming read-modify-write: masked load AND masked store, so
            # inactive lanes are neither read nor written and the store stays in bounds. Adds no live
            # accumulators (cf. the gemv-T/C spill), so the main loop is untouched. Worth +3.8% on
            # zgetrf n=50 — and that is close to ALL that was available, for the reason below.
            #
            # DO NOT re-chase "AVX-512 buys nothing here" as a defect — it is a hardware fact, settled
            # statically (StrictMode `mca_report`/`register_report`, znver4): the loop body issues 8 zmm
            # FMAs (4 muladd x 2 registers, since Vec{2W,Float64} is 2 zmm), Zen4 has 2 FMA pipes over a
            # 256-bit datapath so each 512-bit FMA occupies a pipe TWICE, giving 8*2/2 = 8 cycles/iter —
            # and llvm-mca reports block_rthroughput = 8.00 exactly. The body sits ON the FMA-port
            # roofline: 10/32 registers, 0 spills, IPC 3.18. Double-pumping means W=8 has the SAME FMA
            # throughput as W=4, so Zen3 and Zen4 taking equal cycles (25.6k vs 25.8k at n=50) is
            # CORRECT. Beating it requires issuing FEWER FMAs (e.g. a 3M/Karatsuba complex product:
            # 3 real multiplies instead of 4), not a faster loop.
            @inbounds if i < n
                msk = Vec($clane) <= (n - i)
                o = i * 2 * $sz
                a0 = vload($V2, pv0 + o, msk); a1 = vload($V2, pv1 + o, msk)
                t = vload($V2, pc + o, msk)
                t = muladd(a0, ar0, t); t = muladd(shufflevector(a0, Val($swp)), s0, t)
                t = muladd(a1, ar1, t); t = muladd(shufflevector(a1, Val($swp)), s1, t)
                vstore(t, pc + o, msk)
            end
        end
        return c
    end
end

# Multi-column form of `_qr_axpy2_cmplx!`: applies the SAME rank-2 update to `ncols` consecutive
# trailing columns in ONE call, instead of one call per column.
#
# WHY: `_cgetf2_simd!` drove the single-column kernel ~240 times per zgetrf(50) panel, on vectors of
# only 18-48 elements (2-6 main-loop iterations each). Measured per-call overhead by fitting
# t = a + b*n over the range the panel actually uses: **a = 6.66 ns = 18.7 cycles**, which is 58% of
# the call at n=18 and 34% at n=48. Folding the column loop inside removes that per-call cost
# (~240 * 18.7 = 4.5 kcyc of a 66 kcyc factorization).
#
# The column loop stays OUTER and the row loop INNER — deliberately, and NOT to save the v0/v1 loads.
# Hoisting rows outside would reuse those loads but would then have to rebuild the `ar0/ar1/s0/s1`
# broadcasts per (row-block, column) instead of once per column, and the per-column op count comes out
# the same either way. The win here is the call boundary, nothing else; do not "improve" this by
# swapping the loops without measuring.
#
# BIT-IDENTICAL to the per-column form: each column sees the same four FMAs, in the same order, on the
# same data. `lu.jl` relies on that (its blocked and flat panel paths must agree bit-for-bit).
# u0/u1 are read from rows jl and jl+1 of each column rather than passed in, so no scratch is needed —
# the caller must have already stored U[jl+1, jc] there (it does, in the pass just above the call).
@generated function _qr_axpy2_cols_cmplx!(
        n::Int, ncols::Int, prow0::Ptr{Complex{T}}, prow1::Ptr{Complex{T}},
        pv0c::Ptr{Complex{T}}, pv1c::Ptr{Complex{T}}, pcc::Ptr{Complex{T}}, ldc::Int
    ) where {T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    clane = Expr(:tuple, ((l + 1) >> 1 for l in 1:(2W))...)
    sgn0 = :($V2($(Expr(:tuple, (iseven(l) ? :(-k0i) : :k0i for l in 0:(2W - 1))...))))
    sgn1 = :($V2($(Expr(:tuple, (iseven(l) ? :(-k1i) : :k1i for l in 0:(2W - 1))...))))
    return quote
        csz = sizeof(Complex{$T})
        pv0 = Ptr{$T}(pv0c); pv1 = Ptr{$T}(pv1c)
        @inbounds for jc in 0:(ncols - 1)
            off = jc * ldc * csz
            u0 = -unsafe_load(prow0 + off); u1 = -unsafe_load(prow1 + off)
            k0r = real(u0); k0i = imag(u0); k1r = real(u1); k1i = imag(u1)
            pc = Ptr{$T}(pcc + off)
            ar0 = $V2(k0r); ar1 = $V2(k1r); s0 = $sgn0; s1 = $sgn1; i = 0
            while i + $W <= n
                o = i * 2 * $sz
                a0 = vload($V2, pv0 + o); a1 = vload($V2, pv1 + o); t = vload($V2, pc + o)
                t = muladd(a0, ar0, t); t = muladd(shufflevector(a0, Val($swp)), s0, t)
                t = muladd(a1, ar1, t); t = muladd(shufflevector(a1, Val($swp)), s1, t)
                vstore(t, pc + o)
                i += $W
            end
            if i < n
                msk = Vec($clane) <= (n - i)
                o = i * 2 * $sz
                a0 = vload($V2, pv0 + o, msk); a1 = vload($V2, pv1 + o, msk)
                t = vload($V2, pc + o, msk)
                t = muladd(a0, ar0, t); t = muladd(shufflevector(a0, Val($swp)), s0, t)
                t = muladd(a1, ar1, t); t = muladd(shufflevector(a1, Val($swp)), s1, t)
                vstore(t, pc + o, msk)
            end
        end
        return nothing
    end
end

# Store `v` at `p` as two vectors of half the length, low half first. The stores are volatile: LLVM
# merges two adjacent plain stores into one store of the whole vector.
@generated function _vstore_halves(v::Vec{N, T}, p::Ptr{T}) where {N, T <: BlasReal}
    H = N ÷ 2; lt = T === Float64 ? "double" : "float"
    idx(r) = join(("i32 $i" for i in r), ", ")
    ir = """
    define void @entry(ptr %p, <$N x $lt> %v) #0 {
      %lo = shufflevector <$N x $lt> %v, <$N x $lt> poison, <$H x i32> <$(idx(0:(H - 1)))>
      %hi = shufflevector <$N x $lt> %v, <$N x $lt> poison, <$H x i32> <$(idx(H:(N - 1)))>
      store volatile <$H x $lt> %lo, ptr %p, align $(sizeof(T))
      %q = getelementptr i8, ptr %p, i64 $(H * sizeof(T))
      store volatile <$H x $lt> %hi, ptr %q, align $(sizeof(T))
      ret void
    }
    attributes #0 = { alwaysinline }
    """
    return quote
        $(Expr(:meta, :inline))
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Ptr{$T}, NTuple{$N, VecElement{$T}}}, p, v.data)
    end
end

# COPY STORES HALF VECTORS PAST L1 where a vector is 32 bytes. Measured on Zen3, Float64, x and y at
# multiples of 32 bytes, time with whole-vector stores over time with half stores
# (bench/probes/copy_store_halves.jl):
#     n = 1000 0.51 | 3000 0.90 | 4000 0.99 | 5000 1.04 | 10000 1.04 | 30000 1.05
#     65000 1.07 | 100000 1.10 | 300000 1.08 | 1000000 1.08
# 4000 elements are 32 kB, the L1 size; Float32 crosses at the same number of bytes (0.51 at 8 kB,
# 1.01 at 32 kB, 1.10 at 2.4 MB). The gain needs both operands at a multiple of the vector size: with
# y 8 bytes off it is 0.93 at n = 10000 and 1.05 at n = 300000, with both 8 bytes off 0.84 and 0.87.
# It belongs to a stream that is only written: scal, axpy and complex scal, which load each line
# before they store it, lose with half stores at every size (0.50 to 0.92).
# PDM: Literal — on where a vector is 32 bytes (`_at_copy_halves(_HW)`), measured on Zen3 only. TUNABLE.
const _COPY_HALVES = @load_preference("copy_halves", _at_copy_halves(_HW))::Bool

# The whole unrolled steps of `y .= x` with half stores; returns the number of elements copied.
@inline function _copy_halves!(n::Int, px::Ptr{T}, py::Ptr{T}) where {T <: BlasReal}
    V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    i = 0
    while i + step <= n
        o = i * sz
        _vstore_halves(vload(V, px + o), py + o)
        _vstore_halves(vload(V, px + o + W * sz), py + o + W * sz)
        _vstore_halves(vload(V, px + o + 2W * sz), py + o + 2W * sz)
        _vstore_halves(vload(V, px + o + 3W * sz), py + o + 3W * sz)
        i += step
    end
    return i
end

@inline function _copy_simd!(n::Int, x, y) # T inferred from the pointer/array element type
    T = _et(x); px = _ptr(x); py = _ptr(y); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    GC.@preserve x y begin
        i = (_COPY_HALVES && n * sz > _L1_BYTES && (UInt(px) | UInt(py)) % (W * sz) == 0) ?
            _copy_halves!(n, px, py) : 0
        while i + step <= n
            o = i * sz
            vstore(vload(V, px + o), py + o)
            vstore(vload(V, px + o + W * sz), py + o + W * sz)
            vstore(vload(V, px + o + 2W * sz), py + o + 2W * sz)
            vstore(vload(V, px + o + 3W * sz), py + o + 3W * sz)
            i += step
        end
        while i + W <= n
            o = i * sz
            vstore(vload(V, px + o), py + o)
            i += W
        end
        while i < n
            j = i + 1
            unsafe_store!(py, unsafe_load(px, j), j)
            i += 1
        end
    end
    return y
end

@inline function _swap_simd!(n::Int, x, y)
    T = _et(x); px = _ptr(x); py = _ptr(y); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    GC.@preserve x y begin
        i = 0
        while i + step <= n
            o = i * sz
            for u in 0:(_UNROLL - 1)
                oo = o + u * W * sz
                vx = vload(V, px + oo); vy = vload(V, py + oo)
                vstore(vy, px + oo); vstore(vx, py + oo)
            end
            i += step
        end
        while i + W <= n
            o = i * sz
            vx = vload(V, px + o); vy = vload(V, py + o)
            vstore(vy, px + o); vstore(vx, py + o)
            i += W
        end
        while i < n
            j = i + 1
            t = unsafe_load(px, j)
            unsafe_store!(px, unsafe_load(py, j), j)
            unsafe_store!(py, t, j)
            i += 1
        end
    end
    return nothing
end

# Reductions use 4 independent accumulators so the FMA/add latency is hidden — a single
# accumulator is latency-bound (serial dependency) and leaves the pipeline idle at L1-resident
# sizes. 4 chains × W lanes per iteration; then a W-at-a-time pass, then one masked vector folded into
# the accumulator before the horizontal sum.
# PDM: Literal — 4 chains x W lanes, an ILP count tied to _ILP_TARGET.
const _UNROLL = 4

# ── THE FIXED-BLOCK REDUCTION, WHICH IS WHAT MAKES A THREADED REDUCTION REPRODUCIBLE ────────────────
#
# WHY A REDUCTION CANNOT SIMPLY BE SPLIT. `_dot_simd` below carries `_UNROLL` vector chains, folds them
# `(a0+a1)+(a2+a3)`, then takes a horizontal `sum(acc)`. Floating-point addition is not associative, so
# ANY change of grouping moves the last bits — a worker holding half the vector and a caller holding all
# of it do not produce summable pieces. There is no partition of the current kernel that reproduces its
# own result.
#
# req#11 requires `set_num_threads(n)` to change nothing for ANY n, and n = 1 is an n. So the blocked form
# has to be the ONLY form, used at every worker count including serial. That changes this library's dot
# bit-for-bit against previous versions — permitted, since req#11's scope is thread counts, not versions —
# and is the price of a threaded reduction existing at all.
#
# THE SHAPE: chunk `n` into blocks of `_red_block(T)` elements, reduce each block with the UNCHANGED
# kernel, and fold the partials in FIXED INDEX ORDER. The block grid is a function of `(n, T)` only, so
# the worker count decides who computes a partial, never how the partials combine. Serial folds
# incrementally as it goes; a threaded driver folds a partials buffer over the same indices in the same
# order, which is why the two agree exactly.
#
# MEASURED COST, gate regime (fresh operands per sample, `_L1REP` reps loop), blocked/whole:
#     B(elems)   n=1e4   3e4   1e5   3e5   1e6
#     2048       1.009 1.011 1.011 1.014 1.009
#     8192       1.002 1.003 1.004 1.005 1.007     <- shipped
#     16384      1.002 1.001 1.005 1.005 1.003
#     65536      1.002 1.001 1.001 1.001 1.001
# ACCURACY IS NOT A TRADE HERE, it improves: relative error against a BigFloat reference at n=1e5 is
# 8.63e-16 whole against 2.24e-16 blocked, because the per-block fold is a shallower tree than one long
# chain. n=1e6: 1.73e-16 whole, 7.59e-16 blocked — comparable.
#
# B MUST BE A MULTIPLE OF `_UNROLL * _vwidth(T)`, or a block grows its own masked remainder and the fold order
# starts depending on where tails fall, which is the invariant this whole construction exists to hold.
# PDM: Literal — 256 blocks' worth of fold overhead per block, validated by the table above rather than derived; the FORM (a multiple of the kernel's step, so it scales with unroll and ISA width) is what carries across machines. | tune: n/a, the tax is <1% across the measured range
@inline _red_block(::Type{T}) where {T} = 256 * _UNROLL * _vwidth(T)   # req8-ok: validated literal, table above

"""
    _dot_blocked(n, x, y, ::Type{T}) -> T

`dot` over a fixed block grid, partials folded in index order. Bit-identical to the threaded path at any
worker count, which is the entire point; see the note above for why the unblocked kernel cannot be.
"""
# THE SERIAL CORE, SEPARATE ON PURPOSE. A pool job's lost-claim branch reduces the whole vector itself,
# and if it called the threading entry below it would try to claim again, lose again, and recurse —
# spinning until the pool happened to free. Splitting the two makes that impossible rather than unlikely.
@inline function _dot_blocked_serial(n::Int, x, y, ::Type{T}) where {T <: BlasReal}
    B = _red_block(T)
    n <= B && return _dot_simd(n, x, y, T)      # one block: the unchanged kernel, no fold at all
    s = zero(T)
    i = 0
    GC.@preserve x y begin
        px = _ptr(x); py = _ptr(y); sz = sizeof(T)
        while i < n
            len = min(B, n - i)
            s += _dot_simd(len, px + i * sz, py + i * sz, T)
            i += len
        end
    end
    return s
end

@inline function _dot_blocked(n::Int, x, y, ::Type{T}) where {T <: BlasReal}
    # THREAD IT if the pool is on and there is work for two workers. One atomic read and a compare when
    # threading is off, as at `_axpy!`. The threaded path folds the SAME block grid in the SAME index
    # order as the serial core, so the two are bit-identical — which req#11 requires of n = 1 against any
    # other n. Two streams, so the working set is 2·n·sizeof(T).
    #
    # ⚠ EACH WORKER NEEDS AT LEAST TWO BLOCKS, or the RAGGED LAST BLOCK sets the critical path. The block
    # grid is coarse by design (B is large so the per-block fold is under 1%), so at small n the tail is a
    # large fraction of a block and one worker finishes long before another. Measured at n = 10000, where
    # the grid is exactly two blocks of 8192 and 1808: the long block is 82% of the work, which caps the
    # speedup at 1.22x before the join is paid, and the cell measured 0.85x — turning a PASSING gate cell
    # (1.004) into a failing one. `nblk ÷ 2` declines that case and costs nothing above it.
    B = _red_block(T)
    if n > B
        nw = _l1_workers(2 * n * sizeof(T), n, T)
        nw > 1 && (nw = min(nw, cld(n, B) ÷ 2)) > 1 && return _dot_threaded(n, x, y, nw)
    end
    return _dot_blocked_serial(n, x, y, T)
end

"""
    _sumsq_blocked(n, x, ::Type{T}) -> T

Σxᵢ² over the shared block grid — `nrm2`'s fast path. `_sumsq_simd` has the same four-chain shape as
`_dot_simd`, so the same argument applies: a split changes the grouping, therefore one grid at every
worker count.

`_nrm2`'s range guard (`_sumsq_ok(ss)`) is unaffected: a fold of finite partials that
reaches Inf is still caught, and a block being smaller than the whole vector can only make the fast path
survive where one long accumulator overflowed — a better answer under the same contract. The grid is
fixed, so WHICH path runs cannot vary with the worker count.
"""
@inline function _sumsq_blocked_serial(n::Int, x, ::Type{T}) where {T <: BlasReal}
    B = _red_block(T)
    n <= B && return _sumsq_simd(n, x, T)
    s = zero(T)
    i = 0
    GC.@preserve x begin
        px = _ptr(x); sz = sizeof(T)
        while i < n
            len = min(B, n - i)
            s += _sumsq_simd(len, px + i * sz, T)
            i += len
        end
    end
    return s
end

@inline function _sumsq_blocked(n::Int, x, ::Type{T}) where {T <: BlasReal}
    B = _red_block(T)
    if n > B
        nblk = cld(n, B)
        nw = min(_l1_workers(n * sizeof(T), n, T), nblk ÷ 2)
        nw > 1 && return _sumsq_threaded(n, x, nw)
    end
    return _sumsq_blocked_serial(n, x, T)
end

"""
    _asum_blocked(n, x, ::Type{T}) -> T

`asum` over the same fixed block grid as `_dot_blocked`, for the same reason: `_asum_simd` carries EIGHT
chains and folds them `((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7))`, so a split changes the grouping. One grid
serves both — `_red_block` is a multiple of `8·_vwidth(T)` as well as of `_UNROLL·_vwidth(T)`, so no block
of either kernel grows its own tail.
"""
@inline function _asum_blocked_serial(n::Int, x, ::Type{T}) where {T <: BlasReal}
    B = _red_block(T)
    n <= B && return _asum_simd(n, x, T)
    s = zero(T)
    i = 0
    GC.@preserve x begin
        px = _ptr(x); sz = sizeof(T)
        while i < n
            len = min(B, n - i)
            s += _asum_simd(len, px + i * sz, T)
            i += len
        end
    end
    return s
end

@inline function _asum_blocked(n::Int, x, ::Type{T}) where {T <: BlasReal}
    B = _red_block(T)
    if n > B
        nblk = cld(n, B)
        nw = min(_l1_workers(n * sizeof(T), n, T), nblk ÷ 2)   # ONE stream here, unlike dot's two
        nw > 1 && return _asum_threaded(n, x, nw)
    end
    return _asum_blocked_serial(n, x, T)
end

@inline function _dot_simd(n::Int, x, y, ::Type{T}) where {T <: BlasReal}
    px = _ptr(x); py = _ptr(y); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    GC.@preserve x y begin
        a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
        i = 0
        while i + step <= n
            o = i * sz
            a0 = muladd(vload(V, px + o), vload(V, py + o), a0)
            a1 = muladd(vload(V, px + o + W * sz), vload(V, py + o + W * sz), a1)
            a2 = muladd(vload(V, px + o + 2W * sz), vload(V, py + o + 2W * sz), a2)
            a3 = muladd(vload(V, px + o + 3W * sz), vload(V, py + o + 3W * sz), a3)
            i += step
        end
        acc = (a0 + a1) + (a2 + a3)
        while i + W <= n
            o = i * sz
            acc = muladd(vload(V, px + o), vload(V, py + o), acc)
            i += W
        end
        if i < n                                  # masked remainder folded into `acc`; inactive lanes load 0 and add nothing
            msk = Vec(ntuple(l -> l, Val(W))) <= (n - i)
            acc = muladd(vload(V, px + i * sz, msk), vload(V, py + i * sz, msk), acc)
        end
        s = sum(acc)
    end
    return s
end

# `_dot_simd` for a substitution recurrence (trsv-T), where `y[n]` — and a few elements before it — were
# stored as scalars by the caller's previous steps. A vector load that covers a pending scalar store is not
# forwarded from it and waits for the store to commit, which then sits on the recurrence's critical path
# once per solved element. So the last `r` elements, `1 <= r <= W`, are read with scalar loads after the
# horizontal sum, and the newest element is never inside a vector load. (Keeping `r = n mod W`, so that
# every W-th element still lands in a full vector, measured 2-9% slower on Zen4 at n=32..256.)
# Measured Zen4, `trsv` U,T in `_trsv_simd!`, ns per solve, `_dot_simd` -> this form:
#     n=32 516 -> 227, n=64 1062 -> 489, n=128 2203 -> 1198, n=256 4714 -> 3747, n=512 17258 -> 17072
# The L,T form's newest element is the FIRST one of its dot, so it needs the mirror image of this order.
@inline function _dot_subst(n::Int, x, y, ::Type{T}) where {T <: BlasReal}
    px = _ptr(x); py = _ptr(y)
    nv = ((n - 1) ÷ _vwidth(T)) * _vwidth(T)      # a multiple of W, so `_dot_simd` has no remainder
    GC.@preserve x y begin
        s = _dot_simd(nv, px, py, T)
        for i in (nv + 1):n
            s += unsafe_load(px, i) * unsafe_load(py, i)
        end
    end
    return s
end

# EIGHT accumulators, not four — **Derive**: cover the FP-add LATENCY across the add pipes. Each vector
# costs one load, one `abs` (a `vandpd`) and one `vaddpd` into an accumulator, so the loop's floor is set
# by how many INDEPENDENT add chains are in flight: chains >= add_latency x add_pipes. On Zen4 that is
# ~4 cycles x 2 pipes = 8; four chains leaves the pipes idle half the time.
# MEASURED, and this is why it matters (Zen4, freq-locked, `bench/cellrep.jl`): at 16 KB of
# L1-resident data our 4-chain kernel ran 2000 doubles in ~316 cycles = 1.26 cycles/vector where L1 can
# sustain ~1.0. OpenBLAS ships TWO kernels for this and we tie the slower one:
#     dasum_k_COOPERLAKE   4x zmm, 256 B/iter, serial fold   -> we WIN 1.227 (asum n=2000)
#     zasum_k_COOPERLAKE   8x zmm, 512 B/iter, pipelined     -> we LOSE 0.960 (dzasum n=1000)
# Same 16 KB, same PB time either way (112.4 vs 112.6 ns) — the complex reinterpret costs nothing, the
# gap is purely that our shared kernel is 4-wide against their 8-wide. `dzasum`/`asum` bind against
# OpenBLAS at EVERY size on this fleet (AOCL runs 7.6-19.5x slower — it never implemented these), so
# the 8-wide kernel is the target to match.
# Registers are not a constraint: 8 of 32 zmm on AVX-512, 8 of 16 ymm on AVX2.
@inline function _asum_simd(n::Int, x, ::Type{T}) where {T <: BlasReal}
    px = _ptr(x); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = 8 * W
    GC.@preserve x begin
        a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
        a4 = zero(V); a5 = zero(V); a6 = zero(V); a7 = zero(V)
        i = 0
        while i + step <= n
            o = i * sz
            a0 += abs(vload(V, px + o))
            a1 += abs(vload(V, px + o + W * sz))
            a2 += abs(vload(V, px + o + 2W * sz))
            a3 += abs(vload(V, px + o + 3W * sz))
            a4 += abs(vload(V, px + o + 4W * sz))
            a5 += abs(vload(V, px + o + 5W * sz))
            a6 += abs(vload(V, px + o + 6W * sz))
            a7 += abs(vload(V, px + o + 7W * sz))
            i += step
        end
        acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))   # balanced fold, log depth
        while i + W <= n
            acc += abs(vload(V, px + i * sz))
            i += W
        end
        if i < n                                  # masked remainder folded into `acc`; inactive lanes load 0 and add nothing
            msk = Vec(ntuple(l -> l, Val(W))) <= (n - i)
            acc += abs(vload(V, px + i * sz, msk))
        end
        s = sum(acc)
    end
    return s
end

# Sum of squares, SIMD, 4 accumulators. Fast path for nrm2 — may overflow to Inf or underflow to 0
# on extreme inputs; the caller (_nrm2) detects that and falls back to scaled lassq.
@inline function _sumsq_simd(n::Int, x, ::Type{T}) where {T <: BlasReal}
    px = _ptr(x); V = _vec(T); W = _vwidth(T); sz = sizeof(T); step = _UNROLL * W
    GC.@preserve x begin
        a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
        i = 0
        while i + step <= n
            o = i * sz
            v0 = vload(V, px + o); v1 = vload(V, px + o + W * sz)
            v2 = vload(V, px + o + 2W * sz); v3 = vload(V, px + o + 3W * sz)
            a0 = muladd(v0, v0, a0); a1 = muladd(v1, v1, a1)
            a2 = muladd(v2, v2, a2); a3 = muladd(v3, v3, a3)
            i += step
        end
        acc = (a0 + a1) + (a2 + a3)
        while i + W <= n
            v = vload(V, px + i * sz); acc = muladd(v, v, acc); i += W
        end
        if i < n                                  # masked remainder folded into `acc`; inactive lanes load 0 and add nothing
            msk = Vec(ntuple(l -> l, Val(W))) <= (n - i)
            v = vload(V, px + i * sz, msk); acc = muladd(v, v, acc)
        end
        s = sum(acc)
    end
    return s
end

# ── DUAL REDUCTIONS: the `dupEven` formulation (docs/src/dual.md) ──────────────────────────────────
# A Vec{2W} over the interleaved [v p v p …] buffer holds W duals. `dupEven(x) = [x_v, x_v, …]` — an
# in-lane duplicate-even shuffle, the same cost class as the complex swap — puts the VALUE in both lanes of
# its pair, so ONE op per vector produces both halves of the reduction and the parity fold
# (`_fold2_cmplx`, gemm.jl) lands them as [Σ even lanes, Σ odd lanes]:
#   nrm2:  acc = muladd(x, dupEven(x), acc)   → [Σ x_v²,  Σ x_v·x_p]      d‖x‖ = Σ x_v x_p / ‖x‖
#   asum:  acc += flipsign(x, dupEven(x))     → [Σ |x_v|, Σ flipsign(x_p, x_v)]   sign BIT, as ForwardDiff's abs
# The value lane never multiplies a partial, so an infinite partial cannot NaN-poison the value (the
# `sgn = [0, b]` swap-adjacent form would compute `t + 0·x_p` there). The ε² term Σ x_p² is never formed —
# that is the complex kernel's `bd`, and the ε²-leak test is what catches a reinterpret-as-complex mistake.
# `n` counts DUAL elements; `xp` is the real Ptr; results are the two real sums, the caller builds the Dual.
# `Expr(:meta, :inline)` in the generated body: `@inline` does not propagate into @generated CodeInfo.
@inline @generated function _dup_even(v::Vec{N, T}) where {N, T}
    dup = Expr(:tuple, (2 * (l ÷ 2) for l in 0:(N - 1))...)                      # 0,0,2,2,…
    return :($(Expr(:meta, :inline)); shufflevector(v, Val($dup)))
end
# flipsign by the sign BIT, as integer ops: `v ⊻ (s & signmask)`. SIMD.jl's `flipsign(v, s)` is
# `vifelse(signbit(s), -v, v)`, which lowered to TWO ops (`vpmovq2m` + masked `vxorpd`) and put dual asum at
# 0.48x its complex twin in L1; the bit form is ONE `vpternlogq` on AVX-512 (`vandpd`+`vxorpd` on AVX2).
# Measured n=1e3: 75 → 98.5 GB/s, n=1e4: 0.86 → 0.99x of complex (bench/probes/dual_asum_flip.jl).
# Bit-identical to `flipsign` for every input, ±0.0 and NaN included — both act on the sign bit only.
@inline _uint(::Type{Float64}) = UInt64
@inline _uint(::Type{Float32}) = UInt32
@inline function _flipsign_bits(v::Vec{N, T}, s::Vec{N, T}) where {N, T <: BlasReal}
    VI = Vec{N, _uint(T)}
    m = VI(reinterpret(_uint(T), -zero(T)))                                      # the sign bit
    return reinterpret(Vec{N, T}, reinterpret(VI, v) ⊻ (reinterpret(VI, s) & m))
end
@inline function _sumsq_dual_simd(n::Int, xp::Ptr{T}) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{2W, T}; sz = sizeof(T); step = _UNROLL * W
    a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
    i = 0
    @inbounds while i + step <= n
        o = 2 * i * sz
        v0 = vload(V, xp + o); v1 = vload(V, xp + o + 2W * sz)
        v2 = vload(V, xp + o + 4W * sz); v3 = vload(V, xp + o + 6W * sz)
        a0 = muladd(v0, _dup_even(v0), a0); a1 = muladd(v1, _dup_even(v1), a1)
        a2 = muladd(v2, _dup_even(v2), a2); a3 = muladd(v3, _dup_even(v3), a3)
        i += step
    end
    acc = (a0 + a1) + (a2 + a3)
    @inbounds while i + W <= n
        v = vload(V, xp + 2 * i * sz); acc = muladd(v, _dup_even(v), acc); i += W
    end
    f = _fold2_cmplx(acc)                                  # [Σ x_v², Σ x_v·x_p]
    ss = f[1]; sp = f[2]
    @inbounds while i < n
        j = i + 1; v = unsafe_load(xp, 2j - 1); p = unsafe_load(xp, 2j)
        ss = muladd(v, v, ss); sp = muladd(v, p, sp); i += 1
    end
    return ss, sp
end
# Eight chains, as the real `_asum_simd` (FP-add latency x add pipes — see its note).
@inline function _asum_dual_simd(n::Int, xp::Ptr{T}) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{2W, T}; sz = sizeof(T); step = 8 * W
    a0 = zero(V); a1 = zero(V); a2 = zero(V); a3 = zero(V)
    a4 = zero(V); a5 = zero(V); a6 = zero(V); a7 = zero(V)
    i = 0
    @inbounds while i + step <= n
        o = 2 * i * sz
        v = vload(V, xp + o); a0 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 2W * sz); a1 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 4W * sz); a2 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 6W * sz); a3 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 8W * sz); a4 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 10W * sz); a5 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 12W * sz); a6 += _flipsign_bits(v, _dup_even(v))
        v = vload(V, xp + o + 14W * sz); a7 += _flipsign_bits(v, _dup_even(v))
        i += step
    end
    acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    @inbounds while i + W <= n
        v = vload(V, xp + 2 * i * sz); acc += _flipsign_bits(v, _dup_even(v)); i += W
    end
    f = _fold2_cmplx(acc)                                  # [Σ |x_v|, Σ flipsign(x_p, x_v)]
    sa = f[1]; sp = f[2]
    @inbounds while i < n
        j = i + 1; v = unsafe_load(xp, 2j - 1); p = unsafe_load(xp, 2j)
        sa += abs(v); sp += flipsign(p, v); i += 1
    end
    return sa, sp
end

# SIMD argmax for BLAS iamax: 1-based index of the first element with maximal |x|. Real unit-stride;
# assumes n ≥ 4W (caller routes shorter / strided / complex to the scalar loop). Two implementations,
# selected by ISA at build time (`_SIMD_BYTES` const-folds → trim-safe, no runtime branch):
#
#  • AVX2 + AVX-512 (`_iamax_thresh!`): DEPENDENCY-FREE THRESHOLD SCAN. The hot loop keeps a broadcast
#    running max `thr` (invariant except on the rare advance) and does FOUR INDEPENDENT `|xⱼ| > thr`
#    compares per iter, OR-ing the masks into ONE `any` branch — no loop-carried accumulator, so it
#    out-throughputs even a bare vmaxpd reduction. The predicted-not-taken cold path (max advances
#    ~O(log n) for random data) scalar-scans the blocks for the new max + its first lane. Tracks NO index
#    in the hot path, unlike the chain kernel below. WIDTH-GENERAL (W=4 f64 / W=8 f32). Beats OpenBLAS
#    1.6–2.1× on Zen4. (Old AVX2 chain was the worst AOCL miss: f64 0.55×, f32 0.32× — git log.)
#
#    It does NOT gate AOCL-BLIS. Measured 2026-08-03, Zen4, freq-locked, bench/plots.jl arms=pb,
#    pb/AOCL by size: n=1e3 0.967 | 3e3 1.039 | 1e4 0.957 | 3e4 0.974 | 1e5 0.937 | 3e5 1.03 | 1e6 1.016
#    ⇒ gate 0.937. Two claims that used to stand here are FALSE and were removed: "gates AOCL at EVERY
#    size" (unreproducible — it came from bench/iamax_nb.jl, which the kb already flags for stale seeding),
#    and "at n≥1e6 both sit on the shared DRAM roofline" (the harness runs `_L1REP(1e6)=30` reps over one
#    8 MB buffer, so it is L3-resident; 73–77 GB/s is far above Zen4 single-thread DRAM. n=1e6 is an
#    L3-bandwidth cell at the half-L3 edge, not a roofline).
#
#    THE GAP vs AOCL, read from `bli_damaxv_zen_int_avx512`'s disassembly: it issues TWO ops per vector —
#    `vandnpd (mem),zmm_sign,zmmX` (abs FUSED into the load) then `vmaxpd` into 4 accumulators — and finds
#    only the max VALUE, taking a SECOND PASS for the index. This scan issues three (vload, vandpd,
#    vcmppd). A ceiling probe deleting the abs measured +21% at n=1e3, +2% at n=1e5, ~0 at n=1e6, so the
#    third op costs real time only where the loop is issue-bound. AOCL can afford its second pass because
#    inside the gate's size range the re-read is L3-resident; it would lose in a true DRAM regime, which
#    the gate does not currently measure at all.
#    FALSIFIED 2026-08-03 (do not rebuild): porting that as a CHUNKED single-pass max-accumulate —
#    accumulate 2 ops/vector over an L1-resident chunk, re-walk only a chunk whose max beats `gmax` —
#    was correct (netlib NaN/tie intact: `max(::Vec,::Vec)` is llvm.maxnum and drops NaN, while
#    `maximum(::Vec)` and scalar `max` propagate, so the fold and tail used the strict `>` walk) and MUCH
#    slower: pb/AOCL 0.435/0.486/0.599/0.697/0.827/0.897/0.921 across n=1e3…1e6. Reason is RE-WALK
#    GRANULARITY: this scan detects per BLOCK and rescans ~NB·W elements, a chunk is 64× coarser, and at
#    small n the chunk IS the array so it degenerates to a literal two-pass. Any revival must detect at
#    block granularity — which is what this kernel already does.
#  • SSE / NEON (narrower than 32 B, unvalidated) (`_iamax_chain4!`): the original 4-chain lane-parallel
#    running max + parallel index vector (loop-carried, latency-bound → 4 chains). Kept as the fallback.
#
# Tie rule everywhere: equal value → keep the SMALLER index ⇒ BLAS first-occurrence semantics (strict `>`).
# NB: OB/AOCL idamax are alignment-volatile (time swings ~60% with the array's address) while these are
# stable — sample many fresh allocations and take the median (see bench/plots.jl iamax entry).
@inline _amax_up(m, i, nv, ni) = (t = nv > m; (vifelse(t, nv, m), vifelse(t, ni, i)))
# Fold across chains: indices interleave, so the tie must pick the smaller index explicitly.
@inline _amax_merge(m0, i0, m1, i1) = begin
    take = (m1 > m0) | ((m1 == m0) & (i1 < i0))
    (vifelse(take, m1, m0), vifelse(take, i1, i0))
end

# NB = independent |xⱼ|>thr compare-chains per hot-loop iteration. It is a REAL parameter (`Val{NB}`,
# body generated from it). It used to be `const _IAMAX_NB = min(4, _NVREG - 1)`, advertised as the
# tunable unroll but INERT and a trap: it fed only `step` while the body loaded four blocks
# unconditionally, so setting it to 2 made the loop re-read every element AND read up to 2W past the
# guard, and 8 made it SKIP half the data and return wrong answers. (The NB numbers in the old comment
# did not come from turning it — bench/iamax_nb.jl @evals its own unrolled kernels; those are suspect
# for a different reason, the kb records that file as carrying stale seeding.)
#
# NB IS CHOSEN BY L2 RESIDENCY — PDM **Derive** tier, no knob, no preference, no runtime measurement.
# Criterion: while the stream fits L2, load latency is low and two lines in flight cover it, so the
# shorter loop (less per-iteration overhead, fewer live registers) wins; once the stream leaves L2 the
# misses must be hidden by more outstanding lines, and 4 beats 2. Measured on Zen4 (L2 = 1 MB,
# freq-locked, plots.jl's own fresh-allocation regime, 90 samples, GB/s median) — NB=2 over NB=4:
#     7 KB +12.7% | 23 KB +8.8% | 78 KB +5.1% | 234 KB +4.2% | 781 KB +4.2% | 1024 KB (=L2) +1.5%
#     1562 KB −5.5% | 2343 KB −0.4% | 4.6 MB −7.6% | 7.6 MB −11.1% | 15 MB −9.5% | 30 MB −9.9%
# The sign flips exactly at L2, which is why the criterion is `n*sizeof(T) <= _L2_BYTES` and not a fitted
# constant. NOTE THE STATISTIC: at n≥600 KB the NB=2 loss is a TAIL, not a slower best case (n=1e6:
# identical min, ~15% worse median, p90/min 1.20 vs 1.06) — consistent with fewer outstanding lines
# absorbing an L3 miss worse. A 24-sample A/B could not see it and ranked NB=2 ahead at every size; it
# took ~90 samples. Do not re-rank this knob from a small sample.
# RESIDENT unroll — **Derive**: hold TWO CACHE LINES in flight per iteration. While the stream fits L2 the
# load latency is low, so extra chains buy nothing and the shorter loop's lower per-iteration overhead
# wins; two lines is what keeps the load stream fed without lengthening the body. The ISA sets how many
# blocks that is, which is the whole point of deriving it — AVX-512 (_SIMD_BYTES=64) → 2, AVX2 (32) → 4.
# BOTH are the measured optimum on their box, and they are DIFFERENT NUMBERS: shipping the Zen4 value (2)
# as a literal regressed Zen3's iamax from gate 1.022 (PASS) to 0.934 (FAIL), −18/−19% at n=1e3/3e3.
# That is the req#8 lesson in one line: the constant that looked µarch-specific was a fixed byte budget.
const _IAMAX_NB_RESIDENT = max(1, 2 * _CACHELINE ÷ _SIMD_BYTES)
# STREAMING unroll — past L2 the criterion changes from bytes to ILP: independent compare chains to cover
# the miss latency. Four is ISA-invariant here and is also the incumbent value, now validated BOTH ways —
# Zen4 4 blocks = 4 lines (n=1e6: 72.3 vs 64.3 GB/s for 2), Zen3 4 blocks = 2 lines (78.5, beating both 2
# at 75.0 and 8 at 77.4). Deriving this as a line budget like the resident arm gives 8 on AVX2, which
# MEASURED WORSE on Zen3 at every size — so it is a chain count, not a byte budget.
# PDM: Literal — ILP chain count, ISA-invariant by the latency x throughput argument.
# req8-ok: ILP chain count, ISA-invariant, incumbent value measured optimal on Zen3 and Zen4 (see above)
const _IAMAX_NB_STREAM = 4
# WIDTH IS NOT THE REMAINING GAP — measured 2026-08-04, Zen4, freq-locked, plots.jl op=iamax.
# AOCL's `bli_damaxv_zen_int_avx512` (the reference that binds here; OpenBLAS is at 2.04, we beat it 2x)
# streams 512 B/iteration = 8 zmm, against our 128 B at NB=2, so NB=8 looked like the obvious lever.
# It is decisively WORSE at every resident size — gate ratios NB=2 -> NB=8:
#     n=1e3 1.058 -> 0.822 | 3e3 1.112 -> 0.944 | 1e4 0.964 -> 0.882 | 3e4 0.976 -> 0.899 | 1e5 0.942 -> 0.890
# with NB=4 already recorded 4-5% worse in the same band. Widening OUR structure costs more than it buys:
# each extra block adds a live vector AND a live mask plus its index-walk arm, so register pressure and
# loop size grow faster than the memory-level parallelism helps.
# What is NOT yet falsified is AOCL's STRUCTURE at width: it has no per-block threshold compare and no
# mask OR-tree — it computes |x| with `vandnpd` straight off memory (we already fuse that, via `vandpd`),
# then a log-depth `vmaxpd` REDUCTION TREE, reduces to one scalar per iteration, and branches into the
# index search only when that scalar beats the running max. That keeps 8 blocks in flight with 8 vector
# registers and ONE mask-free compare, which is exactly what our width-8 attempt could not do. If iamax
# n=1e4..1e5 is attacked again, that is the design to port — not another NB value.

# The tree's fold node. WHICH SPELLING IS ONE INSTRUCTION IS INVERTED BETWEEN ISAs, so the choice is
# keyed on the architecture rather than written once and assumed portable. Lowerings read off this
# build:
#
#     aarch64   max(a, b)                 -> fmaxnm                                    (1 insn)
#               vifelse(!(b > a), a, b)   -> fcmgt + bif                               (2)
#     x86-64    vifelse(!(b > a), a, b)   -> vmaxpd                                    (1)
#               max(a, b)                 -> vmaxpd + vcmpunordpd + masked mov         (3)
#
# At NB=8 the tree has 7 nodes, so the wrong spelling costs 7 extra instructions per 8 blocks.
#
# THE TWO FORMS DIFFER ON NaN AND THAT IS SAFE HERE. `fmaxnm` is IEEE maxNum: it returns the non-NaN
# operand, so a NaN never reaches the root; `vifelse(!(b > a), a, b)` keeps `a` unless `b` is strictly
# greater, so a NaN can reach it. The root only decides whether to ENTER the per-block walk, and it
# decides on real values either way — a block holding a NaN beside a new maximum still sends that
# maximum to the root. Inside the walk nothing changes: the per-block guard is unordered, so it fires
# on NaN regardless, and the lane scan uses a strict `>` that skips NaN. Neither spelling can select a
# NaN as the answer, which is the netlib contract.
@inline _vmaxfold(a::Vec{W, T}, b::Vec{W, T}) where {W, T} =
    Sys.ARCH === :aarch64 ? max(a, b) : vifelse(!(b > a), a, b)

# MAX-REDUCTION-TREE scan — the structural port of AOCL's `bli_damaxv_zen_int_avx512`, which is the
# reference that binds `iamax` in the L2-resident band on Zen4 (OpenBLAS is at ~2x, we beat it).
#
# THE DIFFERENCE FROM `_iamax_thresh!` IS NOT WIDTH, IT IS WHAT THE HOT LOOP HOLDS. The threshold form
# compares every block against `thr` and ORs the masks, so each extra block costs a live VECTOR *and* a
# live MASK plus its own index-walk arm — which is why widening it collapsed (NB=8 measured 0.822 at
# n=1e3). This form folds the blocks into one vector with a log-depth `vifelse`-max tree and issues ONE
# compare for the whole iteration, so NB blocks cost NB vectors and a single mask. That is how AOCL keeps
# 8 blocks in flight, and it is the only structurally distinct design left after width was falsified at
# NB=4 and NB=8 under the mask form.
#
# LOWERINGS (verified on this box, Julia 1.12.6 / SIMD.jl, strict mode, no fast-math):
#   * `vifelse(a > b, a, b)` -> ONE `vmaxpd` (memory operand folds). Plain `max(::Vec,::Vec)` is
#     llvm.maxnum and lowers to `vmaxpd + vcmpunordpd + masked mov` = 3 ops, which would lose on paper.
#   * `any(!(m <= thr))`     -> ONE `vcmpnlepd` + `kortestb`, i.e. the unordered predicate in one insn.
#
# SEMANTICS — the netlib contract is preserved exactly, and every hazard is already test-pinned by the
# "iamax NaN/Inf semantics", "first-occurrence on ties" and "max-tree detect" testitems:
#   * seed `gmax = |x[1]|` (NOT typemin) — same as the threshold form; the reason is recorded there.
#   * DETECT is conservative under NaN: `vmaxpd` propagates its second operand, so a NaN anywhere in the
#     iteration reaches the tree root, and the unordered `!(m <= thr)` fires on it. It can fire when no
#     real max advanced (extra cold-path entries), never miss one.
#   * WALK is unchanged: per block, guarded by its own recomputed unordered test, then a strict `>` scan
#     lane 1..W in block order 0..NB-1, so first-occurrence on ties holds and NaN is skipped by `>`.
#     Recomputing the guard against an ALREADY-UPDATED `thr` mid-walk can only skip more blocks.
@generated function _iamax_tree!(::Val{NB}, n::Int, xp::Ptr{T}, seed::T) where {NB, T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    vs = [Symbol(:v, j) for j in 0:(NB - 1)]
    loads = [:($(vs[j + 1]) = abs(vload($V, xp + (o + $(j * W)) * $sz))) for j in 0:(NB - 1)]
    # BALANCED pairwise fold => depth log2(NB), not a left-fold chain of length NB.
    #
    # THE PREDICATE IS `!(b > a)`, NOT `a > b`, AND THAT IS A CORRECTNESS REQUIREMENT — not a style
    # choice. `vifelse(a > b, a, b)` takes `b` whenever the compare is false, and a compare against NaN
    # is ALWAYS false, so that form drops whichever operand sits in `a`. A NaN could therefore swallow a
    # larger value at one node and then be dropped itself one node up:
    #     node(v0,v1): 99 > NaN -> false -> takes NaN   (the 99 is gone)
    #     node(·,v2v3): NaN > 1 -> false -> takes 1     (the NaN is gone too)
    # leaving a root of all-1.0, so `any(!(m <= thr))` never fired and iamax returned its seed index.
    # That shipped: PureBLAS.iamax was WRONG (returned 1, netlib/OpenBLAS return 2) for any Float64
    # vector in this kernel's band (_L1_BYTES < n*sizeof(T) <= _L2_BYTES) holding a max followed by a
    # NaN in the SAME LANE of a later block — e.g. n=4161, x[2]=99, x[10]=NaN. The header note claiming
    # "vmaxpd propagates its second operand, so a NaN anywhere reaches the tree root" was false: a NaN
    # only survives while it stays in the `b` slot, which is why NaN-then-max passed and max-then-NaN
    # did not.
    # `!(b > a)` keeps `a` unless `b` is STRICTLY greater, so neither operand is ever discarded in
    # favour of a smaller one: for NaN-free data it is still the exact max, and when a NaN is present
    # the root is either the true max or NaN — both of which fire the unordered detect. The walk is
    # unchanged (per-block unordered guard + strict `>` scan), so first-occurrence on ties still holds.
    bal(items) = length(items) == 1 ? items[1] :
        (
            m = length(items) ÷ 2; a = bal(items[1:m]); b = bal(items[(m + 1):end]);
            :(_vmaxfold($a, $b))
        )
    tree = bal(Any[vs...])
    walks = [
        quote
            if any(!($(vs[j + 1]) <= thr))            # per-block unordered guard, cold path only
                bm = gmax; bl = 0
                for l in 1:$W
                    $(vs[j + 1])[l] > bm && (bm = $(vs[j + 1])[l]; bl = l)   # strict > ⇒ first on ties
                end
                bl != 0 && (gmax = bm; bi = o + $(j * W) + bl; thr = $V(gmax))
            end
        end for j in 0:(NB - 1)
    ]
    return quote
        $(Expr(:meta, :inline))
        step = $(NB * W)
        # `bi = 0` means NOTHING in this range strictly exceeded `seed`. The caller supplies the seed
        # and interprets the zero; `_iamax_simd!` passes |x[1]| and maps 0 back to 1, which is the
        # netlib contract. A blocked caller passes the WHOLE vector's |x[1]| to every block, so a
        # block that finds nothing better is simply skipped by the fold.
        gmax = seed; bi = 0; thr = $V(seed); o = 0
        @inbounds while o + step <= n
            $(loads...)
            m = $tree                                  # log-depth vmaxpd fold, NO masks
            if any(!(m <= thr))                        # ONE vcmpnlepd + kortestb for the whole iteration
                $(walks...)
            end
            o += step
        end
        @inbounds while o + $W <= n                    # leftover full blocks — identical to _iamax_thresh!
            u0 = abs(vload($V, xp + o * $sz))
            if any(u0 > thr)
                bm = gmax; bl = 0
                for l in 1:$W
                    u0[l] > bm && (bm = u0[l]; bl = l)
                end
                bl != 0 && (gmax = bm; bi = o + bl; thr = $V(gmax))
            end
            o += $W
        end
        if o < n                                       # masked remainder; inactive lanes load 0, which never exceeds `gmax` (>= 0 or NaN)
            msk = Vec($(Expr(:tuple, (1:W)...))) <= (n - o)
            u0 = abs(vload($V, xp + o * $sz, msk))
            if any(u0 > thr)
                bm = gmax; bl = 0
                for l in 1:$W
                    u0[l] > bm && (bm = u0[l]; bl = l)
                end
                bl != 0 && (gmax = bm; bi = o + bl; thr = $V(gmax))
            end
        end
        return bi
    end
end

@generated function _iamax_thresh!(::Val{NB}, n::Int, xp::Ptr{T}, seed::T) where {NB, T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T)
    vs = [Symbol(:v, j) for j in 0:(NB - 1)]
    cs = [Symbol(:c, j) for j in 0:(NB - 1)]
    loads = [:($(vs[j + 1]) = abs(vload($V, xp + (o + $(j * W)) * $sz))) for j in 0:(NB - 1)]
    cmps = [:($(cs[j + 1]) = $(vs[j + 1]) > thr) for j in 0:(NB - 1)]
    ortree = reduce((a, b) -> :($a | $b), cs)
    walks = [
        quote
            if any($(cs[j + 1]))
                bm = gmax; bl = 0
                for l in 1:$W
                    $(vs[j + 1])[l] > bm && (bm = $(vs[j + 1])[l]; bl = l)   # strict > ⇒ first lane on ties
                end
                bl != 0 && (gmax = bm; bi = o + $(j * W) + bl; thr = $V(gmax))
            end
        end for j in 0:(NB - 1)
    ]
    # Straight-line only: no ntuple, no closure, no tuple return. A closure in this loop body measured
    # 160× slower on 2026-07-31 and 300× on 2026-08-03. `Expr(:meta, :inline)` is emitted because
    # `@inline` does NOT propagate into @generated CodeInfo on 1.12.
    #
    # FALSIFIED 2026-08-03, do NOT rebuild — CHUNKED MAX-ACCUMULATE. AOCL's `bli_damaxv_zen_int_avx512`
    # issues 2 ops/vector (`vandnpd (mem),zmm_sign,zmmX` — abs fused into the load — then `vmaxpd` into 4
    # accumulators, no index in the hot loop, index on a SECOND pass) where this scan issues 3 (vload,
    # vandpd, vcmppd). Porting it single-pass — accumulate over an L1-resident chunk, re-walk only a chunk
    # whose max beats `gmax` — was CORRECT (netlib NaN/tie intact: `max(::Vec,::Vec)` is llvm.maxnum and
    # drops NaN, while `maximum(::Vec)` and scalar `max` propagate, so the fold and tail used the strict
    # `>` walk) and MUCH slower: pb/AOCL 0.435/0.486/0.599/0.697/0.827/0.897/0.921 at n=1e3…1e6. Reason is
    # RE-WALK GRANULARITY — this scan detects per BLOCK and rescans ~NB·W elements, a chunk is 64× coarser,
    # and at small n the chunk IS the array so it degenerates into a literal two-pass. Any revival must
    # detect at block granularity, which is what this already does. AOCL can afford its second pass only
    # because inside the gate's size range the re-read is L3-resident.
    return quote
        $(Expr(:meta, :inline))
        step = $(NB * W)
        # Seed from |x[1]|, NOT typemin — reference netlib `idamax` starts `DMAX = DABS(DX(1))`, and seeding
        # lower silently changed the NaN contract WITH VECTOR LENGTH: `[NaN, 1.0]` returned 1 on the scalar
        # path (n < 4W) but the index of the true max on this one, because a NaN never beats typemin and so
        # got skipped, whereas seeding from x[1] makes every later compare-with-NaN false and pins the answer
        # at 1. Same routine, two different semantics either side of an internal threshold (found 2026-07-31
        # by the new netlib-oracle NaN testitem). For finite data this is identical — element 1 is simply
        # accounted for up front instead of via the first compare — and it can only REDUCE cold-path entries,
        # since the starting threshold is now a real element rather than typemin.
        # `_iamax_simd_try` gates on n >= 4W, so x[1] always exists here.
        # The seed is the CALLER's, for the reason given at `_iamax_tree!`: `bi = 0` reports "nothing
        # here beat the seed", which is what lets a blocked caller seed every block from the whole
        # vector's |x[1]| and keep these semantics exactly.
        gmax = seed; bi = 0; thr = $V(seed); o = 0
        @inbounds while o + step <= n                 # dependency-free: NB independent compares vs `thr`
            $(loads...)
            # FALSIFIED 2026-07-31: rescanning ONLY the blocks whose mask is non-empty via a small closure
            # returning the updated `(gmax, bi, thr)` is semantically exact and looks like an NB× cut of
            # cold-path work — but it measured 0.006 vs AOCL, ~160× SLOWER, at every size. The closure
            # defeats whatever keeps this loop in registers. That is why the walks below are generated
            # straight-line instead.
            $(cmps...)
            if any($ortree)                                              # rare (running max advances)
                $(walks...)
            end
            o += step
        end
        @inbounds while o + $W <= n                    # leftover full blocks
            u0 = abs(vload($V, xp + o * $sz))
            if any(u0 > thr)
                bm = gmax; bl = 0
                for l in 1:$W
                    u0[l] > bm && (bm = u0[l]; bl = l)
                end
                bl != 0 && (gmax = bm; bi = o + bl; thr = $V(gmax))
            end
            o += $W
        end
        if o < n                                       # masked remainder; inactive lanes load 0, which never exceeds `gmax` (>= 0 or NaN)
            msk = Vec($(Expr(:tuple, (1:W)...))) <= (n - o)
            u0 = abs(vload($V, xp + o * $sz, msk))
            if any(u0 > thr)
                bm = gmax; bl = 0
                for l in 1:$W
                    u0[l] > bm && (bm = u0[l]; bl = l)
                end
                bl != 0 && (gmax = bm; bi = o + bl; thr = $V(gmax))
            end
        end
        return bi
    end
end

@inline function _iamax_chain4!(n::Int, xp::Ptr{T}) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); step = 4W
    lane = Vec(ntuple(i -> i, Val(W)))               # 1,2,…,W
    ld(o) = abs(vload(V, xp + o * sz))
    # SEED = broadcast |x[1]|, NOT the first blocks' own values — a CORRECTNESS requirement.
    # `_amax_up` keeps its running max when `nv > m` is false, and every compare against NaN is false,
    # so a NaN that lands IN THE SEED poisons that lane forever: no later element, however large, can
    # ever displace it. Seeding each lane from ld(0..3W) made the first 4W elements act like netlib's
    # x[1] — but netlib's `dmax` can only become NaN if x[1] itself is NaN (`abs(x[k]) > dmax` never
    # succeeds for a NaN, so a NaN mid-vector is simply skipped). Broadcasting |x[1]| reproduces that
    # exactly: NaN elsewhere never enters the running max, and a NaN at position 1 correctly makes every
    # compare fail so index 1 is returned. This is the same defect that made `_iamax_tree!`'s fold drop
    # the true max (see the note there); `_iamax_thresh!`/`_iamax_tree!` were already correct here
    # because they broadcast `thr` from |x[1]|.
    a1 = abs(unsafe_load(xp, 1))
    seed_i = Vec(ntuple(_ -> 1, Val(W)))             # every lane starts at index 1, like netlib's ix
    m0 = V(a1); m1 = V(a1); m2 = V(a1); m3 = V(a1)
    i0 = seed_i; i1 = seed_i; i2 = seed_i; i3 = seed_i
    o = 0                                            # nothing preloaded now, so start at the top
    @inbounds while o + step <= n                    # 4 independent chains (cheap inner update)
        (m0, i0) = _amax_up(m0, i0, ld(o), lane + o)
        (m1, i1) = _amax_up(m1, i1, ld(o + W), lane + (o + W))
        (m2, i2) = _amax_up(m2, i2, ld(o + 2W), lane + (o + 2W))
        (m3, i3) = _amax_up(m3, i3, ld(o + 3W), lane + (o + 3W))
        o += step
    end
    (m0, i0) = _amax_merge(m0, i0, m1, i1); (m2, i2) = _amax_merge(m2, i2, m3, i3)
    (m0, i0) = _amax_merge(m0, i0, m2, i2)           # fold 4 chains → 1
    @inbounds while o + W <= n                        # leftover full blocks
        (m0, i0) = _amax_up(m0, i0, ld(o), lane + o); o += W
    end
    if o < n                                          # masked remainder (no OOB read)
        msk = lane <= (n - o)
        v = abs(vload(V, xp + o * sz, msk)); take = (v > m0) & msk
        m0 = vifelse(take, v, m0); i0 = vifelse(take, lane + o, i0)
    end
    mx = m0[1]; bi = i0[1]
    @inbounds for l in 2:W
        ml = m0[l]
        (ml > mx || (ml == mx && i0[l] < bi)) && (mx = ml; bi = i0[l])
    end
    return bi
end

# ISA-selected at build time: the `_SIMD_BYTES` compare const-folds, so the dead arm is eliminated
# (trim-safe, no runtime dispatch). AVX2 + AVX-512 (≥32 B) → threshold scan; narrower unvalidated ISAs
# (SSE/NEON) keep the 4-chain.
#
# The unroll is picked by L2 RESIDENCY — PDM Derive tier, see `_iamax_thresh!`. Both `Val`s are LITERAL,
# so this stays trim-safe (no runtime→Val) and both specializations are statically reachable; the test is
# a single compare against a const-folded `_L2_BYTES`.
# TREE width — **Derive**: eight cache lines in flight, bounded by the register file. The tree holds NB
# live vectors plus a root and `thr`, so NB must leave headroom in `_NVREG` (32 on AVX-512, 16 on AVX2);
# the line budget gives 8 on AVX-512 and 16 on AVX2, and the clamp keeps the latter buildable.
# Unlike the threshold form, an extra block here costs ONE vector and no mask — which is the whole
# reason widening is available to this structure and was not available to that one.
const _IAMAX_NB_TREE = clamp(8 * _CACHELINE ÷ _SIMD_BYTES, 4, _NVREG ÷ 4)

# THREE-WAY ROUTING, all Derive-tier over detected cache sizes:
#   L1-resident   -> threshold form, NB=2. It GATES here (n=1e3 1.058, n=3e3 1.112) and the tree's
#                    all-blocks-eligible cold path is worse at tiny n; do not disturb what passes.
#   L2-resident   -> TREE. This is the failing band (n=1e4/3e4/1e5 = 0.964/0.976/0.942 vs AOCL) and the
#                    only band where AOCL's structure beats ours.
#   beyond L2     -> threshold form, NB=4 (the stream arm). It GATES (n=3e5 1.029, n=1e6 1.022).
# The L1-resident band uses the TREE form at the RESIDENT width — form changes, width does not.
#
# Derived, not fitted. Per iteration of NB blocks the threshold form issues NB compares + (NB−1) ORs +
# 1 test ≈ 2·NB mask ops, while the tree folds log-depth and issues ONE compare: (NB−1) folds + 1
# compare + 1 test = NB+1. The mask work the tree removes therefore grows with NB — at NB=4 it is 8 ops
# against 5 — so the tree wins wherever NB is more than about 2, on any ISA. (The abs is NOT part of
# this: LLVM already folds it into the load as `vandpd (mem)`, which is AOCL's own `vandnpd` trick, so
# both forms pay 1 op/vector there. An earlier note in this file claiming we issue a separate vload was
# wrong — read off the AVX2 disassembly on Zen3.)
#
# Measured on Zen3 (AVX2, freq-locked, bench/probes/iamax_live.jl in plots.jl's rep-loop regime),
# tree vs thresh at the RESIDENT width, PB/OpenBLAS:
#     n=1000  1.937 -> 2.303 (+19%)   n=3000  1.940 -> 2.393 (+23%)
#     n=10000 2.000 -> 2.068 (+3%)    n=30000 2.129 -> 2.188 (+3%)
# n=3000 is the cell that missed: 0.966 vs AOCL, the largest real BLAS-1 gap on the fleet.
#
# NB stays `_IAMAX_NB_RESIDENT` rather than `_IAMAX_NB_TREE` on purpose. The two agree at
# _SIMD_BYTES=32 (both 4) but are 2 vs 8 at 64, so passing NB_TREE here would change form AND width on
# AVX-512 — and widening the resident band was already measured much worse (NB=8 threshold: 0.822 at
# n=1e3). Keeping the width fixed makes this one variable on every ISA.
#
# AARCH64 TAKES THE TREE AT ONE WIDTH AND DOES NOT BAND-SWITCH. The three-way routing above turns on
# two crossings that were derived and validated on AVX2/AVX-512; neither reproduces here. Measured on
# an M6 (median of repeated sweeps in the L1 rep-loop regime, GB/s read):
#
#     n          1000  3000  10000  100000  1000000
#     4-chain    56.4  56.9   57.3    42.6     57.2   GB/s
#     thresh, 4  87.9  86.1   87.0    89.0     90.1
#     tree, 4   111.6 106.8  112.3   112.6    114.6
#     tree, 8   121.9 122.4  126.6   125.9    123.6
#     tree, 16  123.6 125.1  133.2   134.3    124.8
#     tree, 32  116.5 124.9  139.1   117.1    114.9
#
# with OpenBLAS at 96 / 115 / 96 / 116 / 115 on the same ladder. The tree beats the threshold form
# at every size, so neither of the two crossings the routing above turns on reproduces here, and
# aarch64 takes one form at one width. That width is `_IAMAX_NB_RESIDENT` — two cache lines in
# flight, 16 vectors on this ISA, which leaves 18 of 32 NEON registers live counting the root and
# `thr`. `_IAMAX_NB_TREE` clamps to `_NVREG ÷ 4`, a bound written for AVX-512's register budget that
# costs width here for no reason this ISA has.
#
# `nroute` IS THE ROUTE TOKEN, and it is separate from `n` for the same reason `_gemm_core!` carries
# one: the three arms below are keyed on a working-set size, so a caller holding a BLOCK of a longer
# vector would pick a different arm than the undivided problem does. The arms do not all agree on
# NaN-free data either — the threshold form is the past-L2 winner and the tree form is not — so a
# block-keyed route would both change the answer's provenance and throw away the arm the size was
# supposed to select. Blocked callers pass the whole vector's length here and the block's length as
# `n`; `_iamax_simd!` passes the same value twice, which is the undivided case.
@inline _iamax_route!(nroute::Int, n::Int, xp::Ptr{T}, seed::T) where {T <: BlasReal} =
    _SIMD_BYTES >= 32 ?
    (
        nroute * sizeof(T) <= _L1_BYTES ? _iamax_tree!(Val(_IAMAX_NB_RESIDENT), n, xp, seed) :
        nroute * sizeof(T) <= _L2_BYTES ? _iamax_tree!(Val(_IAMAX_NB_TREE), n, xp, seed) :
        _iamax_thresh!(Val(_IAMAX_NB_STREAM), n, xp, seed)
    ) :
    _iamax_tree!(Val(_IAMAX_NB_RESIDENT), n, xp, seed)

# The netlib entry: seed from |x[1]| and map "nothing beat the seed" back to index 1. Element 1 is
# accounted for by the seed rather than by a first compare, so a NaN at position 1 makes every later
# compare false and 1 is returned — see the note at `_iamax_thresh!` for why that is required.
@inline function _iamax_simd!(n::Int, xp::Ptr{T}) where {T <: BlasReal}
    (_SIMD_BYTES < 32 && Sys.ARCH !== :aarch64) && return _iamax_chain4!(n, xp)
    v = _iamax_route!(n, n, xp, abs(unsafe_load(xp, 1)))
    return iszero(v) ? 1 : v
end

"""
    _iamax_blocked_serial(n, xp) -> Int

`iamax` over the same fixed block grid `_dot_blocked` uses, folded in block order. Bit-identical to
the threaded path at any worker count, and — unlike the reductions — also to the UNBLOCKED kernel,
because an argmax fold loses no precision.

EACH BLOCK IS SEEDED FROM THE RUNNING MAXIMUM, which starts at `|x[1]|`. Netlib's scan starts its
running maximum at `|x[1]|` and only ever advances it on a strict `>`. A block seeded from the running
maximum reports the index of the first element that beats it, and 0 otherwise, which is exactly the
sequential scan cut at block boundaries. The threaded chunks cannot see earlier blocks and seed every
block from `|x[1]|` instead: a block then may propose a candidate an earlier block has already beaten,
and the driver's strict-`>` fold in block order rejects it, so both paths return the same index. Ties
resolve to the lower index at both levels: inside a block by the kernel's strict-`>` lane walk,
across blocks by the strict `>` against the running maximum.

The serial path seeds from the running maximum because a block seeded from `|x[1]|` re-climbs to its
own maximum and takes the kernel's lane-walk branch about `log(B)` times per block. On Zen3 that costs
8-16% at n = 1e5…1e6 against the running seed, which runs within 2% of the unblocked single pass.

Seeding each block from its OWN first element would be wrong, and silently: a block whose first
element is NaN would report that element with a NaN maximum, the fold would reject it on the
unordered compare, and a genuine maximum later in that block would be lost. A seed that starts at
`|x[1]|` keeps netlib's NaN contract whole — a NaN anywhere but position 1 is skipped by `>`, and a
NaN AT position 1 makes the seed NaN so every block reports 0 and the answer is 1.
"""
@inline function _iamax_blocked_serial(n::Int, xp::Ptr{T}) where {T <: BlasReal}
    B = _red_block(T)
    n <= B && return _iamax_simd!(n, xp)        # one block: the unchanged kernel, no fold at all
    best = abs(unsafe_load(xp, 1)); bi = 1; sz = sizeof(T); off = 0
    while off < n
        len = min(B, n - off)
        v = _iamax_route!(n, len, xp + off * sz, best)
        if !iszero(v)
            a = abs(unsafe_load(xp, off + v))   # the block's maximum; reloading it is exact
            a > best && (best = a; bi = off + v)
        end
        off += len
    end
    return bi
end

# THE POOL RETURNS `T`, so the winning index travels home as a float and has to round-trip exactly.
# `maxintfloat` is that bound: 2^53 for Float64, which no vector reaches, and 2^24 = 16777216 for
# Float32, which a 64 MB vector does. Past it the blocked SERIAL path still runs, so the cap costs
# correctness nothing — it only declines the pool.
@inline _iamax_mt_nmax(::Type{T}) where {T <: BlasReal} = Int(maxintfloat(T))

"""
    _iamax_blocked(n, x, ::Type{T}) -> Int

Threading entry for `iamax`. Same admission shape as `_dot_blocked`, including its `nblk ÷ 2` floor:
the block grid is coarse, so one worker holding only a ragged tail sets the critical path.
"""
@inline function _iamax_blocked(n::Int, x, ::Type{T}) where {T <: BlasReal}
    # A 16-byte-datapath x86 box keeps its old path entirely. `_iamax_chain4!` carries its own
    # lane-wise seed and has no seeded form, so there is nothing for the grid to fold; routing it to
    # the tree kernel instead would be a silent behaviour change on a platform the fleet cannot test.
    (_SIMD_BYTES < 32 && Sys.ARCH !== :aarch64) && return GC.@preserve x _iamax_simd!(n, _ptr(x))
    B = _red_block(T)
    # ONE `GC.@preserve` over both exits, and the pointer taken once. The threaded driver joins
    # before it returns, so the operand is live for every worker; going through the `Ptr` method
    # also means a stride-1 `SubArray` reaches the pool, which the `DenseArray` method would miss.
    GC.@preserve x begin
        xp = _ptr(x)
        if n > B && n <= _iamax_mt_nmax(T)
            nblk = cld(n, B)
            nw = min(_l1_workers(n * sizeof(T), n, T), nblk ÷ 2)
            nw > 1 && return _iamax_threaded(n, xp, nw)
        end
        return _iamax_blocked_serial(n, xp)
    end
end

# Complex iamax (icamax/izamax): 1-based index of the first element with maximal |re|+|im|. A 4-chain
# argmax (the shape of the real `_iamax_chain4!`; the real kernel takes other arms on 32-byte and wider
# x86 vectors, this one does not), where each Vec{2W} load is W complex elements — deinterleave → re/im,
# magnitude = |re|+|im| → Vec{W}. `n` counts COMPLEX elements; xp points at the interleaved [r i r i…]
# buffer (Ptr{T}, T the real type). Was a scalar loop (~0.6× OB); this vectorizes the magnitude + argmax.
# |re|+|im| in the INTERLEAVED domain: abs, then add each real to its swapped partner (within-128-bit-lane
# shuffle — far cheaper than the cross-lane deinterleave). Result Vec{2W} has magnitude mₖ=|rₖ|+|iₖ|
# DUPLICATED in each (re,im) lane-pair: [m0,m0,m1,m1,…]. Argmax then runs over 2W lanes with the complex
# index duplicated per pair, so no deinterleave/extract shuffle at all — memory-bandwidth-bound like OB.
# The same scaffold serves the DUAL argmax (docs/src/dual.md, "iamax"): the pair magnitude is |value| in
# both lanes — `dupEven(|x|)` — so the argmax is over |value| only and ties keep the FIRST index, i.e. real
# BLAS semantics; partials never enter the comparison. `ALG` selects the magnitude at codegen time
# (`_pmag2`); the complex instantiation is the byte-identical body it always was (guarded by
# bench/probes/iamax_pair_native.jl).
@inline @generated function _pmag2(::Val{ALG}, av::Vec{N, T}) where {ALG, N, T}
    if ALG === :cplx
        swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(N - 1))...)   # swap adjacent re↔im
        return :($(Expr(:meta, :inline)); av + shufflevector(av, Val($swp)))   # |re|+|im| in both lanes
    else
        dup = Expr(:tuple, (2 * (l ÷ 2) for l in 0:(N - 1))...)                # 0,0,2,2,… duplicate-even
        return :($(Expr(:meta, :inline)); shufflevector(av, Val($dup)))       # |value| in both lanes
    end
end
@inline _iamax_cmplx_simd!(n::Int, xp::Ptr{T}) where {T <: BlasReal} = _iamax_pair_simd!(Val(:cplx), n, xp)
# `alg` is passed as a VALUE (a `Val` singleton) and captured by `magc` as such — a static parameter used
# inside a closure would be captured as a runtime `Symbol`, and `Val(sym)` there is dynamic dispatch.
@inline function _iamax_pair_simd!(alg::Val{ALG}, n::Int, xp::Ptr{T}) where {ALG, T <: BlasReal}
    W = _vwidth(T); V = Vec{2W, T}; sz = sizeof(T); step = 4W
    clane = Vec(ntuple(i -> (i + 1) ÷ 2, Val(2W)))        # 1,1,2,2,…,W,W (complex index per real lane)
    magc(c) = _pmag2(alg, abs(vload(V, xp + 2c * sz)))   # Vec{2W}, mₖ duplicated per pair
    # SEED = broadcast (|re|+|im|) of element 1, NOT the first blocks' own magnitudes — a CORRECTNESS
    # requirement, identical to the real `_iamax_chain4!` case (see the note there). `_amax_up` keeps
    # its running max whenever `nv > m` is false, and every compare against NaN is false, so a NaN in
    # the seed poisons that lane permanently. Measured before this fix: PureBLAS.iamax on a
    # ComplexF64 vector with z[2]=NaN+0im and z[10]=99+0im returned 1 where netlib returns 10.
    a1 = ALG === :cplx ? abs(unsafe_load(xp, 1)) + abs(unsafe_load(xp, 2)) :   # |re|+|im| of element 1
        abs(unsafe_load(xp, 1))                                                # |value| of element 1
    seed_i = Vec(ntuple(_ -> 1, Val(2W)))                 # complex index 1 in every lane
    m0 = V(a1); m1 = V(a1); m2 = V(a1); m3 = V(a1)
    i0 = seed_i; i1 = seed_i; i2 = seed_i; i3 = seed_i
    c = 0                                                 # nothing preloaded now, so start at the top
    @inbounds while c + step <= n                         # 4 independent chains (loop-carried max latency)
        (m0, i0) = _amax_up(m0, i0, magc(c), clane + c)
        (m1, i1) = _amax_up(m1, i1, magc(c + W), clane + (c + W))
        (m2, i2) = _amax_up(m2, i2, magc(c + 2W), clane + (c + 2W))
        (m3, i3) = _amax_up(m3, i3, magc(c + 3W), clane + (c + 3W))
        c += step
    end
    (m0, i0) = _amax_merge(m0, i0, m1, i1); (m2, i2) = _amax_merge(m2, i2, m3, i3)
    (m0, i0) = _amax_merge(m0, i0, m2, i2)                # fold 4 chains → 1
    @inbounds while c + W <= n                             # leftover full blocks (W complex each)
        (m0, i0) = _amax_up(m0, i0, magc(c), clane + c); c += W
    end
    if c < n                                               # masked remainder (no OOB read)
        rem = n - c
        rmsk = Vec(ntuple(i -> i, Val(2W))) <= 2 * rem     # real-lane mask (2 reals / complex)
        av = abs(vload(V, xp + 2c * sz, rmsk)); mag = _pmag2(alg, av)   # masked-out reals load as 0, |·| pairs stay 0
        cmsk = clane <= rem; take = (mag > m0) & cmsk
        m0 = vifelse(take, mag, m0); i0 = vifelse(take, clane + c, i0)
    end
    mx = m0[1]; bi = i0[1]
    @inbounds for l in 2:2W                                # reduce 2W lanes; strict > keeps first occurrence
        ml = m0[l]
        (ml > mx || (ml == mx && i0[l] < bi)) && (mx = ml; bi = i0[l])
    end
    return bi
end
