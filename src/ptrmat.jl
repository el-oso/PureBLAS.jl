# Isbits pointer-backed matrix/vector for the Mode-1 C-ABI boundary.
#
# The old bridge `view(unsafe_wrap(Array, ptr, (ld, nc)), 1:r, 1:c)` builds a non-owning Array header
# PER operand (~80 B) plus a SubArray that heap-boxes when it escapes into a non-inlined pack/driver
# kernel (SubArray is non-isbits — it holds a mutable Array ref) — ~384 B/call across A/B/C.
#
# `PtrMatrix`/`PtrVector` carry only isbits fields, so the whole struct is isbits and passes BY VALUE
# into non-inlined kernels with NO heap box. The buffer is CALLER-owned (not Julia-GC): `parent(A)=A`,
# so the kernels' `GC.@preserve parent(A) …` pattern is a safe no-op (isbits ⇒ @preserve does nothing,
# and the C caller keeps the buffer alive across the call). Column-major, `ld` leading dimension.
# getindex/setindex are unsafe_load/store, so the whole call graph stays trim-clean.

struct PtrMatrix{T} <: AbstractMatrix{T}
    ptr::Ptr{T}
    m::Int
    n::Int
    ld::Int
end

@inline Base.size(A::PtrMatrix) = (A.m, A.n)
Base.IndexStyle(::Type{<:PtrMatrix}) = IndexCartesian()
@inline function Base.getindex(A::PtrMatrix, i::Integer, j::Integer)
    @boundscheck (1 <= i <= A.m && 1 <= j <= A.n) || throw(BoundsError(A, (i, j)))
    return unsafe_load(A.ptr, (j - 1) * A.ld + i)
end
@inline function Base.setindex!(A::PtrMatrix{T}, v, i::Integer, j::Integer) where {T}
    @boundscheck (1 <= i <= A.m && 1 <= j <= A.n) || throw(BoundsError(A, (i, j)))
    unsafe_store!(A.ptr, convert(T, v), (j - 1) * A.ld + i)
    return v
end
# A `PtrMatrix` CARRIES ITS BOUNDS — `m`, `n` and the leading dimension — so `_seg` can check it
# properly rather than wave it through the way it must for a bare `Ptr`. `core.jl` has only an
# `::Array` method plus that `::Ptr` passthrough, and nothing for this type. The backing region spans
# `(n-1)*ld + m` elements: columns start `ld` apart and the last one is `m` tall.
#
# THIS EXISTS BECAUSE A THREADED CHUNK HANDS KERNELS A `PtrMatrix` WHERE THE SERIAL ENTRY HANDS AN
# `Array`. `_gbmvn_run_chunk` rebuilds the banded store as a `PtrMatrix` over the pool's published
# pointer, and `_gbmv_n_simd!`'s wide-band arm validates each column segment through `_seg`. With no
# method for this type that is a MethodError inside a pool worker, which kills the task, leaves the
# driver parked in its join, and reaches CI as signal 11 — and only under `--check-bounds=yes`, so a
# release-mode probe never sees it. CI found this class twice in two different helpers; the sibling
# is `_carrier_arr` at the masked store in `_gbmv_conv!`.
@noinline function _seg_check(a::PtrMatrix, off::Integer, len::Integer)
    len <= 0 && return nothing                                   # empty segment: nothing dereferenced
    lim = (a.n - 1) * a.ld + a.m
    (off >= 0 && off + len <= lim) || throw(BoundsError(a, (off + 1):(off + len)))
    return nothing
end

@inline Base.pointer(A::PtrMatrix) = A.ptr
@inline Base.pointer(A::PtrMatrix{T}, k::Integer) where {T} = A.ptr + (k - 1) * sizeof(T)
@inline Base.strides(A::PtrMatrix) = (1, A.ld)
@inline Base.stride(A::PtrMatrix, d::Integer) = d <= 1 ? 1 : A.ld
@inline Base.unsafe_convert(::Type{Ptr{T}}, A::PtrMatrix{T}) where {T} = A.ptr
@inline Base.elsize(::Type{PtrMatrix{T}}) where {T} = sizeof(T)
@inline Base.parent(A::PtrMatrix) = A

struct PtrVector{T} <: AbstractVector{T}
    ptr::Ptr{T}
    n::Int
end

@inline Base.size(v::PtrVector) = (v.n,)
Base.IndexStyle(::Type{<:PtrVector}) = IndexLinear()
@inline function Base.getindex(v::PtrVector, i::Integer)
    @boundscheck (1 <= i <= v.n) || throw(BoundsError(v, i))
    return unsafe_load(v.ptr, i)
end
@inline function Base.setindex!(v::PtrVector{T}, x, i::Integer) where {T}
    @boundscheck (1 <= i <= v.n) || throw(BoundsError(v, i))
    unsafe_store!(v.ptr, convert(T, x), i)
    return x
end
@noinline function _seg_check(a::PtrVector, off::Integer, len::Integer)
    len <= 0 && return nothing                                   # empty segment: nothing dereferenced
    (off >= 0 && off + len <= a.n) || throw(BoundsError(a, (off + 1):(off + len)))
    return nothing
end
@inline Base.pointer(v::PtrVector) = v.ptr
@inline Base.pointer(v::PtrVector{T}, k::Integer) where {T} = v.ptr + (k - 1) * sizeof(T)
@inline Base.strides(v::PtrVector) = (1,)
@inline Base.stride(v::PtrVector, d::Integer) = d <= 1 ? 1 : v.n
@inline Base.unsafe_convert(::Type{Ptr{T}}, v::PtrVector{T}) where {T} = v.ptr
@inline Base.elsize(::Type{PtrVector{T}}) where {T} = sizeof(T)
@inline Base.parent(v::PtrVector) = v

# Sub-views stay pointer-matrices (isbits, fast-path-eligible) instead of becoming SubArray-of-PtrMatrix
# (non-strided ⇒ falls to the generic kernel). Covers the range/colon combinations the L3 recursion and
# LAPACK panel loops use (view(A, r, r), view(A, :, r), view(A, r, :)); a single-column view(A, :, j) is
# a contiguous PtrVector. Column-major: sub-block (1,1) sits at ptr + (i0 + j0·ld); ld is unchanged.
@inline _vspan(::Colon, n::Int) = (0, n)
@inline _vspan(r::AbstractUnitRange{<:Integer}, ::Int) = (Int(first(r)) - 1, length(r))
# `@boundscheck` is NOT decoration here, and its absence was a real regression. A `view(::Matrix, 1:n, 1:n)`
# with n past the parent throws a `BoundsError`; this method used to be bare pointer arithmetic that
# happily returned a larger PtrMatrix pointing past the end. Under the arena the bytes past a borrow are
# a LIVE OUTER BORROW of the same call chain, so what used to be a loud throw became deterministic
# cross-role corruption — exactly the class the rpad/rpack and trsmw field splits exist to prevent,
# re-entering through a different door. Found 2026-09-04 by the stage-4 review: `_syrk_rec!` slices
# `view(scr, 1:n, 1:n)` out of a FIXED `_L3_NB × _L3_NB` borrow with `n <= _fh_syrk_dbase()`, and
# `_SYRK_DBASE` had no `min(…, _L3_NB)` clamp (its sibling `_TRSM_BASE` does). Both halves are now fixed;
# this one is the general backstop, since it restores the check for EVERY borrow slice, not just that one.
# Cost is a handful of comparisons in front of a view that precedes an O(n³) kernel, and `@inbounds` at a
# call site still elides it — the single-column overload above already carried one.
@inline function Base.view(
        A::PtrMatrix{T}, I::Union{Colon, AbstractUnitRange{<:Integer}},
        J::Union{Colon, AbstractUnitRange{<:Integer}}
    ) where {T}
    i0, ni = _vspan(I, A.m)
    j0, nj = _vspan(J, A.n)
    @boundscheck (i0 >= 0 && j0 >= 0 && i0 + ni <= A.m && j0 + nj <= A.n) || throw(BoundsError(A, (I, J)))
    return PtrMatrix(A.ptr + (i0 + j0 * A.ld) * sizeof(T), ni, nj, A.ld)
end
@inline function Base.view(A::PtrMatrix{T}, ::Colon, j::Integer) where {T}
    @boundscheck (1 <= j <= A.n) || throw(BoundsError(A, (:, j)))
    return PtrVector(A.ptr + (j - 1) * A.ld * sizeof(T), A.m)
end
# …and a PARTIAL column, `view(A, k:n, j)`. Without this method the pair (UnitRange, Integer) misses
# every overload above and falls to Base's generic `view`, giving a `SubArray{T,1,PtrMatrix{T},…}` —
# which is NOT a `StridedVector` (PtrMatrix is not in that closed Union), so `_dense1` returns false and
# the operand drops off the SIMD path. Found 2026-09-04 by the stage-3 arena review: sytrf!/hetrf!'s
# four panel drivers slice exactly this shape as the gemv OUTPUT (`view(W, k:n, k)`, eight sites), so
# the entire BLAS-2 half of the Bunch–Kaufman panel had silently become the generic scalar loop the
# moment `W` became a borrow. Same wire-the-fastest-path class as `_dense1(::PtrVector)` below.
@inline function Base.view(A::PtrMatrix{T}, I::AbstractUnitRange{<:Integer}, j::Integer) where {T}
    @boundscheck ((1 <= j <= A.n) && (isempty(I) || (first(I) >= 1 && last(I) <= A.m))) ||
        throw(BoundsError(A, (I, j)))
    return PtrVector(A.ptr + ((Int(first(I)) - 1) + (j - 1) * A.ld) * sizeof(T), length(I))
end
@inline function Base.view(v::PtrVector{T}, I::AbstractUnitRange{<:Integer}) where {T}
    @boundscheck (isempty(I) || (first(I) >= 1 && last(I) <= length(v))) || throw(BoundsError(v, I))
    return PtrVector(v.ptr + (Int(first(I)) - 1) * sizeof(T), length(I))
end

# Fast-path predicate: unit-stride-1 dense matrix. For a StridedMatrix argument this const-folds to the
# identical `isa StridedMatrix && stride(A,1)==1` check the kernels used before (zero Mode-2 overhead);
# PtrMatrix is not in the closed StridedMatrix Union, so it gets an explicit `true` method.
#
# ⚠ `isbitstype(eltype(A))` IS LOAD-BEARING, not belt-and-braces. Every one of this predicate's ~79 call
# sites uses it to gate a `pointer(A)` + `unsafe_load`/`unsafe_store!` fast path, so what the callers
# actually need is "the elements are stored INLINE", which "unit stride" does not imply. A
# `Matrix{BigFloat}` satisfies both original clauses — it is a dense Array with `stride(A,1)==1` — while
# its buffer holds REFERENCES to heap-allocated mantissas. Taking `pointer` of it yields a Ptr into that
# reference array, and emitting a `pointerref` on a non-bits type SEGFAULTS JULIA'S CODE GENERATOR
# (`emit_pointerref`, intrinsics.cpp:804) — on 1.12.7 and 1.13.0-rc3 alike, with no Julia frames because
# it dies during compilation, not execution.
#
# It crashed even when the guarded call was never REACHED: `_trsm!` does `isone(α) || _scal_all!(B, α)`,
# and with α==1 that call never runs, but it is still compiled. So a runtime-dead branch was enough.
# Found via getrf!'s widening to `T<:Real` (BigFloat now reaches trsm); the hazard predates it.
#
# Zero cost: `eltype(A)` is statically known at every call site, so `isbitstype` const-folds. Nothing
# that works today changes — Float64/Float32/complex and ForwardDiff.Dual are all bits types.
@inline _strided1(A) = A isa StridedMatrix && isbitstype(eltype(A)) && stride(A, 1) == 1
# PtrMatrix wraps a raw pointer, so its elements are inline by construction.
@inline _strided1(::PtrMatrix) = true

# The BLAS op-char a lazy transpose wrapper STANDS FOR, or 'N' when the operand is not one.
#
# `A'` is `Adjoint`: transpose for real, CONJUGATE transpose for complex. `transpose(A)` is always the
# plain transpose. Folding the wrapper into the caller's trans char turns a generically-indexed operand
# back into a strided one, which is worth 1.05-1.16x on real BLAS-3 and 1.29-1.35x on complex `gemm`,
# where packing through `getindex` pays conjugation and interleaving the pointer path does cheaply.
#
# This only NAMES the operation. Each call site folds it or not, because the trans vocabularies differ
# and a wrong fold is a silent numerical error rather than a crash: `syrk` is 'N'/'T' (symmetric --
# plain transpose), so a COMPLEX `Adjoint` is not expressible there and must be left alone; `herk` is
# 'N'/'C' (Hermitian -- conjugated), so a complex `Transpose` is not expressible there. `gemm` has all
# three and can fold anything. Sites therefore test for the specific char they accept.
@inline _lazyop(A::Adjoint) = eltype(A) <: Complex ? 'C' : 'T'
@inline _lazyop(A::Transpose) = 'T'
@inline _lazyop(A) = 'N'

# VECTOR analogue of `_strided1`, and it exists for the same reason — with a measured incident behind it.
#
# The BLAS-2 fast-path predicates (`_l2_simd_ok`, `_l2c_simd_ok`) ask `x isa StridedVector && stride(x,1)
# == 1`. `_strided1` was taught about `PtrMatrix` so the C-ABI's matrix argument passes; the VECTOR half
# was never taught about `Ptr`, and the C-ABI passes raw `Ptr{T}` vectors. A raw pointer IS unit-stride
# by construction — it is the densest possible representation — but `Ptr <: StridedVector` is false, so
# every C-ABI BLAS-2 call failed the guard and fell to the generic scalar loop.
#
# MEASURED (Zen5, dgemv trans='T', A = 400x200, the PureOSQP inner-loop shape):
#     OpenBLAS                                     10.40 us   1.00x
#     PureBLAS, native call (Matrix, Vector)        6.54 us   1.59x   <- kernel is FASTER than OB
#     PureBLAS, via activate()/LBT (PtrMatrix, Ptr) 104.08 us  0.10x   <- 16x slower, same kernel
# So an application using `activate()` got the scalar path for every gemv while the gate — which calls
# natively — saw the SIMD path and reported gemvT passing. No gate row could see it. Same class as the
# `izamax` C-ABI miss recorded in level1.jl: "a wire-the-fastest-path miss that no gate row could see".
@inline _dense1(x) = x isa StridedVector && stride(x, 1) == 1
@inline _dense1(::Ptr) = true
# ...and `PtrVector`, for the SAME reason one step further out. An arena borrow (`borrow!(s, T, n)`,
# arena.jl) hands back a `PtrVector`, which — like `Ptr` and unlike the `view(ws.field, 1:n)` it
# replaces — is not in the `StridedVector` union. Every scratch vector a converted LAPACK routine feeds
# to `trsv!`/`trmv!`/`gemv!` would therefore have silently dropped to the generic scalar loop: same
# wire-the-fastest-path miss as the two above, arriving through the workspace refactor instead of the
# C-ABI. Unit-stride and elements-inline both hold by construction (`borrow!` returns a heap `Vector`
# for a non-isbits `T` rather than a pointer), exactly as for `_strided1(::PtrMatrix)`.
@inline _dense1(::PtrVector) = true

# ===== Container-type normalization for the gemm kernels =====
#
# The microkernels only ever consume `pointer`, `stride(·,2)` and the dims, but they were specialized on
# whatever container reached them. Twelve distinct types did — 6 shapes × 2 element types:
#   Matrix{T}; PtrMatrix{T}; SubArray{T,2,Matrix{T},(Slice,UnitRange),true};
#   SubArray{T,2,Matrix{T},(UnitRange,Slice),false}; SubArray{T,2,Matrix{T},(UnitRange,UnitRange),false};
#   ReshapedArray{T,2,SubArray{T,1,Vector{T},(UnitRange,),true},()}
# all of them strided column-major and semantically identical to the kernels. That fan-out — not the
# Val-parameterized tile geometry, whose every axis is only 2 wide — is what put 280 specializations on
# each of `_gemm_unpacked!`/`_split`/`_mr1` and 432 on `_gemm_cmplx_impl!`, and it drives BOTH `.text`
# and `.ldata` (the serialized MethodInstance/CodeInstance graph) in the pkgimage.
#
# `_pm` collapses them to one type per element type. Mode 1 already feeds PtrMatrix into these exact
# kernels, so after normalization Mode 1 and Mode 2 SHARE instances instead of duplicating the gemm
# universe per container.
@inline _pm(A::PtrMatrix) = A
@inline _pm(A::AbstractMatrix{T}) where {T} =
    PtrMatrix{T}(pointer(A), size(A, 1), size(A, 2), Int(stride(A, 2)))

# `_root` is the load-bearing half. The drivers root their operands with `parA = parent(A); GC.@preserve
# parA …`, but `parent(::PtrMatrix)` returns the struct ITSELF (isbits), so once a PtrMatrix is passed
# down those preserves become SILENT NO-OPS and nothing keeps the buffer alive. The preserve therefore
# has to move to the conversion site and root the real owner, which is what this peels to: an `Array`
# for Julia-owned memory, or the PtrMatrix itself when the buffer is caller/C-owned (preserving an
# isbits value is a legitimate no-op there — the C caller owns it across the call).
@inline _root(A::Array) = A
@inline _root(A::PtrMatrix) = A
# Peel until peeling stops making progress. `parent` is the identity for anything that owns its own
# buffer, so a bare `_root(parent(A))` recurses forever on any dense type that is not `Array` --
# `FixedSizeArray` peels to a `Memory`, whose parent is itself, and gemm! died with a
# StackOverflowError rather than a MethodError. Stopping at the fixed point roots the object that
# actually owns the memory, which is all the callers need: they only ever `GC.@preserve` the result.
@inline function _root(A)
    p = parent(A)
    return p === A ? A : _root(p)
end

# ── POINTER FORM AT THE NATIVE ENTRY POINTS (`@gated ptr`, core.jl) ─────────────────────────────────
#
# `_pcall(f, args...)` is `f(args...)` with every dense BLAS-float array passed as a `PtrMatrix` or
# `PtrVector` (integer vectors such as `ipiv` too), under `GC.@preserve` of the arrays that own the
# memory; a pointer form among the results is replaced by the argument it was made from, so the
# caller gets its own array back. `f` sees the same memory, sizes and leading dimensions as before.
#
# The call is left as it is, decided from the argument types alone, when
#   * an array argument is anything else: another element type (duals, mixed types), a lazy wrapper,
#     an array type outside `StridedArray` (no `pointer` is asked of those);
#   * two arrays of different types would get the same pointer type: the result could then be either
#     of them, and its type would no longer be inferred;
# and at run time when a view has a row step (`_strided1`/`_dense1` are false), so that such a view
# keeps the route it has in `f`.
#
# An empty array gets its argument position as the pointer. Nothing reads through it, and it keeps
# the pointer forms of two empty arrays apart: Julia gives all empty arrays of one type the same
# address, and the result could otherwise be mapped back to the wrong one of them.
@inline _pform(A::PtrMatrix, ::Int) = A
@inline _pform(x::PtrVector, ::Int) = x
@inline _pform(A::AbstractMatrix{T}, i::Int) where {T} =
    isempty(A) ? PtrMatrix{T}(Ptr{T}(i), size(A, 1), size(A, 2), Int(stride(A, 2))) : _pm(A)
@inline _pform(x::AbstractVector{T}, i::Int) where {T} = PtrVector{T}(isempty(x) ? Ptr{T}(i) : pointer(x), length(x))

# What `_pcall` does with an argument of type `A`: :mat/:vec are converted, :ptr and :other pass, :bad
# leaves the whole call as it is.
function _pkind(A)
    A <: Union{PtrMatrix, PtrVector} && return :ptr
    A <: AbstractArray || return :other
    A <: StridedMatrix && eltype(A) <: BlasFloat && return :mat
    A <: StridedVector && isbitstype(eltype(A)) && eltype(A) <: Union{BlasFloat, Integer} && return :vec
    return :bad
end
_ptype(A, kind) = kind === :mat ? PtrMatrix{eltype(A)} : kind === :vec ? PtrVector{eltype(A)} : A

@generated function _pcall(f::F, args::Vararg{Any, N}) where {F, N}
    plain = Expr(:block, Expr(:meta, :inline), :(f($((:(args[$i]) for i in eachindex(args))...))))
    kinds = map(_pkind, args)
    conv = [i for i in eachindex(args) if kinds[i] in (:mat, :vec)]
    (isempty(conv) || :bad in kinds) && return plain
    mats = unique!([eltype(args[i]) for i in eachindex(args) if args[i] <: AbstractMatrix])
    length(mats) <= 1 || return plain
    for i in eachindex(args)   # a BLAS-float vector belongs to the matrices' element type or its real type
        (kinds[i] === :vec && eltype(args[i]) <: BlasFloat && !isempty(mats)) || continue
        eltype(args[i]) in (mats[1], real(mats[1])) || return plain
    end
    for i in conv, j in conv
        (_ptype(args[i], kinds[i]) === _ptype(args[j], kinds[j]) && args[i] !== args[j]) && return plain
    end
    ok = Any[:($(kinds[i] === :mat ? :_strided1 : :_dense1)(args[$i])) for i in conv if !(args[i] <: Array)]
    roots = [Symbol(:r, i) for i in conv]; ps = [Symbol(:p, i) for i in conv]
    setup = Any[]
    for (k, i) in pairs(conv)
        push!(setup, :($(roots[k]) = _root(args[$i])), :($(ps[k]) = _pform(args[$i], $i)))
    end
    passed = Any[:(args[$i]) for i in eachindex(args) if kinds[i] === :ptr]   # returned as they are
    pargs = Any[(k = findfirst(==(i), conv); isnothing(k) ? :(args[$i]) : ps[k]) for i in eachindex(args)]
    fast = Expr(
        :block, setup...,
        :(res = $(Expr(:gc_preserve, :(f($(pargs...))), roots...))),
        :(return _back(res, ($(ps...), $(passed...)), ($((:(args[$i]) for i in conv)...), $(passed...))))
    )
    return Expr(:block, Expr(:meta, :inline), isempty(ok) ? fast : Expr(:if, foldl((a, b) -> :($a && $b), ok), fast), plain.args[2])
end

# These forwards nest: an entry calls kernels that call other entries. Inference takes the same method
# again below itself for a recursion and may widen its arguments or its result; the nesting ends with
# the kernels, so it is told not to.
for g in (_gate, _pcall), m in methods(g)
    m.recursion_relation = Returns(true)
end

# A pointer form among the results goes back as the array it was made from; an argument that came in
# pointer form goes back as it is. Any other pointer result is an error.
@inline _back(r, ps::Tuple, os::Tuple) = r
@inline _back(r::Tuple, ps::Tuple, os::Tuple) = map(x -> _back(x, ps, os), r)
@inline _back(r::Union{PtrMatrix, PtrVector}, ps::Tuple, os::Tuple) = _back1(r, ps, os)
@inline _back1(r::P, ps::Tuple{P, Vararg{Any}}, os::Tuple) where {P} = r === ps[1] ? os[1] : _back1(r, Base.tail(ps), Base.tail(os))
@inline _back1(r, ps::Tuple{Any, Vararg{Any}}, os::Tuple) = _back1(r, Base.tail(ps), Base.tail(os))
@inline _back1(r, ::Tuple{}, ::Tuple{}) = _throw_back(r)
@noinline _throw_back(r) = throw(ArgumentError(lazy"PureBLAS: a $(typeof(r)) result is none of the arguments"))
