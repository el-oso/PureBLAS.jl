# LAPACK SVD (gesvd) — pure Julia, built on PureBLAS blocks. Three layers:
#   1. gebrd  — two-sided Householder bidiagonalization  A = Q·B·Pᵀ  (B upper-bidiagonal, m≥n).
#   2. the bidiagonal SVD of B: dqds (`_dlasq1!`, svd_dqds.jl) for singular values alone, divide and
#      conquer (`bdsdc!`, svd_dc.jl) when vectors are wanted, implicit-shift QR (`bdsqr!`, here) for
#      element types other than Float64 and as the fallback when dqds reports a failure.
#   3. driver — back-transform the bidiagonal singular vectors through the reflectors of Q and P.
# Householder = standard LAPACK convention (H = I − τ·v·vᵀ, v[1]=1 implicit). m<n is handled by
# transposing. Float64 and complex have values and vectors; any other real type has values only.

# --- Householder generator (LAPACK dlarfg) on a strided segment ---------------------------------
# x = [α; tail]. Returns (β, τ): the reflector H = I − τ·v·vᵀ with v = [1; x[2:]/(α−β)] zeros the
# tail, leaving β at x[1]. On return x[2:] holds the essential v; x[1] is left to the caller.
#
# A tail whose VALUES are all zero is the identity reflector (τ = 0, β = α) only when the tail is
# exactly zero. A dual-number tail with zero values and nonzero partials still moves x to first
# order, so it takes the general formula with ‖tail‖ = 0: β = −α, τ = 2, v = tail/(2α). The
# partials then reach v, and through it every later column. With α also zero in value the norm of x
# has no derivative at that point: the identity reflector is returned and x is left as it is, live
# partials included. A caller that can be reached with dual numbers must not go on from there as if
# the tail were annihilated; `_larfg_chk` is the test and the error for it.
@inline function _larfg!(x::AbstractVector{T}) where {T <: Real}
    n = length(x)
    @inbounds begin
        α = x[1]
        n == 1 && return α, zero(T)
        xnorm = _larfg_xnorm(x)
        if _valzero(xnorm)
            (_valzero(α) || _larfg_tail_exactzero(x)) && return α, zero(T)
        end
        β = -copysign(hypot(α, xnorm), α)
        # dlarfg's rescale: below safmin, 1/(α−β) overflows. Multiply x by 1/safmin (a power of two, so
        # exact) until β is in range, and scale β back at the end; v and τ do not change under the scaling.
        # x[1] is not written: callers read α back from it.
        knt = 0
        if abs(β) < _larfg_safmin(T)
            rs = inv(_larfg_safmin(T))
            while true
                knt += 1
                for i in 2:length(x)
                    x[i] *= rs
                end
                α *= rs; β *= rs
                (abs(β) < _larfg_safmin(T) && knt < 20) || break
            end
            xnorm = _larfg_xnorm(x); β = -copysign(hypot(α, xnorm), α)
        end
        τ = (β - α) / β
        s = one(T) / (α - β)
        for i in 2:n
            x[i] *= s
        end
        for _ in 1:knt
            β *= _larfg_safmin(T)
        end
    end
    return β, τ
end
# dlamch('S')/dlamch('E'): the smallest value whose reciprocal does not overflow, with a margin of 1/eps.
@inline _larfg_safmin(::Type{T}) where {T} = floatmin(T) / eps(T)
# Is x[2:end] zero in value AND in every partial?
@inline function _larfg_tail_exactzero(x::AbstractVector)
    @inbounds for i in 2:length(x)
        _exactzero(x[i]) || return false
    end
    return true
end
# To be called right after `β, τ = _larfg!(x)`, with the same x. Throws when `_larfg!` returned the
# identity for an x that is zero in value but carries partials it could not use (in the tail, or in
# the imaginary part of a complex α): β = ±‖x‖ has no derivative there, so neither has the factor
# `op` computes. Never true for a plain floating-point x, where τ = 0 means the tail is exactly zero.
@inline function _larfg_chk(op::Symbol, what::Symbol, i::Int, τ, x::AbstractVector)
    _larfg_drops(τ, x) && _throw_larfg_nodiff(op, what, i)
    return nothing
end
@inline _larfg_drops(τ, x::AbstractVector) =
    _exactzero(τ) && !(_larfg_tail_exactzero(x) && _exactzero(imag(@inbounds x[1])))
@noinline _throw_larfg_nodiff(op::Symbol, what::Symbol, i::Int) = throw(
    ArgumentError(lazy"$op: $what $i is zero in value from the pivot on but not in its partials, so the factorization has no derivative at this matrix")
)
# ‖x[2:end]‖₂ for `_larfg!`. A tail whose values are all zero returns `zero(T)` itself, never a
# zero carrying partials: √ has no derivative at 0, and `_larfg!` decides that case from the tail.
@inline function _larfg_xnorm(x::AbstractVector{T}) where {T <: Real}
    n = length(x)
    @inbounds begin
        ss = zero(T)                                 # SIMD sum-of-squares (avoids O(n²) Base.hypot in gebrd);
        @simd for i in 2:n
            ss = muladd(x[i], x[i], ss)
        end   # fast path — exact for the common regime.
        xnorm = sqrt(ss)
        # Scaled recompute when the fast ss over/underflowed. The underflow case matters: when x is NORMAL
        # but its squares are DENORMAL (|x| ≲ √floatmin), ss < floatmin loses mantissa bits and the
        # reflector loses orthogonality (dlarfg guards this; same principle as req#6 nrm2/lassq). The
        # common path (ss finite, ≥ floatmin) is UNCHANGED — this only reroutes the extreme-scale tails.
        if !isfinite(xnorm) || ss < floatmin(T)
            scale = zero(T)
            for i in 2:n
                scale = max(scale, abs(x[i]))
            end
            _valzero(scale) && return zero(T)
            ssum = zero(T)
            for i in 2:n
                t = x[i] / scale; ssum = muladd(t, t, ssum)
            end
            xnorm = scale * sqrt(ssum)
        end
    end
    return xnorm
end

# Apply H = I − τ·v·vᵀ (v[1]≡1, v[2:]=v[2:]) to C (size len×nc) from the LEFT:  C := H·C.
# Per column this is exactly a DOT then an AXPY against v, so when C's columns are contiguous we hand
# both to the tuned SIMD kernels instead of walking scalar. The scalar body below is kept verbatim as
# the fallback for non-strided C, non-BlasReal T (Dual/AD, req: the scalar path stays differentiable),
# and any element type `_dot_simd`/`_axpy_simd!` do not cover.
# WHY THIS MATTERS: `geqp3` applies one reflector per column across the whole trailing matrix, so this
# is its O(m·n²) inner loop — running it scalar is the routine's dominant cost, not its unblocked
# structure. Also on the hot path of gels, gebrd/unmbr (svd.jl) and hessenberg.
# Numerics: the dot is reassociated by the SIMD reduction, so results differ from the scalar order at
# the last ulp — same class of change as any blocked-vs-unblocked reformulation, and the QR/SVD tests
# check residuals, not bitwise equality.
@inline function _house_left!(C::AbstractMatrix{T}, v::AbstractVector{T}, τ::T) where {T <: Real}
    τ == zero(T) && return C
    len, nc = size(C)
    # `_dense1(v)`, not the inlined `v isa StridedVector && stride(v,1)==1` this used to spell: hessenberg.jl's
    # gehrd!/_orghr_into! now stage their reflector in an arena `PtrVector` (arena.jl), which is unit-stride
    # by construction but is NOT in the `StridedVector` union — so the raw predicate would have silently
    # dropped both to the generic scalar loop below. Same wire-the-fastest-path miss `_dense1` was added for
    # in ptrmat.jl; widening only, every operand that passed before still passes.
    if T <: BlasReal && len > 1 && _strided1(C) && _dense1(v)
        sz = sizeof(T)
        GC.@preserve C v begin
            pc = pointer(C); pv = pointer(v); ld = stride(C, 2)
            @inbounds for j in 1:nc
                cp = pc + (j - 1) * ld * sz
                c1 = unsafe_load(cp, 1)
                w = τ * (c1 + _dot_simd(len - 1, cp + sz, pv + sz, T))   # v[1] ≡ 1
                unsafe_store!(cp, c1 - w, 1)
                _axpy_simd!(len - 1, -w, pv + sz, cp + sz)
            end
        end
        return C
    elseif _pairT(T) && len > 1 && _strided1(C) && _dense1(v)
        # Dual pairs (ForwardDiff extension loaded): the SAME dot+axpy shape on the pair-tagged BLAS-1
        # kernels (docs/src/dual.md), which read the interleaved (value, partial) buffer directly. This
        # panel was the scalar 38-45 % of a blocked dual geqrf (dual_lp.md §7) and, at n ≤ 32 where the
        # whole QR is one unblocked panel, the reason dual geqrf sat at 0.8× LinearAlgebra's generic
        # qrfactUnblocked! (same algorithm, so a scalar tie was the best this loop could do). `_pairT` is a
        # compile-time `false` in the main env, so nothing here reaches a BlasReal instantiation.
        sz = sizeof(T); R = _pairvT(T)
        GC.@preserve C v begin
            pc = pointer(C); pv = pointer(v); ld = stride(C, 2)
            @inbounds for j in 1:nc
                cp = pc + (j - 1) * ld * sz
                c1 = unsafe_load(cp, 1)
                w = τ * (c1 + _mkpair(T, _dot_pair_simd(Val(:dual), len - 1, cp + sz, pv + sz, R, Val(false))...))
                unsafe_store!(cp, c1 - w, 1)
                wv, wp = _parts(w)
                _axpy_pair_simd!(Val(:dual), len - 1, -wv, -wp, pv + sz, cp + sz)
            end
        end
        return C
    end
    @inbounds for j in 1:nc
        w = C[1, j]
        for i in 2:len
            w = muladd(v[i], C[i, j], w)
        end
        w *= τ
        C[1, j] -= w
        for i in 2:len
            C[i, j] -= v[i] * w
        end
    end
    return C
end

# --- Stage 1: unblocked bidiagonalization (LAPACK dgebd2), m ≥ n → upper bidiagonal -------------
# Overwrites A: below-diag holds the left reflectors (Q), above-superdiag the right reflectors (Pᵀ).
# d[1:n] = diagonal, e[1:n-1] = superdiagonal of B. tauq/taup the reflector coefficients.
@gated function gebd2!(
        A::AbstractMatrix{Float64}, d::AbstractVector{Float64}, e::AbstractVector{Float64},
        tauq::AbstractVector{Float64}, taup::AbstractVector{Float64}
    )
    Base.require_one_based_indexing(A, d, e, tauq, taup)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebd2!, m, n)
    _gebrd_chklen(:gebd2!, n, d, e, tauq, taup)
    @inbounds for i in 1:n
        xq = view(A, i:m, i)                      # left reflector zeros A[i+1:m, i]
        β, τq = _larfg!(xq)
        d[i] = β; tauq[i] = τq
        if i < n
            _house_left!(view(A, i:m, (i + 1):n), xq, τq)   # xq[1] treated as 1
        end
        A[i, i] = β
        if i < n
            xp = view(A, i, (i + 1):n)                # right reflector zeros A[i, i+2:n]
            β2, τp = _larfg!(xp)
            e[i] = β2; taup[i] = τp
            if i < m
                _larf_right!(view(A, (i + 1):m, (i + 1):n), xp, τp)
            end
            A[i, i + 1] = β2
        else
            taup[i] = 0.0
        end
    end
    return A
end

# ── Complex bidiagonalization (LAPACK zgebd2): real d,e — τ complex, β real. Left applies conj(τq); the
# right reflector operates on the zlacgv-CONJUGATED row (the phase dance that keeps e real).
# ‖x[2:end]‖₂ for the complex `_larfg!`. As in the real method, a tail whose values are all zero
# returns `zero(R)` itself; entries that are zero in value are skipped in the scaled recompute, where
# `abs` of a complex zero has no derivative.
@inline function _larfg_xnorm(x::AbstractVector{T}) where {T <: Complex}
    R = real(T); n = length(x)
    n <= 1 && return zero(R)
    @inbounds begin
        ss = zero(R); for i in 2:n
            ss += abs2(x[i])
        end
        xnorm = sqrt(ss)
        # Scaled recompute when the naive Σ|xᵢ|² over/underflowed. The underflow case is real: when x is
        # NORMAL but its squares are DENORMAL (|x| ≲ √floatmin), ss < floatmin loses mantissa bits and the
        # reflector goes non-unitary — mirrors the real _larfg! guard (req#6-analogous). This method is shared
        # by the complex SVD path (zgebd2/zgesvd), so the fix reaches there too. Common path UNCHANGED.
        if !isfinite(xnorm) || ss < floatmin(R)
            scale = zero(R)
            for i in 2:n
                _valzero(x[i]) && continue
                scale = max(scale, abs(x[i]))
            end
            _valzero(scale) && return zero(R)
            ssum = zero(R)
            for i in 2:n
                _valzero(x[i]) && continue
                t = abs(x[i]) / scale; ssum = muladd(t, t, ssum)
            end
            xnorm = scale * sqrt(ssum)
        end
    end
    return xnorm
end
# The zero-valued tail follows the real method: the identity reflector only when the tail is exactly
# zero and α is exactly real, or when α is zero in value too.
@inline function _larfg!(x::AbstractVector{T}) where {T <: Complex}
    R = real(T)
    @inbounds begin
        α = x[1]; xnorm = _larfg_xnorm(x)
        # n==1 (empty tail) with imag(α)≠0 still needs the phase rotation (τ≠0, β real) — do NOT early-return
        # on n==1; only the genuinely-trivial α (xnorm=0 AND real α) is τ=0.
        if _valzero(xnorm)
            (_valzero(α) || (_exactzero(imag(α)) && _larfg_tail_exactzero(x))) && return real(α), zero(T)
        end
        β = -copysign(hypot(abs(α), xnorm), real(α))
        # zlarfg's rescale, as in the real `_larfg!`.
        knt = 0
        if abs(β) < _larfg_safmin(R)
            rs = inv(_larfg_safmin(R))
            while true
                knt += 1
                for i in 2:length(x)
                    x[i] *= rs
                end
                α *= rs; β *= rs
                (abs(β) < _larfg_safmin(R) && knt < 20) || break
            end
            xnorm = _larfg_xnorm(x); β = -copysign(hypot(abs(α), xnorm), real(α))
        end
        τ = T((β - real(α)) / β, -imag(α) / β)
        s = one(T) / (α - β)
        for i in 2:length(x)
            x[i] *= s
        end
        for _ in 1:knt
            β *= _larfg_safmin(R)
        end
    end
    return β, τ
end
@inline function _house_left!(C::AbstractMatrix{T}, v::AbstractVector{T}, τ::T) where {T <: Complex}
    iszero(τ) && return C
    len, nc = size(C)
    @inbounds for j in 1:nc
        w = C[1, j]; for i in 2:len
            w += conj(v[i]) * C[i, j]
        end
        w *= τ; C[1, j] -= w
        for i in 2:len
            C[i, j] -= v[i] * w
        end
    end
    return C
end
@gated function gebd2!(
        A::AbstractMatrix{T}, d::AbstractVector{R}, e::AbstractVector{R},
        tauq::AbstractVector{T}, taup::AbstractVector{T}
    ) where {T <: Complex, R <: Real}
    Base.require_one_based_indexing(A, d, e, tauq, taup)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebd2!, m, n)
    _gebrd_chklen(:gebd2!, n, d, e, tauq, taup)
    @inbounds for i in 1:n
        β, τq = _larfg!(view(A, i:m, i))
        _larfg_chk(:gebd2!, :column, i, τq, view(A, i:m, i))
        d[i] = β; tauq[i] = τq
        i < n && _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), conj(τq))
        A[i, i] = β
        if i < n
            xp = view(A, i, (i + 1):n)
            for j in eachindex(xp)
                xp[j] = conj(xp[j])
            end
            β2, τp = _larfg!(xp); e[i] = β2; taup[i] = τp
            _larfg_chk(:gebd2!, :row, i, τp, xp)
            i < m && _larf_right!(view(A, (i + 1):m, (i + 1):n), xp, τp)
            for j in eachindex(xp)
                xp[j] = conj(xp[j])
            end
            A[i, i + 1] = β2
        else
            taup[i] = zero(T)
        end
    end
    return A
end

# --- Stage 1b: BLOCKED bidiagonalization (LAPACK dlabrd panel + gemm trailing update), m ≥ n -----
# Reduce the first nb rows/cols of the (mm×nn) submatrix As to bidiagonal form, accumulating the
# matrices X (mm×nb) and Y (nn×nb) that drive the rank-2nb trailing update. Faithful dlabrd port;
# the matrix-vector ops are PureBLAS gemv!. d,e,tauq,taup,X,Y are local (1-based) to this block.
# Direct gemv kernel (skips the public kwarg wrapper's ~200 ns dispatch/char-parse — critical in _labrd's
# thousands of tiny gemv calls). y := α·op(A)·x + β·y with op = ('T' if tr) on A (m×n = size(Av)), unit inc.
@inline _lg!(yv, Av, xv, α::Float64, β::Float64, tr::Bool) =
    _gemv!(tr, false, size(Av, 1), size(Av, 2), α, Av, xv, 1, β, yv, 1)

# arow/tmp are caller-provided scratch (from the SVD workspace): arow ≥ nn (active reflector row), tmp ≥ nb.
function _labrd!(
        As::AbstractMatrix{Float64}, d, e, tauq, taup, X, Y, nb::Int,
        arow::AbstractVector{Float64}, tmp::AbstractVector{Float64}
    )
    mm, nn = size(As)
    @inbounds for i in 1:nb
        if i > 1
            for t in 1:(i - 1)
                tmp[t] = Y[i, t]
            end                       # Y[i,1:i-1] strided → contiguous
            _lg!(view(As, i:mm, i), view(As, i:mm, 1:(i - 1)), view(tmp, 1:(i - 1)), -1.0, 1.0, false)
            _lg!(view(As, i:mm, i), view(X, i:mm, 1:(i - 1)), view(As, 1:(i - 1), i), -1.0, 1.0, false)
        end
        β, τq = _larfg!(view(As, i:mm, i))
        d[i] = β; tauq[i] = τq; As[i, i] = 1.0
        if i < nn
            L = nn - i
            _lg!(view(Y, (i + 1):nn, i), view(As, i:mm, (i + 1):nn), view(As, i:mm, i), 1.0, 0.0, true)
            if i > 1
                _lg!(view(Y, 1:(i - 1), i), view(As, i:mm, 1:(i - 1)), view(As, i:mm, i), 1.0, 0.0, true)
                _lg!(view(Y, (i + 1):nn, i), view(Y, (i + 1):nn, 1:(i - 1)), view(Y, 1:(i - 1), i), -1.0, 1.0, false)
                _lg!(view(Y, 1:(i - 1), i), view(X, i:mm, 1:(i - 1)), view(As, i:mm, i), 1.0, 0.0, true)
                _lg!(view(Y, (i + 1):nn, i), view(As, 1:(i - 1), (i + 1):nn), view(Y, 1:(i - 1), i), -1.0, 1.0, true)
            end
            for r in (i + 1):nn
                Y[r, i] *= τq
            end
            # Update the active row A(i, i+1:nn) entirely in a contiguous buffer.
            for t in 1:L
                arow[t] = As[i, i + t]
            end
            for t in 1:i
                tmp[t] = As[i, t]
            end                        # As[i,1:i] strided → contiguous
            _lg!(view(arow, 1:L), view(Y, (i + 1):nn, 1:i), view(tmp, 1:i), -1.0, 1.0, false)
            if i > 1
                for t in 1:(i - 1)
                    tmp[t] = X[i, t]
                end                   # X[i,1:i-1] strided → contiguous
                _lg!(view(arow, 1:L), view(As, 1:(i - 1), (i + 1):nn), view(tmp, 1:(i - 1)), -1.0, 1.0, true)
            end
            β2, τp = _larfg!(view(arow, 1:L))
            e[i] = β2; taup[i] = τp; arow[1] = 1.0                       # arow now = the reflector v (v[1]=1)
            As[i, i + 1] = 1.0
            for t in 2:L
                As[i, i + t] = arow[t]
            end
            _lg!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, (i + 1):nn), view(arow, 1:L), 1.0, 0.0, false)
            _lg!(view(X, 1:i, i), view(Y, (i + 1):nn, 1:i), view(arow, 1:L), 1.0, 0.0, true)
            _lg!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, 1:i), view(X, 1:i, i), -1.0, 1.0, false)
            if i > 1
                _lg!(view(X, 1:(i - 1), i), view(As, 1:(i - 1), (i + 1):nn), view(arow, 1:L), 1.0, 0.0, false)
                _lg!(view(X, (i + 1):mm, i), view(X, (i + 1):mm, 1:(i - 1)), view(X, 1:(i - 1), i), -1.0, 1.0, false)
            end
            for r in (i + 1):mm
                X[r, i] *= τp
            end
        else
            taup[i] = 0.0
        end
    end
    return As
end

# Complex blocked panel (LAPACK zlabrd): faithful port of the real _labrd! with zlabrd's conjugation
# dance — d,e stay REAL; τ complex; left ops use vᴴ (gemv 'C' where the real path uses 'T'); the active
# row is reduced in the CONJUGATED domain (arow ≡ conj(row)), so the P reflector is built there and the
# essential v is stored back conjugated (matching zgebrd's 'N','C' trailing gemm). mode 0=N,1=T,2=C.
@inline _lgc!(yv, Av, xv, α::T, β::T, mode::Int) where {T <: Complex} =
    _gemv!(mode != 0, mode == 2, size(Av, 1), size(Av, 2), α, Av, xv, 1, β, yv, 1)
# Real operands: 'C' is 'T'.
@inline _lgc!(yv, Av, xv, α::T, β::T, mode::Int) where {T <: Real} =
    _gemv!(mode != 0, false, size(Av, 1), size(Av, 2), α, Av, xv, 1, β, yv, 1)

# Sequential reference (the fused `_labrd!` below falls back here for legacy nb-sized tmp, and it is
# the entrywise A/B oracle). Body is the faithful zlabrd port; only the name differs from the fused method.
function _labrd_seq!(
        As::AbstractMatrix{T}, d::AbstractVector{R}, e::AbstractVector{R}, tauq, taup, X, Y,
        nb::Int, arow::AbstractVector{T}, tmp::AbstractVector{T}
    ) where {T <: Complex, R <: Real}
    mm, nn = size(As)
    o = one(T); z = zero(T)
    @inbounds for i in 1:nb
        if i > 1
            for t in 1:(i - 1)
                tmp[t] = conj(Y[i, t])
            end                 # zlacgv Y(i,1:i-1)
            _lgc!(view(As, i:mm, i), view(As, i:mm, 1:(i - 1)), view(tmp, 1:(i - 1)), -o, o, 0)
            _lgc!(view(As, i:mm, i), view(X, i:mm, 1:(i - 1)), view(As, 1:(i - 1), i), -o, o, 0)
        end
        β, τq = _larfg!(view(As, i:mm, i))
        d[i] = β; tauq[i] = τq; As[i, i] = o
        if i < nn
            L = nn - i
            _lgc!(view(Y, (i + 1):nn, i), view(As, i:mm, (i + 1):nn), view(As, i:mm, i), o, z, 2)   # Aᴴ·v
            if i > 1
                _lgc!(view(Y, 1:(i - 1), i), view(As, i:mm, 1:(i - 1)), view(As, i:mm, i), o, z, 2)
                _lgc!(view(Y, (i + 1):nn, i), view(Y, (i + 1):nn, 1:(i - 1)), view(Y, 1:(i - 1), i), -o, o, 0)
                _lgc!(view(Y, 1:(i - 1), i), view(X, i:mm, 1:(i - 1)), view(As, i:mm, i), o, z, 2)
                _lgc!(view(Y, (i + 1):nn, i), view(As, 1:(i - 1), (i + 1):nn), view(Y, 1:(i - 1), i), -o, o, 2)
            end
            for r in (i + 1):nn
                Y[r, i] *= τq
            end
            # Update the active row in the CONJUGATED domain: arow ← conj(A(i,i+1:nn)).
            for t in 1:L
                arow[t] = conj(As[i, i + t])
            end
            for t in 1:i
                tmp[t] = conj(As[i, t])
            end                  # zlacgv A(i,1:i)
            _lgc!(view(arow, 1:L), view(Y, (i + 1):nn, 1:i), view(tmp, 1:i), -o, o, 0)
            if i > 1
                for t in 1:(i - 1)
                    tmp[t] = conj(X[i, t])
                end             # zlacgv X(i,1:i-1)
                _lgc!(view(arow, 1:L), view(As, 1:(i - 1), (i + 1):nn), view(tmp, 1:(i - 1)), -o, o, 2)
            end
            β2, τp = _larfg!(view(arow, 1:L))
            e[i] = β2; taup[i] = τp; arow[1] = o                        # arow = conj-domain reflector v (v[1]=1)
            As[i, i + 1] = o
            for t in 2:L
                As[i, i + t] = conj(arow[t])
            end               # store the un-conjugated essential v
            _lgc!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, (i + 1):nn), view(arow, 1:L), o, z, 0)
            _lgc!(view(X, 1:i, i), view(Y, (i + 1):nn, 1:i), view(arow, 1:L), o, z, 2)
            _lgc!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, 1:i), view(X, 1:i, i), -o, o, 0)
            if i > 1
                _lgc!(view(X, 1:(i - 1), i), view(As, 1:(i - 1), (i + 1):nn), view(arow, 1:L), o, z, 0)
                _lgc!(view(X, (i + 1):mm, i), view(X, (i + 1):mm, 1:(i - 1)), view(X, 1:(i - 1), i), -o, o, 0)
            end
            for r in (i + 1):mm
                X[r, i] *= τp
            end
        else
            taup[i] = z
        end
    end
    return As
end

# Fused complex zlabrd panel (BLAS-2.5 / Howell-2008): ONE group-blocked sweep of the trailing block per
# column replaces the reference's TWO streams (Y-pass `_labrd_seq!` ref-311 gemv-'C' + X-pass ref-341
# gemv-'N'), halving big-pass DRAM traffic where the trailing block exceeds the LLC (~1.18× the panel,
# ~1.15–1.2× gebrd at large n; the compute-bound conj-dot pass caps it below 2×). Fusion is legal because
# per trailing column c, the final τq-scaled Y[c,i] — and hence the UNSCALED reflector entry â_j — is
# computable on the spot (its correction ingredients w1/w2/τq are pre-sweep constants); the Householder
# scaling is DEFERRED to an epilogue: `_larfg!(arow)` as-is (inherits phase/underflow bit-identically), then
# X_big = s·x̂ + (1−s·â₁)·col₁ with s=1/(α−β). A scale-guard recomputes X via the ref gemv for extreme-
# magnitude columns (unscaled col·â ~‖A‖² can denormal/overflow). All ≤nb-wide skinny corrections verbatim.
# EXACT signature of `_labrd_seq!` (gebrd! calls it unchanged; needs a 4·nb `tmp` else falls back).
# Group width `nc_g` is req#8 D-tier derived (slab L2-residency). Type-generic (heavy ops via `_lgc!`).
function _labrd!(
        As::AbstractMatrix{T}, d::AbstractVector{R}, e::AbstractVector{R}, tauq, taup, X, Y,
        nb::Int, arow::AbstractVector{T}, tmp::AbstractVector{T}
    ) where {T <: Complex, R <: Real}
    length(tmp) >= 4 * nb || return _labrd_seq!(As, d, e, tauq, taup, X, Y, nb, arow, tmp)
    return _labrd_fused!(As, d, e, tauq, taup, X, Y, nb, arow, tmp)
end

# The fused panel itself, for real and complex `T` alike: on a real `T` every `conj` is the identity
# and gemv-'C' is gemv-'T'. `tmp` must hold 4·nb elements.
function _labrd_fused!(
        As::AbstractMatrix{T}, d::AbstractVector{R}, e::AbstractVector{R}, tauq, taup, X, Y,
        nb::Int, arow::AbstractVector{T}, tmp::AbstractVector{T}
    ) where {T <: Number, R <: Real}
    mm, nn = size(As)
    o = one(T); z = zero(T); Rt = real(T)
    # tmp carve — four disjoint nb-slots held simultaneously per column (the ref serializes w1/w2 through
    # Y[1:i-1,i]): tmpc=conj(As[i,1:i]) [ref 325–327], w1=As[i:mm,1:i-1]ᴴ·v [ref 313], w2=X[i:mm,1:i-1]ᴴ·v
    # [ref 315], xr=conj(X[i,1:i-1]) [ref 330–332].
    w1o = nb; w2o = 2 * nb; xro = 3 * nb
    @inbounds for i in 1:nb
        if i > 1                                                                   # q-reflector [ref 300–308]
            for t in 1:(i - 1)
                tmp[t] = conj(Y[i, t])
            end
            _lgc!(view(As, i:mm, i), view(As, i:mm, 1:(i - 1)), view(tmp, 1:(i - 1)), -o, o, 0)
            _lgc!(view(As, i:mm, i), view(X, i:mm, 1:(i - 1)), view(As, 1:(i - 1), i), -o, o, 0)
        end
        β, τq = _larfg!(view(As, i:mm, i))
        d[i] = β; tauq[i] = τq; As[i, i] = o
        if i < nn
            L = nn - i
            if i > 1                                                               # per-i skinny vectors
                _lgc!(view(tmp, (w1o + 1):(w1o + i - 1)), view(As, i:mm, 1:(i - 1)), view(As, i:mm, i), o, z, 2)  # w1 [ref 313]
                _lgc!(view(tmp, (w2o + 1):(w2o + i - 1)), view(X, i:mm, 1:(i - 1)), view(As, i:mm, i), o, z, 2)   # w2 [ref 315]
                for t in 1:(i - 1)
                    Y[t, i] = tmp[w2o + t]                                          # ref's final Y[1:i-1,i] state
                end
                for t in 1:(i - 1)
                    tmp[xro + t] = conj(X[i, t])                                    # xr [ref 330–332]
                end
            end
            for t in 1:i
                tmp[t] = conj(As[i, t])                                             # tmpc [ref 325–327]; tmp[i]=1 exactly
            end
            for r in (i + 1):mm
                X[r, i] = z                                                         # zero x̂ (accumulator)
            end
            # nc_g — req#8 D-tier: the slab the dot pass (1) streamed must stay L2-resident when accumulate
            # pass (3) re-reads it (slab ≤ ½·L2; other half = x̂ col + v + Y rows + tmp). Grouping also
            # amortizes the x̂ RMW over nc_g columns (the ungrouped v1 form throttled DRAM to ~17 GB/s).
            mmi = mm - i
            nc_g = max(1, (_L2_BYTES ÷ 2) ÷ (max(mmi, 1) * sizeof(T)))
            jg = 1
            while jg <= L
                ncg = min(nc_g, L - jg + 1)
                cg = (i + jg):(i + jg + ncg - 1)
                _lgc!(view(Y, cg, i), view(As, i:mm, cg), view(As, i:mm, i), o, z, 2)   # (1) batched gemv-'C' dot [ref 311]
                for j in jg:(jg + ncg - 1)                                          # (2) per-column skinny algebra
                    c = i + j
                    hy = z; ha = z; sY = z; sA = z
                    for t in 1:(i - 1)
                        act = conj(As[t, c])
                        hy += act * tmp[w2o + t]                                    # [ref 316]
                        ha += act * tmp[xro + t]                                    # [ref 333]
                    end
                    for t in 1:(i - 1)
                        yct = Y[c, t]
                        sY += yct * tmp[w1o + t]                                    # [ref 314]
                        sA += yct * tmp[t]                                          # [ref 328]
                    end
                    yci = τq * (Y[c, i] - sY - hy)                                  # [ref 311..320]; τq BEFORE arow use
                    Y[c, i] = yci
                    arow[j] = conj(As[i, c]) - sA - yci - ha                        # raw â_j [ref 322–333]
                end
                _lgc!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, cg), view(arow, jg:(jg + ncg - 1)), o, o, 0)  # (3) batched gemv-'N' accumulate [ref 341, unscaled]
                jg += ncg
            end
            # epilogue: deferred Householder + x̂→X recovery + verbatim skinny X fixes
            β2, τp = _larfg!(view(arow, 1:L))                                       # [ref 335]; inherits phase/underflow
            e[i] = β2; taup[i] = τp
            α_raw = arow[1]
            arow[1] = o                                                            # [ref 336]
            As[i, i + 1] = o                                                       # [ref 337]
            for t in 2:L
                As[i, i + t] = conj(arow[t])                                       # un-conjugated essential v [ref 338–340]
            end
            if iszero(τp)
                for r in (i + 1):mm
                    X[r, i] = z
                end
            else
                # Scale guard, in the precision of T (d and e may be wider than real(T)). x̂ is a sum of
                # products of two entries of A, so it can overflow, or fall among the subnormals, where A
                # itself does not; and 1/(α−β) overflows when the row norm |β2| is below safmin.
                xm = zero(Rt)
                for r in (i + 1):mm
                    xm = max(xm, abs(real(X[r, i])), abs(imag(X[r, i])))
                end
                lo = _larfg_safmin(Rt)
                if abs(β2) > lo && lo < xm < floatmax(Rt) * eps(Rt)                  # false for a NaN xm
                    s = o / (α_raw - β2); k1 = o - s * α_raw                        # X_big = s·x̂ + (1−s·â₁)·col₁
                    for r in (i + 1):mm
                        X[r, i] = s * X[r, i] + k1 * As[r, i + 1]
                    end
                elseif mm > i                                                      # extreme scale: exact ref recompute
                    _lgc!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, (i + 1):nn), view(arow, 1:L), o, z, 0)
                end
                _lgc!(view(X, 1:i, i), view(Y, (i + 1):nn, 1:i), view(arow, 1:L), o, z, 2)          # [ref 342]
                _lgc!(view(X, (i + 1):mm, i), view(As, (i + 1):mm, 1:i), view(X, 1:i, i), -o, o, 0) # [ref 343]
                if i > 1
                    _lgc!(view(X, 1:(i - 1), i), view(As, 1:(i - 1), (i + 1):nn), view(arow, 1:L), o, z, 0)        # [ref 345]
                    _lgc!(view(X, (i + 1):mm, i), view(X, (i + 1):mm, 1:(i - 1)), view(X, 1:(i - 1), i), -o, o, 0) # [ref 346]
                end
                for r in (i + 1):mm
                    X[r, i] *= τp                                                   # [ref 348–350]
                end
            end
        else
            taup[i] = z
        end
    end
    return As
end


# --- Stage 1c: one-sweep unblocked bidiagonalization, m ≥ n ----------------------------------------
# Same factorization and storage as `gebd2!` (LAPACK reflectors, real d and e, zgebd2's conjugated row
# for complex T), with the trailing block read and written ONCE per column instead of four times.
# Step i leaves its two-sided update pending: with v the column reflector, u the row reflector (held
# in the conjugated domain, as zgebd2 builds it), y[j] = conj(τq)·(vᴴ·a_j) and z = τp·(D − v·y)·u,
# the trailing block is owed D ← D − v·y − z·uᴴ. Step i+1 applies that to each column as it visits
# it, and in the same visit takes the column's product with the new column reflector (which gives the
# new y[j] and the new row entry) and adds the column times that row entry to an accumulator x̂.
# The row reflector is generated afterwards, so x̂ holds D·(unnormalized row); with s = 1/(α − β) the
# product with the normalized u is s·x̂ + (1 − s·α)·D[:, 1].
#
# x̂ sums products of two entries of A, so it can overflow or fall among the subnormals where A does
# not; `1/(α − β)` overflows when the row norm is below safmin. In either case D·u is recomputed from
# the normalized u.
#
# y, u hold at least n elements and z, xh at least m; all four are scratch.
function _gebd2_fused!(
        A::AbstractMatrix{T}, d::AbstractVector, e::AbstractVector, tauq::AbstractVector,
        taup::AbstractVector, y::AbstractVector{T}, u::AbstractVector{T}, z::AbstractVector{T},
        xh::AbstractVector{T}
    ) where {T <: Number}
    Base.require_one_based_indexing(A, d, e, tauq, taup, y, u, z, xh)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebrd!, m, n)
    (length(y) >= n && length(u) >= n && length(z) >= m && length(xh) >= m) || _throw_brd_ws(m, n, 2)
    Rt = real(T); o = one(T)
    pend = false
    @inbounds for i in 1:n
        if pend
            yi = y[i]; ui = conj(u[i])
            @simd ivdep for r in i:m
                A[r, i] -= A[r, i - 1] * yi + z[r] * ui
            end
        end
        β, τq = _larfg!(view(A, i:m, i))
        _larfg_chk(:gebrd!, :column, i, τq, view(A, i:m, i))
        d[i] = β; tauq[i] = τq
        if i < n
            τc = conj(τq)
            for r in (i + 1):m
                xh[r] = zero(T)
            end
            for j in (i + 1):n
                w = zero(T)
                if pend
                    yj = y[j]; uj = conj(u[j])
                    a1 = A[i, j] - (A[i, i - 1] * yj + z[i] * uj)
                    @simd ivdep for r in (i + 1):m
                        a = A[r, j] - (A[r, i - 1] * yj + z[r] * uj)
                        A[r, j] = a
                        w += conj(A[r, i]) * a
                    end
                else
                    a1 = A[i, j]
                    @simd for r in (i + 1):m
                        w += conj(A[r, i]) * A[r, j]
                    end
                end
                w = τc * (a1 + w)
                y[j] = w
                xp = conj(a1 - w)                      # row i after the column reflector, conjugated
                u[j] = xp
                @simd ivdep for r in (i + 1):m
                    xh[r] += A[r, j] * xp
                end
            end
            xpv = view(u, (i + 1):n)
            β2, τp = _larfg!(xpv)
            _larfg_chk(:gebrd!, :row, i, τp, xpv)
            e[i] = β2; taup[i] = τp
            α = u[i + 1]; u[i + 1] = o
            for j in (i + 2):n
                A[i, j] = conj(u[j])
            end
            if iszero(τp)
                for r in (i + 1):m
                    z[r] = zero(T)
                end
            else
                yu = zero(T)
                for j in (i + 1):n
                    yu += y[j] * u[j]
                end
                xm = zero(Rt)
                for r in (i + 1):m
                    xm = max(xm, abs(real(xh[r])), abs(imag(xh[r])))
                end
                lo = _larfg_safmin(Rt)
                s = o; k1 = zero(T)
                if abs(β2) > lo && lo < xm < floatmax(Rt) * eps(Rt)      # false for a NaN xm
                    s = o / (α - β2); k1 = o - s * α
                else
                    for r in (i + 1):m
                        xh[r] = A[r, i + 1]
                    end
                    for j in (i + 2):n
                        uj = u[j]
                        for r in (i + 1):m
                            xh[r] += A[r, j] * uj
                        end
                    end
                end
                @simd ivdep for r in (i + 1):m
                    z[r] = τp * (s * xh[r] + k1 * A[r, i + 1] - A[r, i] * yu)
                end
            end
            A[i, i + 1] = β2
            pend = true
        else
            taup[i] = zero(T)
        end
        A[i, i] = β
    end
    return A
end

# Which reduction runs on an mm×nn block: the one-sweep unblocked form while the block stays in L1, the
# blocked panels beyond. The unblocked form writes the block once per column; the blocked form only reads
# it per column and writes it once per panel, which pays as soon as those writes leave L1. The bound is
# twice L1, the remaining block averaging a third of the first one, and at most 128 KiB, where the two
# forms tie on a machine with a 128 KiB L1. The complex form needs at least four numbers per vector: with
# one per vector it is slower at every size. `PUREBLAS_FORCE_brd_unb` sets the bound in bytes (0 turns the
# unblocked form off).
# PDM: Derived — L1 residency of the block over the whole reduction; `_L1_BYTES` is detected.
@inline _brd_unb_bytes() = (f = _FKR_brd_unb[]; f >= 0 ? f : min(2 * _L1_BYTES, 1 << 17))   # req8-ok: tie measured on a 128 KiB L1
@inline _brd_fused(::Type{T}) where {T} = !iszero(_brd_unb_bytes()) && (T <: Real || _vwidth(real(T)) >= 8)   # req8-ok: 4 complex per vector
@inline _brd_unb(mm::Int, nn::Int, ::Type{T}) where {T} = _brd_fused(T) && mm * nn * sizeof(T) <= _brd_unb_bytes()
# Bidiagonalization panel width.
#
# `_BRD_NB_MAX` is the smallest column count the workspace growers give the panel buffers (`gebrd_X`,
# `gebrd_Y`, `labrd_tmp`). They size for `_brd_cap() = max(_BRD_NB_MAX, _brd_nb())`, so the default
# width always fits, pinned or forced. `gebrd!` checks the buffers against the width it is asked to
# run and throws when they are too small. Code outside this file does not widen the workspace
# itself; it calls `_svd_grow_bidiag!` or `_svd_grow!`.
const _BRD_NB_MAX = max(16, 2 * _vwidth(Float64))
const _BRD_NB_CANDS = Tuple(
    sort!(
        collect(
            unique(
                clamp.((_vwidth(Float64) ÷ 2, _vwidth(Float64), 2 * _vwidth(Float64), _BRD_NB_MAX), 2, _BRD_NB_MAX)
            )
        )
    )
)::Tuple{Vararg{Int}}
# The width in use: the `brd_nb` preference when set, else the `_FKR_brd_nb` force hook when it is
# non-negative, else the literal `_BRD_NB`. Nothing is measured at run time.
# PDM: Literal — machine-invariant 8. | tune: no
const _BRD_NB_PREF = @load_preference("brd_nb", nothing)
@static if isnothing(_BRD_NB_PREF)
    @inline _brd_nb() = (f = _FKR_brd_nb[]; f >= 0 ? f : _BRD_NB)
else
    @inline _brd_nb() = _BRD_NB_PREF::Int
end
# Panel-buffer column count the growers allocate: every width `_brd_nb()` can return fits.
@inline _brd_cap() = max(_BRD_NB_MAX, _brd_nb())
# Bidiagonalisation panel width. PDM EXEMPT (machine-invariant) — deliberately NOT an `_at_*` function:
# a function of a hardware descriptor that ignores its argument would be a fake formula. Same
# classification as `_BT_NB` below.
#
# THE EVIDENCE IS THAT IT DOES NOT MOVE. Gate-measured 2026-08-20 by forcing the alternative through
# bench/plots.jl on an AVX2 part (4 lanes) and two AVX-512 parts (8 lanes): 8 wins on all three —
#   AVX-512 (a)  4 -> gesvd 0.988 FAIL  |  8 -> 1.058 PASS   (+7.1%)
#   AVX-512 (b)  4 -> gesvd 1.053 PASS  |  8 -> 1.101 PASS   (+4.6%)
#   AVX2         8 already best
# A value that is unchanged across two ISAs and three microarchitectures is not cache- or width-derived;
# it is structural to the gebrd panel. A formula over the lane count gives 4 on the AVX-512 parts and
# is 5-7% slower there.
#
# CAVEAT that outranks the fit: the optimum depends on how fast the panel's gemv runs relative to the
# trailing gemm, so it tracks CODEGEN, not hardware. Re-A/B with PUREBLAS_FORCE_brd_nb after any change
# to the gebrd panel path.
# PDM: Literal — machine-INVARIANT 8 on three boxes and two ISAs.
const _BRD_NB = 8   # req8-ok: machine-invariant, gate-measured on all three boxes (table above)

# Back-transform (compact-WY dlarfb) block. A register-invariant literal, NOT a fake formula: 32 is the
# register-invariant compact-WY panel cap — the SAME value `_qr_nb` caps at (its comment: cap 32,
# "µarch-invariant: floor·(_NVREG÷8) = 32 both ISAs"). The panel is deep enough to amortize the rank-nb
# trailing gemm while the T-factor (nb²) stays L1-resident; that balance is 32 on AVX2 (16 regs) and AVX-512
# (32) alike — deriving off _NVREG would evaluate to 32 on every real machine, so a formula adds nothing
# (cf. `_TR_TB`). Bigger than the bidiag panel `_BRD_NB` (nb=16 here regressed large-n vectors). Pinned
# (P-tier) for calibration/override; fleet-confirm the invariance if a very-wide-register box ever appears.
# PDM: Literal — back-transform block, measured invariant; confirm on a very-wide-register box before deriving. | tune: candidate
const _BT_NB = @load_preference("bt_nb", 32)::Int
@inline _fh_bt_nb() = (f = _FKR_bt_nb[]; f >= 0 ? f : _BT_NB)
# Which bidiagonal solver computes the singular VECTORS: `bdsqr!` only for the trivial bidiagonal
# with no off-diagonal (n ≤ 1, where it runs no QR sweep), divide-and-conquer (`bdsdc!`) for every
# n ≥ 2. Both solvers handle clustered, graded and rank-deficient bidiagonals (`bdsqr!` is the
# reference dbdsqr iteration). A size crossover between them is a speed question that has not been
# measured with this `bdsqr!`; bench/gesvd_cross.jl is the harness for it.
@inline _svd_vectors_by_qr(n::Int) = n <= 1

# ── SVD scratch: one owned workspace per element type (mirrors L3Workspace/workspace.jl) ────────────
# Every internal SVD buffer — bidiag arrays, gebrd/labrd panels, bidiagonal singular-vector blocks, the
# bdsdc D&C staging, the two back-transform accumulators (padded), the compact-WY T/G/W/Y blocks, and the
# m<n transpose staging — lives here as a concrete field, grown on demand and reused across calls. So a
# warm `gesvd!` into caller-provided U/S/Vt allocates NOTHING. There is one owner per element type with
# a native kernel (Float64, ComplexF64, ComplexF32), each a module-level const selected by `_svdws(T)`
# at compile time: no IdDict fallback, and unconditionally trim-safe. The complex drivers take their
# vector staging from the arena and use only the panel fields here.
#
# THREADING: the owners are `Base.OncePerTask`, and must be: `gesvd!` holds this workspace across
# `gemm!` calls that thread, and the driver's join yields, after which the task usually resumes on a
# DIFFERENT thread (measured 78% of yields). A per-THREAD owner there hands the same buffer to two
# live tasks. Cost is ~13 ns per lookup, which is nothing against an O(n³) factorization.
mutable struct SVDWorkspace{T}
    d::Vector{T}; e::Vector{T}; tauq::Vector{T}; taup::Vector{T}   # bidiagonal + reflector scalars
    gebrd_X::Matrix{T}; gebrd_Y::Matrix{T}                         # dlabrd panels
    labrd_arow::Vector{T}; labrd_tmp::Vector{T}                    # dlabrd contiguous row/col temps
    Lvec::Matrix{T}; Rvec::Matrix{T}                               # B's left/right singular vectors (N×N)
    dc_diag::Vector{T}; dc_subdiag::Vector{T}                      # bdsdc: working copies of d and e
    dc_z::Vector{T}; dc_dsig::Vector{T}; dc_zw::Vector{T}          # bdsdc merge: z, secular poles, saved z
    dc_U2::Matrix{T}; dc_V2::Matrix{T}; dc_Q::Matrix{T}            # bdsdc merge: grouped vectors (N×N), secular vectors
    dc_idxq::Vector{Int}; dc_idxp::Vector{Int}; dc_idxc::Vector{Int}   # bdsdc merge: orderings
    dc_coltyp::Vector{Int}; dc_col::Vector{Int}                    # bdsdc merge: column type and source column
    UApad::Matrix{T}; VQ::Matrix{T}                                # U back-transform: padded accumulator + Q reflectors
    Vpad::Matrix{T}; VP::Matrix{T}                                 # V back-transform: padded accumulator + P reflectors
    bt_T::Matrix{T}; bt_G::Matrix{T}; bt_W::Matrix{T}; bt_Yb::Matrix{T}   # compact-WY back-transform blocks
    trbuf::Matrix{T}; Usc::Matrix{T}; Vtsc::Matrix{T}             # m<n transpose staging (Aᵀ, Ū, V̄ᵀ)
    cabi_U::Matrix{T}; cabi_Vt::Matrix{T}                         # C-ABI dgesvd scratch for jobu/jobvt ∈ {'N','O'}
    dqds_Z::Vector{Float64}; dqds_st::_DqdsState                  # dqds (dlasq) values path: 4n qd-array + state
end
function SVDWorkspace{T}() where {T}
    ev() = T[]; em() = Matrix{T}(undef, 0, 0); iv() = Int[]
    return SVDWorkspace{T}(
        ev(), ev(), ev(), ev(), em(), em(), ev(), ev(), em(), em(),
        ev(), ev(), ev(), ev(), ev(), em(), em(), em(), iv(), iv(), iv(), iv(), iv(),
        em(), em(), em(), em(), em(), em(), em(), em(), em(), em(), em(), em(), em(),
        Float64[], _DqdsState()
    )
end

# One workspace per thread (written during the call) — see `_l3ws`.
const _SVDWS = Base.OncePerTask{SVDWorkspace{Float64}}(SVDWorkspace{Float64})
@inline _svdws() = _opt(_SVDWS)
# Type-keyed form of the owner, so generic code can write `_svdws(T)` for real AND complex alike
# (GKH ownership: resolved at compile time per type, never a runtime lookup).
@inline _svdws(::Type{Float64}) = _opt(_SVDWS)
# Complex SVD: a separate owned workspace per complex type. The blocked-bidiag panels (gebrd_X/Y,
# labrd_arow/tmp), the compact-WY blocks (bt_T/G/W) and the C-ABI scratch are grown and used here; the
# other vector buffers stay empty. d,e are real and are borrowed from the arena by the drivers.
const _SVDWS_C = Base.OncePerTask{SVDWorkspace{ComplexF64}}(SVDWorkspace{ComplexF64})
const _SVDWS_C32 = Base.OncePerTask{SVDWorkspace{ComplexF32}}(SVDWorkspace{ComplexF32})
@inline _svdws(::Type{ComplexF64}) = _opt(_SVDWS_C)
@inline _svdws(::Type{ComplexF32}) = _opt(_SVDWS_C32)

# Grow only the blocked-bidiag panels and the dqds array (vector buffers untouched). `nb` is a panel
# width the caller will run beyond the default.
@noinline function _svd_grow_bidiag!(ws::SVDWorkspace{T}, M::Int, N::Int, nb::Int = 0) where {T}
    nbb = max(_brd_cap(), nb)        # every width `_brd_nb()` returns fits, and so does the one asked for
    ws.gebrd_X = _gm(ws.gebrd_X, M, nbb); ws.gebrd_Y = _gm(ws.gebrd_Y, N, nbb)
    ws.labrd_arow = _gv(ws.labrd_arow, max(N, 1)); ws.labrd_tmp = _gv(ws.labrd_tmp, max(N, 4 * nbb))  # 4·nb: fused _labrd!
    ws.dqds_Z = _gv(ws.dqds_Z, 4 * N + 4)
    return ws
end

# Grow-only in BOTH dimensions: a buffer too small in one keeps its extent in the other, so calls that
# alternate between shapes stop reallocating once the largest row and column counts have been seen.
@noinline _gm(b::Matrix{T}, r::Int, c::Int) where {T} =
    (size(b, 1) < r || size(b, 2) < c) ? Matrix{T}(undef, max(r, size(b, 1)), max(c, size(b, 2))) : b
@noinline _gv(b::Vector{T}, n::Int) where {T} = length(b) < n ? Vector{T}(undef, n) : b

# Grow ONLY the divide-and-conquer scratch `bdsdc!` uses (`_svd_grow!` also grows it, but it
# sizes the whole m≥n vector path — far more than the bidiagonal-SVD entry needs on its own).
@noinline function _svd_grow_dc!(ws::SVDWorkspace{T}, N::Int) where {T}
    ws.dc_diag = _gv(ws.dc_diag, N); ws.dc_subdiag = _gv(ws.dc_subdiag, N)
    ws.dc_z = _gv(ws.dc_z, N + 1); ws.dc_dsig = _gv(ws.dc_dsig, N); ws.dc_zw = _gv(ws.dc_zw, N)
    ws.dc_U2 = _gm(ws.dc_U2, N, N); ws.dc_V2 = _gm(ws.dc_V2, N, N); ws.dc_Q = _gm(ws.dc_Q, N, N)
    ws.dc_idxq = _gv(ws.dc_idxq, N); ws.dc_idxp = _gv(ws.dc_idxp, N); ws.dc_idxc = _gv(ws.dc_idxc, N)
    ws.dc_coltyp = _gv(ws.dc_coltyp, N); ws.dc_col = _gv(ws.dc_col, N)
    return ws
end

# Grow every m≥n-path buffer to fit a reduced M×N problem forming `nu` U-columns. Buffers are pure scratch
# (fully re-initialized per call), so growth just reallocates when too small — nothing to preserve.
@noinline function _svd_grow!(ws::SVDWorkspace{T}, M::Int, N::Int, nu::Int) where {T}
    nbb = _brd_cap(); nbt = _fh_bt_nb()    # panel-buffer bound, not the chosen width (see _BRD_NB_MAX)
    ldu = M % 256 == 0 ? M + 8 : M
    ldv = N % 256 == 0 ? N + 8 : N
    ws.d = _gv(ws.d, N); ws.e = _gv(ws.e, max(N, 1)); ws.tauq = _gv(ws.tauq, N); ws.taup = _gv(ws.taup, N)
    ws.gebrd_X = _gm(ws.gebrd_X, M, nbb); ws.gebrd_Y = _gm(ws.gebrd_Y, N, nbb)
    ws.labrd_arow = _gv(ws.labrd_arow, N); ws.labrd_tmp = _gv(ws.labrd_tmp, max(N, 4 * nbb))  # 4·nb: fused complex _labrd!
    ws.Lvec = _gm(ws.Lvec, N, N); ws.Rvec = _gm(ws.Rvec, N, N)
    _svd_grow_dc!(ws, N)
    ws.UApad = _gm(ws.UApad, ldu, nu); ws.VQ = _gm(ws.VQ, M, N)
    ws.Vpad = _gm(ws.Vpad, ldv, N); ws.VP = _gm(ws.VP, N, max(N - 1, 1))
    ws.bt_T = _gm(ws.bt_T, nbt, nbt); ws.bt_G = _gm(ws.bt_G, nbt, nbt)
    ws.bt_W = _gm(ws.bt_W, nbt, nu); ws.bt_Yb = _gm(ws.bt_Yb, nbt, nu)
    ws.dqds_Z = _gv(ws.dqds_Z, 4 * N + 4)
    return ws
end


# Workspace-free arity — THE contracted entry point. The 6-arg forms below take a `SVDWorkspace`
# positionally, which is a PureBLAS-internal scratch type: contracting that arity would pin the backend
# interface to this implementation's scratch rather than to a swappable surface. This arity fetches the
# GKH-owned workspace for `T` instead, so the public signature is (A, d, e, tauq, taup) — exactly what
# the C-ABI shim already does inline at cabi_lapack2.jl. Still 0-alloc: the owner is a compile-time const
# and `_svd_grow_bidiag!` only reallocates when a buffer is too small for this shape.
@gated function gebrd!(
        A::AbstractMatrix{T}, d::AbstractVector, e::AbstractVector,
        tauq::AbstractVector, taup::AbstractVector; nb::Int = _brd_nb()
    ) where {T <: Number}
    Base.require_one_based_indexing(A, d, e, tauq, taup)
    m, n = size(A)
    _has_brd_kernel(T) || return _gebrd_generic!(A, d, e, tauq, taup)
    ws = _svdws(T)
    _svd_grow_bidiag!(ws, m, n, min(nb, n))
    return gebrd!(A, d, e, tauq, taup, ws; nb = nb)
end

# Element types with a blocked `gebrd!` kernel on an owned `SVDWorkspace`. Every other real element type
# (Float32, dual numbers) takes the unblocked reduction, which needs no workspace.
_has_brd_kernel(::Type) = false
_has_brd_kernel(::Type{<:Union{Float64, ComplexF64, ComplexF32}}) = true
function _gebrd_generic!(A::AbstractMatrix, d, e, tauq, taup)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebrd!, m, n)
    _gebrd_chklen(:gebrd!, n, d, e, tauq, taup)
    _gebrd_unblocked!(A, d, e, tauq, taup)
    n > 0 && (taup[n] = zero(eltype(taup)))            # no right reflector in the last row
    # The bidiagonal goes back into A, as `gebd2!` leaves it.
    for i in 1:n
        A[i, i] = d[i]
        i < n && (A[i, i + 1] = e[i])
    end
    return A
end

# Argument checks shared by `gebd2!` and `gebrd!`, made once before the first write. The reduction
# writes d[1:n], e[1:n-1], tauq[1:n] and taup[1:n].
@noinline _throw_brd_len(op::Symbol, name::Symbol, need::Int, got::Int) =
    throw(DimensionMismatch(lazy"$op: $name must have length at least $need, got $got"))
@inline function _gebrd_chklen(op::Symbol, n::Int, d, e, tauq, taup)
    length(d) >= n || _throw_brd_len(op, :d, n, length(d))
    length(e) >= n - 1 || _throw_brd_len(op, :e, n - 1, length(e))
    length(tauq) >= n || _throw_brd_len(op, :tauq, n, length(tauq))
    length(taup) >= n || _throw_brd_len(op, :taup, n, length(taup))
    return nothing
end
# The blocked driver indexes the panel buffers without bounds checks, so their capacity for this
# shape and width is verified here.
@noinline _throw_brd_ws(m::Int, n::Int, nb::Int) = throw(
    ArgumentError(lazy"gebrd!: the workspace panels do not hold a $m×$n reduction at nb = $nb; grow them with _svd_grow_bidiag!")
)
@inline function _gebrd_chkws(ws::SVDWorkspace, m::Int, n::Int, nb::Int)
    (
        size(ws.gebrd_X, 1) >= m && size(ws.gebrd_X, 2) >= nb && size(ws.gebrd_Y, 1) >= n &&
            size(ws.gebrd_Y, 2) >= nb && length(ws.labrd_arow) >= n && length(ws.labrd_tmp) >= 4 * nb
    ) || _throw_brd_ws(m, n, nb)
    return nothing
end

# ── power-of-two `lda` aliasing in the bidiagonalization ────────────────────────────────────────────
# `_labrd!`'s panel walks COLUMNS of A (the reflector, and the gemv operands `As[i:m, j]`) once per
# column of the panel, and the two trailing `gemm!`s read A directly. At an `lda` that is a multiple of
# the L1 quarter-way stride those column walks collapse onto a few cache sets, exactly as they do in
# `gehrd` (`_gehrd_needs_pad`, hessenberg.jl) and `potrf`. Same predicate, same remedy.
#
# MEASURED (bench/probes/gebrd_po2_pad.jl, GF/s of (8/3)n³): PB holds 17.6-18.0 GF at
# every non-po2 n from 832 to 1152 and drops to 14.65 @1024, 13.47 @1536, 10.06 @2048. Padding the
# CALLER'S A recovers +12.4% / +4.3% / +19.2%; padding the `gebrd_X`/`gebrd_Y` workspace instead is a
# null (−1.5% / −0.1% / +10.1%) and "both" is indistinguishable from "A padded". So it is A's stride,
# and only A's — do not re-chase the X/Y buffers.
#
# The two m×n copies are nothing against the O(m·n²) reduction, and the predicate over-fires on a
# couple of harmless sizes (896 and 1152 both satisfy it and show no loss); that is the right trade
# here, and it is the same over-firing `_gehrd_needs_pad` accepts.
@inline _gebrd_needs_pad(A, m::Int, n::Int) =
    _strided1(A) && n >= 128 &&
    (stride(A, 2) * sizeof(eltype(A))) % _ARENA_WAY_QUARTER == 0

# Factor in an alias-free copy. ESCAPE AUDIT (@scope arn): `b` reaches `_gebrd_run!` and its callees,
# which read/write it elementwise or hand it to `gemm!`/`_gemv!` as an operand; none retains it. The
# copy-back is inside the block, and `A` — the caller's storage — is what is returned. Mirrors
# `_gehrd_padded!` (hessenberg.jl) line for line.
function _gebrd_padded!(
        A::AbstractMatrix{Float64}, d::AbstractVector{Float64}, e::AbstractVector{Float64},
        tauq::AbstractVector{Float64}, taup::AbstractVector{Float64}, ws::SVDWorkspace{Float64}, nb::Int
    )
    m, n = size(A)
    @scope arn begin
        ldb = _offway_ld(m, Float64)
        b = borrow!(arn, Float64, m, n, ldb)
        lda = stride(A, 2); sz = sizeof(Float64)
        GC.@preserve A b begin
            pa = pointer(A); pb = pointer(b)
            @inbounds for j in 0:(n - 1)
                unsafe_copyto!(pb + (j * ldb) * sz, pa + (j * lda) * sz, m)
            end
            _gebrd_run!(b, d, e, tauq, taup, ws, nb)
            @inbounds for j in 0:(n - 1)          # reflectors live in A's triangles — copy ALL of it back
                unsafe_copyto!(pa + (j * lda) * sz, pb + (j * ldb) * sz, m)
            end
        end
    end
    return A
end

# Blocked bidiagonalization driver (LAPACK dgebrd): blocked panels via _labrd! + two gemm! trailing
# updates, finishing the tail with the unblocked gebd2!. Requires m ≥ n.
@gated function gebrd!(
        A::AbstractMatrix{Float64}, d::AbstractVector{Float64}, e::AbstractVector{Float64},
        tauq::AbstractVector{Float64}, taup::AbstractVector{Float64}, ws::SVDWorkspace{Float64};
        nb::Int = _brd_nb()
    )
    Base.require_one_based_indexing(A, d, e, tauq, taup)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebrd!, m, n)
    _gebrd_chklen(:gebrd!, n, d, e, tauq, taup)
    (n > nb && nb >= 2) && _gebrd_chkws(ws, m, n, nb)
    if _gebrd_needs_pad(A, m, n)
        return _gebrd_padded!(A, d, e, tauq, taup, ws, nb)
    end
    return _gebrd_run!(A, d, e, tauq, taup, ws, nb)
end

# Which real panel runs. `_labrd!` sweeps the trailing block twice per panel column (the gemv-'T' that
# builds Y, then the gemv-'N' that builds X); `_labrd_fused!` sweeps it once, in column groups that stay
# L2-resident between the two uses, and pays for that with scalar per-column corrections. So the fused
# panel is worth its corrections exactly when the second sweep would otherwise leave L2: when the
# smallest trailing block this panel sweeps, (mm-nb)×(nn-nb), does not fit there.
# `_EXPFLAG[_EXP15]` set true restores the two-sweep panel at every size (A/B arm).
# PDM: Derived — L2 residency of the trailing block the panel re-sweeps; `_L2_BYTES` is detected.
@inline _brd_fuse(mm::Int, nn::Int, nb::Int, ::Type{T}) where {T} =
    (mm - nb) * (nn - nb) * sizeof(T) > _L2_BYTES && !(@inbounds _EXPFLAG[_EXP15])

# The reduction itself, on storage whose `lda` is already alias-free (or on the caller's A when it was).
function _gebrd_run!(
        A::AbstractMatrix{Float64}, d::AbstractVector{Float64}, e::AbstractVector{Float64},
        tauq::AbstractVector{Float64}, taup::AbstractVector{Float64}, ws::SVDWorkspace{Float64}, nb::Int
    )
    m, n = size(A)
    k = n
    nx = nb
    X = ws.gebrd_X; Y = ws.gebrd_Y
    # A matrix no wider than one panel. The one-sweep kernel needs n > 2 to have a trailing block to fuse,
    # and a tall block favors the vectorized reflector applies of `gebd2!`. Zen4, time of `gebd2!` over the
    # one-sweep kernel: 2×2 0.76, 3×3 1.09, 4×4 1.19, 8×8 1.16, 16×8 1.31, 64×8 0.95.
    if 2 < k <= nx && m <= 2 * n && _brd_fused(Float64)      # req8-ok: shape rule, no cache or width in it
        return _gebd2_fused!(A, d, e, tauq, taup, view(Y, 1:n, 1), view(Y, 1:n, 2), view(X, 1:m, 1), view(X, 1:m, 2))
    end
    if k <= nx || nb < 2
        return gebd2!(A, d, e, tauq, taup)
    end
    i = 1
    @inbounds while i <= k - nx
        mm = m - i + 1; nn = n - i + 1
        _brd_unb(mm, nn, Float64) && break
        As = view(A, i:m, i:n)
        di = view(d, i:k); ei = view(e, i:(k - 1)); tqi = view(tauq, i:k); tpi = view(taup, i:k)
        fuse = _brd_fuse(mm, nn, nb, Float64)
        if fuse
            _labrd_fused!(
                As, di, ei, tqi, tpi, view(X, 1:mm, 1:nb), view(Y, 1:nn, 1:nb), nb,
                view(ws.labrd_arow, 1:nn), view(ws.labrd_tmp, 1:(4 * nb))
            )
        else
            _labrd!(
                As, di, ei, tqi, tpi, view(X, 1:mm, 1:nb), view(Y, 1:nn, 1:nb), nb,
                view(ws.labrd_arow, 1:nn), view(ws.labrd_tmp, 1:nb)
            )
        end
        # trailing update A[i+nb:m, i+nb:n] −= V·Yₜᵀ + Xₜ·Ar
        if i + nb <= k
            tr = view(A, (i + nb):m, (i + nb):n)
            if fuse && 2 * nb <= min(size(X, 2), size(Y, 2))
                # One rank-2nb update, tr −= [Xₜ V]·[Arᵀ Yₜ]ᵀ, so the trailing block is read and
                # written once per panel instead of twice. V goes beside X; Y moves over and Arᵀ
                # takes its place (Y is dead after this update).
                for c in 1:nb
                    for r in (nb + 1):mm
                        X[r, nb + c] = A[i + r - 1, i + c - 1]
                    end
                    for r in (nb + 1):nn
                        Y[r, nb + c] = Y[r, c]
                        Y[r, c] = A[i + c - 1, i + r - 1]
                    end
                end
                gemm!(tr, view(X, (nb + 1):mm, 1:(2 * nb)), view(Y, (nb + 1):nn, 1:(2 * nb)); transB = 'T', alpha = -1.0, beta = 1.0)
            else
                gemm!(tr, view(A, (i + nb):m, i:(i + nb - 1)), view(Y, (nb + 1):nn, 1:nb); transB = 'T', alpha = -1.0, beta = 1.0)
                gemm!(tr, view(X, (nb + 1):mm, 1:nb), view(A, i:(i + nb - 1), (i + nb):n); alpha = -1.0, beta = 1.0)
            end
        end
        for j in i:(i + nb - 1)                      # restore the panel's diagonal/superdiagonal
            A[j, j] = d[j]
            A[j, j + 1] = e[j]
        end
        i += nb
    end
    if i <= k                                  # unblocked tail
        mm = m - i + 1; nn = n - i + 1
        if !_brd_fused(eltype(A))                  # the four-sweep tail
            gebd2!(view(A, i:m, i:n), view(d, i:k), view(e, i:(k - 1)), view(tauq, i:k), view(taup, i:k))
        else
            _gebd2_fused!(
                view(A, i:m, i:n), view(d, i:k), view(e, i:(k - 1)), view(tauq, i:k), view(taup, i:k),
                view(Y, 1:nn, 1), view(Y, 1:nn, 2), view(X, 1:mm, 1), view(X, 1:mm, 2)
            )
        end
    end
    return A
end

# Complex blocked bidiagonalization driver (LAPACK zgebrd): zlabrd panels + two gemm trailing updates
# (the first with transB='C' — the block update is A −= V·Yᴴ − X·Uᴴ), unblocked zgebd2! tail. m ≥ n.
@gated function gebrd!(
        A::AbstractMatrix{T}, d::AbstractVector{R}, e::AbstractVector{R}, tauq::AbstractVector{T},
        taup::AbstractVector{T}, ws::SVDWorkspace{T}; nb::Int = _brd_nb()
    ) where {T <: Complex, R <: Real}
    Base.require_one_based_indexing(A, d, e, tauq, taup)
    m, n = size(A)
    m >= n || _throw_mge_n(:gebrd!, m, n)
    _gebrd_chklen(:gebrd!, n, d, e, tauq, taup)
    (n > nb && nb >= 2) && _gebrd_chkws(ws, m, n, nb)
    k = n; nx = nb
    if k <= nx || nb < 2
        return gebd2!(A, d, e, tauq, taup)
    end
    X = ws.gebrd_X; Y = ws.gebrd_Y
    o = one(T)
    i = 1
    @inbounds while i <= k - nx
        mm = m - i + 1; nn = n - i + 1
        _brd_unb(mm, nn, T) && break
        As = view(A, i:m, i:n)
        _labrd!(
            As, view(d, i:k), view(e, i:(k - 1)), view(tauq, i:k), view(taup, i:k),
            view(X, 1:mm, 1:nb), view(Y, 1:nn, 1:nb), nb,
            view(ws.labrd_arow, 1:nn), view(ws.labrd_tmp, 1:(4 * nb))   # fused _labrd! needs 4·nb tmp
        )
        if i + nb <= k
            tr = view(A, (i + nb):m, (i + nb):n)
            gemm!(tr, view(A, (i + nb):m, i:(i + nb - 1)), view(Y, (nb + 1):nn, 1:nb); transB = 'C', alpha = -o, beta = o)
            gemm!(tr, view(X, (nb + 1):mm, 1:nb), view(A, i:(i + nb - 1), (i + nb):n); alpha = -o, beta = o)
        end
        for j in i:(i + nb - 1)
            A[j, j] = d[j]
            A[j, j + 1] = e[j]
        end
        i += nb
    end
    if i <= k
        mm = m - i + 1; nn = n - i + 1
        if !_brd_fused(eltype(A))                  # the four-sweep tail
            gebd2!(view(A, i:m, i:n), view(d, i:k), view(e, i:(k - 1)), view(tauq, i:k), view(taup, i:k))
        else
            _gebd2_fused!(
                view(A, i:m, i:n), view(d, i:k), view(e, i:(k - 1)), view(tauq, i:k), view(taup, i:k),
                view(Y, 1:nn, 1), view(Y, 1:nn, 2), view(X, 1:mm, 1), view(X, 1:mm, 2)
            )
        end
    end
    return A
end

# --- Stage 2: bidiagonal SVD via implicit-shift QR (LAPACK dbdsqr) -------------------------------
# Givens: (c,s,r) with c·f + s·g = r, −s·f + c·g = 0. r ≥ 0 (sign absorbed by later normalization).
# Generic over T<:Real. Used by the tridiagonal eigensolvers (eigen.jl) and the band reduction
# (bidiag_band.jl), not by `bdsqr!`, which needs the scaled `_lartg`.
@inline function _givens(f::T, g::T) where {T <: Real}
    r2 = f * f + g * g
    _givens_inrange(r2) || return _givens_scaled(f, g)
    r = sqrt(r2)
    return f / r, g / r, r
end
# c² + s² = 1 holds to rounding only where f² + g² is a normal number with room for its rounding errors.
@inline _givens_inrange(r2::T) where {T <: AbstractFloat} = floatmin(T) / eps(T) <= r2 <= floatmax(T)
@inline _givens_inrange(r2::Real) = _givens_inrange(_l1v(r2))
@noinline function _givens_scaled(f::T, g::T) where {T <: Real}
    u = _l1v(f) >= _l1v(g) ? abs(f) : abs(g)
    _valzero(u) && return one(T), zero(T), zero(T)
    fs = f / u; gs = g / u; rs = sqrt(fs * fs + gs * gs)
    return fs / rs, gs / rs, rs * u
end

# M := M·G over columns (j1,j2), G = [[c,−s],[s,c]]: new_col_j1 = c·old_j1 + s·old_j2, etc. The two
# columns are contiguous (column-major) → SIMD over rows; this is bdsqr's hot vector-accumulation loop.
@inline function _rot_cols!(M::AbstractMatrix{Float64}, j1::Int, j2::Int, c::Float64, s::Float64)
    s == 0.0 && return M
    nr = size(M, 1)
    # `_strided1(M)`, not the inline spelling. NOT reachable with a `PtrMatrix` today — every caller tree
    # (bdsqr!'s `SVDWorkspace` views, `_steqr!`'s `_GVDWork.Z`, and the C-ABI wrappers, which copy into a
    # fresh `Matrix` first) terminates in a real `Matrix`. It is written this way because that is a fact
    # about TODAY's callers, not about this function: the moment the arena conversion reaches svd.jl or
    # eigen_dc.jl, `M` becomes a `PtrMatrix` and the inline `isa` would drop this loop to the scalar tail
    # SILENTLY, with no test failure and no gate row moving. kb
    # `strided-gates-drop-pointer-operands-to-scalar` — the same trap has now fired five times.
    if _strided1(M)
        ld = stride(M, 2)
        GC.@preserve M begin
            p = pointer(M); vc = _CVF(c); vs = _CVF(s); i = 1
            @inbounds while i + _CHOLW - 1 <= nr
                pa = _cvptr(p, i, j1, ld); pb = _cvptr(p, i, j2, ld)
                a = vload(_CVF, pa); b = vload(_CVF, pb)
                vstore(vc * a + vs * b, pa); vstore(vc * b - vs * a, pb); i += _CHOLW
            end
            @inbounds while i <= nr
                a = unsafe_load(p, _clidx(i, j1, ld)); b = unsafe_load(p, _clidx(i, j2, ld))
                unsafe_store!(p, c * a + s * b, _clidx(i, j1, ld)); unsafe_store!(p, c * b - s * a, _clidx(i, j2, ld)); i += 1
            end
        end
    else
        @inbounds for i in 1:nr
            a = M[i, j1]; b = M[i, j2]
            M[i, j1] = c * a + s * b; M[i, j2] = c * b - s * a
        end
    end
    return M
end

# Generic (non-Float64) scalar column rotation — the Float32 _steqr!/_stedc! eigen path (no SIMD
# fast-path). Float64 dispatches to the more-specific SIMD method above; Float32 lands here.
@inline function _rot_cols!(M::AbstractMatrix{T}, j1::Int, j2::Int, c::T, s::T) where {T <: Real}
    _exactzero(s) && return M      # a zero-valued s with nonzero partials still rotates the partials
    @inbounds for i in 1:size(M, 1)
        a = M[i, j1]; b = M[i, j2]
        M[i, j1] = c * a + s * b; M[i, j2] = c * b - s * a
    end
    return M
end

# Column-accumulated operand of the real `bdsqr!`. The shared iteration (`_bdsqr_core!`) rotates ROWS
# of Vᵀ and COLUMNS of U; a row rotation of Vᵀ is the same column rotation of V. Wrapping a matrix
# sends both kinds to `_rot_cols!`, which has the SIMD path for Float64.
struct _ColAcc{M <: AbstractMatrix}
    M::M
end
@inline _colacc(::Nothing) = nothing
@inline _colacc(M::AbstractMatrix) = _ColAcc(M)

@noinline _throw_bdsqr_dim(name::Symbol, what::Symbol, need::Int, got::Int) =
    throw(DimensionMismatch(lazy"bdsqr!: $name must have $what $need, got $got"))

# Real bidiagonal SVD, B upper bidiagonal (diagonal d, superdiagonal e): returns LAPACK's `info`, 0 on
# success, otherwise the number of superdiagonals that did not converge. On success d holds the
# singular values (descending, ≥ 0) and e is destroyed. The left rotations are accumulated into the
# COLUMNS of U and the right rotations into the COLUMNS of V (either may be `nothing`), so with
# U = V = I on entry B₀ = U·diag(d)·Vᵀ. Generic over `T <: Real`: Float32, BigFloat and dual numbers
# run the same iteration as Float64.
#
# The iteration's deflation threshold has an absolute floor near the underflow threshold, so a
# bidiagonal whose largest entry is below safmin, or above 1/safmin, is first scaled into range by a
# power of two and the singular values are scaled back.
function _bdsqr_info!(
        d::AbstractVector{T}, e::AbstractVector{T}, U::Union{Nothing, AbstractMatrix{T}},
        V::Union{Nothing, AbstractMatrix{T}}
    ) where {T <: Real}
    Base.require_one_based_indexing(d, e)
    isnothing(U) || Base.require_one_based_indexing(U)
    isnothing(V) || Base.require_one_based_indexing(V)
    n = length(d)
    length(e) >= n - 1 || _throw_bdsqr_dim(:e, :length, n - 1, length(e))
    isnothing(U) || size(U, 2) >= n || _throw_bdsqr_dim(:U, :columns, n, size(U, 2))
    isnothing(V) || size(V, 2) >= n || _throw_bdsqr_dim(:V, :columns, n, size(V, 2))
    iszero(n) && return 0
    mx = zero(T)
    @inbounds for i in 1:n
        mx = max(mx, abs(d[i]))
    end
    @inbounds for i in 1:(n - 1)
        mx = max(mx, abs(e[i]))
    end
    sfm = _larfg_safmin(T)
    up = !_valzero(mx) && mx < sfm                   # both false for a NaN
    down = mx > inv(sfm)
    if up || down
        f = up ? inv(sfm) : sfm
        @inbounds for i in 1:n
            d[i] *= f
        end
        @inbounds for i in 1:(n - 1)
            e[i] *= f
        end
    end
    info = _bdsqr_core!(false, d, e, _colacc(V), _colacc(U), nothing)
    if up || down
        g = up ? sfm : inv(sfm)
        @inbounds for i in 1:n
            d[i] *= g
        end
    end
    return info
end

"""
    bdsqr!(d, e, U, V) -> d

Singular values of the real upper bidiagonal matrix with diagonal `d` and superdiagonal `e`, by the
implicit-shift QR iteration of LAPACK's `dbdsqr`. `d` is overwritten with the singular values in
descending order and `e` is destroyed. `U` and `V` are `nothing` or matrices with `length(d)`
columns whose columns are rotated, so that with `U = V = I` on entry `B = U * Diagonal(d) * V'`.

Throws `LAPACKException(info)` if `info` superdiagonals fail to converge.
"""
function bdsqr!(
        d::AbstractVector{T}, e::AbstractVector{T}, U::Union{Nothing, AbstractMatrix{T}},
        V::Union{Nothing, AbstractMatrix{T}}
    ) where {T <: Real}
    Base.require_one_based_indexing(d, e)
    info = _bdsqr_info!(d, e, U, V)
    iszero(info) || throw(LAPACKException(info))
    return d
end

# ── The bdsqr iteration: LAPACK {d,z}bdsqr (Demmel–Kahan implicit-zero-shift QR). The bidiagonal B
# is REAL (diag d, off-diag e); the Givens rotations are REAL and accumulate into Vt (right rotations
# on ROWS), U (left rotations on COLUMNS), C (left rotations on ROWS), each a real or complex matrix,
# a `_ColAcc`, or `nothing`. Control flow mirrors Reference-LAPACK dbdsqr.f (tol>0 relative-accuracy
# path): direction chosen per block, zero-shift sweeps when the shift would lose relative accuracy,
# convergence tests in both directions. Uses _lartg/_lasv2/_qz_safmin (qz.jl).

# DLAS2: singular values of the 2×2 upper-triangular [f g; 0 h] (overflow/underflow-safe), for the shift.
@inline function _las2(f::R, g::R, h::R) where {R <: Real}
    fa = abs(f); ga = abs(g); ha = abs(h)
    fhmn = min(fa, ha); fhmx = max(fa, ha)
    if fhmn == zero(R)
        ssmin = zero(R)
        if fhmx == zero(R)
            ssmax = ga
        else
            mn = min(fhmx, ga); mx = max(fhmx, ga)
            ssmax = mx * sqrt(one(R) + (mn / mx)^2)
        end
        return ssmin, ssmax
    end
    if ga < fhmx
        as = one(R) + fhmn / fhmx
        at = (fhmx - fhmn) / fhmx
        au = (ga / fhmx)^2
        c = R(2) / (sqrt(as * as + au) + sqrt(at * at + au))
        return fhmn * c, fhmx / c
    end
    au = fhmx / ga
    if au == zero(R)
        return (fhmn * fhmx) / ga, ga
    end
    as = one(R) + fhmn / fhmx
    at = (fhmx - fhmn) / fhmx
    c = one(R) / (sqrt(one(R) + (as * au)^2) + sqrt(one(R) + (at * au)^2))
    ssmin = (fhmn * c) * au
    return ssmin + ssmin, ga / (c + c)
end

# Real Givens on complex ROWS (i1,i2): [c s; −s c] convention (matches _lartg), dlasr 'L'.
@inline function _rot_rows_cx!(M::AbstractMatrix, i1::Int, i2::Int, c::R, s::R) where {R <: Real}
    @inbounds for j in 1:size(M, 2)
        a = M[i1, j]; b = M[i2, j]
        M[i1, j] = c * a + s * b
        M[i2, j] = c * b - s * a
    end
    return M
end
# Real Givens on complex COLUMNS (j1,j2) — dlasr 'R'.
@inline function _rot_cols_cx!(M::AbstractMatrix, j1::Int, j2::Int, c::R, s::R) where {R <: Real}
    @inbounds for i in 1:size(M, 1)
        a = M[i, j1]; b = M[i, j2]
        M[i, j1] = c * a + s * b
        M[i, j2] = c * b - s * a
    end
    return M
end
@inline function _negate_row_cx!(M::AbstractMatrix, i::Int)
    @inbounds for j in 1:size(M, 2)
        M[i, j] = -M[i, j]
    end
    return M
end
@inline function _swap_rows_cx!(M::AbstractMatrix, i1::Int, i2::Int)
    @inbounds for j in 1:size(M, 2)
        M[i1, j], M[i2, j] = M[i2, j], M[i1, j]
    end
    return M
end

# The accumulator operations on an absent operand, and on a column-accumulated one.
@inline _rot_rows_cx!(::Nothing, ::Int, ::Int, c, s) = nothing
@inline _rot_cols_cx!(::Nothing, ::Int, ::Int, c, s) = nothing
@inline _negate_row_cx!(::Nothing, ::Int) = nothing
@inline _swap_rows_cx!(::Nothing, ::Int, ::Int) = nothing
@inline _swap_cols!(::Nothing, ::Int, ::Int) = nothing
@inline _rot_rows_cx!(w::_ColAcc, i1::Int, i2::Int, c, s) = (_rot_cols!(w.M, i1, i2, c, s); nothing)
@inline _rot_cols_cx!(w::_ColAcc, j1::Int, j2::Int, c, s) = (_rot_cols!(w.M, j1, j2, c, s); nothing)
@inline _negate_row_cx!(w::_ColAcc, i::Int) = (_rot_cols_negate!(w.M, i); nothing)
@inline _swap_rows_cx!(w::_ColAcc, i1::Int, i2::Int) = (_swap_cols!(w.M, i1, i2); nothing)
@inline _swap_cols!(w::_ColAcc, j1::Int, j2::Int) = (_swap_cols!(w.M, j1, j2); nothing)

"""
    bdsqr!(uplo, d, e, Vt, U, C) -> (d, Vt, U, C)

LAPACK `zbdsqr`/`cbdsqr`: singular values of the real bidiagonal matrix B (`uplo = 'U'` upper or
`'L'` lower, diagonal `d`, off-diagonal `e`), with the rotations applied to the complex matrices
`Vt` (n×ncvt, rows), `U` (nru×n, columns) and `C` (n×ncc, rows). An operand is absent when its free
dimension is zero (`size(Vt, 2)`, `size(U, 1)`, `size(C, 2)`); otherwise its other dimension must be
`n = length(d)`. On return `d` holds the singular values in descending order and `e` is destroyed;
with `Vt = U = I` on entry, `B = U * Diagonal(d) * Vt`.

Throws `LAPACKException(info)` if `info` off-diagonals fail to converge.
"""
function bdsqr!(
        uplo::AbstractChar, d::AbstractVector{R}, e::AbstractVector{R},
        Vt::AbstractMatrix{Complex{R}}, U::AbstractMatrix{Complex{R}},
        C::AbstractMatrix{Complex{R}}
    ) where {R <: AbstractFloat}
    Base.require_one_based_indexing(d, e, Vt, U, C)
    info = _bdsqr_info!(uplo, d, e, Vt, U, C)
    iszero(info) || throw(LAPACKException(info))
    return d, Vt, U, C
end

# The same, returning LAPACK's `info` instead of throwing on non-convergence (argument errors throw).
function _bdsqr_info!(
        uplo::AbstractChar, d::AbstractVector{R}, e::AbstractVector{R},
        Vt::AbstractMatrix{Complex{R}}, U::AbstractMatrix{Complex{R}},
        C::AbstractMatrix{Complex{R}}
    ) where {R <: AbstractFloat}
    Base.require_one_based_indexing(d, e, Vt, U, C)
    n = length(d)
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("bdsqr!: uplo must be 'U' or 'L'"))
    length(e) >= n - 1 || _throw_bdsqr_dim(:e, :length, n - 1, length(e))
    # Absent means the FREE dimension is zero. A 0×k `Vt` is empty too, but its k columns would be
    # indexed at rows 1:n.
    (iszero(size(Vt, 2)) || size(Vt, 1) == n) || _throw_bdsqr_dim(:Vt, :rows, n, size(Vt, 1))
    (iszero(size(U, 1)) || size(U, 2) == n) || _throw_bdsqr_dim(:U, :columns, n, size(U, 2))
    (iszero(size(C, 2)) || size(C, 1) == n) || _throw_bdsqr_dim(:C, :rows, n, size(C, 1))
    return _bdsqr_core!(uplo == 'L', d, e, Vt, U, C)
end

# Returns `info`: 0, or the number of off-diagonals that have not converged once the rotation count
# passes 6·n². Sizes are the caller's responsibility.
function _bdsqr_core!(lower::Bool, d::AbstractVector{R}, e::AbstractVector{R}, Vt, U, C) where {R <: Real}
    n = length(d)
    iszero(n) && return 0
    if isone(n)
        @inbounds if d[1] < zero(R)
            d[1] = -d[1]; _negate_row_cx!(Vt, 1)
        end
        return 0
    end
    epsv = eps(R) / 2
    unfl = _qz_safmin(R)
    if lower
        @inbounds for i in 1:(n - 1)
            cs, sn, r = _lartg(d[i], e[i])
            d[i] = r; e[i] = sn * d[i + 1]; d[i + 1] = cs * d[i + 1]
            _rot_cols_cx!(U, i, i + 1, cs, sn)
            _rot_rows_cx!(C, i, i + 1, cs, sn)
        end
    end
    tolmul = max(R(10), min(R(100), epsv^(-R(1) / 8)))
    tol = tolmul * epsv
    smax = zero(R)
    @inbounds for i in 1:n
        smax = max(smax, abs(d[i]))
    end
    @inbounds for i in 1:(n - 1)
        smax = max(smax, abs(e[i]))
    end
    # Zero tests are on the VALUE (`_valzero`): for a dual number they guard divisions and choose
    # branches, and a zero value with nonzero partials must take the same branch as an exact zero.
    _valzero(smax) && return 0
    sminoa = abs(@inbounds d[1])
    if !_valzero(sminoa)
        mu = sminoa
        @inbounds for i in 2:n
            mu = abs(d[i]) * (mu / (mu + abs(e[i - 1])))
            sminoa = min(sminoa, mu)
            _valzero(sminoa) && break
        end
    end
    sminoa /= sqrt(R(n))
    maxitr = 6
    thresh = max(tol * sminoa, R(maxitr * n) * (R(n) * unfl))
    maxit = maxitr * n * n
    iter = 0
    oldll = -1; oldm = -1; idir = 0
    m = n
    while m > 1
        if iter > maxit                                  # dbdsqr: info = number of nonzero off-diagonals
            info = 0
            @inbounds for i in 1:(n - 1)
                _valzero(e[i]) || (info += 1)
            end
            return max(info, 1)
        end
        smax_b = abs(@inbounds d[m]); ll = 0; split = false
        @inbounds for lll in 1:(m - 1)
            llc = m - lll; abse = abs(e[llc])
            if abse <= thresh
                ll = llc; split = true; break
            end
            smax_b = max(smax_b, abs(d[llc]), abse)
        end
        if split
            @inbounds e[ll] = zero(R)
            if ll == m - 1
                m -= 1; continue
            end
        end
        ll += 1
        if ll == m - 1
            @inbounds begin
                sigmn, sigmx, sinr, cosr, sinl, cosl = _lasv2(d[m - 1], e[m - 1], d[m])
                d[m - 1] = sigmx; e[m - 1] = zero(R); d[m] = sigmn
            end
            _rot_rows_cx!(Vt, m - 1, m, cosr, sinr)
            _rot_cols_cx!(U, m - 1, m, cosl, sinl)
            _rot_rows_cx!(C, m - 1, m, cosl, sinl)
            m -= 2; continue
        end
        if ll > oldm || m < oldll
            idir = abs(@inbounds d[ll]) >= abs(@inbounds d[m]) ? 1 : 2
        end
        converged = false; sminl = zero(R)
        if idir == 1
            @inbounds if abs(e[m - 1]) <= tol * abs(d[m])
                e[m - 1] = zero(R); converged = true
            else
                mu = abs(d[ll]); sminl = mu
                for lll in ll:(m - 1)
                    if abs(e[lll]) <= tol * mu
                        e[lll] = zero(R); converged = true; break
                    end
                    mu = abs(d[lll + 1]) * (mu / (mu + abs(e[lll]))); sminl = min(sminl, mu)
                end
            end
        else
            @inbounds if abs(e[ll]) <= tol * abs(d[ll])
                e[ll] = zero(R); converged = true
            else
                mu = abs(d[m]); sminl = mu
                for lll in (m - 1):-1:ll
                    if abs(e[lll]) <= tol * mu
                        e[lll] = zero(R); converged = true; break
                    end
                    mu = abs(d[lll]) * (mu / (mu + abs(e[lll]))); sminl = min(sminl, mu)
                end
            end
        end
        converged && continue
        oldll = ll; oldm = m
        shift = zero(R)
        if !(R(n) * tol * (sminl / smax_b) <= max(epsv, R(1) / 100 * tol))
            @inbounds if idir == 1
                sll = abs(d[ll]); shift, _ = _las2(d[m - 1], e[m - 1], d[m])
            else
                sll = abs(d[m]); shift, _ = _las2(d[ll], e[ll], d[ll + 1])
            end
            sll > zero(R) && (shift / sll)^2 < epsv && (shift = zero(R))
        end
        iter += m - ll
        if _valzero(shift)
            if idir == 1
                cs = one(R); oldcs = one(R); sn = zero(R); oldsn = zero(R)
                @inbounds for i in ll:(m - 1)
                    cs, sn, r = _lartg(d[i] * cs, e[i])
                    i > ll && (e[i - 1] = oldsn * r)
                    oldcs, oldsn, dnew = _lartg(oldcs * r, d[i + 1] * sn)
                    d[i] = dnew
                    _rot_rows_cx!(Vt, i, i + 1, cs, sn)
                    _rot_cols_cx!(U, i, i + 1, oldcs, oldsn)
                    _rot_rows_cx!(C, i, i + 1, oldcs, oldsn)
                end
                @inbounds begin
                    h = d[m] * cs; d[m] = h * oldcs; e[m - 1] = h * oldsn
                    abs(e[m - 1]) <= thresh && (e[m - 1] = zero(R))
                end
            else
                cs = one(R); oldcs = one(R); sn = zero(R); oldsn = zero(R)
                @inbounds for i in m:-1:(ll + 1)
                    cs, sn, r = _lartg(d[i] * cs, e[i - 1])
                    i < m && (e[i] = oldsn * r)
                    oldcs, oldsn, dnew = _lartg(oldcs * r, d[i - 1] * sn)
                    d[i] = dnew
                    _rot_rows_cx!(Vt, i - 1, i, oldcs, -oldsn)
                    _rot_cols_cx!(U, i - 1, i, cs, -sn)
                    _rot_rows_cx!(C, i - 1, i, cs, -sn)
                end
                @inbounds begin
                    h = d[ll] * cs; d[ll] = h * oldcs; e[ll] = h * oldsn
                    abs(e[ll]) <= thresh && (e[ll] = zero(R))
                end
            end
        else
            if idir == 1
                @inbounds begin
                    f = (abs(d[ll]) - shift) * (copysign(one(R), d[ll]) + shift / d[ll]); g = e[ll]
                end
                @inbounds for i in ll:(m - 1)
                    cosr, sinr, r = _lartg(f, g)
                    i > ll && (e[i - 1] = r)
                    f = cosr * d[i] + sinr * e[i]; e[i] = cosr * e[i] - sinr * d[i]
                    g = sinr * d[i + 1]; d[i + 1] = cosr * d[i + 1]
                    cosl, sinl, r = _lartg(f, g)
                    d[i] = r; f = cosl * e[i] + sinl * d[i + 1]; d[i + 1] = cosl * d[i + 1] - sinl * e[i]
                    if i < m - 1
                        g = sinl * e[i + 1]; e[i + 1] = cosl * e[i + 1]
                    end
                    _rot_rows_cx!(Vt, i, i + 1, cosr, sinr)
                    _rot_cols_cx!(U, i, i + 1, cosl, sinl)
                    _rot_rows_cx!(C, i, i + 1, cosl, sinl)
                end
                @inbounds begin
                    e[m - 1] = f; abs(e[m - 1]) <= thresh && (e[m - 1] = zero(R))
                end
            else
                @inbounds begin
                    f = (abs(d[m]) - shift) * (copysign(one(R), d[m]) + shift / d[m]); g = e[m - 1]
                end
                @inbounds for i in m:-1:(ll + 1)
                    cosr, sinr, r = _lartg(f, g)
                    i < m && (e[i] = r)
                    f = cosr * d[i] + sinr * e[i - 1]; e[i - 1] = cosr * e[i - 1] - sinr * d[i]
                    g = sinr * d[i - 1]; d[i - 1] = cosr * d[i - 1]
                    cosl, sinl, r = _lartg(f, g)
                    d[i] = r; f = cosl * e[i - 1] + sinl * d[i - 1]; d[i - 1] = cosl * d[i - 1] - sinl * e[i - 1]
                    if i > ll + 1
                        g = sinl * e[i - 2]; e[i - 2] = cosl * e[i - 2]
                    end
                    _rot_rows_cx!(Vt, i - 1, i, cosl, -sinl)
                    _rot_cols_cx!(U, i - 1, i, cosr, -sinr)
                    _rot_rows_cx!(C, i - 1, i, cosr, -sinr)
                end
                @inbounds begin
                    e[ll] = f; abs(e[ll]) <= thresh && (e[ll] = zero(R))
                end
            end
        end
    end
    @inbounds for i in 1:n
        if d[i] < zero(R)
            d[i] = -d[i]; _negate_row_cx!(Vt, i)
        end
    end
    @inbounds for i in 1:(n - 1)
        k = i
        for j in (i + 1):n
            d[j] > d[k] && (k = j)
        end
        if k != i
            d[i], d[k] = d[k], d[i]
            _swap_rows_cx!(Vt, i, k); _swap_cols!(U, i, k); _swap_rows_cx!(C, i, k)
        end
    end
    return 0
end

@inline function _rot_cols_negate!(M::AbstractMatrix, j::Int)
    return @inbounds for i in 1:size(M, 1)
        M[i, j] = -M[i, j]
    end
end

# Sort singular values descending, permuting U and V columns to match (selection sort: n is the
# matrix dim, swaps are O(n) columns each — negligible vs the O(n³) sweeps). ponytail.
function _svd_sort!(d::AbstractVector{T}, U, V) where {T <: Real}
    n = length(d)
    @inbounds for i in 1:(n - 1)
        kmax = i
        for j in (i + 1):n
            d[j] > d[kmax] && (kmax = j)
        end
        if kmax != i
            d[i], d[kmax] = d[kmax], d[i]
            !isnothing(U) && _swap_cols!(U, i, kmax)
            !isnothing(V) && _swap_cols!(V, i, kmax)
        end
    end
    return d
end

@inline function _swap_cols!(M::AbstractMatrix{T}, j1::Int, j2::Int) where {T <: Number}
    return @inbounds for i in 1:size(M, 1)
        M[i, j1], M[i, j2] = M[i, j2], M[i, j1]
    end
end

# --- Stage 3: driver. A = Q·B·Pᵀ (gebrd) and B = Ub·Σ·Vbᵀ (bdsdc) ⟹ A = (Q·Ub)·Σ·(P·Vb)ᵀ ---------
# Ub and Vb come from the bidiagonal SVD; Q and P are then applied to them as blocked reflectors, never
# formed. U is m×n (thin) or m×m, S length-n descending, Vt is n×n. m<n goes through the transpose.

# Apply Q = H(1)···H(k) (standard reflectors, columns of Vfull, implicit unit diagonal already made
# explicit; roff = row offset of reflector i's support below its index) to C from the left, in place:
# C := Q·C. Blocked compact-WY (dlarft + dlarfb) driven by PureBLAS gemm! — the BLAS-3 back-transform
# that replaces explicit form-Q/P + combine. Vfull is M×k with the reflector vectors as its columns.
# Compact-WY T/G/W/Y blocks come from the SVD workspace (ws.bt_*, grown in _svd_grow!) — the former per-call
# fresh zeros(nb,nb)+3 allocs cost ~32 KB per gesvd (2 calls), dominating tiny-n SVD. T's region is re-zeroed
# per use below (gemm reads the full Tv, so its strict-lower must be 0).
function _apply_reflectors_left!(
        Vfull::AbstractMatrix{Float64}, tau::AbstractVector{Float64},
        C::AbstractMatrix{Float64}, k::Int, nb::Int, roff::Int, ws::SVDWorkspace{Float64}
    )
    M = size(Vfull, 1); nc = size(C, 2)
    (k == 0 || nc == 0) && return C
    T = view(ws.bt_T, 1:nb, 1:nb); G = view(ws.bt_G, 1:nb, 1:nb)
    W = view(ws.bt_W, 1:nb, 1:nc); Yb = view(ws.bt_Yb, 1:nb, 1:nc)
    @inbounds for j in 1:nb, i in 1:nb
        T[i, j] = 0.0
    end   # gemm reads the full Tv (lower must be 0)
    nblk = cld(k, nb)
    @inbounds for b in nblk:-1:1                          # blocks right-to-left (apply H(k)…H(1))
        pc = (b - 1) * nb + 1
        pb = min(nb, k - pc + 1)
        rs = pc + roff
        Vp = view(Vfull, rs:M, pc:(pc + pb - 1))               # (M-rs+1)×pb, unit lower trapezoid
        Cb = view(C, rs:M, 1:nc)
        Gv = view(G, 1:pb, 1:pb); gemm!(Gv, Vp, Vp; transA = 'T', alpha = true, beta = false)  # G = VᵀV
        Tv = view(T, 1:pb, 1:pb)                          # dlarft (forward, columnwise): T upper-tri
        for c in 1:pb
            tc = tau[pc + c - 1]
            Tv[c, c] = tc
            for ii in 1:(c - 1)
                s = 0.0
                for kk in ii:(c - 1)
                    s = muladd(Tv[ii, kk], Gv[kk, c], s)
                end
                Tv[ii, c] = -tc * s
            end
        end
        Wv = view(W, 1:pb, 1:nc); gemm!(Wv, Vp, Cb; transA = 'T', alpha = true, beta = false)   # W = VᵀC
        Yv = view(Yb, 1:pb, 1:nc); gemm!(Yv, Tv, Wv; alpha = true, beta = false)                # Y = T·W
        gemm!(Cb, Vp, Yv; alpha = -1.0, beta = true)                                            # C −= V·Y
    end
    return C
end

# COMPLEX blocked back-transform (zunmbr role): C := Q·C, Q = H_k·⋯·H_1 (trans='N'), applied in nb-wide
# compact-WY blocks — the complex mirror of `_apply_reflectors_left!` (BLAS-3 on ~half the with-vectors
# flops). `Vfull` is the
# explicit unit-lower-trapezoid reflector panel (built by the caller with roff row-offset; the P-side stores
# CONJUGATED essentials). Block reflector Q_b = I − V·T·Vᴴ: G = VᴴV (herk), zlarft T (upper), apply via
# W = VᴴC (gemm 'C'), W := T·W (trmm), C −= V·W. Blocks run reverse (rightmost first ⇒ Q·C). Uses the
# ws.bt_T/G/W buffers (grown for the complex workspace by the caller).
function _zapply_reflectors_left!(
        Vfull::AbstractMatrix{T}, tau::AbstractVector{T},
        C::AbstractMatrix{T}, k::Int, nb::Int, roff::Int, ws::SVDWorkspace{T}
    ) where {T <: Complex}
    M = size(Vfull, 1); nc = size(C, 2)
    (k == 0 || nc == 0) && return C
    Tm = view(ws.bt_T, 1:nb, 1:nb); G = view(ws.bt_G, 1:nb, 1:nb); W = view(ws.bt_W, 1:nb, 1:nc)
    nblk = cld(k, nb)
    @inbounds for b in nblk:-1:1                          # reverse blocks ⇒ apply H(k)…H(1) = Q
        pc = (b - 1) * nb + 1
        pb = min(nb, k - pc + 1)
        rs = pc + roff
        Vp = view(Vfull, rs:M, pc:(pc + pb - 1))
        Cb = view(C, rs:M, 1:nc)
        Gv = view(G, 1:pb, 1:pb)
        herk!(Gv, Vp; uplo = 'U', trans = 'C', alpha = true, beta = false)   # G = VᴴV, upper
        Tv = view(Tm, 1:pb, 1:pb)                          # zlarft (forward): Q_b = I − V·T·Vᴴ, T upper
        for c in 1:pb
            tc = tau[pc + c - 1]
            Tv[c, c] = tc
            for ii in 1:(c - 1)
                s = zero(T)
                for kk in ii:(c - 1)
                    s = muladd(Tv[ii, kk], Gv[kk, c], s)
                end
                Tv[ii, c] = -tc * s
            end
            for r in (c + 1):pb
                Tv[r, c] = zero(T)
            end
        end
        Wv = view(W, 1:pb, 1:nc)
        gemm!(Wv, Vp, Cb; transA = 'C', alpha = true, beta = false)          # W = VᴴC
        trmm!(Wv, Tv; side = 'L', uplo = 'U', transA = 'N')                  # W := T·W
        gemm!(Cb, Vp, Wv; alpha = -one(T), beta = one(T))                    # C −= V·W
    end
    return C
end

# Trim-safe transpose into a caller buffer B (n×m) ← A (m×n). Hand loop (permutedims isn't guaranteed
# trim-clean and the C-ABI SVD path must be juliac-analyzable). O(mn), negligible vs the O(mn·min) SVD.
function _svd_transpose!(B::AbstractMatrix{Float64}, A::AbstractMatrix{Float64})
    m, n = size(A)
    @inbounds for j in 1:n, i in 1:m
        B[j, i] = A[i, j]
    end
    return B
end
# Allocating variant (used only by the concrete-return C-ABI wrappers, which may allocate their outputs).
_svd_transpose(A::AbstractMatrix{Float64}) = _svd_transpose!(Matrix{Float64}(undef, size(A, 2), size(A, 1)), A)

# Trim-safe CONJUGATE transpose B (n×m) ← Aᴴ (from A m×n). The complex SVD's Vᴴ (and the m<n transpose
# path) need conjugate-transpose, not plain transpose. Real T is a plain transpose (conj is a no-op).
function _svd_ctranspose!(B::AbstractMatrix{T}, A::AbstractMatrix{T}) where {T <: Number}
    m, n = size(A)
    @inbounds for j in 1:n, i in 1:m
        B[j, i] = conj(A[i, j])
    end
    return B
end

# Output-size checks for the in-place drivers, made before anything is written: U at least m×nu,
# S at least min(m,n), Vt at least nv×n, where nu = m (full_u and m > n) or min(m,n), and nv = n
# (full_v and n > m) or min(m,n).
@noinline _throw_svd_dim(name::Symbol, r::Int, c::Int, gr::Int, gc::Int) =
    throw(DimensionMismatch(lazy"gesvd!: $name must be at least $r×$c, got $gr×$gc"))
@noinline _throw_svd_len(op::Symbol, need::Int, got::Int) =
    throw(DimensionMismatch(lazy"$op: S must have length at least $need, got $got"))
@inline function _gesvd_chk(m::Int, n::Int, U, S, Vt, full_u::Bool, full_v::Bool)
    mn = min(m, n)
    nu = (full_u && m > n) ? m : mn
    nv = (full_v && n > m) ? n : mn
    (size(U, 1) >= m && size(U, 2) >= nu) || _throw_svd_dim(:U, m, nu, size(U, 1), size(U, 2))
    length(S) >= mn || _throw_svd_len(:gesvd!, mn, length(S))
    (size(Vt, 1) >= nv && size(Vt, 2) >= n) || _throw_svd_dim(:Vt, nv, n, size(Vt, 1), size(Vt, 2))
    return nothing
end
# Reference quick return for an A with no rows or no columns: there are no singular values, and a
# full factor is the identity.
function _gesvd_empty!(U, Vt, m::Int, n::Int, full_u::Bool, full_v::Bool)
    if full_u
        @inbounds for j in 1:m, i in 1:m
            U[i, j] = i == j
        end
    end
    if full_v
        @inbounds for j in 1:n, i in 1:n
            Vt[i, j] = i == j
        end
    end
    return 0
end

# ── in-place SVD core (m ≥ n) ─────────────────────────────────────────────────────────────────────────
# Writes into caller U (m×nu), S (length n), Vt (n×n). ALL scratch comes from ws (grown once up front) ⇒
# 0-alloc steady state. Destroys A. nu = m if full_u&&m>n (form the orthonormal complement of range(A)),
# else n (=min). full_v is handled one level up (transpose), so here Vt is always n×n.
# Returns LAPACK's `info`: 0, or > 0 when the bidiagonal SVD did not converge (U, S, Vt are then not
# written).
function _gesvd_core!(
        A::AbstractMatrix{Float64}, U::AbstractMatrix{Float64}, S::AbstractVector{Float64},
        Vt::AbstractMatrix{Float64}, ws::SVDWorkspace{Float64}; full_u::Bool = false
    )
    m, n = size(A)
    nu = (full_u && m > n) ? m : n
    _svd_grow!(ws, m, n, nu)
    d = view(ws.d, 1:n); e = view(ws.e, 1:max(n - 1, 0))
    tauq = view(ws.tauq, 1:n); taup = view(ws.taup, 1:n)
    gebrd!(A, d, e, tauq, taup, ws)
    nb = _fh_bt_nb()
    # B's left/right singular vectors (Lvec/Rvec, n×n): bdsqr for the trivial n ≤ 1, divide-and-conquer
    # otherwise (see `_svd_vectors_by_qr`). Both write svals into d.
    Lvec = view(ws.Lvec, 1:n, 1:n); Rvec = view(ws.Rvec, 1:n, 1:n)
    if _svd_vectors_by_qr(n)
        fill!(Lvec, 0.0); fill!(Rvec, 0.0)
        @inbounds for i in 1:n
            Lvec[i, i] = 1.0; Rvec[i, i] = 1.0
        end
        info = _bdsqr_info!(d, e, Lvec, Rvec)    # B = Lvec·diag(d)·Rvecᵀ
    else
        info = _bdsdc_info!(d, e, Lvec, Rvec, ws)   # B = Lvec·diag(d)·Rvecᵀ
    end
    iszero(info) || return info
    s = d
    # U_A = Q·[Lvec 0; 0 I]. Full-U (m>n): trailing bidiagonal rows are zero ⇒ Ub_full = [Lvec 0; 0 I_{m−n}];
    # the extra unit columns pushed through Q become the orthonormal complement of range(A). ws.UApad's row
    # count is the padded ld (+8 on po2 m) so the transA='T' accumulator's column stride doesn't thrash L1.
    UA = view(ws.UApad, 1:m, 1:nu)
    @inbounds for j in 1:nu, i in 1:m
        UA[i, j] = 0.0
    end
    @inbounds for j in 1:n, i in 1:n
        UA[i, j] = Lvec[i, j]
    end
    @inbounds for j in (n + 1):nu
        UA[j, j] = 1.0
    end   # complement unit columns e_{n+1..m}
    VQ = view(ws.VQ, 1:m, 1:n)
    @inbounds for j in 1:n, i in 1:m
        VQ[i, j] = 0.0
    end
    @inbounds for j in 1:n
        VQ[j, j] = 1.0
        for i in (j + 1):m
            VQ[i, j] = A[i, j]
        end
    end
    _apply_reflectors_left!(VQ, tauq, UA, n, nb, 0, ws)   # Q applied over all nu columns
    # V_A = P·Rvec — apply the right (row) reflectors (k=n-1, support offset by 1).
    Vmat = view(ws.Vpad, 1:n, 1:n)
    @inbounds for j in 1:n, i in 1:n
        Vmat[i, j] = Rvec[i, j]
    end
    if n > 1
        VP = view(ws.VP, 1:n, 1:(n - 1))
        @inbounds for j in 1:(n - 1), i in 1:n
            VP[i, j] = 0.0
        end
        @inbounds for j in 1:(n - 1)
            VP[j + 1, j] = 1.0
            for r in (j + 2):n
                VP[r, j] = A[j, r]
            end
        end
        _apply_reflectors_left!(VP, taup, Vmat, n - 1, nb, 1, ws)
    end
    _svd_sort!(s, UA, Vmat)                     # descending; sorts cols 1:n, complement cols n+1:nu untouched
    @inbounds for i in 1:n
        S[i] = s[i]
    end
    @inbounds for j in 1:nu, i in 1:m
        U[i, j] = UA[i, j]
    end
    _svd_transpose!(Vt, Vmat)                   # Vt = V_Aᵀ (n×n)
    return 0
end

# In-place SVD values core (m ≥ n): fill S (length n) with the singular values. 0-alloc steady state.
# Grows only what this path reads: the gebrd panels, the dqds array and d, e, τ. Returns `info`.
function _svals_core!(A::AbstractMatrix{Float64}, S::AbstractVector{Float64}, ws::SVDWorkspace{Float64})
    m, n = size(A)
    _svd_grow_bidiag!(ws, m, n)
    ws.d = _gv(ws.d, n); ws.e = _gv(ws.e, max(n, 1)); ws.tauq = _gv(ws.tauq, n); ws.taup = _gv(ws.taup, n)
    d = view(ws.d, 1:n); e = view(ws.e, 1:max(n - 1, 0))
    tauq = view(ws.tauq, 1:n); taup = view(ws.taup, 1:n)
    gebrd!(A, d, e, tauq, taup, ws)
    # dqds (dlasq) for singular VALUES; it leaves (|d|, e) intact when it fails, and QR takes over.
    info = _dlasq1!(d, e, ws.dqds_Z, ws.dqds_st)
    iszero(info) || (info = _bdsqr_info!(d, e, nothing, nothing))
    iszero(info) || return info
    @inbounds for i in 1:n
        S[i] = d[i]
    end
    return 0
end

# ── in-place entries (caller provides the output buffers; 0-alloc steady state) ─────────────────────────
# Full SVD: writes into U (m×nu / m×m), S (min), Vt (ncv×n / n×n). full_u: U's m×m complement (m>n).
# full_v: Vt's n×n complement (n>m) — realized via the transpose path (full_v on A ≡ full_u on Aᵀ).
# m<n: SVD Aᵀ (tall) = Ū·Σ·V̄ᵀ ⟹ A = V̄·Σ·Ūᵀ ⟹ U(A)=V̄=(V̄ᵀ)ᵀ, Vt(A)=Ūᵀ. All staging (Aᵀ, Ū, V̄ᵀ) from ws.
#
# `_gesvd_info!` returns LAPACK's `info` (0, or > 0 when the bidiagonal SVD did not converge; the
# outputs are then not written). `gesvd!` throws `LAPACKException(info)` instead. Undersized outputs
# throw `DimensionMismatch` from both.
function _gesvd_info!(
        A::AbstractMatrix{Float64}, U::AbstractMatrix{Float64}, S::AbstractVector{Float64},
        Vt::AbstractMatrix{Float64}; full_u::Bool = false, full_v::Bool = false
    )
    Base.require_one_based_indexing(A, U, S, Vt)
    m, n = size(A)
    _gesvd_chk(m, n, U, S, Vt, full_u, full_v)
    iszero(min(m, n)) && return _gesvd_empty!(U, Vt, m, n, full_u, full_v)
    ws = _svdws()
    if m < n
        ws.trbuf = _gm(ws.trbuf, n, m)
        At = view(ws.trbuf, 1:n, 1:m); _svd_transpose!(At, A)
        nU = (full_v && n > m) ? n : m           # Ū columns (full_v(A) ≡ full_u(Aᵀ)); full_u(A) adds nothing
        ws.Usc = _gm(ws.Usc, n, nU); ws.Vtsc = _gm(ws.Vtsc, m, m)
        Usc = view(ws.Usc, 1:n, 1:nU); Vtsc = view(ws.Vtsc, 1:m, 1:m)
        info = _gesvd_core!(At, Usc, S, Vtsc, ws; full_u = full_v)
        iszero(info) || return info
        _svd_transpose!(U, Vtsc)                 # U(A) = (V̄ᵀ)ᵀ  (m×m)
        _svd_transpose!(Vt, Usc)                 # Vt(A) = Ūᵀ  (nU×n)
        return 0
    end
    return _gesvd_core!(A, U, S, Vt, ws; full_u)
end
@gated function gesvd!(
        A::AbstractMatrix{Float64}, U::AbstractMatrix{Float64}, S::AbstractVector{Float64},
        Vt::AbstractMatrix{Float64}; full_u::Bool = false, full_v::Bool = false
    )
    Base.require_one_based_indexing(A, U, S, Vt)
    info = _gesvd_info!(A, U, S, Vt; full_u, full_v)
    iszero(info) || throw(LAPACKException(info))
    return U, S, Vt
end

# ── GENERIC (T<:Real) SVD: singular VALUES ────────────────────────────────────────────────────────────
# So that a ForwardDiff.Dual / Float32 / Float16 / BigFloat matrix has an SVD. Assembled from generic
# pieces:
#   * `_larfg!` (LAPACK τ), `_house_left!`, `_larf_right!` (hessenberg.jl, T<:Number) — the reflectors;
#   * `_bdsqr_info!` — the dbdsqr iteration on the bidiagonal, generic over T<:Real.
# The Float64 path has a blocked `gebrd!` and dqds (`_dlasq1!`); this one is UNBLOCKED and uses the QR
# iteration only. Float64 remains the more specific method.
#
# Unblocked bidiagonalisation, LAPACK dgebd2, m >= n. `_larfg!` leaves x[1] at α and writes the essential
# v into x[2:], and both appliers take v[1] ≡ 1 implicitly — so the whole view is passed and α ignored.
#
# A column or row that is zero in value from the pivot on, but not in its partials, gets the identity as
# its reflector and its partials are dropped. The factors then have no derivative, and `strict` throws.
# The singular values may still have one: in value the bidiagonal splits there, and what was dropped
# couples vectors of different blocks, which changes a simple nonzero singular value only to second
# order. With `strict = false` the function returns whether anything was dropped.
function _gebrd_unblocked!(
        A::AbstractMatrix{T}, d::AbstractVector{T}, e::AbstractVector{T},
        tauq::AbstractVector{T}, taup::AbstractVector{T}; strict::Bool = true
    ) where {T <: Real}
    m, n = size(A); dropped = false
    @inbounds for i in 1:n
        βq, τq = _larfg!(view(A, i:m, i))                       # annihilate below the diagonal
        if _larfg_drops(τq, view(A, i:m, i))
            strict && _throw_larfg_nodiff(:gebrd!, :column, i)
            dropped = true
        end
        d[i] = βq; tauq[i] = τq
        i < n && _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), τq)
        if i < n
            βp, τp = _larfg!(view(A, i, (i + 1):n))             # annihilate right of the superdiagonal
            if _larfg_drops(τp, view(A, i, (i + 1):n))
                strict && _throw_larfg_nodiff(:gebrd!, :row, i)
                dropped = true
            end
            e[i] = βp; taup[i] = τp
            i < m && _larf_right!(view(A, (i + 1):m, (i + 1):n), view(A, i, (i + 1):n), τp)
        end
    end
    return dropped
end
# A singular value that is zero or repeated has no derivative of its own once partials were dropped.
function _svals_nodiff_chk(S::AbstractVector, n::Int)
    tol = n * eps(typeof(_l1v(S[1]))) * _l1v(S[1])
    for i in 1:n
        (_l1v(S[i]) <= tol || (i < n && _l1v(S[i] - S[i + 1]) <= tol)) && _throw_svals_nodiff(i)
    end
    return nothing
end
@noinline _throw_svals_nodiff(i::Int) =
    throw(ArgumentError(lazy"gesvd!: singular value $i is zero or repeated and has no derivative at this matrix"))

# Singular values of a tall (m ≥ n) generic-real A into S[1:n], with caller scratch. Returns `info`.
function _svals_tall!(A::AbstractMatrix{T}, S::AbstractVector{T}, d, e, tauq, taup) where {T <: Real}
    n = size(A, 2)
    dropped = _gebrd_unblocked!(A, d, e, tauq, taup; strict = false)
    info = _bdsqr_info!(d, e, nothing, nothing)
    iszero(info) || return info
    @inbounds for i in 1:n
        S[i] = d[i]
    end
    dropped && _svals_nodiff_chk(S, n)
    return 0
end

# σ(A) = σ(Aᵀ), so a wide A is transposed into scratch and reduced as a tall matrix. The scratch is
# borrowed from the arena for isbits element types (dual numbers included), which keeps the entry
# allocation-free; the arena's handles are pointer-backed, so a non-isbits type (BigFloat) uses heap
# arrays instead.
function _gesvd_vals_info!(A::AbstractMatrix{T}, S::AbstractVector{T}) where {T <: Real}
    Base.require_one_based_indexing(A, S)
    m, n = size(A); mn = min(m, n)
    length(S) >= mn || _throw_svd_len(:gesvd_vals!, mn, length(S))
    iszero(mn) && return 0
    if !isbitstype(T)
        d = zeros(T, mn); e = zeros(T, mn - 1); tauq = zeros(T, mn); taup = zeros(T, mn)
        m >= n && return _svals_tall!(A, S, d, e, tauq, taup)
        Ah = zeros(T, n, m)
        _svd_ctranspose!(Ah, A)
        return _svals_tall!(Ah, S, d, e, tauq, taup)
    end
    # ESCAPE AUDIT (@scope arn): the five borrows reach `_svals_tall!`, which reads and writes them
    # elementwise and returns an Int; S is the caller's.
    @scope arn begin
        db = borrow!(arn, T, mn); eb = borrow!(arn, T, mn - 1)
        tq = borrow!(arn, T, mn); tp = borrow!(arn, T, mn)
        if m < n
            At = borrow!(arn, T, n, m)
            _svd_ctranspose!(At, A)
            return _svals_tall!(At, S, db, eb, tq, tp)
        end
        return _svals_tall!(A, S, db, eb, tq, tp)
    end
end

"""
    gesvd_vals!(A, S) -> S

Singular values of `A` (m×n) in descending order into `S[1:min(m,n)]`. `A` is destroyed. Float64 and
complex `A` use a blocked bidiagonalization and dqds; any other real element type (Float32, BigFloat,
dual numbers) uses an unblocked bidiagonalization and the QR iteration. Allocation-free at steady
state for isbits element types.

Throws `DimensionMismatch` if `S` is shorter than `min(m,n)` and `LAPACKException(info)` if the
bidiagonal iteration does not converge.
"""
@gated function gesvd_vals!(A::AbstractMatrix{T}, S::AbstractVector{T}) where {T <: Real}
    Base.require_one_based_indexing(A, S)
    info = _gesvd_vals_info!(A, S)
    iszero(info) || throw(LAPACKException(info))
    return S
end

@gated function gesvd!(A::AbstractMatrix{T}; want_vectors::Bool = true) where {T <: Real}
    Base.require_one_based_indexing(A)
    # Singular VECTORS for the generic path would need a generic orgbr (accumulate the bidiagonalisation
    # reflectors into U and Vᵀ) plus vector-carrying bdsqr rotations. Not implemented — and an explicit
    # error is the honest outcome, since silently returning values where vectors were asked for is the
    # worse failure. Float64/complex keep the full driver.
    want_vectors && throw(
        ArgumentError(
            "gesvd!: singular vectors are implemented for Float64 and complex only; " *
                "for $(T) pass want_vectors=false (singular values are supported)"
        )
    )
    S = Vector{T}(undef, min(size(A)...))
    gesvd_vals!(A, S)
    return (S,)
end

function _gesvd_vals_info!(A::AbstractMatrix{Float64}, S::AbstractVector{Float64})
    Base.require_one_based_indexing(A, S)
    m, n = size(A)
    length(S) >= min(m, n) || _throw_svd_len(:gesvd_vals!, min(m, n), length(S))
    iszero(min(m, n)) && return 0
    ws = _svdws()
    if m < n                                      # σ(A) = σ(Aᵀ)
        ws.trbuf = _gm(ws.trbuf, n, m)
        At = view(ws.trbuf, 1:n, 1:m); _svd_transpose!(At, A)
        return _svals_core!(At, S, ws)
    end
    return _svals_core!(A, S, ws)
end
@gated function gesvd_vals!(A::AbstractMatrix{Float64}, S::AbstractVector{Float64})
    Base.require_one_based_indexing(A, S)
    info = _gesvd_vals_info!(A, S)
    iszero(info) || throw(LAPACKException(info))
    return S
end

# Full SVD of A (Float64), convenience allocating form. want_vectors=false → (S,); true → (U, S, Vᵀ),
# economy (U m×min, Vᵀ min×n). Allocates the outputs, then calls the 0-alloc in-place entry.
@gated function gesvd!(A::AbstractMatrix{Float64}; want_vectors::Bool = true)
    Base.require_one_based_indexing(A)
    m, n = size(A); mn = min(m, n)
    if !want_vectors
        S = Vector{Float64}(undef, mn)
        gesvd_vals!(A, S)
        return (S,)
    end
    U = Matrix{Float64}(undef, m, mn)
    S = Vector{Float64}(undef, mn)
    Vt = Matrix{Float64}(undef, mn, n)
    gesvd!(A, U, S, Vt)
    return U, S, Vt
end

# Complex SVD singular VALUES (zgesvd, want_vectors=false): blocked complex bidiagonalization (real d,e)
# → dqds on the real bidiagonal, with the QR iteration as the fallback when dqds reports a failure.
# σ(A)=σ(Aᵀ), so m<n transposes to tall. d and e are Float64 for ComplexF32 too: dqds is a Float64
# kernel, and σ is rounded into S's element type at the end. All scratch is arena-borrowed.
function _zsvals_tall!(
        A::AbstractMatrix{T}, S::AbstractVector{<:Real}, d, e, tauq, taup, ws::SVDWorkspace{T}
    ) where {T <: BlasComplex}
    m, n = size(A)
    _svd_grow_bidiag!(ws, m, n)
    fill!(d, 0.0); fill!(e, 0.0)
    gebrd!(A, d, e, tauq, taup, ws)                          # blocked zgebrd (zlabrd panels + gemm trailing)
    info = _dlasq1!(d, e, ws.dqds_Z, ws.dqds_st)
    iszero(info) || (info = _bdsqr_info!(d, e, nothing, nothing))
    iszero(info) || return info
    @inbounds for i in 1:n
        S[i] = d[i]
    end
    return 0
end
function _gesvd_vals_info!(A::AbstractMatrix{T}, S::AbstractVector{<:Real}) where {T <: BlasComplex}
    Base.require_one_based_indexing(A, S)
    m, n = size(A); mn = min(m, n)
    length(S) >= mn || _throw_svd_len(:gesvd_vals!, mn, length(S))
    iszero(mn) && return 0
    ws = _svdws(T)
    # ESCAPE AUDIT (@scope arn): the borrows reach `_zsvals_tall!` and, through it, `gebrd!`, dqds and
    # the QR iteration, which read and write them and retain nothing; S is the caller's.
    @scope arn begin
        db = borrow!(arn, Float64, mn); eb = borrow!(arn, Float64, max(mn - 1, 0))
        tq = borrow!(arn, T, mn); tp = borrow!(arn, T, mn)
        if m < n
            At = borrow!(arn, T, n, m)
            @inbounds for j in 1:n, i in 1:m
                At[j, i] = A[i, j]
            end
            return _zsvals_tall!(At, S, db, eb, tq, tp, ws)
        end
        return _zsvals_tall!(A, S, db, eb, tq, tp, ws)
    end
end
@gated function gesvd_vals!(A::AbstractMatrix{T}, S::AbstractVector{<:Real}) where {T <: BlasComplex}
    Base.require_one_based_indexing(A, S)
    info = _gesvd_vals_info!(A, S)
    iszero(info) || throw(LAPACKException(info))
    return S
end
# ── Complex in-place SVD core (m ≥ n), mirrors _gesvd_core! (the _heev! pattern for SVD) ────────────────
# gebrd! (complex; real d,e + complex tauq/taup) → REAL bidiagonal SVD (bdsqr!/bdsdc! into real Lvec/Rvec)
# → realify into complex U/V staging → apply complex Q (tauq) / P (taup) back-transforms → Vᴴ = conjugate
# transpose. B is REAL, so its singular-vector blocks are REAL scratch, borrowed from the arena like the
# rest. nu = m when full_u&&m>n (orthonormal complement of range(A)), else n. Returns LAPACK's `info`:
# 0, or > 0 when the bidiagonal SVD did not converge (U, S, Vt are then not written).
function _zgesvd_core!(
        A::AbstractMatrix{T}, U::AbstractMatrix{T}, S::AbstractVector{R},
        Vt::AbstractMatrix{T}, ws::SVDWorkspace{T}; full_u::Bool = false
    ) where {T <: Complex, R <: Real}
    m, n = size(A)
    nu = (full_u && m > n) ? m : n
    _svd_grow_bidiag!(ws, m, n)
    # ARENA ESCAPE AUDIT (@scope arn). Nine borrows, all released here; nothing borrowed reaches the
    # caller. `d`/`e` go into gebrd! and then the bidiagonal SVD, which write them; `s = d` is
    # read out element-by-element into the caller's `S`. `Lvec`/`Rvec` are written by the bidiagonal SVD
    # and read into `UA`/`VA`. `UA` is copied into the caller's `U` and `VA` is conjugate-transposed into
    # the caller's `Vt` — both COPIES. `VQ`/`VP` reach
    # only `_zapply_reflectors_left!`, which uses them as reflector panels and returns its `C` argument.
    # `_svd_sort!` permutes in place and returns nothing borrowed.
    #
    # Every callee takes `AbstractVector`/`AbstractMatrix`, so a PtrMatrix is accepted, and the
    # rotation kernel these reach, `_rot_cols!` (this file), tests
    # `_strided1` rather than `isa StridedMatrix`, so a PtrMatrix keeps its SIMD path.
    @scope arn begin
        d = borrow!(arn, Float64, n); fill!(d, 0.0)
        e = borrow!(arn, Float64, max(n - 1, 0)); fill!(e, 0.0)
        # Zero-filled: an O(n) fill, and no reader of d/e then depends on gebrd! writing every entry.
        tauq = borrow!(arn, T, n); taup = borrow!(arn, T, n)
        gebrd!(A, d, e, tauq, taup, ws)                     # complex bidiagonalization (real d,e; complex τ)
        # REAL bidiagonal SVD: B = Lvec·diag(d)·Rvecᵀ (bdsqr for the trivial n ≤ 1, D&C otherwise — mirror the real
        # core). Lvec/Rvec are REAL (B is real bidiagonal); the D&C reuses the Float64 global workspace.
        Lvec = borrow!(arn, Float64, n, n); Rvec = borrow!(arn, Float64, n, n)
        if _svd_vectors_by_qr(n)
            fill!(Lvec, 0.0); fill!(Rvec, 0.0)
            @inbounds for i in 1:n
                Lvec[i, i] = 1.0; Rvec[i, i] = 1.0
            end
            info = _bdsqr_info!(d, e, Lvec, Rvec)
        else
            rws = _svdws()                                  # the D&C scratch lives on the Float64 workspace
            _svd_grow_dc!(rws, n)
            info = _bdsdc_info!(d, e, Lvec, Rvec, rws)
        end
        iszero(info) || return info
        s = d
        nb = _fh_bt_nb()                                          # grow the compact-WY back-transform buffers (complex ws)
        ws.bt_T = _gm(ws.bt_T, nb, nb); ws.bt_G = _gm(ws.bt_G, nb, nb); ws.bt_W = _gm(ws.bt_W, nb, max(nu, n))
        # U_A = Q·[Lvec 0; 0 I]: realify Lvec into the complex staging, push the n+1:nu unit columns through Q
        # (they become the orthonormal complement of range(A) when full_u & m>n). Q applied BLOCKED (zunmbr).
        UA = borrow!(arn, T, m, nu)
        fill!(UA, zero(T))
        @inbounds for j in 1:n, i in 1:n
            UA[i, j] = T(Lvec[i, j])
        end
        @inbounds for j in (n + 1):nu
            UA[j, j] = one(T)
        end
        VQ = borrow!(arn, T, m, n)                           # explicit unit-trapezoid Q panel (un-conjugated essentials)
        fill!(VQ, zero(T))
        @inbounds for j in 1:n
            VQ[j, j] = one(T)
            for i in (j + 1):m
                VQ[i, j] = A[i, j]
            end
        end
        _zapply_reflectors_left!(VQ, tauq, UA, n, nb, 0, ws)
        # V_A = P·Rvec (realify Rvec, apply the right reflectors BLOCKED; P essentials are CONJUGATED).
        VA = borrow!(arn, T, n, n)
        @inbounds for j in 1:n, i in 1:n
            VA[i, j] = T(Rvec[i, j])
        end
        if n > 1
            VP = borrow!(arn, T, n, n - 1)   # an `if`, not a loop — one borrow per call, which @scope allows
            fill!(VP, zero(T))
            @inbounds for j in 1:(n - 1)
                VP[j + 1, j] = one(T)
                for r in (j + 2):n
                    VP[r, j] = conj(A[j, r])
                end
            end
            _zapply_reflectors_left!(VP, taup, VA, n - 1, nb, 1, ws)
        end
        _svd_sort!(s, UA, VA)                                # descending; complement cols n+1:nu untouched
        @inbounds for i in 1:n
            S[i] = R(s[i])
        end
        @inbounds for j in 1:nu, i in 1:m
            U[i, j] = UA[i, j]
        end
        _svd_ctranspose!(Vt, VA)                             # Vt = V_Aᴴ (CONJUGATE transpose — n×n)
        return 0
    end                                                  # @scope arn
end

# Complex full SVD (in-place; caller provides U/S/Vt). m<n via the CONJUGATE transpose: SVD(Aᴴ)=Ū·Σ·V̄ᴴ ⟹
# A=V̄·Σ·Ūᴴ ⟹ U(A)=V̄=(V̄ᴴ)ᴴ, Vᴴ(A)=Ūᴴ (σ preserved). full_u/full_v mirror the real path (full_v(A)≡full_u(Aᴴ)).
# `_gesvd_info!` returns `info`; `gesvd!` throws `LAPACKException(info)`, as in the real method.
function _gesvd_info!(
        A::AbstractMatrix{T}, U::AbstractMatrix{T}, S::AbstractVector{<:Real},
        Vt::AbstractMatrix{T}; full_u::Bool = false, full_v::Bool = false
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, U, S, Vt)
    m, n = size(A)
    _gesvd_chk(m, n, U, S, Vt, full_u, full_v)
    iszero(min(m, n)) && return _gesvd_empty!(U, Vt, m, n, full_u, full_v)
    ws = _svdws(T)
    m >= n && return _zgesvd_core!(A, U, S, Vt, ws; full_u)
    nU = (full_v && n > m) ? n : m
    # ESCAPE AUDIT (@scope arn): Aᴴ and the two staging factors reach `_zgesvd_core!`, which retains
    # nothing, and are copied (conjugate-transposed) into the caller's U and Vt before the block ends.
    @scope arn begin
        At = borrow!(arn, T, n, m)                               # At = Aᴴ (tall, n>m)
        Usc = borrow!(arn, T, n, nU)
        Vtsc = borrow!(arn, T, m, m)
        _svd_ctranspose!(At, A)
        info = _zgesvd_core!(At, Usc, S, Vtsc, ws; full_u = full_v)
        iszero(info) || return info
        _svd_ctranspose!(U, Vtsc)                                # U(A) = V̄ = (V̄ᴴ)ᴴ  (m×m)
        _svd_ctranspose!(Vt, Usc)                                # Vt(A) = Ūᴴ  (nU×n)
        return 0
    end
end
@gated function gesvd!(
        A::AbstractMatrix{T}, U::AbstractMatrix{T}, S::AbstractVector{<:Real},
        Vt::AbstractMatrix{T}; full_u::Bool = false, full_v::Bool = false
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, U, S, Vt)
    info = _gesvd_info!(A, U, S, Vt; full_u, full_v)
    iszero(info) || throw(LAPACKException(info))
    return U, S, Vt
end

# Complex full SVD (zgesvd), convenience allocating form. want_vectors=false → (S,); true → (U, S, Vᴴ),
# economy (U m×min, Vᴴ min×n). Mirrors the Float64 convenience entry.
@gated function gesvd!(A::AbstractMatrix{T}; want_vectors::Bool = true) where {T <: BlasComplex}
    Base.require_one_based_indexing(A)
    m, n = size(A); mn = min(m, n)
    if !want_vectors
        S = Vector{real(T)}(undef, mn)
        gesvd_vals!(A, S)                                        # destructive (mirrors the real path)
        return (S,)
    end
    U = Matrix{T}(undef, m, mn)
    S = Vector{real(T)}(undef, mn)
    Vt = Matrix{T}(undef, mn, n)
    gesvd!(A, U, S, Vt)
    return U, S, Vt
end
