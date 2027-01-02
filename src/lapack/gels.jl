# Least-squares / minimum-norm solve (LAPACK gels):  solve  min‖op(A)·x − b‖₂  for the
# overdetermined case (rows ≥ cols, via QR:  x = R⁻¹·Qᴴ·b) and the minimum-norm solution of the
# underdetermined case (rows < cols, via LQ = QR-of-adjoint:  x = Q·[L⁻¹·b; 0]). Composed from
# PureBLAS's existing QR (`geqrf!`, qr.jl — the blocked path, used for Float64 and complex; Float32
# takes the unblocked `_geqr2!` below), the reflector kernel
# `_house_left!` (svd.jl) for the Q/Qᴴ back-transforms, and `trsm!` (level3.jl) for the triangular
# solve. Generic over Float32/Float64/ComplexF32/ComplexF64.  op(A): trans='N' → A, 'T' → Aᵀ,
# 'C' → Aᴴ (trans='T' is rejected for complex, matching LAPACK).
#
# B is sized max(rows,cols of op(A)) × nrhs (LAPACK ldb convention): on input its first `rows` rows
# hold b; on output its first `cols` rows hold the solution x.

# ---- factorization: which element types `gels!` factors with `geqrf!`; the rest take `_geqr2!` ----
# `geqrf!` accepts Float32 too; `gels!` has not been timed on that route, so Float32 stays unblocked.
@inline _fast_geqrf(::Type{Float64}) = true
@inline _fast_geqrf(::Type{ComplexF64}) = true
@inline _fast_geqrf(::Type{ComplexF32}) = true
@inline _fast_geqrf(::Type{T}) where {T} = false

# Unblocked Householder QR (LAPACK geqr2), standard τ convention — composes _larfg!/_house_left!.
# The `gels!` factorization for Float32, and the complex `qr_unblocked!` panel for a matrix without
# contiguous columns (qr.jl). Generic over the element type.
function _geqr2!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T}
    m, n = size(A); k = min(m, n)
    @inbounds for i in 1:k
        β, τ = _larfg!(view(A, i:m, i)); tau[i] = τ; A[i, i] = β
        if i < n
            τa = T <: Complex ? conj(τ) : τ
            _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), τa)
        end
    end
    return A, tau
end

# Factor M = Q·R in place; leave `tau` in STANDARD LAPACK convention regardless of which path ran
# (geqrf!'s real path stores the inverted "faer" τ = 1/τ_LAPACK, Inf for a trivial reflector — bridge
# it back here so every downstream apply speaks one convention; complex geqrf! already is LAPACK).
function _gels_factor!(M::AbstractMatrix{T}, tau::AbstractVector{T}) where {T}
    m, n = size(M); k = min(m, n)
    if _fast_geqrf(T)
        geqrf!(M, view(tau, 1:k))
        if T <: BlasReal
            @inbounds for i in 1:k
                t = tau[i]; tau[i] = isfinite(t) ? one(T) / t : zero(T)
            end
        end
    else
        _geqr2!(M, view(tau, 1:k))
    end
    return tau
end

# Reflector-apply coefficients (tau in LAPACK convention). Qᴴ applies conj(τ) on complex, Q applies τ.
@inline _tau_Qh(τ::T) where {T <: BlasReal} = τ
@inline _tau_Qh(τ::T) where {T <: BlasComplex} = conj(τ)
@inline _tau_Q(τ::T) where {T <: BlasReal} = τ
@inline _tau_Q(τ::T) where {T <: BlasComplex} = τ

# B := Qᴴ·B   (Q = H_1⋯H_k stored in the factored M; forward order).  v[1]≡1 implicit.
function _apply_Qh!(M::AbstractMatrix{T}, tau::AbstractVector{T}, B::AbstractMatrix{T}, k::Int) where {T}
    m = size(M, 1)
    @inbounds for i in 1:k
        _house_left!(view(B, i:m, :), view(M, i:m, i), _tau_Qh(tau[i]))
    end
    return B
end
# B := Q·B   (reverse order).
function _apply_Q!(M::AbstractMatrix{T}, tau::AbstractVector{T}, B::AbstractMatrix{T}, k::Int) where {T}
    m = size(M, 1)
    @inbounds for i in k:-1:1
        _house_left!(view(B, i:m, :), view(M, i:m, i), _tau_Q(tau[i]))
    end
    return B
end

# True when every entry of M is zero, and for an empty M. Stops at the first nonzero entry.
function _iszero_mat(M::AbstractMatrix)
    for x in M
        iszero(x) || return false
    end
    return true
end

@gated function gels!(trans::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: BlasFloat}
    Base.require_one_based_indexing(A, B)
    trans = _upper_ascii(trans)
    trans === 'N' || trans === 'T' || trans === 'C' ||
        _throw_trans_ntc(:gels!, trans)
    (T <: Complex && trans === 'T') &&
        throw(ArgumentError("gels!: trans='T' invalid for complex element type — use 'C'"))
    size(B, 1) >= max(size(A)...) || _throw_brows_opa(:gels!, size(B, 1), max(size(A)...))
    info = _gels_info!(trans, A, B)
    iszero(info) || throw(SingularException(info))
    return A, B
end
# Returns dgels's `info`: i > 0 if the triangular factor has an exact zero at (i, i), found before B is
# touched. `trans` is 'N', 'T' or 'C', and B has at least max(size(A)...) rows.
function _gels_info!(trans::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T}
    # M = op(A), p×q, on borrowed arena scratch. (A itself is left untouched — LAPACK overwrites A, we don't;
    # that promise is exactly what forces M to exist even for trans='N'.)
    ma, na = size(A)
    p = trans === 'N' ? ma : na
    q = trans === 'N' ? na : ma
    k = min(p, q)
    nrhs = size(B, 2)
    # M and Mh are borrowed at EXACTLY p×q / q×p with ld = the row count. Criterion for taking the
    # default (exact) ld rather than `_odd_ld`: it reproduces today's stride. `_wsgrow` hands back the
    # GROWN matrix, whose ld equals the row count on every call that sets a new high-water mark — which
    # is every call in an ascending size sweep, i.e. the whole gate. Exact ld keeps that and makes it
    # unconditional, so a caller going large-then-small stops getting a different library. Padding to
    # `_odd_ld` would be a NEW stride (gels is gated at square power-of-two n) and is not taken on
    # theory alone. Nothing escapes: both handles die with the scope, `A`/`B` are the caller's.
    @scope arn begin
        M = borrow!(arn, T, p, q)
        tau = borrow!(arn, T, k)
        if trans === 'N'
            @inbounds for j in 1:q, i in 1:p
                M[i, j] = A[i, j]
            end
        elseif trans === 'T'
            @inbounds for j in 1:q, i in 1:p
                M[i, j] = A[j, i]
            end
        else
            @inbounds for j in 1:q, i in 1:p
                M[i, j] = conj(A[j, i])
            end
        end
        # dgels: for a zero matrix (and for an empty one) the solution is zero, and no factorization runs.
        if _iszero_mat(M)
            @inbounds for j in 1:nrhs, r in 1:max(p, q)
                B[r, j] = zero(T)
            end
            return 0
        end
        if p >= q
            # overdetermined:  x = R⁻¹·(Qᴴ·b)[1:q]
            _gels_factor!(M, tau)
            i0 = _zero_diag(M, q)                          # dgels: rank-deficient R, before B is touched
            iszero(i0) || return i0
            _apply_Qh!(M, tau, view(B, 1:p, :), k)
            trsm!(view(B, 1:q, :), view(M, 1:q, 1:q); side = 'L', uplo = 'U', transA = 'N', diag = 'N')
        else
            # underdetermined min-norm:  Mᴴ = Q_r·R_r (tall QR),  M = R_rᴴ·Q_rᴴ,  x = Q_r·[R_r⁻ᴴ·b; 0]
            Mh = borrow!(arn, T, q, p)                     # q×p, tall — this arm only, hence the borrow here
            @inbounds for j in 1:p, i in 1:q
                Mh[i, j] = conj(M[j, i])
            end
            _gels_factor!(Mh, tau)                         # R_r = Mh[1:p,1:p] upper
            i0 = _zero_diag(Mh, p)                         # dgels: rank-deficient R_r, before B is touched
            iszero(i0) || return i0
            tc = T <: Complex ? 'C' : 'T'
            trsm!(view(B, 1:p, :), view(Mh, 1:p, 1:p); side = 'L', uplo = 'U', transA = tc, diag = 'N')  # w = R_r⁻ᴴ·b
            @inbounds for j in 1:nrhs, r in (p + 1):q
                B[r, j] = zero(T)
            end
            _apply_Q!(Mh, tau, view(B, 1:q, :), k)         # x = Q_r·[w; 0]
        end
        return 0
    end
end
