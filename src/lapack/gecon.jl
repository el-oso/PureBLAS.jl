# Condition-number estimation: gecon / trcon / pocon.
#
# rcond = 1 / (‖A‖ · ‖A⁻¹‖) estimated from an existing factorization. ‖A⁻¹‖ is estimated WITHOUT
# forming the inverse, via the Higham–Hager 1-norm estimator `_lacn2_estimate` (trsen.jl, a port of
# DLACN2/ZLACN2): it needs only the action of op = A⁻¹ (and opᴴ) on a vector, which we supply through
# PureBLAS's triangular solves (trsv!) over the stored factors + the LU row pivots. Each driver below
# passes `applyop!(x, kase)`, which overwrites x with op·x (kase 1) or opᴴ·x (kase 2). Generic over
# Float64/Float32/ComplexF64/ComplexF32.
#
# Source mirrored: the LAPACK reference DGECON/DTRCON/DPOCON (+ Z variants) drivers for the solve wiring
# and the 1-norm↔∞-norm operator swap.

# true for the 1-norm ('1' or 'O'), false for the ∞-norm ('I'); any other letter throws.
@inline function _cond_onenorm(norm::Char)
    (norm == '1' || norm == 'O' || norm == 'o') && return true
    (norm == 'I' || norm == 'i') || throw(ArgumentError("norm must be '1', 'O' or 'I'"))
    return false
end

@inline _cond_check_uplo(uplo::Char) =
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("uplo must be 'U' or 'L'"))

# true when every entry of the lower (`lo`) and/or upper (`up`) triangle of A is finite. The diagonal is
# included unless `unit`: a unit diagonal is not stored, and what the array holds there means nothing.
function _cond_finite(A::AbstractMatrix, lo::Bool, up::Bool, unit::Bool)
    n = size(A, 1); ok = true
    for j in 1:n, i in (up ? 1 : j):(lo ? n : j)
        ok &= (unit & (i == j)) | isfinite(A[i, j])
    end
    return ok
end

# rcond from the estimate `ainv` of ‖A⁻¹‖. The solves behind the estimate are unscaled, so on a nearly
# singular factor it can overflow to Inf, or to NaN through Inf − Inf. With finite factors both mean
# ‖A⁻¹‖ is beyond the floating-point range, and rcond is 0. A NaN already in the factors stays a NaN.
@inline function _cond_rcond(ainv::R, anorm, A::AbstractMatrix, lo::Bool, up::Bool, unit::Bool = false) where {R}
    isnan(ainv) && _cond_finite(A, lo, up, unit) && return zero(R)
    return iszero(ainv) ? zero(R) : (one(R) / ainv) / anorm
end

# Apply the LU row permutation P (getrf ipiv, LAPACK convention) to x: forward for A/Aᴴ solves. Only
# ipiv[1:length(x)] is read; `gecon!` checks that those pivots lie in 1:length(x) before the first call.
@inline function _cond_perm_fwd!(x, ipiv)
    @inbounds for i in eachindex(x)
        p = ipiv[i]; if p != i
            x[i], x[p] = x[p], x[i]
        end
    end
    return x
end
@inline function _cond_perm_bwd!(x, ipiv)          # Pᵀ (reverse order), for the adjoint solve
    @inbounds for i in reverse(eachindex(x))
        p = ipiv[i]; if p != i
            x[i], x[p] = x[p], x[i]
        end
    end
    return x
end

"""
    gecon!(normA, A_lu, ipiv; norm='1') -> rcond

Estimate the reciprocal condition number `1/(‖A‖·‖A⁻¹‖)` of a general matrix `A` from its LU
factorization (`A_lu`, `ipiv` as returned by `getrf!`). `normA` is `‖A‖₁` (norm='1'/'O') or `‖A‖_∞`
(norm='I') of the ORIGINAL `A`. Estimates `‖A⁻¹‖` with the Higham–Hager estimator, applying `A⁻¹`
via getrs-style solves (Px → L⁻¹ → U⁻¹) through the stored factors. Generic over s/d/c/z.
Only `ipiv[1:n]` is used. Returns 1 for an empty matrix and 0 when `normA` is 0, as `dgecon` does.
"""
@gated function gecon!(
        normA::Real, A_lu::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer};
        norm::Char = '1'
    ) where {T <: BlasFloat}
    Base.require_one_based_indexing(A_lu, ipiv)
    n = size(A_lu, 1)
    size(A_lu, 2) == n || throw(DimensionMismatch("gecon!: A_lu must be square"))
    length(ipiv) >= n || throw(DimensionMismatch("gecon!: length(ipiv) < n"))
    one1 = _cond_onenorm(norm)
    iszero(n) && return one(real(T))
    normA <= 0 && return zero(real(T))
    _check_ipiv(:gecon!, ipiv, n, n)
    return _gecon(normA, A_lu, ipiv, one1)
end
# The three estimates on checked arguments, n ≥ 1; `one1` for the 1-norm.
function _gecon(normA::Real, A_lu::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, one1::Bool) where {T}
    n = size(A_lu, 1)

    # A⁻¹·y = U⁻¹ L⁻¹ P y ; A⁻ᴴ·y = Pᵀ L⁻ᴴ U⁻ᴴ y
    solveA!(x) = (
        _cond_perm_fwd!(x, ipiv);
        trsv!(A_lu, x; uplo = 'L', trans = 'N', diag = 'U');
        trsv!(A_lu, x; uplo = 'U', trans = 'N', diag = 'N'); x
    )
    solveAH!(x) = (
        trsv!(A_lu, x; uplo = 'U', trans = 'C', diag = 'N');
        trsv!(A_lu, x; uplo = 'L', trans = 'C', diag = 'U');
        _cond_perm_bwd!(x, ipiv); x
    )

    # norm='1': op=A⁻¹. norm='I': ‖A⁻¹‖_∞ = ‖A⁻ᴴ‖₁ ⇒ op=A⁻ᴴ. kase 2 (the adjoint) flips which solve runs.
    applyop!(x, kase) = one1 == (kase == 1) ? solveA!(x) : solveAH!(x)

    ainv = _lacn2_estimate(n, applyop!, T)
    return _cond_rcond(ainv, real(normA), A_lu, true, true)
end

# 1-norm / ∞-norm of a triangular matrix (with unit-diagonal handling), for trcon's own ‖A‖.
function _cond_trnorm(A::AbstractMatrix{T}, uplo::Char, diag::Char, one1::Bool) where {T}
    n = size(A, 1); R = real(T); up = uplo == 'U'; unit = diag == 'U'
    val = zero(R)
    @inbounds if one1                               # max column sum
        for j in 1:n
            s = unit ? one(R) : zero(R)
            rng = up ? (unit ? (1:(j - 1)) : (1:j)) : (unit ? ((j + 1):n) : (j:n))
            for i in rng
                s += abs(A[i, j])
            end
            s > val && (val = s)
        end
    else                                            # max row sum
        for i in 1:n
            s = unit ? one(R) : zero(R)
            rng = up ? (unit ? ((i + 1):n) : (i:n)) : (unit ? (1:(i - 1)) : (1:i))
            for j in rng
                s += abs(A[i, j])
            end
            s > val && (val = s)
        end
    end
    return val
end

"""
    trcon!(A; uplo='U', diag='N', norm='1') -> rcond

Estimate the reciprocal condition number of the triangular matrix `A` (upper if `uplo='U'`, unit
diagonal if `diag='U'`). `‖A‖` is computed directly; `‖A⁻¹‖` via the Higham–Hager estimator driving
`trsv!` solves. Generic over s/d/c/z.
"""
@gated function trcon!(A::AbstractMatrix{T}; uplo::Char = 'U', diag::Char = 'N', norm::Char = '1') where {T <: BlasFloat}
    Base.require_one_based_indexing(A)
    uplo = _upper_ascii(uplo); diag = _upper_ascii(diag)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("trcon!: A must be square"))
    _cond_check_uplo(uplo)
    (diag == 'N' || diag == 'U') || throw(ArgumentError("trcon!: diag must be 'N' or 'U'"))
    one1 = _cond_onenorm(norm)
    iszero(n) && return one(real(T))
    return _trcon(A, uplo, diag, one1)
end
function _trcon(A::AbstractMatrix{T}, uplo::Char, diag::Char, one1::Bool) where {T}
    n = size(A, 1)
    anorm = _cond_trnorm(A, uplo, diag, one1)
    anorm <= 0 && return zero(real(T))

    solveA!(x) = trsv!(A, x; uplo = uplo, trans = 'N', diag = diag)
    solveAH!(x) = trsv!(A, x; uplo = uplo, trans = 'C', diag = diag)
    applyop!(x, kase) = one1 == (kase == 1) ? solveA!(x) : solveAH!(x)

    ainv = _lacn2_estimate(n, applyop!, T)
    return _cond_rcond(ainv, anorm, A, uplo == 'L', uplo == 'U', diag == 'U')
end

"""
    pocon!(normA, A_chol; uplo='L', norm='1') -> rcond

Estimate the reciprocal condition number of a Hermitian positive-definite `A` from its Cholesky
factor (`A_chol`: `A = L·Lᴴ` if `uplo='L'`, `A = Uᴴ·U` if `uplo='U'`). `normA` is `‖A‖₁ = ‖A‖_∞`
(equal for Hermitian). `A⁻¹` is Hermitian, so op = opᴴ and norm='1'/'I' coincide. Generic s/d/c/z.
"""
@gated function pocon!(normA::Real, A_chol::AbstractMatrix{T}; uplo::Char = 'L', norm::Char = '1') where {T <: BlasFloat}
    Base.require_one_based_indexing(A_chol)
    uplo = _upper_ascii(uplo)
    n = size(A_chol, 1)
    size(A_chol, 2) == n || throw(DimensionMismatch("pocon!: A_chol must be square"))
    _cond_check_uplo(uplo)
    _cond_onenorm(norm)                                # validates the letter; both norms coincide here
    iszero(n) && return one(real(T))
    normA <= 0 && return zero(real(T))
    return _pocon(normA, A_chol, uplo == 'L')
end
function _pocon(normA::Real, A_chol::AbstractMatrix{T}, lower::Bool) where {T}
    n = size(A_chol, 1)
    # A⁻¹ = L⁻ᴴ L⁻¹ (lower) or U⁻¹ U⁻ᴴ (upper); Hermitian ⇒ same operator for op and opᴴ.
    # One closure type: a ternary choosing between two lambdas has a `Union` type, which `_lacn2_estimate`
    # then dispatches on at run time.
    function applyop!(x, _kase)
        if lower
            trsv!(A_chol, x; uplo = 'L', trans = 'N', diag = 'N')
            trsv!(A_chol, x; uplo = 'L', trans = 'C', diag = 'N')
        else
            trsv!(A_chol, x; uplo = 'U', trans = 'C', diag = 'N')
            trsv!(A_chol, x; uplo = 'U', trans = 'N', diag = 'N')
        end
        return x
    end

    ainv = _lacn2_estimate(n, applyop!, T)
    return _cond_rcond(ainv, real(normA), A_chol, lower, !lower)
end
