# Condition-number estimation: gecon / trcon / pocon.
#
# rcond = 1 / (‖A‖ · ‖A⁻¹‖) estimated from an existing factorization. ‖A⁻¹‖ is estimated WITHOUT
# forming the inverse, via the Higham–Hager 1-norm estimator (LAPACK's DLACN2/ZLACN2): it needs only the action of op = A⁻¹ (and opᴴ) on a vector, which we
# supply through PureBLAS's triangular solves (trsv!) over the stored factors + the LU row pivots.
#
# The estimator is `_lacn2_estimate` (trsen.jl, a port of DLACN2/ZLACN2); each driver below supplies
# `applyop!(x, kase)`, which overwrites x with op·x (kase 1) or opᴴ·x (kase 2). Generic over
# Float64/Float32/ComplexF64/ComplexF32.
#
# Source mirrored: the LAPACK reference DGECON/DTRCON/DPOCON (+ Z variants) drivers for the solve wiring
# and the 1-norm↔∞-norm operator swap.

@inline _cond_onenorm(norm::Char) = (norm == '1' || norm == 'O' || norm == 'o')

# Apply the LU row permutation P (getrf ipiv, LAPACK convention) to x: forward for A/Aᴴ solves.
@inline function _cond_perm_fwd!(x, ipiv)
    @inbounds for i in eachindex(ipiv)
        p = ipiv[i]; if p != i
            x[i], x[p] = x[p], x[i]
        end
    end
    return x
end
@inline function _cond_perm_bwd!(x, ipiv)          # Pᵀ (reverse order), for the adjoint solve
    @inbounds for i in length(ipiv):-1:1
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
"""
function gecon!(
        normA::Real, A_lu::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer};
        norm::Char = '1'
    ) where {T <: BlasFloat}
    Base.require_one_based_indexing(A_lu, ipiv)
    n = size(A_lu, 1)
    size(A_lu, 2) == n || throw(DimensionMismatch("gecon!: A_lu must be square"))
    (n == 0 || normA <= 0) && return zero(real(T))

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

    one1 = _cond_onenorm(norm)
    # norm='1': op=A⁻¹. norm='I': ‖A⁻¹‖_∞ = ‖A⁻ᴴ‖₁ ⇒ op=A⁻ᴴ. kase 2 (the adjoint) flips which solve runs.
    applyop!(x, kase) = ((one1 == (kase == 1)) ? solveA!(x) : solveAH!(x))

    ainv = _lacn2_estimate(n, applyop!, T)
    return iszero(ainv) ? zero(real(T)) : (one(real(T)) / ainv) / real(normA)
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
function trcon!(A::AbstractMatrix{T}; uplo::Char = 'U', diag::Char = 'N', norm::Char = '1') where {T <: BlasFloat}
    Base.require_one_based_indexing(A)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("trcon!: A must be square"))
    n == 0 && return one(real(T))
    one1 = _cond_onenorm(norm)
    anorm = _cond_trnorm(A, uplo, diag, one1)
    anorm <= 0 && return zero(real(T))

    solveA!(x) = trsv!(A, x; uplo = uplo, trans = 'N', diag = diag)
    solveAH!(x) = trsv!(A, x; uplo = uplo, trans = 'C', diag = diag)
    applyop!(x, kase) = ((one1 == (kase == 1)) ? solveA!(x) : solveAH!(x))

    ainv = _lacn2_estimate(n, applyop!, T)
    return iszero(ainv) ? zero(real(T)) : (one(real(T)) / ainv) / anorm
end

"""
    pocon!(normA, A_chol; uplo='L', norm='1') -> rcond

Estimate the reciprocal condition number of a Hermitian positive-definite `A` from its Cholesky
factor (`A_chol`: `A = L·Lᴴ` if `uplo='L'`, `A = Uᴴ·U` if `uplo='U'`). `normA` is `‖A‖₁ = ‖A‖_∞`
(equal for Hermitian). `A⁻¹` is Hermitian, so op = opᴴ and norm='1'/'I' coincide. Generic s/d/c/z.
"""
function pocon!(normA::Real, A_chol::AbstractMatrix{T}; uplo::Char = 'L', norm::Char = '1') where {T <: BlasFloat}
    Base.require_one_based_indexing(A_chol)
    n = size(A_chol, 1)
    size(A_chol, 2) == n || throw(DimensionMismatch("pocon!: A_chol must be square"))
    (n == 0 || normA <= 0) && return zero(real(T))

    # A⁻¹ = L⁻ᴴ L⁻¹ (lower) or U⁻¹ U⁻ᴴ (upper); Hermitian ⇒ same operator for op and opᴴ.
    # One closure type: a ternary choosing between two lambdas has a `Union` type, which
    # `_lacn2_estimate` then dispatches on at run time.
    lower = uplo == 'L'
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
    return iszero(ainv) ? zero(real(T)) : (one(real(T)) / ainv) / real(normA)
end
