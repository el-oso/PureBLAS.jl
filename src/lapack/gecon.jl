# Condition-number estimation: gecon / trcon / pocon.
#
# rcond = 1 / (‖A‖ · ‖A⁻¹‖) estimated from an existing factorization. ‖A⁻¹‖ is estimated WITHOUT
# forming the inverse, via the Higham–Hager block-1-norm estimator (LAPACK's DLACON/ZLACON, thread-
# safe variant DLACN2/ZLACN2): it needs only the action of op = A⁻¹ (and opᴴ) on a vector, which we
# supply through PureBLAS's triangular solves (trsv!) over the stored factors + the LU row pivots.
#
# The estimator loop below is a DIRECT transcription of LAPACK's reference DLACON (real) and ZLACON
# (complex) — the sign-vector iteration, the est≤estold cycling break, the real-only sign-repeat
# convergence test, and the final alternate-vector estimate 2·‖x‖₁/(3n). Reverse-communication (the
# Fortran KASE/JUMP state machine) is replaced by a callback `applyop!(x, adjoint)`; the arithmetic
# is byte-for-byte the same. Generic over Float64/Float32/ComplexF64/ComplexF32.
#
# Source mirrored: LAPACK 3.x reference DLACON.f / ZLACON.f (netlib), and the DGECON/DTRCON/DPOCON
# (+ Z variants) drivers for the solve wiring and the 1-norm↔∞-norm operator swap.

# 1-norm of a vector: Σ|xᵢ| (real DASUM; complex DZSUM1 = Σ modulus, NOT cabs1 dzasum). abs(z) = |z|
# covers both, matching the exact reference metric for each type.
@inline function _cond_absum(x::AbstractVector{T}) where {T}
    s = zero(real(T))
    @inbounds for i in eachindex(x)
        s += abs(x[i])
    end
    return s
end

# Index of first element of maximum modulus (real IDAMAX; complex IZMAX1 — modulus, not cabs1).
@inline function _cond_iamax(x::AbstractVector{T}) where {T}
    R = real(T); m = -one(R); idx = 1
    @inbounds for i in eachindex(x)
        a = abs(x[i]); if a > m
            m = a; idx = i
        end
    end
    return idx
end

# Complex/real "sign": SIGN(1,x)=±1 (real, DLACON), x/|x| or 1 if |x|≤safmin (complex, ZLACON).
@inline _cond_sign(x::T) where {T <: Real} = x >= zero(T) ? one(T) : -one(T)
@inline function _cond_sign(x::T) where {T <: Complex}
    ax = abs(x)
    return ax > floatmin(real(T)) ? x / ax : one(T)
end

# ── _lacn2!: Higham–Hager 1-norm estimator of ‖op‖₁. `applyop!(x, adj)` overwrites x with op·x when
# adj=false and opᴴ·x when adj=true. Returns the estimate. The x/v/isgn scratch is BORROWED from the
# arena for the duration of one call (arena.jl), so the estimator — and gecon!/trcon!/pocon! with it —
# is allocation-free from the second call at any given size (the first at a new arena high-water pays
# one slab resize). EXACT DLACON/ZLACON transcription — do not "simplify" the iteration.
function _lacn2!(applyop!, ::Type{T}, n::Int) where {T}
    R = real(T)
    # Arena borrows (arena.jl), not owned fields: x/v are the candidate and the previous iterate, isgn the
    # real-only sign-repeat test vector (DLACON has it, ZLACON does not — length 0 for complex, exactly as
    # the field it replaces). All three are hoisted above the iteration below, so the scope holds three
    # borrows for one estimator call. NOTHING ESCAPES: `x` is handed to `applyop!`, whose three closures
    # (gecon!/trcon!/pocon!, further down this file) only forward it to `trsv!` and the pivot permutations
    # and return it; none retains it, and `v`/`isgn` never cross the callback at all.
    @scope arn begin
        x = borrow!(arn, T, n)
        v = borrow!(arn, T, n)
        isgn = borrow!(arn, Int, T <: Real ? n : 0)
        itmax = 5

        fill!(x, one(T) / n)
        applyop!(x, false)                              # x ← op·x   (KASE 1, JUMP 1)
        if n == 1
            v[1] = x[1]
            return abs(v[1])
        end
        est = _cond_absum(x)
        @inbounds for i in eachindex(x)
            x[i] = _cond_sign(x[i])
        end
        if T <: Real
            @inbounds for i in eachindex(x)
                isgn[i] = round(Int, real(x[i]))
            end
        end
        applyop!(x, true)                               # x ← opᴴ·x  (KASE 2, JUMP 2)
        j = _cond_iamax(x)
        iter = 2

        final = false
        while true                                      # MAIN LOOP (iterations 2..ITMAX)
            fill!(x, zero(T)); @inbounds x[j] = one(T)
            applyop!(x, false)                          # x ← op·eⱼ  (KASE 1, JUMP 3)
            copyto!(v, x)
            estold = est
            est = _cond_absum(v)

            if T <: Real                                # real: repeated sign vector ⇒ converged (→ final)
                same = true
                @inbounds for i in eachindex(x)
                    if round(Int, real(_cond_sign(x[i]))) != isgn[i]
                        same = false; break
                    end
                end
                same && (final = true)
            end
            if !final && est <= estold                  # cycling test (both real & complex) ⇒ final
                final = true
            end
            final && break

            @inbounds for i in eachindex(x)
                x[i] = _cond_sign(x[i])
            end
            if T <: Real
                @inbounds for i in eachindex(x)
                    isgn[i] = round(Int, real(x[i]))
                end
            end
            applyop!(x, true)                           # x ← opᴴ·x  (KASE 2, JUMP 4)
            jlast = j
            j = _cond_iamax(x)
            # DLACON compares the signed X(JLAST) with |X(J)|; ZLACON compares the two moduli.
            xlast = T <: Real ? real(x[jlast]) : abs(x[jlast])
            if xlast != abs(x[j]) && iter < itmax
                iter += 1
                continue
            end
            break
        end

        # FINAL STAGE: alternate signed test vector xᵢ = ±(1 + (i-1)/(n-1)); take max with est.
        altsgn = one(R)
        @inbounds for i in 1:n
            x[i] = T(altsgn * (one(R) + R(i - 1) / R(n - 1)))
            altsgn = -altsgn
        end
        applyop!(x, false)                              # x ← op·x   (KASE 1, JUMP 5)
        temp = 2 * (_cond_absum(x) / (3 * n))
        if temp > est
            copyto!(v, x)
            est = temp
        end
        return est
    end
end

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

    # norm='1': op=A⁻¹. norm='I': ‖A⁻¹‖_∞ = ‖A⁻ᴴ‖₁ ⇒ op=A⁻ᴴ. adj flips which solve runs.
    applyop!(x, adj) = ((one1 ? !adj : adj) ? solveA!(x) : solveAH!(x))

    ainv = _lacn2!(applyop!, T, n)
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
    anorm = _cond_trnorm(A, uplo, diag, one1)
    anorm <= 0 && return zero(real(T))

    solveA!(x) = trsv!(A, x; uplo = uplo, trans = 'N', diag = diag)
    solveAH!(x) = trsv!(A, x; uplo = uplo, trans = 'C', diag = diag)
    applyop!(x, adj) = ((one1 ? !adj : adj) ? solveA!(x) : solveAH!(x))

    ainv = _lacn2!(applyop!, T, n)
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

    # A⁻¹ = L⁻ᴴ L⁻¹ (lower) or U⁻¹ U⁻ᴴ (upper); Hermitian ⇒ same operator for op and opᴴ.
    # One closure type: a ternary choosing between two lambdas has a `Union` type, which `_lacn2!` then
    # dispatches on at run time.
    lower = uplo == 'L'
    function applyop!(x, _adj)
        if lower
            trsv!(A_chol, x; uplo = 'L', trans = 'N', diag = 'N')
            trsv!(A_chol, x; uplo = 'L', trans = 'C', diag = 'N')
        else
            trsv!(A_chol, x; uplo = 'U', trans = 'C', diag = 'N')
            trsv!(A_chol, x; uplo = 'U', trans = 'N', diag = 'N')
        end
        return x
    end

    ainv = _lacn2!(applyop!, T, n)
    return _cond_rcond(ainv, real(normA), A_chol, lower, !lower)
end
