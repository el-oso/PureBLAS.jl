# LAPACK gesvx — the expert general-solve driver: A·X = B (or AᵀX=B / AᴴX=B) with optional
# equilibration, an LU factorization, iterative refinement, and forward/backward error bounds +
# a reciprocal condition number. Composed from PureBLAS's own getrf!/trsm!/_laswp!/gecon! (correctness-
# first — self-consistent on standard-convention factors). Generic over s/d/c/z via T<:BlasFloat.
#
# ferr is a forward-error bound in LAPACK's form, for the system matrix op(A) (A, Aᵀ or Aᴴ):
#   ferr_j ≤ ‖op(A)⁻¹‖_∞ · ‖ |r| + (n+1)·ε·(|op(A)||x|+|b|) ‖_∞ / ‖x‖_∞ ,  ε = eps/2
# with ‖op(A)⁻¹‖_∞ from the Higham–Hager estimator: gecon! norm='I' for trans='N', norm='1' otherwise
# (‖A⁻ᵀ‖_∞ = ‖A⁻¹‖₁). On an equilibrated system the bound is divided by colcnd (trans='N') or rowcnd
# (trans≠'N') so that it holds for the unscaled solution, as in dgesvx. berr is LAPACK's componentwise
# backward error. Results are not bit-identical to OpenBLAS.

# ── geequ: row/col equilibration scale factors (LAPACK dgeequ/zgeequ). R_i = 1/max_j|A_ij|; then
# C_j = 1/max_i|R_i·A_ij|, with |·| = |re|+|im| for complex. Returns (rowcnd, colcnd, amax, info); R, C
# filled in place. info = i for the first exactly zero row i, else m+j for the first exactly zero
# column j, else 0; when info > 0 the factors must not be applied. ─────────────────────────────────────
function _geequ!(A::AbstractMatrix{T}, R::AbstractVector{Tr}, C::AbstractVector{Tr}) where {T, Tr <: Real}
    m, n = size(A)
    sfmin = floatmin(Tr)
    info = 0
    @inbounds for i in 1:m
        R[i] = zero(Tr)
    end
    @inbounds for j in 1:n, i in 1:m
        a = _bk_cabs1(A[i, j]); a > R[i] && (R[i] = a)
    end
    rcmin = Tr(Inf); rcmax = zero(Tr); amax = zero(Tr)
    @inbounds for i in 1:m
        amax = max(amax, R[i])
        (iszero(R[i]) && iszero(info)) && (info = i)
        R[i] = R[i] > sfmin ? one(Tr) / R[i] : one(Tr)
        rcmin = min(rcmin, R[i]); rcmax = max(rcmax, R[i])
    end
    rowcnd = rcmax > 0 ? max(rcmin, sfmin) / min(rcmax, one(Tr) / sfmin) : one(Tr)
    @inbounds for j in 1:n
        C[j] = zero(Tr)
    end
    @inbounds for j in 1:n, i in 1:m
        a = _bk_cabs1(A[i, j]) * R[i]; a > C[j] && (C[j] = a)
    end
    ccmin = Tr(Inf); ccmax = zero(Tr)
    @inbounds for j in 1:n
        (iszero(C[j]) && iszero(info)) && (info = m + j)
        C[j] = C[j] > sfmin ? one(Tr) / C[j] : one(Tr)
        ccmin = min(ccmin, C[j]); ccmax = max(ccmax, C[j])
    end
    colcnd = ccmax > 0 ? max(ccmin, sfmin) / min(ccmax, one(Tr) / sfmin) : one(Tr)
    return rowcnd, colcnd, amax, info
end

# Ratio of the smallest to the largest of the scale factors s[1:n], clamped as dgesvx clamps
# ROWCND/COLCND. Throws unless every factor is positive (dgesvx's info = -11 / -12).
function _equ_cnd(s::AbstractVector{Tr}, n::Int, name::Symbol) where {Tr <: Real}
    lo = Tr(Inf); hi = zero(Tr)
    for i in 1:n
        lo = min(lo, s[i]); hi = max(hi, s[i])
    end
    lo > 0 || throw(ArgumentError(lazy"gesvx!: the scale factors in $name must be positive"))
    sfmin = floatmin(Tr)
    return max(lo, sfmin) / min(hi, one(Tr) / sfmin)
end

# dlaqge: decide the equilibration type from (rowcnd, colcnd, amax) and scale A in place. Returns equed.
function _laqge!(
        A::AbstractMatrix{T}, R::AbstractVector{Tr}, C::AbstractVector{Tr},
        rowcnd::Tr, colcnd::Tr, amax::Tr
    ) where {T, Tr <: Real}
    m, n = size(A)
    small = floatmin(Tr) / eps(Tr); large = one(Tr) / small
    (amax == 0 || m == 0 || n == 0) && return 'N'
    dorow = !(rowcnd >= Tr(0.1) && amax >= small && amax <= large)
    docol = !(colcnd >= Tr(0.1))
    if dorow && docol
        @inbounds for j in 1:n, i in 1:m
            A[i, j] *= R[i] * C[j]
        end
        return 'B'
    elseif dorow
        @inbounds for j in 1:n, i in 1:m
            A[i, j] *= R[i]
        end
        return 'R'
    elseif docol
        @inbounds for j in 1:n, i in 1:m
            A[i, j] *= C[j]
        end
        return 'C'
    end
    return 'N'
end

# ── gerfs: iterative refinement of the solution X (columns), returning ferr, berr per RHS. `A` is the
# ORIGINAL (possibly-equilibrated) matrix; `AF`/`ipiv` its LU factors. `ainv_inf` = ‖op(A)⁻¹‖_∞ estimate. ──
function _gerfs!(
        trans::Char, A::AbstractMatrix{T}, AF::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        B::AbstractMatrix{T}, X::AbstractMatrix{T}, ferr::AbstractVector{Tr},
        berr::AbstractVector{Tr}, ainv_inf::Tr
    ) where {T, Tr <: Real}
    n = size(A, 1); nrhs = size(B, 2)
    epsm = eps(Tr) / 2; sfmin = floatmin(Tr)        # dlamch('Epsilon'): half the spacing of 1
    safe1 = (n + 1) * sfmin; safe2 = safe1 / epsm
    notran = trans == 'N'
    opel(i, k) = notran ? A[i, k] : (trans == 'T' ? A[k, i] : conj(A[k, i]))  # op(A)[i,k]
    # Arena borrows so gesvx!'s refinement step allocates nothing. All three are fully written per RHS
    # column before being read (r and wrk in the residual loop, dx by the getrs! solve), so reused bytes
    # carry nothing stale. `wrk` is REAL and now simply `borrow!(arn, Tr, n)` alongside the two
    # element-typed ones — the `_l3ws(real(T))` "different owner ⇒ cannot alias" argument is replaced by
    # disjoint byte ranges. Hoisted above `for j`/`for _iter`, where it already was.
    # ESCAPE AUDIT: `dx` goes into `_lu_solve_vec!` (trsv! + pivot swaps) and comes back; nothing here
    # retains a handle, and `_gerfs!` returns `ferr, berr` — the caller's own arrays.
    @scope arn begin
        r = borrow!(arn, T, n)
        wrk = borrow!(arn, Tr, n)
        dx = borrow!(arn, T, n)
        @inbounds for j in 1:nrhs
            x = view(X, :, j); b = view(B, :, j)
            lstres = Tr(3)
            # At most 5 corrections, as dgerfs (ITMAX); the residual is recomputed after the last one,
            # so berr[j], r and wrk always describe the x that is returned.
            ncorr = 0
            while true
                for i in 1:n                                  # r = b - op(A)·x  ; wrk = |b| + |op(A)|·|x|
                    acc = b[i]; w = abs(b[i])
                    for k in 1:n
                        aik = opel(i, k); acc -= aik * x[k]; w += abs(aik) * abs(x[k])
                    end
                    r[i] = acc; wrk[i] = w
                end
                s = zero(Tr)                                     # componentwise backward error
                for i in 1:n
                    s = wrk[i] > safe2 ? max(s, abs(r[i]) / wrk[i]) :
                        max(s, (abs(r[i]) + safe1) / (wrk[i] + safe1))
                end
                berr[j] = s
                (s <= epsm || s > lstres / 2 || ncorr >= 5) && break
                lstres = s; ncorr += 1
                for i in 1:n
                    dx[i] = r[i]
                end                  # solve op(A)·δx = r on the LU factors
                _lu_solve_vec!(trans, AF, ipiv, dx)
                for i in 1:n
                    x[i] += dx[i]
                end
            end
            # ferr: w_i = |r_i| + (n+1)·ε·(|op(A)||x|+|b|)_i ; ferr ≤ ‖op(A)⁻¹‖_∞·‖w‖_∞ / ‖x‖_∞. r/wrk hold
            # the residual and |b|+|op(A)||x| of the returned x.
            wmax = zero(Tr)
            for i in 1:n
                wv = abs(r[i]) + (n + 1) * epsm * wrk[i]
                wmax = max(wmax, wv)
            end
            xmax = zero(Tr); for i in 1:n
                xmax = max(xmax, abs(x[i]))
            end
            ferr[j] = xmax > 0 ? ainv_inf * wmax / xmax : ainv_inf * wmax
        end
        return ferr, berr
    end
end

# op(A)·δx = r on the LU factors (mirrors getrs_64_'s composition).
function _lu_solve_vec!(
        trans::Char, AF::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        d::AbstractVector{T}
    ) where {T}
    n = length(d)
    if trans == 'N'
        @inbounds for i in 1:n                               # P·r
            q = Int(ipiv[i]); (q != i) && ((d[i], d[q]) = (d[q], d[i]))
        end
        trsv!(AF, d; uplo = 'L', trans = 'N', diag = 'U')
        trsv!(AF, d; uplo = 'U', trans = 'N', diag = 'N')
    else
        trsv!(AF, d; uplo = 'U', trans = trans, diag = 'N')
        trsv!(AF, d; uplo = 'L', trans = trans, diag = 'U')
        @inbounds for i in n:-1:1
            q = Int(ipiv[i]); (q != i) && ((d[i], d[q]) = (d[q], d[i]))
        end
    end
    return d
end

_anorm1(A) = (
    m = size(A, 1); n = size(A, 2); v = zero(real(eltype(A)));
    @inbounds for j in 1:n
        s = zero(real(eltype(A))); for i in 1:m
            s += abs(A[i, j])
        end; v = max(v, s)
    end; v
)
_anorm_inf(A) = (
    m = size(A, 1); n = size(A, 2); v = zero(real(eltype(A)));
    @inbounds for i in 1:m
        s = zero(real(eltype(A))); for j in 1:n
            s += abs(A[i, j])
        end; v = max(v, s)
    end; v
)
_amax(A) = (
    v = zero(real(eltype(A))); @inbounds for a in A
        v = max(v, abs(a))
    end; v
)

"""
    gesvx!(fact, trans, A, AF, ipiv, equed, R, C, B, X, ferr, berr) -> (X, equed, rcond, ferr, berr, rpgf)
    gesvx!(fact, trans, A, AF, ipiv, equed, R, C, B) -> (X, equed, rcond, ferr, berr, rpgf)

Expert general solver (LAPACK `gesvx`). `fact ∈ {'F','N','E'}` (factored/notyet/equilibrate),
`trans ∈ {'N','T','C'}`. Optionally equilibrates (`equed`), LU-factors into `AF`/`ipiv`, solves,
iteratively refines, and returns error bounds + reciprocal condition number `rcond` and reciprocal
pivot growth `rpgf`. `A`, `AF`, `ipiv`, `R`, `C`, `B` may be modified in place. Generic over s/d/c/z.
Throws `SingularException(i)` if the factor U has U(i,i) exactly zero. A tiny `rcond` (below
`eps/2`, LAPACK's info = n+1) is not an error: X is computed and `rcond` reports it.

`equed`, `R` and `C` are read only for `fact = 'F'`; for `'N'` and `'E'` they are outputs and the
returned `equed` is `'N'` unless `'E'` scaled the matrix. `rcond` is for the matrix after
equilibration, in the 1-norm for `trans = 'N'` and the ∞-norm otherwise, as in `dgesvx`. Option
letters must be uppercase; any other letter throws `ArgumentError`.

The first form is the IN-PLACE one, mirroring `getrf!(A, ipiv)` / `gbtrf!(kl, ku, m, AB, ipiv)`: the
caller supplies X (n×nrhs), ferr and berr — Netlib's `DGESVX` OUT arguments — so the driver honours
its `!` and never allocates them. The second allocates the three and delegates.
"""
@gated function gesvx!(
        fact::Char, trans::Char, A::AbstractMatrix{T}, AF::AbstractMatrix{T},
        ipiv::AbstractVector{<:Integer}, equed::Char, R::AbstractVector{Tr},
        C::AbstractVector{Tr}, B::AbstractMatrix{T}, X::AbstractMatrix{T},
        ferr::AbstractVector{Tr}, berr::AbstractVector{Tr}
    ) where {T <: BlasFloat, Tr <: Real}
    Base.require_one_based_indexing(A, AF, ipiv, R, C, B, X, ferr, berr)
    X, equed, rcond, ferr, berr, rpgf, info =
        _gesvx_info!(fact, trans, A, AF, ipiv, equed, R, C, B, X, ferr, berr)
    info > 0 && throw(SingularException(info))
    return X, equed, rcond, ferr, berr, rpgf
end

# gesvx! plus dgesvx's `info` for an exact zero pivot U(i,i): info = i, with X, ferr and berr left
# unset, rcond = 0 and rpgf the reciprocal pivot growth of the first i columns, as in dgesvx. The
# C-ABI shims read it here so they can still return equed/R/C/AF/ipiv on that path.
function _gesvx_info!(
        fact::Char, trans::Char, A::AbstractMatrix{T}, AF::AbstractMatrix{T},
        ipiv::AbstractVector{<:Integer}, equed::Char, R::AbstractVector{Tr},
        C::AbstractVector{Tr}, B::AbstractMatrix{T}, X::AbstractMatrix{T},
        ferr::AbstractVector{Tr}, berr::AbstractVector{Tr}
    ) where {T <: BlasFloat, Tr <: Real}
    Base.require_one_based_indexing(A, AF, ipiv, R, C, B, X, ferr, berr)
    n = size(A, 1); nrhs = size(B, 2)
    size(A, 2) == n || throw(DimensionMismatch("gesvx!: A must be square"))
    size(AF) == (n, n) || throw(DimensionMismatch("gesvx!: size(AF) ≠ size(A)"))
    size(B, 1) == n || throw(DimensionMismatch("gesvx!: size(B,1) must equal n"))
    size(X) == (n, nrhs) || throw(DimensionMismatch("gesvx!: size(X) ≠ (size(A,1), size(B,2))"))
    length(ipiv) >= n || throw(DimensionMismatch("gesvx!: length(ipiv) < n"))
    length(R) >= n || throw(DimensionMismatch("gesvx!: length(R) < n"))
    length(C) >= n || throw(DimensionMismatch("gesvx!: length(C) < n"))
    length(ferr) >= nrhs || throw(DimensionMismatch("gesvx!: length(ferr) < size(B,2)"))
    length(berr) >= nrhs || throw(DimensionMismatch("gesvx!: length(berr) < size(B,2)"))
    (fact == 'F' || fact == 'N' || fact == 'E') ||
        throw(ArgumentError("gesvx!: fact must be 'F', 'N' or 'E'"))
    (trans == 'N' || trans == 'T' || trans == 'C') ||
        throw(ArgumentError("gesvx!: trans must be 'N', 'T' or 'C'"))
    # `equed`, `R` and `C` are inputs only for fact='F'; otherwise they are outputs, as in dgesvx.
    if fact == 'F'
        (equed == 'N' || equed == 'R' || equed == 'C' || equed == 'B') ||
            throw(ArgumentError("gesvx!: equed must be 'N', 'R', 'C' or 'B' when fact = 'F'"))
        _check_ipiv(:gesvx!, ipiv, n, n)
    else
        equed = 'N'
    end
    iszero(n) && return X, equed, one(Tr), ferr, berr, one(Tr), 0

    # 1) equilibrate (fact='E'): compute R,C, scale A, choose equed. An exactly zero row or column
    # leaves A unscaled (the factorization below then reports the singularity).
    rowcnd = one(Tr); colcnd = one(Tr)
    if fact == 'E'
        rowcnd, colcnd, amax, infequ = _geequ!(A, R, C)
        iszero(infequ) && (equed = _laqge!(A, R, C, rowcnd, colcnd, amax))
    end
    rowequ = equed == 'R' || equed == 'B'
    colequ = equed == 'C' || equed == 'B'
    if fact == 'F'                                    # caller's factors: recompute their condition
        rowequ && (rowcnd = _equ_cnd(R, n, :R))
        colequ && (colcnd = _equ_cnd(C, n, :C))
    end

    # 2) reciprocal pivot growth = maxabs(A) / maxabs(U) (LAPACK dgesvx work[1]).
    # 3) factor (fact='N' or 'E'): AF ← A, getrf!.
    if fact == 'N' || fact == 'E'
        @inbounds for j in 1:n, i in 1:n
            AF[i, j] = A[i, j]
        end
        _, _, info = getrf!(AF, ipiv)
        if info != 0                                   # dgesvx: U(info,info) is exactly zero
            umax = zero(Tr); @inbounds for j in 1:info, i in 1:j
                umax = max(umax, abs(AF[i, j]))
            end
            amx = zero(Tr); @inbounds for j in 1:info, i in 1:n
                amx = max(amx, abs(A[i, j]))
            end
            return X, equed, zero(Tr), ferr, berr, (iszero(umax) ? one(Tr) : amx / umax), info
        end
    end
    umax = zero(Tr); @inbounds for j in 1:n, i in 1:j
        umax = max(umax, abs(AF[i, j]))
    end
    amx = _amax(A)
    rpgf = umax == 0 ? one(Tr) : amx / umax

    # 4) scale B (row-equilibration for trans='N', col for trans≠'N').
    scaleB = notran = trans == 'N'
    if (notran && rowequ) || (!notran && colequ)
        f = notran ? R : C
        @inbounds for j in 1:nrhs, i in 1:n
            B[i, j] *= f[i]
        end
    end

    # 5) solve AF·X = B (X ← B, then triangular solves).
    @inbounds for j in 1:nrhs, i in 1:n
        X[i, j] = B[i, j]
    end
    if notran
        _laswp!(X, ipiv, 1, n, 1, nrhs)
        trsm!(X, AF; side = 'L', uplo = 'L', transA = 'N', diag = 'U', alpha = one(T))
        trsm!(X, AF; side = 'L', uplo = 'U', transA = 'N', diag = 'N', alpha = one(T))
    else
        trsm!(X, AF; side = 'L', uplo = 'U', transA = trans, diag = 'N', alpha = one(T))
        trsm!(X, AF; side = 'L', uplo = 'L', transA = trans, diag = 'U', alpha = one(T))
        @inbounds for i in n:-1:1
            q = Int(ipiv[i])
            (q != i) && (
                for j in 1:nrhs
                    (X[i, j], X[q, j]) = (X[q, j], X[i, j])
                end
            )
        end
    end

    # 6) rcond of the equilibrated matrix and ‖op(A)⁻¹‖_∞ for ferr. The system matrix is op(A):
    # trans='N' ⇒ rcond in the 1-norm and ‖A⁻¹‖_∞ for ferr; trans≠'N' ⇒ rcond in the ∞-norm and
    # ‖op(A)⁻¹‖_∞ = ‖A⁻¹‖₁ for ferr.
    a1 = _anorm1(A); ainf = _anorm_inf(A)
    rcond1 = gecon!(a1, AF, ipiv; norm = '1')
    rcondI = gecon!(ainf, AF, ipiv; norm = 'I')
    rcond = notran ? rcond1 : rcondI
    rcf = notran ? rcondI : rcond1
    nrmf = notran ? ainf : a1
    ainv_inf = (rcf > 0 && nrmf > 0) ? one(Tr) / (rcf * nrmf) : zero(Tr)

    # 7) iterative refinement → ferr, berr (on the equilibrated system).
    _gerfs!(trans, A, AF, ipiv, B, X, ferr, berr, ainv_inf)

    # 8) unscale X (col-equilibration for trans='N', row for trans≠'N'). ferr bounds the relative error
    # of the scaled solution; dividing by the condition of the scaling makes it hold for X.
    if (notran && colequ) || (!notran && rowequ)
        f = notran ? C : R
        cnd = notran ? colcnd : rowcnd
        @inbounds for j in 1:nrhs, i in 1:n
            X[i, j] *= f[i]
        end
        @inbounds for j in 1:nrhs
            ferr[j] /= cnd
        end
    end
    return X, equed, rcond, ferr, berr, rpgf, 0
end

# Convenience: allocate X/ferr/berr and delegate. The arity and the 6-tuple are load-bearing (the
# C-ABI shims in cabi_lapack3.jl destructure them).
@gated function gesvx!(
        fact::Char, trans::Char, A::AbstractMatrix{T}, AF::AbstractMatrix{T},
        ipiv::AbstractVector{<:Integer}, equed::Char, R::AbstractVector{Tr},
        C::AbstractVector{Tr}, B::AbstractMatrix{T}
    ) where {T <: BlasFloat, Tr <: Real}
    Base.require_one_based_indexing(A, AF, ipiv, R, C, B)
    n = size(A, 1); nrhs = size(B, 2)
    return gesvx!(
        fact, trans, A, AF, ipiv, equed, R, C, B, Matrix{T}(undef, n, nrhs),
        Vector{Tr}(undef, nrhs), Vector{Tr}(undef, nrhs)
    )
end
