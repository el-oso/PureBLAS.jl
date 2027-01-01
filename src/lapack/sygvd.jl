# Generalized symmetric/Hermitian-definite eigensolver (LAPACK dsygvd / zhegvd + dsygst / zhegst).
# Solves one of three generalized problems with A symmetric/Hermitian and B symmetric/Hermitian
# POSITIVE-DEFINITE:
#   itype 1:  A·x = λ·B·x
#   itype 2:  A·B·x = λ·x
#   itype 3:  B·A·x = λ·x
#
# This COMPOSES already-validated PureBLAS kernels — it introduces no new math:
#   potrf!(B)             → B = L·Lᴴ  (uplo 'L')  or  B = Uᴴ·U  (uplo 'U')
#   trsm!/trmm! (L3)      → sygst/hegst two-sided reduction to a standard problem C·y = λ·y
#   _syev!/_heev!         → the standard symmetric/Hermitian eigensolver (eigen.jl)
#   trsm!/trmm! (L3)      → back-transform eigenvectors y → x
#
# Reduction (LAPACK dsygst, two-sided triangular solve/mult; C returned in A):
#   itype 1, uplo 'L':  C = L⁻¹·A·L⁻ᴴ        itype 1, uplo 'U':  C = U⁻ᴴ·A·U⁻¹
#   itype 2/3, uplo 'L': C = Lᴴ·A·L          itype 2/3, uplo 'U': C = U·A·Uᴴ
# We run the reduction on the FULL (symmetrized) A rather than dsygs2's one-triangle column
# recurrence — mathematically identical (A symmetric ⇒ C symmetric), two BLAS-3 calls, reuses
# the fastest trsm/trmm paths. _syev!/_heev! then reads one triangle of C as usual.
#
# Back-transform of eigenvectors (LAPACK dsygv/zhegv — NOTE the grouping):
#   itype 1 OR 2:  x = trsm  (uplo 'U' ⇒ solve U·X=Y ; uplo 'L' ⇒ solve Lᴴ·X=Y)
#   itype 3:       x = trmm  (uplo 'U' ⇒ X = Uᴴ·Y     ; uplo 'L' ⇒ X = L·Y)
# (itype 2 back-transforms with trsm like itype 1, NOT with trmm like itype 3 — see report.)
# Eigenvectors then satisfy the generalized B-orthonormality Xᴴ·B·X = I.
#
# Generic over Float64/Float32/ComplexF64/ComplexF32 (trim-safe, SIMD via the composed kernels).

# Fill the non-`uplo` triangle from the `uplo` triangle so the two-sided trsm/trmm see a full
# symmetric/Hermitian A. For complex, the mirrored entries are conjugated and the diagonal is
# realified (LAPACK ignores the imaginary part of a Hermitian diagonal).
function _gvd_symmetrize!(A::AbstractMatrix{T}, uplo::Char) where {T <: Number}
    n = size(A, 1)
    cplx = T <: Complex
    @inbounds if uplo == 'L'
        for j in 1:n
            cplx && (A[j, j] = T(real(A[j, j])))
            for i in (j + 1):n
                A[j, i] = cplx ? conj(A[i, j]) : A[i, j]
            end
        end
    else
        for j in 1:n
            cplx && (A[j, j] = T(real(A[j, j])))
            for i in (j + 1):n
                A[i, j] = cplx ? conj(A[j, i]) : A[j, i]
            end
        end
    end
    return A
end

# Two-sided reduction of the generalized problem to a standard one, C := reduction(A), in place in A.
# Split out so the allocating and in-place entries share ONE copy (see the table at the top of the file).
function _gvd_reduce!(itype::Integer, uplo::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T}, ct::Char) where {T <: Number}
    if itype == 1
        if uplo == 'L'                                    # C = L⁻¹·A·L⁻ᴴ
            trsm!(A, B; side = 'L', uplo = 'L', transA = 'N', diag = 'N')
            trsm!(A, B; side = 'R', uplo = 'L', transA = ct, diag = 'N')
        else                                              # C = U⁻ᴴ·A·U⁻¹
            trsm!(A, B; side = 'L', uplo = 'U', transA = ct, diag = 'N')
            trsm!(A, B; side = 'R', uplo = 'U', transA = 'N', diag = 'N')
        end
    else                                                  # itype 2 or 3 share the reduction
        if uplo == 'L'                                    # C = Lᴴ·A·L
            trmm!(A, B; side = 'L', uplo = 'L', transA = ct, diag = 'N')
            trmm!(A, B; side = 'R', uplo = 'L', transA = 'N', diag = 'N')
        else                                              # C = U·A·Uᴴ
            trmm!(A, B; side = 'L', uplo = 'U', transA = 'N', diag = 'N')
            trmm!(A, B; side = 'R', uplo = 'U', transA = ct, diag = 'N')
        end
    end
    return A
end

# Back-transform eigenvectors of C (in Z) into generalized eigenvectors X (LAPACK dsygv/zhegv).
function _gvd_backtransform!(itype::Integer, uplo::Char, Z::AbstractMatrix{T}, B::AbstractMatrix{T}, ct::Char) where {T <: Number}
    if itype == 1 || itype == 2                           # x = inv(L)ᴴ·y  or  inv(U)·y  (trsm)
        trsm!(Z, B; side = 'L', uplo = uplo, transA = (uplo == 'U' ? 'N' : ct), diag = 'N')
    else                                                  # itype 3: x = L·y  or  Uᴴ·y  (trmm)
        trmm!(Z, B; side = 'L', uplo = uplo, transA = (uplo == 'U' ? ct : 'N'), diag = 'N')
    end
    return Z
end

# dsygvd's `info` as the exception of the native entries. 1..n is the standard eigensolver's (the
# tridiagonal iteration did not converge), raised as `LAPACKException(info)` as
# `LinearAlgebra.LAPACK.sygvd!` does: the eigenvalues are not valid. n + i means the leading minor of
# order i of B is not positive definite: `PosDefException(i)`.
@noinline _gvd_throw_info(info::Int, n::Int) =
    info > n ? throw(PosDefException(info - n)) : throw(LAPACKException(info))
@inline _gvd_chkinfo(info::Int, n::Int) = info > 0 ? _gvd_throw_info(info, n) : nothing

# ── Owned scratch for the in-place entries ──────────────────────────────────────────────────────
# Deliberately NOT more fields on `L3Workspace` (178 and counting): four buffers, one algorithm, one
# file. `Zr` is only grown on the complex path — the real path leaves it empty and uses `Z` alone.
# GKH ownership: const owner per element type, resolved at compile time.
mutable struct _GVDWork{T, R}
    n::Int
    e::Vector{R}; tau::Vector{T}; Zr::Matrix{R}; Z::Matrix{T}
end
_GVDWork{T, R}() where {T, R} =
    _GVDWork{T, R}(0, R[], T[], Matrix{R}(undef, 0, 0), Matrix{T}(undef, 0, 0))

@noinline function _gvd_grow!(ws::_GVDWork{T, R}, n::Int) where {T, R}
    ws.n >= n && return ws
    m = max(n, 1)
    ws.e = Vector{R}(undef, m); ws.tau = Vector{T}(undef, m)
    ws.Z = Matrix{T}(undef, m, m)
    T <: Complex && (ws.Zr = Matrix{R}(undef, m, m))
    ws.n = m
    return ws
end

# One workspace per thread (written during the call) — see `_l3ws`.
const _GVDWS_F64 = Base.OncePerTask{_GVDWork{Float64, Float64}}(_GVDWork{Float64, Float64})
const _GVDWS_F32 = Base.OncePerTask{_GVDWork{Float32, Float32}}(_GVDWork{Float32, Float32})
const _GVDWS_C64 = Base.OncePerTask{_GVDWork{ComplexF64, Float64}}(_GVDWork{ComplexF64, Float64})
const _GVDWS_C32 = Base.OncePerTask{_GVDWork{ComplexF32, Float32}}(_GVDWork{ComplexF32, Float32})
@inline _gvdws(::Type{Float64}) = _opt(_GVDWS_F64)
@inline _gvdws(::Type{Float32}) = _opt(_GVDWS_F32)
@inline _gvdws(::Type{ComplexF64}) = _opt(_GVDWS_C64)
@inline _gvdws(::Type{ComplexF32}) = _opt(_GVDWS_C32)

# Shared validation for every gvd entry.
@inline function _gvd_check(itype, jobz, uplo, A, B)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("gvd!: A must be square"))
    (size(B, 1) == size(B, 2) == n) || throw(DimensionMismatch("gvd!: B must be square, same size as A"))
    (itype == 1 || itype == 2 || itype == 3) || throw(ArgumentError("gvd!: itype must be 1, 2 or 3"))
    (jobz == 'N' || jobz == 'V') || throw(ArgumentError("gvd!: jobz must be 'N' or 'V'"))
    (uplo == 'U' || uplo == 'L') || throw(ArgumentError("gvd!: uplo must be 'U' or 'L'"))
    return n
end

# ── Public API ──────────────────────────────────────────────────────────────────────────────────
# sygvd!(itype, jobz, uplo, A, B) — REAL generalized symmetric-definite eigensolver.
# hegvd!(itype, jobz, uplo, A, B) — COMPLEX generalized Hermitian-definite eigensolver.
# A, B are overwritten (A → eigenvectors for jobz='V'; B → its Cholesky factor). Returns
# (w, A) for jobz='V' or (w,) for jobz='N'; w ascending, length n.
@gated function sygvd!(
        itype::Integer, jobz::Char, uplo::Char,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(A, B)
    w = Vector{T}(undef, size(A, 1))
    sygvd!(itype, jobz, uplo, A, B, w)
    return jobz == 'V' ? (w, A) : (w,)
end

@gated function hegvd!(
        itype::Integer, jobz::Char, uplo::Char,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, B)
    w = Vector{real(T)}(undef, size(A, 1))
    hegvd!(itype, jobz, uplo, A, B, w)
    return jobz == 'V' ? (w, A) : (w,)
end

# ── In-place entries — THE contracted arity ─────────────────────────────────────────────────────
# The 5-argument forms above return `(w,)` at jobz='N' and `(w, A)` at 'V': a Union whose ARITY depends
# on a runtime Char, so it can never infer concretely and can never carry a strict contract, however
# little it allocates. These take the eigenvalue vector from the caller and always return `A`
# (::AbstractMatrix), which is concrete — and with the `_EDCWork`/`_GVDWork` buffers behind them they
# are 0-alloc. `w` receives the ascending eigenvalues; at jobz='V' `A` receives the generalized
# eigenvectors, at 'N' `A` is destroyed (as LAPACK's own dsygvd/zhegvd leave it).
@gated function sygvd!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, w::AbstractVector{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(A, B, w)
    n = _gvd_check(itype, jobz, uplo, A, B)
    length(w) >= n || throw(DimensionMismatch("sygvd!: length(w) < n"))
    Base.mightalias(w, A) && throw(ArgumentError("sygvd!: `w` must not alias `A`"))
    _gvd_chkinfo(_sygvd_info!(itype, jobz, uplo, A, B, w), n)
    return A
end
# Returns dsygvd's `info`; see `_gvd_throw_info`.
function _sygvd_info!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, w::AbstractVector{T}
    ) where {T <: Real}
    n = size(A, 1)
    f = _pcall(_potrf_info!, B, uplo != 'L')               # B in pointer form, as `potrf!` factors it
    iszero(f) || return n + f
    iszero(n) && return 0
    _gvd_symmetrize!(A, uplo)
    _gvd_reduce!(itype, uplo, A, B, 'T')
    if T <: BlasReal
        ws = _gvdws(T); _gvd_grow!(ws, n)
        return _gvd_solve!(itype, jobz, uplo, A, B, view(w, 1:n), view(ws.e, 1:max(n - 1, 1)), view(ws.tau, 1:max(n - 1, 1)), view(ws.Z, 1:n, 1:n))
    else                                                  # an open set of types has no pool of its own
        @scope arn begin
            e = borrow!(arn, T, max(n - 1, 1)); tau = borrow!(arn, T, max(n - 1, 1)); Z = borrow!(arn, T, n, n)
            return _gvd_solve!(itype, jobz, uplo, A, B, view(w, 1:n), e, tau, Z)
        end
    end
end
# Eigensolve of the reduced problem and back-transform, with the scratch supplied.
function _gvd_solve!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        w::AbstractVector{T}, e::AbstractVector{T}, tau::AbstractVector{T}, Z::AbstractMatrix{T}
    ) where {T <: Real}
    # A dual pair is solved in planes, which needs no dual e and tau.
    info = Int(_pairT(T) ? _syev_pair!(Char(jobz), Char(uplo), A, w, Z) : _syev_core!(jobz, uplo, A, w, e, tau, Z))
    (info > 0 || jobz != 'V') && return info
    _gvd_backtransform!(itype, uplo, Z, B, 'T')
    # Elementwise: `copyto!` from a view first tests for shared memory, and its copy allocates.
    for j in axes(Z, 2), i in axes(Z, 1)
        A[i, j] = Z[i, j]
    end
    return 0
end

@gated function hegvd!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, w::AbstractVector{R}
    ) where {T <: Complex, R <: Real}
    Base.require_one_based_indexing(A, B, w)
    n = _gvd_check(itype, jobz, uplo, A, B)
    length(w) >= n || throw(DimensionMismatch("hegvd!: length(w) < n"))
    _gvd_chkinfo(_hegvd_info!(itype, jobz, uplo, A, B, w), n)
    return A
end
# Returns zhegvd's `info`; see `_gvd_throw_info`.
function _hegvd_info!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, w::AbstractVector{R}
    ) where {T <: Complex, R <: Real}
    n = size(A, 1)
    f = _pcall(_potrf_info!, B, uplo != 'L')               # B in pointer form, as `potrf!` factors it
    iszero(f) || return n + f
    iszero(n) && return 0
    _gvd_symmetrize!(A, uplo)
    _gvd_reduce!(itype, uplo, A, B, 'C')
    if T <: BlasComplex
        ws = _gvdws(T); _gvd_grow!(ws, n)
        return _gvd_solve!(itype, jobz, uplo, A, B, view(w, 1:n), view(ws.e, 1:max(n - 1, 1)), view(ws.tau, 1:max(n - 1, 1)), view(ws.Zr, 1:n, 1:n), view(ws.Z, 1:n, 1:n))
    else
        @scope arn begin
            e = borrow!(arn, R, max(n - 1, 1)); tau = borrow!(arn, T, max(n - 1, 1))
            Zr = borrow!(arn, R, n, n); Z = borrow!(arn, T, n, n)
            return _gvd_solve!(itype, jobz, uplo, A, B, view(w, 1:n), e, tau, Zr, Z)
        end
    end
end
function _gvd_solve!(
        itype::Integer, jobz::AbstractChar, uplo::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        w::AbstractVector{R}, e::AbstractVector{R}, tau::AbstractVector{T}, Zr::AbstractMatrix{R}, Z::AbstractMatrix{T}
    ) where {T <: Complex, R <: Real}
    info = Int(_heev_core!(jobz, uplo, A, w, e, tau, Zr, Z))
    (info > 0 || jobz != 'V') && return info
    _gvd_backtransform!(itype, uplo, Z, B, 'C')
    # Elementwise: `copyto!` from a view first tests for shared memory, and its copy allocates.
    for j in axes(Z, 2), i in axes(Z, 1)
        A[i, j] = Z[i, j]
    end
    return 0
end
