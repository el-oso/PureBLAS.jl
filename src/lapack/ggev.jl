# LAPACK GENERALIZED nonsymmetric-eigen DRIVERS (`eigen(A,B)`/`eigvals(A,B)`/`schur(A,B)`): compose the
# validated QZ kernels (qz.jl gghrd!/hgeqz!, tgevc_gen.jl tgevc!) into the generalized eigensolver,
# mirroring Reference-LAPACK dggev/zggev (eigenvalues + right eigenvectors) and dgges/zgges (generalized
# Schur form + Schur vectors).
#
#   ggev pipeline: QR of B (geqrf!) → apply Qᴴ to A → reduce (A,R) to Hessenberg-triangular (gghrd!,
#                  accumulate Z) → QZ iteration (hgeqz!, Schur form + Z) → right eigenvectors (tgevc! 'B',
#                  back-transform with Z) → normalize (dggev max-|component| scaling).
#   gges pipeline: QR of B → apply Qᴴ to A → form Q_B into VSL → gghrd! (compq='V' into VSL, compz='I'
#                  into VSR) → hgeqz! ('S', accumulate both) → (S,P,α,β,VSL,VSR).
#
# The QR-of-B is a LEFT transform (Q_Bᴴ common to A and B), so it leaves the RIGHT eigenvectors of the
# pencil INVARIANT — for ggev (right vectors only) Q_B is NOT applied to the eigenvectors; only Z (from
# gghrd/hgeqz, applied inside tgevc howmny='B') back-transforms them. For gges the Schur left vectors DO
# carry Q_B (VSL = Q_B·Q_qz). Balancing (dggbal) is skipped (ilo=1, ihi=n) — correctness-first; the QZ
# kernels are norm-scaled internally. jobvl='V' (left eigenvectors) is unsupported (tgevc side='L' is a
# follow-up). Generic over T<:Number, scalar loops, trim-safe.

# geqrf!'s τ convention differs by type: real Float64 stores τ_stored = 1/τ_LAPACK (faer), complex stores
# τ_LAPACK directly (zlarfg). Convert to LAPACK convention (H_i = I − τ·v·vᴴ) for the explicit-Q build.
@inline _ggev_tauL(t::Real) = (isfinite(t) && !iszero(t)) ? one(t) / t : zero(t)
@inline _ggev_tauL(t::Complex) = t

# Form the explicit orthogonal/unitary factor Q = H_1·H_2·…·H_n (n×n) from geqrf!'s reflectors (essential
# part v_i in B[i+1:n, i], v_i[i]=1) and the LAPACK-convention τ. Correctness-first O(n³) accumulation.
function _ggev_formQ!(Q::AbstractMatrix{T}, B::AbstractMatrix{T}, tauL::AbstractVector{T}, n::Int) where {T <: Number}
    fill!(Q, zero(T))
    @inbounds for i in 1:n
        Q[i, i] = one(T)
    end
    @inbounds for i in n:-1:1
        τ = tauL[i]
        iszero(τ) && continue
        for c in 1:n                                       # H_i·Q[:,c] = Q[:,c] − τ·(vᴴ Q[:,c])·v
            s = Q[i, c]
            for r in (i + 1):n
                s += conj(B[r, i]) * Q[r, c]
            end
            s *= τ
            Q[i, c] -= s
            for r in (i + 1):n
                Q[r, c] -= s * B[r, i]
            end
        end
    end
    return Q
end

# QR of B, apply Qᴴ to A, and leave R in the upper triangle of B (strict-lower still holds reflectors,
# which gghrd! zeros). ct = conjugate-transpose char. `Qout`, when given, RECEIVES the explicit Q_B
# (gges!'s VSL); ggev! passes nothing, since the QR is a LEFT transform and leaves the right eigenvectors
# invariant. That out-parameter replaces the `return Q` the field-owned form had: under the arena Q is a
# borrow that dies with the scope, so the copy has to happen INSIDE it.
function _ggev_qrB!(
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, n::Int, ct::Char,
        Qout::Union{Nothing, AbstractMatrix{T}} = nothing
    ) where {T <: Number}
    # Arena borrows (arena.jl), not owned fields. Q and tmp stay SEPARATE borrows: the gemm! reads Q while
    # it writes tmp. No fill! on any of the four: geqrf! writes tau[1:min(m,n)] = tau[1:n] for the square B
    # this path always passes (qr.jl:467/480 → qr_unblocked!, which assigns tau[i] for every i in 1:k),
    # tauL is fully written by the loop below, `_ggev_formQ!` opens with its own fill!(Q, 0), and the gemm!
    # runs beta=0 over all of tmp. Exact `ld` (no `_odd_ld`): the fields these replace were plain
    # `_wsgrow` buffers with no anti-aliasing stride.
    # ESCAPE AUDIT: nothing outlives the scope. `tau` goes only to geqrf!, which writes it and returns.
    # `tauL`/`Q` go to `_ggev_formQ!` (above in this file — a scalar accumulation that writes Q, returns
    # it, and stores nothing anywhere). `Q`/`tmp` go to gemm! (blas3/gemm.jl), which packs into its own
    # workspace and retains neither operand. Both copyto!s run INSIDE the block, so the only things
    # crossing the closing `end` are the caller's own `A` and `Qout`.
    @scope arn begin
        tau = borrow!(arn, T, n)
        tauL = borrow!(arn, T, n)
        Q = borrow!(arn, T, n, n)
        tmp = borrow!(arn, T, n, n)
        geqrf!(B, tau)
        @inbounds for i in 1:n
            tauL[i] = _ggev_tauL(tau[i])
        end
        _ggev_formQ!(Q, B, tauL, n)
        gemm!(tmp, Q, A; transA = ct, transB = 'N', alpha = one(T), beta = zero(T))   # A := Qᴴ·A
        copyto!(A, tmp)
        isnothing(Qout) || copyto!(Qout, Q)
    end
    return nothing
end

# dggev eigenvector normalization (REAL, real-packed VR): scale each eigenvector so its largest-magnitude
# component (|·| for real λ; |re|+|im| jointly for a conjugate pair) is 1. alphai<0 marks the 2nd of a pair.
function _ggev_normalize_real!(VR::AbstractMatrix{R}, alphai::AbstractVector{R}, n::Int) where {R <: Real}
    ZERO = zero(R); smlnum = floatmin(R)
    jc = 1
    @inbounds while jc <= n
        if alphai[jc] < ZERO
            jc += 1; continue
        end
        temp = ZERO
        if iszero(alphai[jc])
            for jr in 1:n
                temp = max(temp, abs(VR[jr, jc]))
            end
            if temp >= smlnum
                t = one(R) / temp
                for jr in 1:n
                    VR[jr, jc] *= t
                end
            end
            jc += 1
        else
            for jr in 1:n
                temp = max(temp, abs(VR[jr, jc]) + abs(VR[jr, jc + 1]))
            end
            if temp >= smlnum
                t = one(R) / temp
                for jr in 1:n
                    VR[jr, jc] *= t; VR[jr, jc + 1] *= t
                end
            end
            jc += 2
        end
    end
    return VR
end

# zggev eigenvector normalization (COMPLEX): scale each column so its largest |component| is 1.
function _ggev_normalize_cmplx!(VR::AbstractMatrix{C}, n::Int) where {C <: Complex}
    R = real(C); smlnum = floatmin(R)
    @inbounds for jc in 1:n
        temp = zero(R)
        for jr in 1:n
            temp = max(temp, abs(real(VR[jr, jc])) + abs(imag(VR[jr, jc])))
        end
        if temp >= smlnum
            t = one(R) / temp
            for jr in 1:n
                VR[jr, jc] *= t
            end
        end
    end
    return VR
end

# The dggev/dgges INFO for a QZ status `h` (hgeqz!'s return): 1..n is passed on (eigenvalues h+1:n are
# valid), any other failure is n+1.
@inline _ggev_qzinfo(h::Int, n::Int) = iszero(h) ? 0 : (1 <= h <= n ? h : n + 1)

@noinline _ggev_throw_vec(op::Symbol, what::String, n::Int) =
    throw(DimensionMismatch(lazy"$op: $what must have length n=$n"))
@noinline _ggev_throw_job(op::Symbol, what::String, c::Char) =
    throw(ArgumentError(lazy"$op: $what must be 'N' or 'V', got '$c'"))

# ── ggev core (REAL), IN-PLACE: every output is caller-provided. A/B overwritten (Schur form). ─────────
# Returns the dggev INFO: 0, 1..n (QZ did not converge; alphar/alphai/beta[info+1:n] are valid), n+1 (other
# QZ failure) or n+2 (tgevc! failed). No eigenvectors are formed unless it is 0.
# `VR` doubles as the (unused) Q slot of gghrd!/hgeqz!: both take compq='N', under which `_qz_init_qz!`
# is a no-op and every Q write is guarded by `ilq`, so the argument is never touched.
function _ggev_core!(
        jobvl::Char, jobvr::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alphar::AbstractVector{T}, alphai::AbstractVector{T}, beta::AbstractVector{T},
        VL::AbstractMatrix{T}, VR::AbstractMatrix{T}
    ) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("ggev!: A and B must be square and the same size"))
    jobvl === 'N' || throw(ArgumentError("ggev!: jobvl must be 'N' (left eigenvectors are not implemented)"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("ggev!: jobvr must be 'N' or 'V'"))
    wantvr = jobvr === 'V'
    wantvr && _qz_square(:ggev!, "vr", VR, n)
    iszero(n) && return 0
    backA = _eig_scale!(A); backB = _eig_scale!(B)          # range scaling, as dggev (geev.jl)
    info = 0
    # `alphaC` is the COMPLEX eigenvalue staging a REAL pencil still needs (hgeqz! reports α complex for
    # both types), so the borrow is `Complex{T}`. No fill!: hgeqz! assigns alpha[i] for every i in 1:n on
    # every exit, before the split below reads it back.
    # ESCAPE AUDIT: `alphaC` reaches only hgeqz! (qz.jl), which writes it and returns; gghrd!/tgevc! never
    # see it and nothing stores it. The scope has to span the whole pipeline because hgeqz! is what fills
    # alphaC and the alphar/alphai split is what empties it — both are inside, so no handle crosses the
    # closing `end`. `_ggev_qrB!` opens its own nested scope, which is exactly what nesting is for.
    @scope arn begin
        alphaC = borrow!(arn, Complex{T}, n)
        fo = !isnothing(_dualV(T))                         # dual numbers: see `_qz_firstorder!` (qz.jl)
        fo || _ggev_qrB!(A, B, n, 'T')
        if fo
            info = _ggev_qzinfo(_gate(_qz_firstorder!, A, B, 1, n, true, alphaC, beta, VR, VR, false, wantvr)::Int, n)
            if wantvr && iszero(info) && !iszero(tgevc!('R', 'B', A, B, VL, VR))
                info = n + 2
            end
        elseif wantvr
            gghrd!('N', 'I', A, B, VR, VR)
            info = _ggev_qzinfo(hgeqz!('S', 'N', 'V', A, B, alphaC, beta, VR, VR), n)
            # tgevc! needs a Schur form, which a failed QZ iteration does not leave.
            if iszero(info) && !iszero(tgevc!('R', 'B', A, B, VL, VR))
                info = n + 2
            end
        else
            gghrd!('N', 'N', A, B, VR, VR)
            info = _ggev_qzinfo(hgeqz!('E', 'N', 'N', A, B, alphaC, beta, VR, VR), n)
        end
        @inbounds for i in 1:n
            alphar[i] = real(alphaC[i]); alphai[i] = imag(alphaC[i])
        end
    end
    _eig_unscale!(alphar, backA); _eig_unscale!(alphai, backA); _eig_unscale!(beta, backB)
    (wantvr && iszero(info)) && _ggev_normalize_real!(VR, alphai, n)
    return info
end

# Allocating form; returns `(alphar, alphai, beta, VR, info)` with `info` as `_ggev_core!` defines it.
function _ggev_run!(jobvl::Char, jobvr::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("ggev!: A and B must be square and the same size"))
    jobvl === 'N' || throw(ArgumentError("ggev!: jobvl must be 'N' (left eigenvectors are not implemented)"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("ggev!: jobvr must be 'N' or 'V'"))
    alphar = zeros(T, n); alphai = zeros(T, n); beta = zeros(T, n)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    info = _ggev_core!(jobvl, jobvr, A, B, alphar, alphai, beta, VR, VR)
    return alphar, alphai, beta, VR, info
end

# ── ggev core (COMPLEX), IN-PLACE. Same VR-as-dummy-Q argument and the same INFO as the real path. ─────
function _ggev_core!(
        jobvl::Char, jobvr::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alpha::AbstractVector{T}, beta::AbstractVector{T},
        VL::AbstractMatrix{T}, VR::AbstractMatrix{T}
    ) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("ggev!: A and B must be square and the same size"))
    jobvl === 'N' || throw(ArgumentError("ggev!: jobvl must be 'N' (left eigenvectors are not implemented)"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("ggev!: jobvr must be 'N' or 'V'"))
    wantvr = jobvr === 'V'
    wantvr && _qz_square(:ggev!, "vr", VR, n)
    iszero(n) && return 0
    backA = _eig_scale!(A); backB = _eig_scale!(B)          # range scaling, as zggev (geev.jl)
    info = 0
    fo = !isnothing(_dualV(real(T)))                       # dual numbers: see `_qz_firstorder!` (qz.jl)
    fo || _ggev_qrB!(A, B, n, 'C')
    if fo
        info = _ggev_qzinfo(_gate(_qz_firstorder!, A, B, 1, n, true, alpha, beta, VR, VR, false, wantvr)::Int, n)
        if wantvr && iszero(info)
            if iszero(tgevc!('R', 'B', A, B, VL, VR))
                _ggev_normalize_cmplx!(VR, n)
            else
                info = n + 2
            end
        end
    elseif wantvr
        gghrd!('N', 'I', A, B, VR, VR)
        info = _ggev_qzinfo(hgeqz!('S', 'N', 'V', A, B, alpha, beta, VR, VR), n)
        if iszero(info)
            if iszero(tgevc!('R', 'B', A, B, VL, VR))
                _ggev_normalize_cmplx!(VR, n)
            else
                info = n + 2
            end
        end
    else
        gghrd!('N', 'N', A, B, VR, VR)
        info = _ggev_qzinfo(hgeqz!('E', 'N', 'N', A, B, alpha, beta, VR, VR), n)
    end
    _eig_unscale!(alpha, backA); _eig_unscale!(beta, backB)
    return info
end

# Allocating form; returns `(alpha, beta, VR, info)`.
function _ggev_run!(jobvl::Char, jobvr::Char, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("ggev!: A and B must be square and the same size"))
    jobvl === 'N' || throw(ArgumentError("ggev!: jobvl must be 'N' (left eigenvectors are not implemented)"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("ggev!: jobvr must be 'N' or 'V'"))
    alpha = zeros(T, n); beta = zeros(T, n)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    info = _ggev_core!(jobvl, jobvr, A, B, alpha, beta, VR, VR)
    return alpha, beta, VR, info
end

# ── gges core (jobvsl='V', jobvsr='V'), IN-PLACE: Schur form S,P (A,B overwritten) + VSL,VSR. ──────────
# Returns the dgges INFO: 0, 1..n (QZ did not converge; (A,B) is not in Schur form, alpha/beta[info+1:n]
# are valid) or n+1 (other QZ failure).
function _gges_core!(
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, alpha::AbstractVector{<:Complex},
        beta::AbstractVector{T}, VSL::AbstractMatrix{T}, VSR::AbstractMatrix{T}
    ) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("gges!: A and B must be square and the same size"))
    _qz_square(:gges!, "vsl", VSL, n); _qz_square(:gges!, "vsr", VSR, n)
    iszero(n) && return 0
    backA = _eig_scale!(A); backB = _eig_scale!(B)          # range scaling, as dgges (geev.jl)
    isnothing(_dualV(T)) ||                                # dual numbers: see `_qz_firstorder!` (qz.jl)
        return _ggev_qzinfo(_gate(_qz_firstorder!, A, B, 1, n, true, alpha, beta, VSL, VSR, true, true)::Int, n)
    _ggev_qrB!(A, B, n, 'T', VSL)                          # VSL starts as Q_B, gghrd/hgeqz post-multiply Q
    gghrd!('V', 'I', A, B, VSL, VSR)
    info = _ggev_qzinfo(hgeqz!('S', 'V', 'V', A, B, alpha, beta, VSL, VSR), n)
    _eig_unscale!(A, backA); _eig_unscale!(B, backB)         # the generalized Schur forms S and P
    _eig_unscale!(alpha, backA); _eig_unscale!(beta, backB)
    return info
end

function _gges_core!(
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, alpha::AbstractVector{T},
        beta::AbstractVector{T}, VSL::AbstractMatrix{T}, VSR::AbstractMatrix{T}
    ) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("gges!: A and B must be square and the same size"))
    _qz_square(:gges!, "vsl", VSL, n); _qz_square(:gges!, "vsr", VSR, n)
    iszero(n) && return 0
    backA = _eig_scale!(A); backB = _eig_scale!(B)          # range scaling, as zgges (geev.jl)
    isnothing(_dualV(real(T))) ||                          # dual numbers: see `_qz_firstorder!` (qz.jl)
        return _ggev_qzinfo(_gate(_qz_firstorder!, A, B, 1, n, true, alpha, beta, VSL, VSR, true, true)::Int, n)
    _ggev_qrB!(A, B, n, 'C', VSL)                          # VSL starts as Q_B (see the real method above)
    gghrd!('V', 'I', A, B, VSL, VSR)
    info = _ggev_qzinfo(hgeqz!('S', 'V', 'V', A, B, alpha, beta, VSL, VSR), n)
    _eig_unscale!(A, backA); _eig_unscale!(B, backB)         # the generalized Schur forms S and P
    _eig_unscale!(alpha, backA); _eig_unscale!(beta, backB)
    return info
end

# Allocating forms; each returns `(A, B, alpha, beta, VSL, VSR, info)`.
function _gges_run!(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("gges!: A and B must be square and the same size"))
    beta = zeros(T, n)
    VSL = Matrix{T}(undef, n, n); VSR = Matrix{T}(undef, n, n)
    alphaC = Vector{Complex{T}}(undef, n)
    info = _gges_core!(A, B, alphaC, beta, VSL, VSR)
    return A, B, alphaC, beta, VSL, VSR, info
end

function _gges_run!(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n && size(B, 1) == n && size(B, 2) == n ||
        throw(DimensionMismatch("gges!: A and B must be square and the same size"))
    alpha = zeros(T, n); beta = zeros(T, n)
    VSL = Matrix{T}(undef, n, n); VSR = Matrix{T}(undef, n, n)
    info = _gges_core!(A, B, alpha, beta, VSL, VSR)
    return A, B, alpha, beta, VSL, VSR, info
end

# `vr`/`vsl`/`vsr` are WRITTEN by gghrd!/hgeqz!/tgevc! while A and B are still being READ and
# transformed, so an input passed as an output buffer is silent garbage rather than the netlib
# overwrite-in-place a caller might expect. `vsl === vsr` is equally fatal (gghrd! accumulates the LEFT
# rotations into VSL and the RIGHT ones into VSR simultaneously). ggev!'s `vl` is never referenced, so
# it is not checked.
@inline function _ggev_check_vr(A, B, VR)
    (Base.mightalias(VR, A) || Base.mightalias(VR, B)) && throw(ArgumentError("ggev!: vr must not alias A or B"))
    return nothing
end
@inline function _gges_check_alias(A, B, VL, VR)
    (Base.mightalias(VR, A) || Base.mightalias(VR, B)) && throw(ArgumentError("gges!: vsr must not alias A or B"))
    (Base.mightalias(VL, A) || Base.mightalias(VL, B)) && throw(ArgumentError("gges!: vsl must not alias A or B"))
    Base.mightalias(VL, VR) && throw(ArgumentError("gges!: vsl and vsr must be distinct"))
    return nothing
end
@inline function _gges_check_job(jobvsl::AbstractChar, jobvsr::AbstractChar)
    (jobvsl == 'N' || jobvsl == 'V') || _ggev_throw_job(:gges!, "jobvsl", Char(jobvsl))
    (jobvsr == 'N' || jobvsr == 'V') || _ggev_throw_job(:gges!, "jobvsr", Char(jobvsr))
    return nothing
end

"""
    ggev!(jobvl, jobvr, A, B) -> (alphar, alphai, beta, vl, vr)   [real]
    ggev!(jobvl, jobvr, A, B) -> (alpha, beta, vl, vr)             [complex]
    ggev!(jobvl, jobvr, A, B, alphar, alphai, beta, vl, vr)        [real, in-place]
    ggev!(jobvl, jobvr, A, B, alpha, beta, vl, vr)                 [complex, in-place]

Generalized eigenvalues and (optionally) right eigenvectors of the pencil `(A,B)` — `A·x = λ·B·x` with
`λ = α/β` (LAPACK dggev/zggev). `jobvr='V'` computes right eigenvectors into `vr`, `'N'` skips them.
`jobvl='V'` (left eigenvectors) is not implemented (throws). For real `A,B`, a complex-conjugate
eigenvalue pair occupies two consecutive `vr` columns as (real, imag) parts (LAPACK real convention).
`A` and `B` are overwritten. `vl` is always empty (left vectors unsupported).

The trailing-buffer form writes into the caller's `alphar`/`alphai`/`beta`/`vr` (`alpha`/`beta`/`vr` for
complex) and allocates nothing; `vl` is accepted and never referenced. It throws `DimensionMismatch`
unless the eigenvalue vectors have length n and, for `jobvr='V'`, `vr` is n×n, and `ArgumentError` if
`vr` aliases `A` or `B` or the eigenvalue vectors alias one another.

Throws `LAPACKException(info)`, as `LinearAlgebra.LAPACK.ggev!` does, when the computation fails:
`1 ≤ info ≤ n` if the QZ iteration did not converge, `n+1` or `n+2` for the other failures of dggev.
The eigenvalue buffers and `vr` then hold no result.

For a dual element type, real or complex (ForwardDiff, nested or not), the values go through the same
computation and the partials of `α/β` and of `vr` are the derivatives. `LAPACKException(info)` with
`1 ≤ info ≤ n` is then also thrown when a repeated eigenvalue has no derivative (its partials couple the
repeated blocks beyond rounding error). For a complex-conjugate pair `beta` has no partials.
"""
@gated function ggev!(jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Real}
    Base.require_one_based_indexing(A, B)
    alphar, alphai, beta, VR, info = _ggev_run!(Char(jobvl), Char(jobvr), A, B)
    iszero(info) || throw(LAPACKException(info))
    return alphar, alphai, beta, Matrix{T}(undef, size(A, 1), 0), VR
end
@gated function ggev!(jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Complex}
    Base.require_one_based_indexing(A, B)
    alpha, beta, VR, info = _ggev_run!(Char(jobvl), Char(jobvr), A, B)
    iszero(info) || throw(LAPACKException(info))
    return alpha, beta, Matrix{T}(undef, size(A, 1), 0), VR
end

@gated function ggev!(
        jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alphar::AbstractVector{T}, alphai::AbstractVector{T}, beta::AbstractVector{T},
        vl::AbstractMatrix{T}, vr::AbstractMatrix{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(A, B, alphar, alphai, beta, vl, vr)
    _ggev_check_vr(A, B, vr)
    n = size(A, 1)
    (length(alphar) == n && length(alphai) == n && length(beta) == n) ||
        _ggev_throw_vec(:ggev!, "alphar, alphai and beta", n)
    (Base.mightalias(alphar, alphai) || Base.mightalias(alphar, beta) || Base.mightalias(alphai, beta)) &&
        throw(ArgumentError("ggev!: alphar, alphai and beta must be distinct"))
    info = _ggev_core!(Char(jobvl), Char(jobvr), A, B, alphar, alphai, beta, vl, vr)
    iszero(info) || throw(LAPACKException(info))
    return alphar, alphai, beta, vl, vr
end
@gated function ggev!(
        jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alpha::AbstractVector{T}, beta::AbstractVector{T},
        vl::AbstractMatrix{T}, vr::AbstractMatrix{T}
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, B, alpha, beta, vl, vr)
    _ggev_check_vr(A, B, vr)
    n = size(A, 1)
    (length(alpha) == n && length(beta) == n) || _ggev_throw_vec(:ggev!, "alpha and beta", n)
    Base.mightalias(alpha, beta) && throw(ArgumentError("ggev!: alpha and beta must be distinct"))
    info = _ggev_core!(Char(jobvl), Char(jobvr), A, B, alpha, beta, vl, vr)
    iszero(info) || throw(LAPACKException(info))
    return alpha, beta, vl, vr
end

"""
    gges!(jobvsl, jobvsr, A, B) -> (A, B, alpha, beta, vsl, vsr)
    gges!(jobvsl, jobvsr, A, B, alpha, beta, vsl, vsr)   [in-place]

Generalized Schur decomposition of the pencil `(A,B)` (LAPACK dgges/zgges): `A`→`S`, `B`→`P` (generalized
Schur form, `A₀ = vsl·S·vsrᴴ`, `B₀ = vsl·P·vsrᴴ`), `alpha`/`beta` the generalized eigenvalues (`λ=α/β`,
`alpha` complex), and the Schur vectors `vsl`/`vsr`. `jobvsl`/`jobvsr` must be `'V'` or `'N'` (anything
else throws `ArgumentError`); both sets of vectors are computed for either letter, `'V'` being what
`schur(A,B)` requests. `A` and `B` are overwritten.

The trailing-buffer form writes into the caller's `alpha`/`beta`/`vsl`/`vsr` and allocates nothing. It
throws `DimensionMismatch` unless `alpha`/`beta` have length n and `vsl`/`vsr` are n×n, and
`ArgumentError` if `vsl`/`vsr` alias `A`, `B` or each other.

Throws `LAPACKException(info)`, as `LinearAlgebra.LAPACK.gges!` does, when the QZ iteration fails
(`1 ≤ info ≤ n`: no convergence, `n+1`: other failure); `A`, `B` are then not in Schur form. For a dual
element type it is also thrown, with `1 ≤ info ≤ n`, when a repeated eigenvalue has no derivative; in a
2×2 block of a real dual `S`, `P` is diagonal in value and upper triangular in the partials.
"""
@gated function gges!(jobvsl::AbstractChar, jobvsr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Real}
    Base.require_one_based_indexing(A, B)
    _gges_check_job(jobvsl, jobvsr)
    S, P, alphaC, beta, VSL, VSR, info = _gges_run!(A, B)
    iszero(info) || throw(LAPACKException(info))
    return S, P, alphaC, beta, VSL, VSR
end
@gated function gges!(jobvsl::AbstractChar, jobvsr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T <: Complex}
    Base.require_one_based_indexing(A, B)
    _gges_check_job(jobvsl, jobvsr)
    S, P, alpha, beta, VSL, VSR, info = _gges_run!(A, B)
    iszero(info) || throw(LAPACKException(info))
    return S, P, alpha, beta, VSL, VSR
end

@gated function gges!(
        jobvsl::AbstractChar, jobvsr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alpha::AbstractVector{<:Complex}, beta::AbstractVector{T},
        vsl::AbstractMatrix{T}, vsr::AbstractMatrix{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(A, B, alpha, beta, vsl, vsr)
    _gges_check_job(jobvsl, jobvsr)
    _gges_check_alias(A, B, vsl, vsr)
    n = size(A, 1)
    (length(alpha) == n && length(beta) == n) || _ggev_throw_vec(:gges!, "alpha and beta", n)
    info = _gges_core!(A, B, alpha, beta, vsl, vsr)
    iszero(info) || throw(LAPACKException(info))
    return A, B, alpha, beta, vsl, vsr
end
@gated function gges!(
        jobvsl::AbstractChar, jobvsr::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        alpha::AbstractVector{T}, beta::AbstractVector{T},
        vsl::AbstractMatrix{T}, vsr::AbstractMatrix{T}
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, B, alpha, beta, vsl, vsr)
    _gges_check_job(jobvsl, jobvsr)
    _gges_check_alias(A, B, vsl, vsr)
    n = size(A, 1)
    (length(alpha) == n && length(beta) == n) || _ggev_throw_vec(:gges!, "alpha and beta", n)
    Base.mightalias(alpha, beta) && throw(ArgumentError("gges!: alpha and beta must be distinct"))
    info = _gges_core!(A, B, alpha, beta, vsl, vsr)
    iszero(info) || throw(LAPACKException(info))
    return A, B, alpha, beta, vsl, vsr
end
