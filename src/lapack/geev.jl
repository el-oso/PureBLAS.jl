# LAPACK nonsymmetric-eigen DRIVERS (`eigen(A)`/`eigvals(A)`/`schur(A)`): compose the validated
# reduction/Schur/eigenvector kernels into the general eigensolver, mirroring Reference-LAPACK
# dgeev/zgeev (eigenvalues + right eigenvectors) and dgees/zgees (Schur form + Schur vectors).
#
#   geev pipeline: gebal (balance) → gehrd (Hessenberg) → orghr (Q) → hseqr (Schur T + vectors)
#                  → trevc (right eigenvectors of the BALANCED matrix) → gebak (undo balance) → normalize.
#   gees pipeline: gebal(job='P', permute-only so Z stays orthogonal) → gehrd → orghr → hseqr → gebak('P').
#
# `gebak!` (LAPACK dgebak/zgebak) is the inverse of gebal's row/col transforms applied to the eigen/Schur
# vectors — implemented here (it had no home yet). The final eigenvector normalization copies dgeev/zgeev
# exactly (unit 2-norm, largest-magnitude component made real; the real-packed conjugate-pair (re,im)
# two-column layout for real A). Generic over T<:Number, scalar loops, trim-safe. Left eigenvectors
# (jobvl='V') route to trevc side='L' which is a documented follow-up — jobvl='V' is rejected here.

# ── DGEBAK / ZGEBAK — undo gebal's permutation + diagonal scaling on the eigen/Schur vectors ──────────
# `job` matches the gebal! job used ('N'/'P'/'S'/'B'); `side='R'` (right vectors). `scale` is gebal!'s
# output: permutation indices in scale[1:ilo-1] & scale[ihi+1:n], diagonal scale factors in scale[ilo:ihi].
# Transcribed from dgebak.f: backward scaling (rows ilo:ihi) then backward permutation (reverse order).
function gebak!(
        job::AbstractChar, side::AbstractChar, ilo::Integer, ihi::Integer,
        scale::AbstractVector{<:Real}, V::AbstractMatrix{T}
    ) where {T <: Number}
    Base.require_one_based_indexing(scale, V)
    (job === 'N' || job === 'P' || job === 'S' || job === 'B') ||
        throw(ArgumentError("gebak!: job must be one of N/P/S/B"))
    (side === 'R' || side === 'L') || throw(ArgumentError("gebak!: side must be 'R' or 'L'"))
    n, m = size(V)
    m == 0 && return V
    job === 'N' && return V
    lo = Int(ilo); hi = Int(ihi)
    rightv = side === 'R'
    # backward balance (scaling) — skipped when ilo == ihi (no scaled block)
    if (job === 'S' || job === 'B') && lo != hi
        @inbounds for i in lo:hi
            s = rightv ? scale[i] : inv(scale[i])
            for j in 1:m
                V[i, j] *= s
            end
        end
    end
    # backward permutation (applies to both sides identically — the swaps are orthogonal)
    if job === 'P' || job === 'B'
        @inbounds for ii in 1:n
            i = ii
            (i >= lo && i <= hi) && continue
            i < lo && (i = lo - ii)
            k = round(Int, scale[i])
            k == i && continue
            for j in 1:m
                V[i, j], V[k, j] = V[k, j], V[i, j]
            end
        end
    end
    return V
end

# Zero gehrd's reflector storage (A[i+2:ihi, i]) so the matrix is a CLEAN upper-Hessenberg for hseqr.
# hseqr/dlahqr only clears a 2-wide sub-band of trash; reflectors of length > 2 (columns whose reduction
# spans ≥ 4 rows) leave garbage below that band which corrupts the Schur form/vectors. Q must already be
# formed (orghr reads these reflectors) — here A's own copy is scrubbed after that.
@inline function _geev_clear_hess!(A::AbstractMatrix{T}, ilo::Int, ihi::Int) where {T <: Number}
    @inbounds for i in ilo:(ihi - 1)
        for r in (i + 2):ihi
            A[r, i] = zero(T)
        end
    end
    return A
end

# 1-norm (max absolute column sum) of the balanced matrix — DLANGE('1'), used for geevx's ABNRM output.
@inline function _geev_lange1(A::AbstractMatrix{T}) where {T <: Number}
    R = real(T); m = size(A, 1); n = size(A, 2); best = zero(R)
    @inbounds for j in 1:n
        s = zero(R)
        for i in 1:m
            s += abs(A[i, j])
        end
        s > best && (best = s)
    end
    return best
end

# lassq-style Euclidean norm of column j (rows 1:n) — DNRM2/DZNRM2, overflow/underflow safe (req#6).
@inline function _geev_colnrm2(V::AbstractMatrix{T}, j::Int, n::Int) where {T <: Number}
    R = real(T); scl = zero(R); ssq = one(R); nz = false
    @inbounds for k in 1:n
        x = V[k, j]
        if !iszero(x)
            nz = true; ax = abs(x)
            if scl < ax
                ssq = one(R) + ssq * (scl / ax)^2; scl = ax
            else
                ssq += (ax / scl)^2
            end
        end
    end
    return nz ? scl * sqrt(ssq) : zero(R)
end

# dgeev final normalization (REAL, real-packed VR): unit 2-norm + largest component made real. A real
# eigenvalue owns one real column; a complex-conjugate pair owns columns (i,i+1) as (re,im) with
# v = VR[:,i] ± i·VR[:,i+1] — normalize the pair jointly and rotate so its largest |v| entry is real.
function _geev_normalize_real!(VR::AbstractMatrix{R}, wi::AbstractVector{R}, n::Int) where {R <: Real}
    ZERO = zero(R); ONE = one(R)
    i = 1
    @inbounds while i <= n
        if iszero(wi[i])
            s = _geev_colnrm2(VR, i, n)
            if !iszero(s)
                g = ONE / s
                for k in 1:n
                    VR[k, i] *= g
                end
            end
            i += 1
        else
            # complex-conjugate pair at columns i, i+1 (wi[i] > 0 first by hseqr ordering)
            s = hypot(_geev_colnrm2(VR, i, n), _geev_colnrm2(VR, i + 1, n))
            if !iszero(s)
                g = ONE / s
                for k in 1:n
                    VR[k, i] *= g; VR[k, i + 1] *= g
                end
            end
            kmax = 1; best = VR[1, i]^2 + VR[1, i + 1]^2
            for k in 2:n
                v = VR[k, i]^2 + VR[k, i + 1]^2
                v > best && (best = v; kmax = k)
            end
            f = VR[kmax, i]; g2 = VR[kmax, i + 1]; r = hypot(f, g2)
            if !iszero(r)
                cs = f / r; sn = g2 / r
                for k in 1:n
                    t = VR[k, i]; u = VR[k, i + 1]
                    VR[k, i] = cs * t + sn * u
                    VR[k, i + 1] = cs * u - sn * t
                end
            end
            VR[kmax, i + 1] = ZERO
            i += 2
        end
    end
    return VR
end

# zgeev final normalization (COMPLEX): unit 2-norm, then multiply by conj/|·| of the largest component
# so that component becomes real positive.
function _geev_normalize_cmplx!(VR::AbstractMatrix{C}, n::Int) where {C <: Complex}
    R = real(C)
    @inbounds for i in 1:n
        s = _geev_colnrm2(VR, i, n)
        if !iszero(s)
            g = one(R) / s
            for k in 1:n
                VR[k, i] *= g
            end
        end
        kmax = 1; best = abs2(VR[1, i])
        for k in 2:n
            v = abs2(VR[k, i]); v > best && (best = v; kmax = k)
        end
        d = VR[kmax, i]; ad = abs(d)
        if !iszero(ad)
            t = conj(d) / ad
            for k in 1:n
                VR[k, i] *= t
            end
            VR[kmax, i] = Complex(real(VR[kmax, i]), zero(R))
        end
    end
    return VR
end

# ── Range scaling (dgeev/dgees/dggev/dgges) ──────────────────────────────────────────────────────────────
# The Hessenberg/QZ reductions lose the eigenvalues when every entry of A is near underflow (the
# Householder and Givens arithmetic flushes to zero) or near overflow (it reaches Inf). As LAPACK does, a
# matrix whose largest |entry| lies outside [√safmin/ε, ε/√safmin] is scaled into that band first, and the
# caller multiplies the eigenvalues — and any Schur form it returns — by the factor this returns. The
# factor is a power of two, so neither the scaling nor the unscaling rounds; it lands the largest entry
# within a factor of 2 of the band edge, which is all the band is for. Element types without
# `floatmin` (e.g. ForwardDiff.Dual) are left as they are.
function _eig_scale!(A::AbstractMatrix{T}) where {T <: Union{AbstractFloat, Complex{<:AbstractFloat}}}
    R = real(T)
    anrm = maximum(abs, A; init = zero(R))
    lo = sqrt(floatmin(R)) / eps(R)     # dgeev SMLNUM (req8-ok: LAPACK algorithm constant, not a tuning knob)
    hi = inv(lo)
    (iszero(anrm) || !isfinite(anrm) || lo <= anrm <= hi) && return one(R)
    e = exponent(anrm < lo ? lo : hi) - exponent(anrm)
    s = ldexp(one(R), e)
    @inbounds for j in axes(A, 2), i in axes(A, 1)
        A[i, j] *= s
    end
    return ldexp(one(R), -e)
end
_eig_scale!(A::AbstractMatrix) = one(real(eltype(A)))

# Multiply every entry by `f`, skipped when f == 1 (the common case).
function _eig_unscale!(x::AbstractArray, f)
    isone(f) && return x
    @inbounds for i in eachindex(x)
        x[i] *= f
    end
    return x
end

# ── geev core (REAL), IN-PLACE — every output is the caller's buffer. Returns (ilo, ihi, abnrm). ────────
# A is overwritten (Schur form). `VR` MUST NOT alias `A`: the reflectors are read out of A into VR and A is
# then destructively reduced (the orgtr!('L',A,tau,A) failure class). Nothing here allocates: `tau`, the
# complex eigenvalue staging `w` and the empty `Z` placeholder are ARENA BORROWS (arena.jl), taken once at
# entry and live for the whole pipeline.
function _geev_run!(
        balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T},
        wr::AbstractVector{T}, wi::AbstractVector{T}, VL::AbstractMatrix{T},
        VR::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("geev!: A must be square"))
    jobvl === 'N' || throw(ArgumentError("geev!: left eigenvectors (jobvl='V') not implemented"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("geev!: jobvr must be 'N' or 'V'"))
    Base.mightalias(VR, A) && throw(ArgumentError("geev!: VR must not alias A (A is reduced destructively after Q is formed into VR)"))
    wantvr = jobvr === 'V'
    n == 0 && return 1, 0, zero(T)
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = balanc)
    abnrm = _geev_lange1(A) * back
    # Arena borrows (arena.jl), replacing the `geevtau`/`geevw`/`geevz0` fields. All three are taken at
    # ENTRY and live to the end of the pipeline: `tau` is live ACROSS the gehrd!→_orghr_into! pair, and `w`
    # across hseqr!→the wr/wi split. Exact `ld` on all three — none of these fields carried an anti-aliasing
    # ld. `Z0` is the n×0 stand-in for the old shared 0×0 placeholder; hseqr! with compz='N' sets
    # wantz=false and never touches it (hseqr.jl:714).
    # ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `w` reaches hseqr!, `Z0` reaches hseqr! (and
    # through it _dlahqr!). Every one of those writes through its argument and returns; none stores a
    # reference in a field, a global or a closure, and nothing borrowed here is returned — the return value
    # is the `(ilo, ihi, abnrm)` tuple of scalars, and every matrix/vector OUTPUT (wr/wi/VL/VR/scale) is the
    # caller's own buffer.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))                        # fully written by gehrd! on every path
        w = borrow!(arn, Complex{T}, n)                             # complex eigenvalue staging for a REAL T
        Z0 = borrow!(arn, T, n, 0)                                  # unreferenced Z for compz='N'
        gehrd!(A, ilo, ihi, tau)
        if wantvr
            _orghr_into!(VR, A, ilo, ihi, tau)                     # reflectors → Q, straight into VR
            _geev_clear_hess!(A, ilo, ihi)                         # scrub reflectors → clean Hessenberg
            hseqr!('S', 'V', A, ilo, ihi, w, VR)                   # Schur T in A; VR := Schur vectors
            trevc!('R', 'B', A, VL, VR)                            # VR := right eigenvectors (balanced)
            gebak!(balanc, 'R', ilo, ihi, scale, VR)               # undo balancing
            @inbounds for i in 1:n
                wr[i] = real(w[i]); wi[i] = imag(w[i])
            end
            _geev_normalize_real!(VR, wi, n)
        else
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('E', 'N', A, ilo, ihi, w, Z0)
            @inbounds for i in 1:n
                wr[i] = real(w[i]); wi[i] = imag(w[i])
            end
        end
    end
    _eig_unscale!(wr, back); _eig_unscale!(wi, back)
    return ilo, ihi, abnrm
end

# Allocating form — returns (WR, WI, VL, VR, ilo, ihi, scale, abnrm), exactly as the C-ABI shims expect.
function _geev_run!(balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    wr = zeros(T, n); wi = zeros(T, n)
    VL = Matrix{T}(undef, n, 0)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    scale = Vector{T}(undef, n)
    ilo, ihi, abnrm = _geev_run!(balanc, jobvl, jobvr, A, wr, wi, VL, VR, scale)
    return wr, wi, VL, VR, ilo, ihi, scale, abnrm
end

# ── geev core (COMPLEX), IN-PLACE — returns (ilo, ihi, abnrm). Same aliasing contract on VR. ────────────
function _geev_run!(
        balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T},
        w::AbstractVector{T}, VL::AbstractMatrix{T}, VR::AbstractMatrix{T},
        scale::AbstractVector{<:Real}
    ) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("geev!: A must be square"))
    jobvl === 'N' || throw(ArgumentError("geev!: left eigenvectors (jobvl='V') not implemented"))
    (jobvr === 'N' || jobvr === 'V') || throw(ArgumentError("geev!: jobvr must be 'N' or 'V'"))
    Base.mightalias(VR, A) && throw(ArgumentError("geev!: VR must not alias A (A is reduced destructively after Q is formed into VR)"))
    R = real(T)
    wantvr = jobvr === 'V'
    n == 0 && return 1, 0, zero(R)
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = balanc)
    abnrm = _geev_lange1(A) * back
    # Arena borrows, same contract as the real method above — no `w` here, the caller owns it (T is already
    # complex). `tau` is live across gehrd!→_orghr_into!; `Z0` is the n×0 placeholder hseqr! ignores under
    # compz='N'. ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `Z0` reaches hseqr!/_zlahqr!; each
    # writes through its argument and returns, none retains it, and neither handle is returned or stored —
    # the outputs (w/VL/VR/scale) are all caller buffers.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        gehrd!(A, ilo, ihi, tau)
        if wantvr
            _orghr_into!(VR, A, ilo, ihi, tau)
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('S', 'V', A, ilo, ihi, w, VR)
            trevc!('R', 'B', A, VL, VR)
            gebak!(balanc, 'R', ilo, ihi, scale, VR)
            _geev_normalize_cmplx!(VR, n)
        else
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('E', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(w, back)
    return ilo, ihi, abnrm
end

function _geev_run!(balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T}) where {T <: Complex}
    R = real(T)
    n = size(A, 1)
    w = zeros(T, n)
    VL = Matrix{T}(undef, n, 0)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    scale = Vector{R}(undef, n)
    ilo, ihi, abnrm = _geev_run!(balanc, jobvl, jobvr, A, w, VL, VR, scale)
    return w, VL, VR, ilo, ihi, scale, abnrm
end

# ── gees core, IN-PLACE — Schur form (A overwritten) + Schur vectors. Permute-only balance keeps Z ──────
# orthogonal. `w` is COMPLEX for both real and complex `T`: the real engine's hseqr! already produces one
# complex vector, so taking it directly deletes BOTH the old wr/wi pair and `gees!`'s `complex.(wr, wi)`
# broadcast. `VS` must not alias `A` (same reason as geev!'s VR).
function _gees_run!(
        jobvs::Char, A::AbstractMatrix{T}, w::AbstractVector{<:Complex},
        VS::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("gees!: A must be square"))
    (jobvs === 'N' || jobvs === 'V') || throw(ArgumentError("gees!: jobvs must be 'N' or 'V'"))
    Base.mightalias(VS, A) && throw(ArgumentError("gees!: VS must not alias A (A is reduced destructively after Q is formed into VS)"))
    wantvs = jobvs === 'V'
    n == 0 && return w, VS
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = 'P')
    # Arena borrows, as in `_geev_run!`. `w` is the CALLER's (complex for a real T), so only the gehrd τ and
    # the n×0 Z placeholder are borrowed. ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `Z0` reaches
    # hseqr! (compz='N' ⇒ wantz=false, so it is never even read); both callees write through the argument
    # and return without retaining it, and the return value here is `(w, VS)` — both caller buffers.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        gehrd!(A, ilo, ihi, tau)
        if wantvs
            _orghr_into!(VS, A, ilo, ihi, tau)
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('S', 'V', A, ilo, ihi, w, VS)
            gebak!('P', 'R', ilo, ihi, scale, VS)
        else
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('S', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(A, back); _eig_unscale!(w, back)           # the Schur form and its eigenvalues
    return w, VS
end

# Allocating form — returns (wr, wi, VS), exactly as the C-ABI shims expect.
function _gees_run!(jobvs::Char, A::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    w = Vector{Complex{T}}(undef, n)
    VS = Matrix{T}(undef, n, jobvs === 'V' ? n : 0)
    _gees_run!(jobvs, A, w, VS, Vector{T}(undef, n))
    wr = zeros(T, n); wi = zeros(T, n)
    @inbounds for i in 1:n
        wr[i] = real(w[i]); wi[i] = imag(w[i])
    end
    return wr, wi, VS
end

function _gees_run!(
        jobvs::Char, A::AbstractMatrix{T}, w::AbstractVector{T},
        VS::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("gees!: A must be square"))
    (jobvs === 'N' || jobvs === 'V') || throw(ArgumentError("gees!: jobvs must be 'N' or 'V'"))
    Base.mightalias(VS, A) && throw(ArgumentError("gees!: VS must not alias A (A is reduced destructively after Q is formed into VS)"))
    wantvs = jobvs === 'V'
    n == 0 && return w, VS
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = 'P')
    # Same borrows and the same escape audit as the real `_gees_run!` above: `tau` is live across
    # gehrd!→_orghr_into!, `Z0` is the n×0 Z that hseqr!('S','N', …) never touches, and neither handle is
    # returned or stored by any callee — `(w, VS)` are the caller's buffers.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        gehrd!(A, ilo, ihi, tau)
        if wantvs
            _orghr_into!(VS, A, ilo, ihi, tau)
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('S', 'V', A, ilo, ihi, w, VS)
            gebak!('P', 'R', ilo, ihi, scale, VS)
        else
            _geev_clear_hess!(A, ilo, ihi)
            hseqr!('S', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(A, back); _eig_unscale!(w, back)           # the Schur form and its eigenvalues
    return w, VS
end

function _gees_run!(jobvs::Char, A::AbstractMatrix{T}) where {T <: Complex}
    n = size(A, 1)
    w = zeros(T, n)
    VS = Matrix{T}(undef, n, jobvs === 'V' ? n : 0)
    _gees_run!(jobvs, A, w, VS, Vector{real(T)}(undef, n))
    return w, VS
end

"""
    geev!(jobvl, jobvr, A, wr, wi, VL, VR, scale) -> (WR, WI, VL, VR)   [real]
    geev!(jobvl, jobvr, A, w, VL, VR, scale)      -> (W, VL, VR)        [complex]
    geev!(jobvl, jobvr, A)                        -> as above, buffers allocated

Eigenvalues and (optionally) right eigenvectors of a general square `A` (LAPACK dgeev/zgeev; balances
with job='B'). `jobvr='V'` computes right eigenvectors into `VR`, `'N'` skips them. `jobvl='V'` (left
eigenvectors) is not implemented (throws). For real `A`, a complex-conjugate eigenvalue pair occupies two
consecutive `VR` columns as (real, imag) parts (LAPACK real convention). `A` is overwritten.

The long forms take every output as a caller buffer (`VR` n×n for `jobvr='V'`, else n×0; `VL` n×0;
`scale` real, length n) and allocate nothing. `VR` MUST NOT be `A`.
"""
function geev!(jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}) where {T <: Real}
    Base.require_one_based_indexing(A)
    wr, wi, VL, VR = _geev_run!('B', Char(jobvl), Char(jobvr), A)
    return wr, wi, VL, VR
end
function geev!(jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T}) where {T <: Complex}
    Base.require_one_based_indexing(A)
    w, VL, VR = _geev_run!('B', Char(jobvl), Char(jobvr), A)
    return w, VL, VR
end
function geev!(
        jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T},
        wr::AbstractVector{T}, wi::AbstractVector{T}, VL::AbstractMatrix{T},
        VR::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    Base.require_one_based_indexing(A, wr, wi, VL, VR, scale)
    _geev_run!('B', Char(jobvl), Char(jobvr), A, wr, wi, VL, VR, scale)
    return wr, wi, VL, VR
end
function geev!(
        jobvl::AbstractChar, jobvr::AbstractChar, A::AbstractMatrix{T},
        w::AbstractVector{T}, VL::AbstractMatrix{T}, VR::AbstractMatrix{T},
        scale::AbstractVector{<:Real}
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, w, VL, VR, scale)
    _geev_run!('B', Char(jobvl), Char(jobvr), A, w, VL, VR, scale)
    return w, VL, VR
end

"""
    gees!(jobvs, A, w, VS, scale) -> (T, Z, w)
    gees!(jobvs, A)               -> (T, Z, w)

Schur decomposition of a general square `A` (LAPACK dgees/zgees): `A` is overwritten with the
(quasi-)upper-triangular Schur form `T`, `Z` (returned) holds the Schur vectors when `jobvs='V'`
(`A₀ = Z·T·Zᴴ`), and `w` the eigenvalues (complex). `jobvs='N'` computes `T`/`w` only.

The 5-argument form takes the caller's `w` (complex, length n), `VS` (n×n for `jobvs='V'`, else n×0) and
`scale` (real, length n) and allocates nothing. `VS` MUST NOT be `A`.
"""
function gees!(jobvs::AbstractChar, A::AbstractMatrix{T}) where {T <: Real}
    Base.require_one_based_indexing(A)
    n = size(A, 1)
    return gees!(
        jobvs, A, Vector{Complex{T}}(undef, n),
        Matrix{T}(undef, n, Char(jobvs) === 'V' ? n : 0), Vector{T}(undef, n)
    )
end
function gees!(jobvs::AbstractChar, A::AbstractMatrix{T}) where {T <: Complex}
    Base.require_one_based_indexing(A)
    n = size(A, 1)
    return gees!(
        jobvs, A, zeros(T, n),
        Matrix{T}(undef, n, Char(jobvs) === 'V' ? n : 0), Vector{real(T)}(undef, n)
    )
end
function gees!(
        jobvs::AbstractChar, A::AbstractMatrix{T}, w::AbstractVector{<:Complex},
        VS::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Number}
    Base.require_one_based_indexing(A, w, VS, scale)
    _gees_run!(Char(jobvs), A, w, VS, scale)
    return A, VS, w
end
