# LAPACK nonsymmetric-eigen DRIVERS (`eigen(A)`/`eigvals(A)`/`schur(A)`): compose the validated
# reduction/Schur/eigenvector kernels into the general eigensolver, mirroring Reference-LAPACK
# dgeev/zgeev (eigenvalues + right eigenvectors) and dgees/zgees (Schur form + Schur vectors).
#
#   geev pipeline: gebal (balance) → gehrd (Hessenberg) → orghr (Q) → hseqr (Schur T + vectors)
#                  → trevc (right eigenvectors of the BALANCED matrix) → gebak (undo balance) → normalize.
#   gees pipeline: gebal(job='P', permute-only so Z stays orthogonal) → gehrd → orghr → hseqr → gebak('P').
#
# `gebak!` (LAPACK dgebak/zgebak) is the inverse of gebal's row/col transforms applied to the eigen/Schur
# vectors. The final eigenvector normalization copies dgeev/zgeev exactly (unit 2-norm,
# largest-magnitude component made real; the real-packed conjugate-pair (re,im) two-column layout for
# real A). Generic over T<:Number, scalar loops, trim-safe. Left eigenvectors are not implemented:
# the native `geev!` throws `ArgumentError` for jobvl='V', and the C-ABI shims return info = -1.
#
# A real dual element type replaces gehrd → orghr → hseqr by `_schur_firstorder!` (below): the same three
# steps on the float values, then a first-order correction in dual arithmetic.
#
# `info`: `_geev_info!`/`_gees_info!` return it for the C-ABI; `_geev_run!`/`_gees_run!` and the public
# `geev!`/`gees!` throw `LAPACKException(info)` when it is > 0. For a float type it is hseqr!'s (the QR
# iteration did not converge; eigenvalues info+1:n are valid). For a dual type it is also positive when
# an eigenvalue is repeated and has no derivative, and the eigenvalue buffers are then all zero.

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
    _chk_ilohi("gebak!", n, ilo, ihi)
    length(scale) >= n || throw(DimensionMismatch(lazy"gebak!: length(scale) = $(length(scale)) < n = $n"))
    lo = Int(ilo); hi = Int(ihi)
    # The permutation entries are used as row indices, so they are checked before V is written.
    if job === 'P' || job === 'B'
        for i in 1:n
            (lo <= i <= hi) && continue
            (1 <= round(Int, scale[i]) <= n) ||
                throw(ArgumentError(lazy"gebak!: scale[$i] = $(scale[i]) is not a row index in 1:$n"))
        end
    end
    iszero(m) && return V
    job === 'N' && return V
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

# Zero gehrd's reflector storage (A[i+2:ihi, i]) so the matrix handed to hseqr! is upper Hessenberg in
# every entry. The QR kernels clear only two sub-subdiagonals themselves, and `hseqr!` clears the rest
# only for job='S'. Q must already be formed (orghr reads these reflectors).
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
# An entry whose value is zero is skipped: it changes neither the norm nor, for a dual number, the
# partials of the norm, and dividing by it would be 0/0.
@inline function _geev_colnrm2(V::AbstractMatrix{T}, j::Int, n::Int) where {T <: Number}
    R = real(T); scl = zero(R); ssq = one(R); nz = false
    @inbounds for k in 1:n
        x = V[k, j]
        if !_valzero(x)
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
            if !_valzero(s)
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
# within a factor of 2 of the band edge, which is all the band is for. Only IEEE float element types
# (real or complex) are scaled; every other element type, ForwardDiff.Dual included, takes the fallback
# method below and is left as it is.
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

# ── Mixing similarity for dual (non-float) element types ──────────────────────────────────────────────
# A matrix that is block triangular in value, with partials below the blocks (a diagonal or triangular
# matrix with a dense perturbation is the common case), has no differentiable Hessenberg form: gehrd!
# meets a column that is zero in value and not in its partials. Its eigenvalues are differentiable when
# they are simple. `_eig_mix!` applies the similarity Q0·A·Q0 with the fixed reflector
# Q0 = I − (2/wᵀw)·w·wᵀ on rows and columns ilo:ihi. Q0 is a constant, so the similarity is exact in
# value and in every partial, and Q0·e₁ has a component along every eigenvector for all but a
# measure-zero set of matrices; the Hessenberg form of the result is then unreduced in value whenever no
# eigenvalue has geometric multiplicity above one. `w` is a fixed scrambled sequence in [0.5, 1.5): the
# same on every machine and at every thread count, and with no structure a matrix is likely to share.
@inline function _eig_mix_w(i::Int)
    h = (i % UInt64) * 0x9e3779b97f4a7c15     # req8-ok: integer hash constants, not tuning knobs
    h ⊻= h >> 32
    h *= 0xd6e8feb86659fd93                   # req8-ok: integer hash constant
    h ⊻= h >> 32
    return 0.5 + (h >> 11) * 0x1.0p-53
end
# Rows ilo:ihi of the columns `cols` of `M` := Q0 · (those rows).
function _eig_mix_rows!(M::AbstractMatrix{T}, ilo::Int, ihi::Int, cols) where {T}
    R = real(T)
    ww = zero(R)
    for i in ilo:ihi
        ww += convert(R, _eig_mix_w(i - ilo + 1))^2
    end
    c = (one(R) + one(R)) / ww
    for j in cols
        s = zero(T)
        for i in ilo:ihi
            s += convert(R, _eig_mix_w(i - ilo + 1)) * M[i, j]
        end
        s *= c
        for i in ilo:ihi
            M[i, j] -= s * convert(R, _eig_mix_w(i - ilo + 1))
        end
    end
    return M
end
# Columns ilo:ihi of the rows `rows` of `M` := (those columns) · Q0.
function _eig_mix_cols!(M::AbstractMatrix{T}, ilo::Int, ihi::Int, rows) where {T}
    R = real(T)
    ww = zero(R)
    for j in ilo:ihi
        ww += convert(R, _eig_mix_w(j - ilo + 1))^2
    end
    c = (one(R) + one(R)) / ww
    for i in rows
        s = zero(T)
        for j in ilo:ihi
            s += M[i, j] * convert(R, _eig_mix_w(j - ilo + 1))
        end
        s *= c
        for j in ilo:ihi
            M[i, j] -= s * convert(R, _eig_mix_w(j - ilo + 1))
        end
    end
    return M
end
# Does this element type and active block get the mixing similarity? Floats never do: for them a zero
# column is exactly zero and gehrd! skips it. A block of two rows needs no reflector.
_eig_mixes(::Type{T}, ilo::Int, ihi::Int) where {T} = !_plainfloat(T) && ihi - ilo >= 2
# A := Q0·A·Q0 for the balanced n×n `A` whose active block is ilo:ihi (zero below it, to its left).
function _eig_mix!(A::AbstractMatrix, ilo::Int, ihi::Int)
    _eig_mix_rows!(A, ilo, ihi, ilo:size(A, 2))
    _eig_mix_cols!(A, ilo, ihi, 1:ihi)
    return A
end

# ── Schur form of a dual matrix: the Schur form of its values, corrected to first order ──────────────
# The QR iteration on dual numbers is not a reliable way to a derivative. A subdiagonal entry converges
# in value before it converges in its partials (at once for a normal matrix), and the sweeps that would
# reduce the partials then build their reflectors from values at rounding level; measured on a 202×202
# permutation matrix, the eigenvalue derivatives come out wrong in the second digit. So for a real dual
# element type with float values the drivers do this instead:
#   1. Z0, T0 := Schur vectors and form of the values of A (float arithmetic, the usual pipeline).
#   2. B := Z0ᵀ·A·Z0 in dual arithmetic. Its values are T0; its partials fill the whole matrix.
#   3. For each diagonal block I of T0, last to first, with J = the columns before it: solve
#      T0[I,I]·X − X·T0[J,J] = −B[I,J] (`trsyl`), where X has partials only, and apply the rotation
#      I + (X − Xᵀ) to B and Z. It is orthogonal to first order, which in dual arithmetic is exact, and
#      it clears B[I,J].
# B is then quasi-triangular in value and partials, and A = Z·B·Zᵀ to first order. The equation in 3 is
# singular when I shares an eigenvalue with an earlier block. If the partials of B that couple the two
# are at rounding level the eigenvalue still has a derivative and X is zero there; otherwise it has none
# and `info` is positive. `_schur_firstorder_strip!` states both tolerances.
# The 2×2 blocks of B are standardized in value only (see `_dlanv2`).
#
# `_eig_firstorder(T)`: is `T` a dual number whose value is a plain float? True for every type of the pair
# protocol; the ForwardDiff extension adds `Dual` with any number of partials. Nested dual numbers need
# the correction to higher order and take the QR iteration, as do all other element types.
@inline _eig_firstorder(::Type{T}) where {T} = _pairT(T)
@inline _eig_fval(x::Real) = signbit(x) ? -_l1v(x) : _l1v(x)

# A := the Schur form, w := its eigenvalues, Z := the Schur vectors when `wantz`. Returns `info`: zero,
# or hseqr!'s positive value when the QR iteration on the values failed, or the last row of a block that
# shares an eigenvalue with an earlier block and is coupled to it. When `info > 0`, A holds no Schur form
# and w is all zero.
function _schur_firstorder!(
        A::AbstractMatrix{T}, ilo::Int, ihi::Int, w::AbstractVector{<:Complex},
        Z::AbstractMatrix{T}, wantz::Bool
    ) where {T <: Real}
    n = size(A, 1)
    F = typeof(_l1v(zero(T)))
    info = 0
    # Arena borrows; none outlives this call, and the callees write through them without keeping them.
    @scope arn begin
        A0 = borrow!(arn, F, n, n); Z0 = borrow!(arn, F, n, n)
        tau = borrow!(arn, F, max(n - 1, 0)); w0 = borrow!(arn, Complex{F}, n)
        Tv = borrow!(arn, T, n, n); W = borrow!(arn, T, n, n)
        ZD = wantz ? Z : borrow!(arn, T, n, n)
        for j in 1:n, i in 1:n
            A0[i, j] = _eig_fval(A[i, j])
        end
        gehrd!(A0, ilo, ihi, tau)
        _orghr_into!(Z0, A0, ilo, ihi, tau)
        _geev_clear_hess!(A0, ilo, ihi)
        info = hseqr!('S', 'V', A0, ilo, ihi, w0, Z0)
        if iszero(info)
            for j in 1:n, i in 1:n
                ZD[i, j] = Z0[i, j]
                Tv[i, j] = A0[i, j]
            end
            gemm!(W, A, ZD; alpha = one(T), beta = zero(T))
            gemm!(A, ZD, W; transA = 'T', alpha = one(T), beta = zero(T))
            tn = _geev_lange1(A0)
            pn = zero(F)                                # 1-norm of the partials of B
            for j in 1:n
                c = zero(F)
                for i in 1:n
                    c += _eig_fval(_dpart(A[i, j]))
                end
                pn = max(pn, c)
            end
            e = n
            while e >= 1
                s = (e > 1 && !iszero(A0[e, e - 1])) ? e - 1 : e
                m = s - 1
                # X, in place of B[I,J]. The values of B[I,J] are rounding noise and are removed.
                for j in 1:m, r in s:e
                    x = A[r, j]
                    A[r, j] = convert(T, _eig_fval(x)) - x
                end
                if !_schur_firstorder_strip!(A, Tv, A0, w0, s, e, pn, tn)
                    info = e
                    break
                end
                _schur_firstorder_rot!(A, ZD, s, e, wantz)
                for j in 1:m, r in s:e
                    A[r, j] = zero(T)
                end
                if s == e
                    w[e] = Complex(A[e, e], zero(T))
                else
                    _, _, _, _, r1r, r1i, r2r, r2i, _, _ = _dlanv2(A[s, s], A[s, e], A[e, s], A[e, e])
                    w[s] = Complex(r1r, r1i); w[e] = Complex(r2r, r2i)
                end
                e = s - 1
            end
        end
    end
    info > 0 && fill!(w, zero(eltype(w)))
    return info
end

# X := the solution of T0[I,I]·X − X·T0[J,J] = C, for I = s:e and J = 1:s-1, in place of C = B[I,J], one
# diagonal block Jb of T0[J,J] at a time (the equation is triangular in J). Returns false when I and
# some Jb share an eigenvalue and are coupled.
#
# Two blocks share an eigenvalue when their eigenvalues are within `tol·‖T0‖₁`, tol = 16·n·ε: the float
# Schur form has a backward error of that order, so closer eigenvalues cannot be told from equal ones.
# Their right-hand side is then compared with `tol·(pn + xmax·‖T0‖₁)`, the rounding error of the partials
# of B = Z0ᵀ·A·Z0 (`pn` = their 1-norm) and of the sums over the blocks already solved (`xmax` = their
# largest partial). At or below it the blocks are not coupled: X[I,Jb] = 0, and the eigenvalue's
# derivatives are the partials of the diagonal. Above it the eigenvalue has no derivative.
function _schur_firstorder_strip!(
        A::AbstractMatrix{T}, Tv::AbstractMatrix{T}, A0::AbstractMatrix{F}, w0::AbstractVector,
        s::Int, e::Int, pn::F, tn::F
    ) where {T, F}
    m = s - 1
    tol = 16 * size(A, 1) * eps(F)                      # req8-ok: rounding-error bound, not hardware tuning
    xmax = zero(F)
    jb = 1
    while jb <= m
        je = (jb < m && !iszero(A0[jb + 1, jb])) ? jb + 1 : jb
        gap = F(Inf)
        for j in jb:je, r in s:e
            acc = A[r, j]
            for k in 1:(jb - 1)
                acc += A[r, k] * Tv[k, j]
            end
            A[r, j] = acc
            gap = min(gap, abs(w0[r] - w0[j]))
        end
        if gap <= tol * tn
            for j in jb:je, r in s:e
                _eig_fval(_dpart(A[r, j])) <= tol * (pn + xmax * tn) || return false
                A[r, j] = zero(T)
            end
        else
            _, scale, sinfo = _trsyl_info!('N', 'N', -1, view(Tv, s:e, s:e), view(Tv, jb:je, jb:je), view(A, s:e, jb:je))
            (iszero(sinfo) && _exactone(scale)) || return false
            for j in jb:je, r in s:e
                xmax = max(xmax, _eig_fval(_dpart(A[r, j])))
            end
        end
        jb = je + 1
    end
    return true
end

# hseqr! for a dual H. Entries below the subdiagonal are not part of H. `accum`: Z := Z·(Schur vectors)
# (compz = 'V'); otherwise Z := the Schur vectors when `wantz`.
function _hseqr_firstorder!(
        wantz::Bool, accum::Bool, H::AbstractMatrix{T}, ilo::Int, ihi::Int,
        w::AbstractVector{<:Complex}, Z::AbstractMatrix{T}
    ) where {T <: Real}
    n = size(H, 1)
    _hqr_clear_lower!(H, n)
    accum || return _schur_firstorder!(H, ilo, ihi, w, Z, wantz)
    info = 0
    @scope arn begin
        Zs = borrow!(arn, T, n, n); W = borrow!(arn, T, n, n)
        info = _schur_firstorder!(H, ilo, ihi, w, Zs, true)
        if iszero(info)
            gemm!(W, Z, Zs; alpha = one(T), beta = zero(T))
            copyto!(Z, W)
        end
    end
    return info
end

# B := (I − Y)·B·(I + Y) and Z := Z·(I + Y) for Y = X − Xᵀ, where X = B[s:e, 1:s-1] has zero values (so
# every product of two entries of X is exactly zero, and the order of the updates below does not matter).
function _schur_firstorder_rot!(B::AbstractMatrix{T}, Z::AbstractMatrix{T}, s::Int, e::Int, wantz::Bool) where {T}
    n = size(B, 1)
    m = s - 1
    for r in s:e
        for j in 1:m                                   # B[J,J] += B[J,r]·X[r,J]
            x = B[r, j]
            _exactzero(x) && continue
            for i in 1:m
                B[i, j] += B[i, r] * x
            end
        end
    end
    for c in s:n
        for r in s:e                                   # B[J,c] += X[r,J]ᵀ·B[r,c] ; B[r,c] −= X[r,J]·B[J,c]
            brc = B[r, c]
            acc = zero(T)
            for k in 1:m
                acc += B[r, k] * B[k, c]
                B[k, c] += B[r, k] * brc
            end
            B[r, c] = brc - acc
        end
    end
    for r in s:e
        for j in 1:m                                   # B[J,r] −= B[J,J]·X[r,J]ᵀ
            x = B[r, j]
            _exactzero(x) && continue
            for i in 1:m
                B[i, r] -= B[i, j] * x
            end
        end
    end
    wantz || return nothing
    for r in s:e, j in 1:m                             # Z[:,J] += Z[:,r]·X[r,J] ; Z[:,r] −= Z[:,J]·X[r,J]ᵀ
        x = B[r, j]
        _exactzero(x) && continue
        for i in 1:n
            Z[i, j] += Z[i, r] * x
            Z[i, r] -= Z[i, j] * x
        end
    end
    return nothing
end

# Size checks shared by every geev/gees entry, made before A is written: `nw` eigenvalue slots, an n×n
# vector matrix when vectors are wanted, and `scale` for gebal!.
function _geev_check(name::String, n::Int, nw::Int, V::AbstractMatrix, wantv::Bool, scale::AbstractVector)
    nw >= n || throw(DimensionMismatch(lazy"$name: the eigenvalue vectors need length ≥ n = $n, got $nw"))
    (!wantv || (size(V, 1) == n && size(V, 2) == n)) ||
        throw(DimensionMismatch(lazy"$name: the vector matrix must be $n×$n, got $(size(V, 1))×$(size(V, 2))"))
    length(scale) >= n || throw(DimensionMismatch(lazy"$name: length(scale) = $(length(scale)) < n = $n"))
    return nothing
end

# ── geev core (REAL), IN-PLACE — every output is the caller's buffer. Returns (ilo, ihi, abnrm, info). ──
# `info` is hseqr!'s: 0, or i > 0 when the QR iteration did not converge; then wr/wi[i+1:n] hold the
# converged eigenvalues and no eigenvectors are computed (dgeev's contract). For a dual T it is
# `_schur_firstorder!`'s, and wr/wi are all zero when it is positive. The C-ABI shims report this `info`;
# `_geev_run!` below throws on it.
# A is overwritten (Schur form). `VR` MUST NOT alias `A`: the reflectors are read out of A into VR and A is
# then destructively reduced (the orgtr!('L',A,tau,A) failure class). Nothing here allocates: `tau`, the
# complex eigenvalue staging `w` and the empty `Z` placeholder are ARENA BORROWS (arena.jl), taken once at
# entry and live for the whole pipeline.
#
# When A's column stride is a multiple of a quarter of an L1 way (`_gehrd_needs_pad`, hessenberg.jl),
# gebal's row walks, gehrd and the QR iteration all miss L1 on it, so the whole pipeline runs on one copy
# with the alias-free leading dimension `_offway_ld` and A receives the result: two n² copies against an
# O(n³) pipeline. Bit 1 of `_EXPINT[17]` runs on A itself for an A/B.
# ESCAPE AUDIT (@scope arn): `b` reaches `_geev_core!`, whose callees read and write it elementwise or
# pass it to BLAS kernels as an operand; none keeps it. The copy back is inside the block and the return
# value is a tuple of scalars.
function _geev_info!(
        balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T},
        wr::AbstractVector{T}, wi::AbstractVector{T}, VL::AbstractMatrix{T},
        VR::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    n = size(A, 1)
    if T <: BlasReal && size(A, 2) == n && _gehrd_needs_pad(A, n) && iszero(@inbounds(_EXPINT[17]) & 1)
        Base.mightalias(VR, A) && throw(ArgumentError("geev!: VR must not alias A (A is reduced destructively after Q is formed into VR)"))
        @scope arn begin
            ldb = _offway_ld(n, T)
            b = borrow!(arn, T, n, n, ldb)
            lda = stride(A, 2); sz = sizeof(T)
            GC.@preserve A b begin
                pa = pointer(A); pb = pointer(b)
                for j in 0:(n - 1)
                    unsafe_copyto!(pb + (j * ldb) * sz, pa + (j * lda) * sz, n)
                end
                r = _geev_core!(balanc, jobvl, jobvr, b, wr, wi, VL, VR, scale)
                for j in 0:(n - 1)
                    unsafe_copyto!(pa + (j * lda) * sz, pb + (j * ldb) * sz, n)
                end
            end
            return r
        end
    end
    return _geev_core!(balanc, jobvl, jobvr, A, wr, wi, VL, VR, scale)
end

function _geev_core!(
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
    _geev_check("geev!", n, min(length(wr), length(wi)), VR, wantvr, scale)
    iszero(n) && return 1, 0, zero(T), 0
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = balanc)
    abnrm = _geev_lange1(A) * back
    info = 0
    # Arena borrows (arena.jl). All three are taken at ENTRY and live to the end of the pipeline: `tau` is
    # live ACROSS the gehrd!→_orghr_into! pair, and `w` across hseqr!→the wr/wi split. `Z0` is the n×0
    # stand-in for Z; hseqr! with compz='N' never touches it.
    # ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `w` reaches hseqr!, `Z0` reaches hseqr! (and
    # through it _dlahqr!). Every one of those writes through its argument and returns; none stores a
    # reference in a field, a global or a closure, and nothing borrowed here is returned — the return value
    # is the `(ilo, ihi, abnrm, info)` tuple of scalars, and every matrix/vector OUTPUT (wr/wi/VL/VR/scale)
    # is the caller's own buffer.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))                        # fully written by gehrd! on every path
        w = borrow!(arn, Complex{T}, n)                             # complex eigenvalue staging for a REAL T
        Z0 = borrow!(arn, T, n, 0)                                  # unreferenced Z for compz='N'
        fo = _eig_firstorder(T)
        mix = !fo && _eig_mixes(T, ilo, ihi)
        mix && _eig_mix!(A, ilo, ihi)
        fo || gehrd!(A, ilo, ihi, tau)
        if fo
            info = _schur_firstorder!(A, ilo, ihi, w, VR, wantvr)  # Schur T in A; VR := Schur vectors
            @inbounds for i in 1:n
                wr[i] = real(w[i]); wi[i] = imag(w[i])
            end
            if wantvr && iszero(info)
                trevc!('R', 'B', A, VL, VR)
                gebak!(balanc, 'R', ilo, ihi, scale, VR)
                _geev_normalize_real!(VR, wi, n)
            end
        elseif wantvr
            _orghr_into!(VR, A, ilo, ihi, tau)                     # reflectors → Q, straight into VR
            mix && _eig_mix_rows!(VR, ilo, ihi, 1:n)               # Q0·Q: the mixing similarity, if applied
            _geev_clear_hess!(A, ilo, ihi)                         # scrub reflectors → clean Hessenberg
            info = hseqr!('S', 'V', A, ilo, ihi, w, VR)            # Schur T in A; VR := Schur vectors
            @inbounds for i in 1:n
                wr[i] = real(w[i]); wi[i] = imag(w[i])
            end
            if iszero(info)                                        # A is a Schur form only on success
                trevc!('R', 'B', A, VL, VR)                        # VR := right eigenvectors (balanced)
                gebak!(balanc, 'R', ilo, ihi, scale, VR)           # undo balancing
                _geev_normalize_real!(VR, wi, n)
            end
        else
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('E', 'N', A, ilo, ihi, w, Z0)
            @inbounds for i in 1:n
                wr[i] = real(w[i]); wi[i] = imag(w[i])
            end
        end
    end
    _eig_unscale!(wr, back); _eig_unscale!(wi, back)
    return ilo, ihi, abnrm, info
end

# Allocating form — returns (WR, WI, VL, VR, ilo, ihi, scale, abnrm, info).
function _geev_info!(balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    wr = zeros(T, n); wi = zeros(T, n)
    VL = Matrix{T}(undef, n, 0)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    scale = Vector{T}(undef, n)
    ilo, ihi, abnrm, info = _geev_info!(balanc, jobvl, jobvr, A, wr, wi, VL, VR, scale)
    return wr, wi, VL, VR, ilo, ihi, scale, abnrm, info
end

# `_geev_run!` is `_geev_info!` for callers with no `info` to report: it throws `LAPACKException(info)`
# when the QR iteration did not converge and returns the same values without the trailing `info`.
function _geev_run!(
        balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T},
        wr::AbstractVector{T}, wi::AbstractVector{T}, VL::AbstractMatrix{T},
        VR::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    ilo, ihi, abnrm, info = _geev_info!(balanc, jobvl, jobvr, A, wr, wi, VL, VR, scale)
    info > 0 && throw(LAPACKException(info))
    return ilo, ihi, abnrm
end
function _geev_run!(
        balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T},
        w::AbstractVector{T}, VL::AbstractMatrix{T}, VR::AbstractMatrix{T},
        scale::AbstractVector{<:Real}
    ) where {T <: Complex}
    ilo, ihi, abnrm, info = _geev_info!(balanc, jobvl, jobvr, A, w, VL, VR, scale)
    info > 0 && throw(LAPACKException(info))
    return ilo, ihi, abnrm
end
function _geev_run!(balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix)
    r = _geev_info!(balanc, jobvl, jobvr, A)
    last(r) > 0 && throw(LAPACKException(last(r)))
    return Base.front(r)
end

# ── geev core (COMPLEX), IN-PLACE — returns (ilo, ihi, abnrm, info). Same contract as the real method. ──
function _geev_info!(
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
    _geev_check("geev!", n, length(w), VR, wantvr, scale)
    iszero(n) && return 1, 0, zero(R), 0
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = balanc)
    abnrm = _geev_lange1(A) * back
    info = 0
    # Arena borrows, same contract as the real method above — no `w` here, the caller owns it (T is already
    # complex). `tau` is live across gehrd!→_orghr_into!; `Z0` is the n×0 placeholder hseqr! ignores under
    # compz='N'. ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `Z0` reaches hseqr!/_zlahqr!; each
    # writes through its argument and returns, none retains it, and neither handle is returned or stored —
    # the outputs (w/VL/VR/scale) are all caller buffers.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        mix = _eig_mixes(T, ilo, ihi)
        mix && _eig_mix!(A, ilo, ihi)
        gehrd!(A, ilo, ihi, tau)
        if wantvr
            _orghr_into!(VR, A, ilo, ihi, tau)
            mix && _eig_mix_rows!(VR, ilo, ihi, 1:n)
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('S', 'V', A, ilo, ihi, w, VR)
            if iszero(info)                                        # A is a Schur form only on success
                trevc!('R', 'B', A, VL, VR)
                gebak!(balanc, 'R', ilo, ihi, scale, VR)
                _geev_normalize_cmplx!(VR, n)
            end
        else
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('E', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(w, back)
    return ilo, ihi, abnrm, info
end

# Allocating form — returns (W, VL, VR, ilo, ihi, scale, abnrm, info).
function _geev_info!(balanc::Char, jobvl::Char, jobvr::Char, A::AbstractMatrix{T}) where {T <: Complex}
    R = real(T)
    n = size(A, 1)
    w = zeros(T, n)
    VL = Matrix{T}(undef, n, 0)
    VR = Matrix{T}(undef, n, jobvr === 'V' ? n : 0)
    scale = Vector{R}(undef, n)
    ilo, ihi, abnrm, info = _geev_info!(balanc, jobvl, jobvr, A, w, VL, VR, scale)
    return w, VL, VR, ilo, ihi, scale, abnrm, info
end

# dgees, after a scale-up is undone: a 2×2 block of the Schur form whose subdiagonal entry underflowed
# to zero no longer holds a complex pair, so the imaginary parts of its eigenvalues are cleared; and if
# it is the superdiagonal entry that became zero, the two rows and columns are swapped so the block is
# upper triangular again.
function _gees_fix_underflow!(A::AbstractMatrix{T}, w::AbstractVector{<:Complex}, VS::AbstractMatrix{T}, wantvs::Bool) where {T <: Real}
    n = size(A, 1)
    i = 1
    while i < n
        if iszero(imag(w[i]))
            i += 1
            continue
        end
        if iszero(A[i + 1, i]) || iszero(A[i, i + 1])
            w[i] = Complex(real(w[i]), zero(T)); w[i + 1] = Complex(real(w[i + 1]), zero(T))
            if !iszero(A[i + 1, i])
                for r in 1:(i - 1)
                    A[r, i], A[r, i + 1] = A[r, i + 1], A[r, i]
                end
                for c in (i + 2):n
                    A[i, c], A[i + 1, c] = A[i + 1, c], A[i, c]
                end
                if wantvs
                    for r in 1:n
                        VS[r, i], VS[r, i + 1] = VS[r, i + 1], VS[r, i]
                    end
                end
                A[i, i + 1] = A[i + 1, i]
                A[i + 1, i] = zero(T)
            end
        end
        i += 2
    end
    return A
end

# ── gees core, IN-PLACE — Schur form (A overwritten) + Schur vectors. Returns hseqr!'s `info`. ─────────
# Permute-only balance keeps Z orthogonal. `w` is COMPLEX for both real and complex `T`: the real engine's
# hseqr! produces one complex vector. `VS` must not alias `A` (same reason as geev!'s VR). When `info > 0`
# the QR iteration did not converge: A is not a Schur form and w[1:info] are not eigenvalues (for a dual
# T see `_schur_firstorder!`: w is then all zero). The C-ABI
# shims report this `info`; `_gees_run!` below throws on it.
function _gees_info!(
        jobvs::Char, A::AbstractMatrix{T}, w::AbstractVector{<:Complex},
        VS::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("gees!: A must be square"))
    (jobvs === 'N' || jobvs === 'V') || throw(ArgumentError("gees!: jobvs must be 'N' or 'V'"))
    Base.mightalias(VS, A) && throw(ArgumentError("gees!: VS must not alias A (A is reduced destructively after Q is formed into VS)"))
    wantvs = jobvs === 'V'
    _geev_check("gees!", n, length(w), VS, wantvs, scale)
    iszero(n) && return 0
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = 'P')
    info = 0
    # Arena borrows, as in `_geev_info!`. `w` is the CALLER's (complex for a real T), so only the gehrd τ
    # and the n×0 Z placeholder are borrowed. ESCAPE AUDIT: `tau` reaches gehrd! and _orghr_into!, `Z0`
    # reaches hseqr! (compz='N' ⇒ wantz=false, so it is never even read); both callees write through the
    # argument and return without retaining it, and the return value here is the scalar `info`.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        fo = _eig_firstorder(T)
        mix = !fo && _eig_mixes(T, ilo, ihi)
        mix && _eig_mix!(A, ilo, ihi)
        fo || gehrd!(A, ilo, ihi, tau)
        if fo
            info = _schur_firstorder!(A, ilo, ihi, w, VS, wantvs)
            wantvs && gebak!('P', 'R', ilo, ihi, scale, VS)
        elseif wantvs
            _orghr_into!(VS, A, ilo, ihi, tau)
            mix && _eig_mix_rows!(VS, ilo, ihi, 1:n)
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('S', 'V', A, ilo, ihi, w, VS)
            gebak!('P', 'R', ilo, ihi, scale, VS)
        else
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('S', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(A, back); _eig_unscale!(w, back)           # the Schur form and its eigenvalues
    back < one(back) && iszero(info) && _gees_fix_underflow!(A, w, VS, wantvs)
    return info
end

# Allocating form — returns (wr, wi, VS, info).
function _gees_info!(jobvs::Char, A::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    w = Vector{Complex{T}}(undef, n)
    VS = Matrix{T}(undef, n, jobvs === 'V' ? n : 0)
    info = _gees_info!(jobvs, A, w, VS, Vector{T}(undef, n))
    wr = zeros(T, n); wi = zeros(T, n)
    @inbounds for i in 1:n
        wr[i] = real(w[i]); wi[i] = imag(w[i])
    end
    return wr, wi, VS, info
end

function _gees_info!(
        jobvs::Char, A::AbstractMatrix{T}, w::AbstractVector{T},
        VS::AbstractMatrix{T}, scale::AbstractVector{<:Real}
    ) where {T <: Complex}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("gees!: A must be square"))
    (jobvs === 'N' || jobvs === 'V') || throw(ArgumentError("gees!: jobvs must be 'N' or 'V'"))
    Base.mightalias(VS, A) && throw(ArgumentError("gees!: VS must not alias A (A is reduced destructively after Q is formed into VS)"))
    wantvs = jobvs === 'V'
    _geev_check("gees!", n, length(w), VS, wantvs, scale)
    iszero(n) && return 0
    back = _eig_scale!(A)
    ilo, ihi = gebal!(A, scale; job = 'P')
    info = 0
    # Same borrows and the same escape audit as the real `_gees_info!` above: `tau` is live across
    # gehrd!→_orghr_into!, `Z0` is the n×0 Z that hseqr!('S','N', …) never touches, and neither handle is
    # returned or stored by any callee.
    @scope arn begin
        tau = borrow!(arn, T, max(n - 1, 0))
        Z0 = borrow!(arn, T, n, 0)
        mix = _eig_mixes(T, ilo, ihi)
        mix && _eig_mix!(A, ilo, ihi)
        gehrd!(A, ilo, ihi, tau)
        if wantvs
            _orghr_into!(VS, A, ilo, ihi, tau)
            mix && _eig_mix_rows!(VS, ilo, ihi, 1:n)
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('S', 'V', A, ilo, ihi, w, VS)
            gebak!('P', 'R', ilo, ihi, scale, VS)
        else
            _geev_clear_hess!(A, ilo, ihi)
            info = hseqr!('S', 'N', A, ilo, ihi, w, Z0)
        end
    end
    _eig_unscale!(A, back); _eig_unscale!(w, back)           # the Schur form and its eigenvalues
    return info
end

# Allocating form — returns (w, VS, info).
function _gees_info!(jobvs::Char, A::AbstractMatrix{T}) where {T <: Complex}
    n = size(A, 1)
    w = zeros(T, n)
    VS = Matrix{T}(undef, n, jobvs === 'V' ? n : 0)
    info = _gees_info!(jobvs, A, w, VS, Vector{real(T)}(undef, n))
    return w, VS, info
end

# `_gees_run!` is `_gees_info!` for callers with no `info` to report: it throws `LAPACKException(info)`
# when the QR iteration did not converge. The in-place form returns `(w, VS)`, the allocating form the
# values of `_gees_info!` without the trailing `info`.
function _gees_run!(jobvs::Char, A::AbstractMatrix, w::AbstractVector, VS::AbstractMatrix, scale::AbstractVector)
    info = _gees_info!(jobvs, A, w, VS, scale)
    info > 0 && throw(LAPACKException(info))
    return w, VS
end
function _gees_run!(jobvs::Char, A::AbstractMatrix)
    r = _gees_info!(jobvs, A)
    last(r) > 0 && throw(LAPACKException(last(r)))
    return Base.front(r)
end

"""
    geev!(jobvl, jobvr, A, wr, wi, VL, VR, scale) -> (WR, WI, VL, VR)   [real]
    geev!(jobvl, jobvr, A, w, VL, VR, scale)      -> (W, VL, VR)        [complex]
    geev!(jobvl, jobvr, A)                        -> as above, buffers allocated

Eigenvalues and (optionally) right eigenvectors of a general square `A` (LAPACK dgeev/zgeev; balances
with job='B'). `jobvr='V'` computes right eigenvectors into `VR`, `'N'` skips them. `jobvl='V'` (left
eigenvectors) is not implemented (throws). For real `A`, a complex-conjugate eigenvalue pair occupies two
consecutive `VR` columns as (real, imag) parts (LAPACK real convention). `A` is overwritten.

The long forms take every output as a caller buffer (`wr`/`wi`/`w` length ≥ n; `VR` n×n for
`jobvr='V'`, else unreferenced; `VL` unreferenced; `scale` real, length ≥ n) and allocate nothing. `VR`
MUST NOT be `A`. A buffer that is too small throws `DimensionMismatch` before `A` is written.

Throws `LAPACKException(i)` if the QR iteration does not converge (dgeev's `info = i > 0`); the
eigenvalue buffers then hold the converged eigenvalues in `i+1:n` and no eigenvectors. Throws
`ArgumentError` if balancing meets a NaN.

For a real dual element type (ForwardDiff) the values go through the same computation and the partials
are obtained from it to first order. `LAPACKException` is then also thrown when a repeated eigenvalue
has no derivative (its partials couple the repeated blocks beyond rounding error), and the eigenvalue
buffers are all zero after either failure.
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

The 5-argument form takes the caller's `w` (complex, length ≥ n), `VS` (n×n for `jobvs='V'`, else
unreferenced) and `scale` (real, length ≥ n) and allocates nothing. `VS` MUST NOT be `A`. A buffer that
is too small throws `DimensionMismatch` before `A` is written.

Throws `LAPACKException(i)` if the QR iteration does not converge (dgees's `info = i > 0`); `A` is then
not a Schur form. For a real dual element type it is also thrown when a repeated eigenvalue has no
derivative, and `w` is all zero after either failure. The 2×2 blocks of a dual `T` have equal diagonal
entries in value, not in the partials.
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
