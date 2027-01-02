# LAPACK GENERALIZED nonsymmetric-eigen QZ kernels (A·x = λ·B·x):
#   gghrd  — reduce (A,B) to generalized upper Hessenberg-triangular form  [dgghrd/zgghrd]
#   hgeqz  — QZ iteration → generalized (real/complex) Schur form           [dhgeqz/zhgeqz]
#   tgevc  — generalized eigenvectors by back-substitution (SIDE='R')       [dtgevc/ztgevc]  (in tgevc_gen.jl)
# CORRECTNESS-FIRST unblocked ports of Reference-LAPACK, transcribed line-for-line. The auxiliaries
# (lartg/zlartg, lag2, lasv2, ladiv, lapy2/3) are local ports; scratch comes from the arena (arena.jl)
# and `_qz_larfg!` uses `_hqr_xnorm` (hseqr.jl), so the file is part of the PureBLAS module.
#
# REAL path (T<:Real): real generalized Schur — S quasi-upper-triangular (2×2 blocks for
# complex-conjugate eigenvalue pairs), T upper-triangular; eigenvalues λ = (αr+iαi)/β.
# COMPLEX path (T<:Complex): S,T both upper-triangular; λ = α/β.
#
# Generic over T (s/d/c/z); scalar loops (unblocked, correctness-first — mirrors hseqr.jl/trevc.jl).

# ── DLAMCH('S') — safe minimum, adjusted so 1/safmin does not overflow ────────────────────────────────
@inline function _qz_safmin(::Type{R}) where {R <: Real}
    sfmin = floatmin(R)
    small = one(R) / floatmax(R)
    small >= sfmin && (sfmin = small * (one(R) + eps(R)))
    return sfmin
end

# DLAMCH('E')*DLAMCH('B') = eps(R) = ULP (unit in last place).
@inline _qz_ulp(::Type{R}) where {R <: Real} = eps(R)

# ── DLAPY2 / DLAPY3 (overflow-safe hypot) ──────────────────────────────────────────────────────────────
@inline _lapy2(x::R, y::R) where {R <: Real} = hypot(x, y)
@inline function _lapy3(x::R, y::R, z::R) where {R <: Real}
    w = max(abs(x), abs(y), abs(z))
    _valzero(w) && return abs(x) + abs(y) + abs(z)    # on the value: w divides below
    return w * sqrt((x / w)^2 + (y / w)^2 + (z / w)^2)
end

# ── DLADIV (robust complex division (a+bi)/(c+di) → (p,q)), Reference-LAPACK ────────────────────────────
@inline function _qz_ladiv2(a::R, b::R, c::R, d::R, r::R, t::R) where {R <: Real}
    if r != zero(R)
        br = b * r
        return br != zero(R) ? (a + br) * t : a * t + (b * t) * r
    else
        return (a + d * (b / c)) * t
    end
end
@inline function _qz_ladiv1(a::R, b::R, c::R, d::R) where {R <: Real}
    r = d / c
    t = one(R) / (c + d * r)
    return _qz_ladiv2(a, b, c, d, r, t), _qz_ladiv2(b, -a, c, d, r, t)
end
@inline function _ladiv(a::R, b::R, c::R, d::R) where {R <: Real}
    BS = R(2); HALF = R(0.5); TWO = R(2)
    aa = a; bb = b; cc = c; dd = d
    ab = max(abs(a), abs(b)); cd = max(abs(c), abs(d)); s = one(R)
    ov = floatmax(R); un = floatmin(R); ϵ = eps(R) / 2; be = BS / (ϵ * ϵ)
    if ab >= HALF * ov
        aa *= HALF; bb *= HALF; s *= TWO
    end
    if cd >= HALF * ov
        cc *= HALF; dd *= HALF; s *= HALF
    end
    if ab <= un * BS / ϵ
        aa *= be; bb *= be; s /= be
    end
    if cd <= un * BS / ϵ
        cc *= be; dd *= be; s *= be
    end
    if abs(d) <= abs(c)
        p, q = _qz_ladiv1(aa, bb, cc, dd)
    else
        p, q = _qz_ladiv1(bb, aa, dd, cc); q = -q
    end
    return p * s, q * s
end
@inline _zladiv(x::T, y::T) where {T <: Complex} =
    (p = _ladiv(real(x), imag(x), real(y), imag(y)); Complex(p[1], p[2]))

# The rotation that clears g in [f; g] has no derivative where f and g are zero in value and g is not zero in
# its partials.
@noinline _lartg_throw() = throw(ArgumentError("the plane rotation of two dual numbers of value zero has no derivative: the Hessenberg-triangular form of this pencil is not differentiable. ggev! and gges! accept such a pencil"))

# ── DLARTG (real plane rotation), Reference-LAPACK dlartg.f90 — [c s; -s c][f;g]=[r;0], c≥0 ─────────────
@inline function _lartg(f::R, g::R) where {R <: Real}
    safmin = _qz_safmin(R); safmax = one(R) / safmin
    rtmin = sqrt(safmin); rtmax = sqrt(safmax / 2)
    f1 = abs(f); g1 = abs(g)
    # Both shortcuts skip a term, so they need an exact zero: a dual zero with live partials takes the
    # general formula, where its partials reach c, s and r.
    if _exactzero(g)
        return one(R), zero(R), f
    elseif _exactzero(f)
        return zero(R), copysign(one(R), g), g1
    elseif !_plainfloat(R) && _valzero(f) && _valzero(g)
        _lartg_throw()
    elseif f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax
        d = sqrt(f * f + g * g)
        c = f1 / d
        r = copysign(d, f)
        return c, g / r, r
    else
        u = min(safmax, max(safmin, f1, g1))
        fs = f / u; gs = g / u
        d = sqrt(fs * fs + gs * gs)
        c = abs(fs) / d
        r = copysign(d, f)
        return c, gs / r, r * u
    end
end

# ── ZLARTG (complex plane rotation), Reference-LAPACK zlartg.f90 ───────────────────────────────────────
# Returns (c::R, s::T, r::T) with [c s; -conj(s) c][f;g]=[r;0], c real ≥ 0.
@inline function _zlartg(f::T, g::T) where {T <: Complex}
    R = real(T)
    safmin = _qz_safmin(R); safmax = one(R) / safmin
    rtmin = sqrt(safmin)
    abssq(z) = real(z)^2 + imag(z)^2
    czero = zero(T)
    if g == czero
        return one(R), czero, f
    elseif !_plainfloat(R) && _valzero(f) && _valzero(g)
        _lartg_throw()
    elseif f == czero
        if real(g) == zero(R)
            r = abs(imag(g)); return zero(R), conj(g) / r, complex(r)
        elseif imag(g) == zero(R)
            r = abs(real(g)); return zero(R), conj(g) / r, complex(r)
        else
            g1 = max(abs(real(g)), abs(imag(g)))
            rtmax = sqrt(safmax / 2)
            if g1 > rtmin && g1 < rtmax
                g2 = abssq(g); d = sqrt(g2)
                return zero(R), conj(g) / d, complex(d)
            else
                u = min(safmax, max(safmin, g1)); gs = g / u
                g2 = abssq(gs); d = sqrt(g2)
                return zero(R), conj(gs) / d, complex(d * u)
            end
        end
    else
        f1 = max(abs(real(f)), abs(imag(f)))
        g1 = max(abs(real(g)), abs(imag(g)))
        rtmax = sqrt(safmax / 4)
        if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax
            f2 = abssq(f); g2 = abssq(g); h2 = f2 + g2
            if f2 >= h2 * safmin
                c = sqrt(f2 / h2); r = f / c
                rtmx2 = rtmax * 2
                if f2 > rtmin && h2 < rtmx2
                    s = (f / sqrt(f2)) * (conj(g) / sqrt(h2))
                else
                    s = conj(g) * (r / h2)
                end
            else
                d = sqrt(f2 * h2); c = f2 / d
                r = c >= safmin ? f / c : f * (h2 / d)
                s = (f / sqrt(f2)) * (conj(g) / sqrt(h2))
            end
            return c, s, r
        else
            u = min(safmax, max(safmin, f1, g1))
            gs = g / u; g2 = abssq(gs)
            local fs, f2, h2, w
            if f1 / u < rtmin
                v = min(safmax, max(safmin, f1)); w = v / u
                fs = f / v; f2 = abssq(fs); h2 = f2 * w^2 + g2
            else
                w = one(R); fs = f / u; f2 = abssq(fs); h2 = f2 + g2
            end
            if f2 >= h2 * safmin
                c = sqrt(f2 / h2); r = fs / c
                rtmx2 = rtmax * 2
                if f2 > rtmin && h2 < rtmx2
                    s = (fs / sqrt(f2)) * (conj(gs) / sqrt(h2))
                else
                    s = conj(gs) * (r / h2)
                end
            else
                d = sqrt(f2 * h2); c = f2 / d
                r = c >= safmin ? fs / c : fs * (h2 / d)
                s = (fs / sqrt(f2)) * (conj(gs) / sqrt(h2))
            end
            return c * w, s, r * u
        end
    end
end

# ── Plane-rotation appliers (DROT/ZROT). First index (i1/j1) is the "cx" lane. ─────────────────────────
# real: new_cx = c·cx + s·cy ; new_cy = c·cy − s·cx
@inline function _grot_rows!(M::AbstractMatrix{R}, i1::Int, i2::Int, jlo::Int, jhi::Int, c::R, s::R) where {R <: Real}
    return @inbounds for j in jlo:jhi
        t = M[i1, j]; u = M[i2, j]
        M[i1, j] = c * t + s * u
        M[i2, j] = c * u - s * t
    end
end
@inline function _grot_cols!(M::AbstractMatrix{R}, j1::Int, j2::Int, ilo::Int, ihi::Int, c::R, s::R) where {R <: Real}
    return @inbounds for i in ilo:ihi
        t = M[i, j1]; u = M[i, j2]
        M[i, j1] = c * t + s * u
        M[i, j2] = c * u - s * t
    end
end
# complex: new_cx = c·cx + s·cy ; new_cy = c·cy − conj(s)·cx
@inline function _zrot_rows!(M::AbstractMatrix{T}, i1::Int, i2::Int, jlo::Int, jhi::Int, c::R, s::T) where {T <: Complex, R <: Real}
    return @inbounds for j in jlo:jhi
        t = M[i1, j]; u = M[i2, j]
        M[i1, j] = c * t + s * u
        M[i2, j] = c * u - conj(s) * t
    end
end
@inline function _zrot_cols!(M::AbstractMatrix{T}, j1::Int, j2::Int, ilo::Int, ihi::Int, c::R, s::T) where {T <: Complex, R <: Real}
    return @inbounds for i in ilo:ihi
        t = M[i, j1]; u = M[i, j2]
        M[i, j1] = c * t + s * u
        M[i, j2] = c * u - conj(s) * t
    end
end

# ── Argument checks of gghrd!/hgeqz!/tgevc! (the INFO = -k conditions of the reference routines). They
# run at the public entry, before the first write: every loop behind them is `@inbounds`.
@noinline _qz_throw_dim(op::Symbol, what::String, n::Int, r::Int, c::Int) =
    throw(DimensionMismatch(lazy"$op: $what must be $n×$n, got $r×$c"))
@noinline _qz_throw_len(op::Symbol, what::String, n::Int, len::Int) =
    throw(DimensionMismatch(lazy"$op: $what must have length ≥ $n, got $len"))
@noinline _qz_throw_range(op::Symbol, ilo::Int, ihi::Int, n::Int) =
    throw(ArgumentError(lazy"$op: need 1 ≤ ilo and ilo-1 ≤ ihi ≤ n, got ilo=$ilo, ihi=$ihi, n=$n"))
@noinline _qz_throw_opt(op::Symbol, what::String, allowed::String, c::Char) =
    throw(ArgumentError(lazy"$op: $what must be $allowed, got '$c'"))

@inline function _qz_square(op::Symbol, what::String, M::AbstractMatrix, n::Int)
    (size(M, 1) == n && size(M, 2) == n) || _qz_throw_dim(op, what, n, size(M, 1), size(M, 2))
    return nothing
end
# Validates a compq/compz letter and returns whether the matrix is accumulated.
@inline function _qz_comp(op::Symbol, what::String, c::AbstractChar)
    (c == 'N' || c == 'I' || c == 'V') || _qz_throw_opt(op, what, "'N', 'I' or 'V'", Char(c))
    return c != 'N'
end
@inline function _qz_range(op::Symbol, ilo::Int, ihi::Int, n::Int)
    (ilo >= 1 && ihi <= n && ihi >= ilo - 1) || _qz_throw_range(op, ilo, ihi, n)
    return nothing
end

@inline function _qz_init_qz!(comp::AbstractChar, Q::AbstractMatrix{T}, n::Int) where {T}
    if comp == 'I'
        fill!(Q, zero(T))
        @inbounds for i in 1:n
            Q[i, i] = one(T)
        end
    end
    return Q
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  gghrd — generalized Hessenberg-triangular reduction (dgghrd / zgghrd)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
"""
    gghrd!(compq, compz, A, B, Q, Z; ilo=1, ihi=size(A,1)) -> (A, B)

Reduce a pair `(A,B)` (`B` already upper triangular) to generalized upper Hessenberg form:
`A ← Qᴴ·A·Z` upper Hessenberg, `B ← Qᴴ·B·Z` upper triangular, via Givens rotations. `compq`/`compz`
∈ `'N'`/`'I'`/`'V'` control accumulation of `Q`/`Z` (`'I'` initialises to `I`, `'V'` post-multiplies the
given matrix). Reference-LAPACK dgghrd/zgghrd. Generic over `T<:Number`.

Throws `ArgumentError` for a `compq`/`compz` letter other than those three (uppercase) or an
`ilo`/`ihi` outside `1 ≤ ilo`, `ilo-1 ≤ ihi ≤ n`, and `DimensionMismatch` unless `A`, `B` (and `Q`, `Z`
when accumulated) are n×n.
"""
function gghrd!(
        compq::AbstractChar, compz::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        Q::AbstractMatrix{T}, Z::AbstractMatrix{T}; ilo::Integer = 1, ihi::Integer = size(A, 1)
    ) where {T <: Real}
    Base.require_one_based_indexing(A, B, Q, Z)
    n = size(A, 1)
    ilq = _qz_comp(:gghrd!, "compq", compq); ilz = _qz_comp(:gghrd!, "compz", compz)
    ilo = Int(ilo); ihi = Int(ihi)
    _qz_square(:gghrd!, "A", A, n); _qz_square(:gghrd!, "B", B, n)
    ilq && _qz_square(:gghrd!, "Q", Q, n)
    ilz && _qz_square(:gghrd!, "Z", Z, n)
    _qz_range(:gghrd!, ilo, ihi, n)
    _qz_init_qz!(compq, Q, n); _qz_init_qz!(compz, Z, n)
    n <= 1 && return A, B
    @inbounds for jc in 1:(n - 1), jr in (jc + 1):n
        B[jr, jc] = zero(T)
    end
    @inbounds for jcol in ilo:(ihi - 2)
        for jrow in ihi:-1:(jcol + 2)
            # Step 1: rotate rows jrow-1,jrow to kill A(jrow,jcol)
            c, s, r = _lartg(A[jrow - 1, jcol], A[jrow, jcol])
            A[jrow - 1, jcol] = r; A[jrow, jcol] = zero(T)
            _grot_rows!(A, jrow - 1, jrow, jcol + 1, n, c, s)
            _grot_rows!(B, jrow - 1, jrow, jrow - 1, n, c, s)
            ilq && _grot_cols!(Q, jrow - 1, jrow, 1, n, c, s)
            # Step 2: rotate cols jrow,jrow-1 to kill B(jrow,jrow-1)
            c, s, r = _lartg(B[jrow, jrow], B[jrow, jrow - 1])
            B[jrow, jrow] = r; B[jrow, jrow - 1] = zero(T)
            _grot_cols!(A, jrow, jrow - 1, 1, ihi, c, s)
            _grot_cols!(B, jrow, jrow - 1, 1, jrow - 1, c, s)
            ilz && _grot_cols!(Z, jrow, jrow - 1, 1, n, c, s)
        end
    end
    return A, B
end

function gghrd!(
        compq::AbstractChar, compz::AbstractChar, A::AbstractMatrix{T}, B::AbstractMatrix{T},
        Q::AbstractMatrix{T}, Z::AbstractMatrix{T}; ilo::Integer = 1, ihi::Integer = size(A, 1)
    ) where {T <: Complex}
    Base.require_one_based_indexing(A, B, Q, Z)
    n = size(A, 1)
    ilq = _qz_comp(:gghrd!, "compq", compq); ilz = _qz_comp(:gghrd!, "compz", compz)
    ilo = Int(ilo); ihi = Int(ihi)
    _qz_square(:gghrd!, "A", A, n); _qz_square(:gghrd!, "B", B, n)
    ilq && _qz_square(:gghrd!, "Q", Q, n)
    ilz && _qz_square(:gghrd!, "Z", Z, n)
    _qz_range(:gghrd!, ilo, ihi, n)
    _qz_init_qz!(compq, Q, n); _qz_init_qz!(compz, Z, n)
    n <= 1 && return A, B
    @inbounds for jc in 1:(n - 1), jr in (jc + 1):n
        B[jr, jc] = zero(T)
    end
    @inbounds for jcol in ilo:(ihi - 2)
        for jrow in ihi:-1:(jcol + 2)
            c, s, r = _zlartg(A[jrow - 1, jcol], A[jrow, jcol])
            A[jrow - 1, jcol] = r; A[jrow, jcol] = zero(T)
            _zrot_rows!(A, jrow - 1, jrow, jcol + 1, n, c, s)
            _zrot_rows!(B, jrow - 1, jrow, jrow - 1, n, c, s)
            ilq && _zrot_cols!(Q, jrow - 1, jrow, 1, n, c, conj(s))
            c, s, r = _zlartg(B[jrow, jrow], B[jrow, jrow - 1])
            B[jrow, jrow] = r; B[jrow, jrow - 1] = zero(T)
            _zrot_cols!(A, jrow, jrow - 1, 1, ihi, c, s)
            _zrot_cols!(B, jrow, jrow - 1, 1, jrow - 1, c, s)
            ilz && _zrot_cols!(Z, jrow, jrow - 1, 1, n, c, s)
        end
    end
    return A, B
end

# ── DLAG2 (2×2 generalized eigenvalue), Reference-LAPACK dlag2.f ───────────────────────────────────────
# Inputs: A = [a11 a12; a21 a22], B = [b11 b12; 0 b22] (b21≡0). `safmin` is the perturbation floor.
# Returns (scale1, scale2, wr1, wr2, wi): eigenvalues (wr1±? ) / scale as in dlag2 (WI≠0 ⇒ complex pair).
function _lag2(a11::R, a21::R, a12::R, a22::R, b11i::R, b12i::R, b22i::R, safmin::R) where {R <: Real}
    ONE = one(R); ZERO = zero(R); HALF = R(0.5); FUZZY1 = ONE + R(1) / R(100000)
    rtmin = sqrt(safmin); rtmax = ONE / rtmin; safmax = ONE / safmin
    anorm = max(abs(a11) + abs(a21), abs(a12) + abs(a22), safmin)
    ascale = ONE / anorm
    a11 *= ascale; a21 *= ascale; a12 *= ascale; a22 *= ascale
    b11 = b11i; b12 = b12i; b22 = b22i
    bmin = rtmin * max(abs(b11), abs(b12), abs(b22), rtmin)
    abs(b11) < bmin && (b11 = copysign(bmin, b11))
    abs(b22) < bmin && (b22 = copysign(bmin, b22))
    bnorm = max(abs(b11), abs(b12) + abs(b22), safmin)
    bsize = max(abs(b11), abs(b22))
    bscale = ONE / bsize
    b11 *= bscale; b12 *= bscale; b22 *= bscale
    binv11 = ONE / b11; binv22 = ONE / b22
    s1 = a11 * binv11; s2 = a22 * binv22
    local as12, ss, abi22, pp, shift
    if abs(s1) <= abs(s2)
        as12 = a12 - s1 * b12; as22 = a22 - s1 * b22
        ss = a21 * (binv11 * binv22); abi22 = as22 * binv22 - ss * b12
        pp = HALF * abi22; shift = s1
    else
        as12 = a12 - s2 * b12; as11 = a11 - s2 * b11
        ss = a21 * (binv11 * binv22); abi22 = -ss * b12
        pp = HALF * (as11 * binv11 + abi22); shift = s2
    end
    qq = ss * as12
    local discr, rr
    if abs(pp * rtmin) >= ONE
        discr = (rtmin * pp)^2 + qq * safmin; rr = sqrt(abs(discr)) * rtmax
    else
        if pp^2 + abs(qq) <= safmin
            discr = (rtmax * pp)^2 + qq * safmax; rr = sqrt(abs(discr)) * rtmin
        else
            discr = pp^2 + qq; rr = sqrt(abs(discr))
        end
    end
    local wr1, wr2, wi
    if discr >= ZERO || rr == ZERO
        sum = pp + copysign(rr, pp); diff = pp - copysign(rr, pp)
        wbig = shift + sum; wsmall = shift + diff
        if HALF * abs(wbig) > max(abs(wsmall), safmin)
            wdet = (a11 * a22 - a12 * a21) * (binv11 * binv22); wsmall = wdet / wbig
        end
        if pp > abi22
            wr1 = min(wbig, wsmall); wr2 = max(wbig, wsmall)
        else
            wr1 = max(wbig, wsmall); wr2 = min(wbig, wsmall)
        end
        wi = ZERO
    else
        wr1 = shift + pp; wr2 = wr1; wi = rr
    end
    # Further scaling (SCALE1, SCALE2)
    c1 = bsize * (safmin * max(ONE, ascale))
    c2 = safmin * max(ONE, bnorm)
    c3 = bsize * safmin
    c4 = (ascale <= ONE && bsize <= ONE) ? min(ONE, (ascale / safmin) * bsize) : ONE
    c5 = (ascale <= ONE || bsize <= ONE) ? min(ONE, ascale * bsize) : ONE
    scale1 = ZERO; scale2 = ZERO
    wabs = abs(wr1) + abs(wi)
    wsize = max(safmin, c1, FUZZY1 * (wabs * c2 + c3), min(c4, HALF * max(wabs, c5)))
    if wsize != ONE
        wscale = ONE / wsize
        if wsize > ONE
            scale1 = (max(ascale, bsize) * wscale) * min(ascale, bsize)
        else
            scale1 = (min(ascale, bsize) * wscale) * max(ascale, bsize)
        end
        wr1 *= wscale
        if wi != ZERO
            wi *= wscale; wr2 = wr1; scale2 = scale1
        end
    else
        scale1 = ascale * bsize; scale2 = scale1
    end
    if wi == ZERO
        wsize = max(safmin, c1, FUZZY1 * (abs(wr2) * c2 + c3), min(c4, HALF * max(abs(wr2), c5)))
        if wsize != ONE
            wscale = ONE / wsize
            if wsize > ONE
                scale2 = (max(ascale, bsize) * wscale) * min(ascale, bsize)
            else
                scale2 = (min(ascale, bsize) * wscale) * max(ascale, bsize)
            end
            wr2 *= wscale
        else
            scale2 = ascale * bsize
        end
    end
    return scale1, scale2, wr1, wr2, wi
end

# ── DLASV2 (SVD of a real 2×2 upper-triangular [f g; 0 h]), Reference-LAPACK dlasv2.f ──────────────────
# Returns (ssmin, ssmax, snr, csr, snl, csl).
function _lasv2(f::R, g::R, h::R) where {R <: Real}
    ZERO = zero(R); ONE = one(R); TWO = R(2); FOUR = R(4); HALF = R(0.5)
    ft = f; fa = abs(ft); ht = h; ha = abs(h)
    pmax = 1; swap = ha > fa
    if swap
        pmax = 3
        ft, ht = ht, ft; fa, ha = ha, fa
    end
    gt = g; ga = abs(gt)
    local ssmin, ssmax, clt, crt, slt, srt
    # Zero tests: `_exactzero` where a term is skipped (the partials of a dual zero must not be),
    # `_valzero` where a division or a square root at zero is avoided.
    if _exactzero(ga)
        ssmin = ha; ssmax = fa; clt = ONE; crt = ONE; slt = ZERO; srt = ZERO
    else
        gasmal = true
        if ga > fa
            pmax = 2
            if (fa / ga) < eps(R) / 2
                gasmal = false
                ssmax = ga
                ssmin = ha > ONE ? fa / (ga / ha) : (fa / ga) * ha
                clt = ONE; slt = ht / gt; srt = ONE; crt = ft / gt
            end
        end
        if gasmal
            d = fa - ha
            l = (_valzero(fa) || _exactzero(d - fa)) ? ONE : d / fa
            m = gt / ft
            t = TWO - l
            mm = m * m; tt = t * t
            s = sqrt(tt + mm)
            r = _valzero(l) ? abs(m) : sqrt(l * l + mm)
            a = HALF * (s + r)
            ssmin = ha / a; ssmax = fa * a
            if _valzero(mm)
                if _valzero(l)
                    t = copysign(TWO, ft) * copysign(ONE, gt)
                else
                    t = gt / copysign(d, ft) + m / t
                end
            else
                t = (m / (s + t) + m / (r + l)) * (ONE + a)
            end
            l = sqrt(t * t + FOUR)
            crt = TWO / l; srt = t / l
            clt = (crt + srt * m) / a
            slt = (ht / ft) * srt / a
        end
    end
    local csl, snl, csr, snr
    if swap
        csl = srt; snl = crt; csr = slt; snr = clt
    else
        csl = clt; snl = slt; csr = crt; snr = srt
    end
    local tsign
    if pmax == 1
        tsign = copysign(ONE, csr) * copysign(ONE, csl) * copysign(ONE, f)
    elseif pmax == 2
        tsign = copysign(ONE, snr) * copysign(ONE, csl) * copysign(ONE, g)
    else
        tsign = copysign(ONE, snr) * copysign(ONE, snl) * copysign(ONE, h)
    end
    ssmax = copysign(ssmax, tsign)
    ssmin = copysign(ssmin, tsign * copysign(ONE, f) * copysign(ONE, h))
    return ssmin, ssmax, snr, csr, snl, csl
end

# ── DLARFG on a short vector (real) — mirrors hseqr.jl `_hqr_larfg!` ────────────────────────────────────
@inline function _qz_larfg!(v::AbstractVector{R}, nr::Int) where {R <: Real}
    nr <= 1 && return zero(R)
    @inbounds begin
        α = v[1]
        xnorm = _hqr_xnorm(v, 2:nr)                       # DNRM2-safe (hseqr.jl)
        xnorm == zero(R) && return zero(R)
        β = -copysign(hypot(α, xnorm), α)
        safmn = _qz_safmin(R) / (eps(R) / 2)
        knt = 0
        if abs(β) < safmn
            rsafmn = one(R) / safmn
            while true
                knt += 1
                for i in 2:nr
                    v[i] *= rsafmn
                end
                β *= rsafmn; α *= rsafmn
                (abs(β) < safmn && knt < 20) || break
            end
            xnorm = _hqr_xnorm(v, 2:nr); β = -copysign(hypot(α, xnorm), α)
        end
        τ = (β - α) / β
        s = one(R) / (α - β)
        for i in 2:nr
            v[i] *= s
        end
        for _ in 1:knt
            β *= safmn
        end
        v[1] = β
        return τ
    end
end

# Frobenius norm of the ilo:ihi diagonal block (DLANHS 'F' role — subdiagonal included for H).
# Scaled by the largest entry, so the squares neither overflow nor underflow.
@inline function _qz_fnorm(A::AbstractMatrix{T}, ilo::Int, ihi::Int) where {T}
    R = real(T); amax = zero(R)
    @inbounds for j in ilo:ihi, i in ilo:ihi
        amax = max(amax, abs(A[i, j]))
    end
    (_valzero(amax) || !isfinite(amax)) && return amax
    s = zero(R)
    @inbounds for j in ilo:ihi, i in ilo:ihi
        s += abs2(A[i, j] / amax)
    end
    return amax * sqrt(s)
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  hgeqz (REAL) — QZ iteration → real generalized Schur form (dhgeqz)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
function _hgeqz!(
        wantt::Bool, wantq::Bool, wantz::Bool, H::AbstractMatrix{R}, T::AbstractMatrix{R},
        ilo::Int, ihi::Int, alphar::AbstractVector{R}, alphai::AbstractVector{R}, beta::AbstractVector{R},
        Q::AbstractMatrix{R}, Z::AbstractMatrix{R}
    ) where {R <: Real}
    n = size(H, 1)
    ONE = one(R); ZERO = zero(R); HALF = R(0.5); SAFETY = R(100)
    ilschr = wantt; ilq = wantq; ilz = wantz
    safmin = _qz_safmin(R); safmax = ONE / safmin; ulp = eps(R)
    anorm = _qz_fnorm(H, ilo, ihi); bnorm = _qz_fnorm(T, ilo, ihi)
    atol = max(safmin, ulp * anorm); btol = max(safmin, ulp * bnorm)
    ascale = ONE / max(safmin, anorm); bscale = ONE / max(safmin, bnorm)
    info = 0
    # The implicit-shift Householder vector. FIXED length 3, and all three slots are written immediately
    # before every `_qz_larfg!`, so it needs no fill!. The scope spans the rest of the routine: `v` is
    # used deep inside the QZ sweep loops, but the BORROW is here, at the top level of the scope, which
    # is what `@scope` requires — one buffer for the whole call, not one per iteration.
    @scope arn begin
        v = borrow!(arn, R, 3)
        # Set eigenvalues ihi+1:n
        @inbounds for j in (ihi + 1):n
            if T[j, j] < ZERO
                if ilschr
                    for jr in 1:j
                        H[jr, j] = -H[jr, j]; T[jr, j] = -T[jr, j]
                    end
                else
                    H[j, j] = -H[j, j]; T[j, j] = -T[j, j]
                end
                if ilz
                    for jr in 1:n
                        Z[jr, j] = -Z[jr, j]
                    end
                end
            end
            alphar[j] = H[j, j]; alphai[j] = ZERO; beta[j] = T[j, j]
        end
        if ihi >= ilo
            ilast = ihi
            if ilschr
                ifrstm = 1; ilastm = n
            else
                ifrstm = ilo; ilastm = ihi
            end
            iiter = 0; eshift = ZERO; maxit = 30 * (ihi - ilo + 1)
            converged = false
            jiter = 0
            @inbounds while jiter < maxit
                jiter += 1
                # ═══ Split the matrix if possible ═══
                route = 0            # 70, 80, 110  (0 = still searching)
                ifirst = 0
                if ilast == ilo
                    route = 80
                elseif abs(H[ilast, ilast - 1]) <= max(safmin, ulp * (abs(H[ilast, ilast]) + abs(H[ilast - 1, ilast - 1])))
                    H[ilast, ilast - 1] = ZERO; route = 80
                end
                if route == 0 && abs(T[ilast, ilast]) <= btol
                    T[ilast, ilast] = ZERO; route = 70
                end
                if route == 0
                    dropped = true
                    for j in (ilast - 1):-1:ilo
                        if j == ilo
                            ilazro = true
                        elseif abs(H[j, j - 1]) <= max(safmin, ulp * (abs(H[j, j]) + abs(H[j - 1, j - 1])))
                            H[j, j - 1] = ZERO; ilazro = true
                        else
                            ilazro = false
                        end
                        if abs(T[j, j]) < btol
                            T[j, j] = ZERO
                            ilazr2 = false
                            if !ilazro
                                temp = abs(H[j, j - 1]); temp2 = abs(H[j, j]); tempr = max(temp, temp2)
                                if tempr < ONE && tempr != ZERO
                                    temp /= tempr; temp2 /= tempr
                                end
                                if temp * (ascale * abs(H[j + 1, j])) <= temp2 * (ascale * atol)
                                    ilazr2 = true
                                end
                            end
                            if ilazro || ilazr2
                                routed = false
                                for jch in j:(ilast - 1)
                                    c, s, r = _lartg(H[jch, jch], H[jch + 1, jch])
                                    H[jch, jch] = r; H[jch + 1, jch] = ZERO
                                    _grot_rows!(H, jch, jch + 1, jch + 1, ilastm, c, s)
                                    _grot_rows!(T, jch, jch + 1, jch + 1, ilastm, c, s)
                                    ilq && _grot_cols!(Q, jch, jch + 1, 1, n, c, s)
                                    ilazr2 && (H[jch, jch - 1] = H[jch, jch - 1] * c)
                                    ilazr2 = false
                                    if abs(T[jch + 1, jch + 1]) >= btol
                                        if jch + 1 >= ilast
                                            route = 80
                                        else
                                            ifirst = jch + 1; route = 110
                                        end
                                        routed = true; break
                                    end
                                    T[jch + 1, jch + 1] = ZERO
                                end
                                routed || (route = 70)
                            else
                                for jch in j:(ilast - 1)
                                    c, s, r = _lartg(T[jch, jch + 1], T[jch + 1, jch + 1])
                                    T[jch, jch + 1] = r; T[jch + 1, jch + 1] = ZERO
                                    jch < ilastm - 1 && _grot_rows!(T, jch, jch + 1, jch + 2, ilastm, c, s)
                                    _grot_rows!(H, jch, jch + 1, jch - 1, ilastm, c, s)
                                    ilq && _grot_cols!(Q, jch, jch + 1, 1, n, c, s)
                                    c, s, r = _lartg(H[jch + 1, jch], H[jch + 1, jch - 1])
                                    H[jch + 1, jch] = r; H[jch + 1, jch - 1] = ZERO
                                    _grot_cols!(H, jch, jch - 1, ifrstm, jch, c, s)
                                    _grot_cols!(T, jch, jch - 1, ifrstm, jch - 1, c, s)
                                    ilz && _grot_cols!(Z, jch, jch - 1, 1, n, c, s)
                                end
                                route = 70
                            end
                            dropped = false; break
                        elseif ilazro
                            ifirst = j; route = 110; dropped = false; break
                        end
                    end
                    if dropped
                        info = n + 1; converged = false; break
                    end
                end

                # ═══ route 70: T(ilast,ilast)=0 — clear H(ilast,ilast-1) ═══
                if route == 70
                    c, s, r = _lartg(H[ilast, ilast], H[ilast, ilast - 1])
                    H[ilast, ilast] = r; H[ilast, ilast - 1] = ZERO
                    _grot_cols!(H, ilast, ilast - 1, ifrstm, ilast - 1, c, s)
                    _grot_cols!(T, ilast, ilast - 1, ifrstm, ilast - 1, c, s)
                    ilz && _grot_cols!(Z, ilast, ilast - 1, 1, n, c, s)
                    route = 80
                end

                # ═══ route 80: standardize trailing 1×1, set α,β ═══
                if route == 80
                    if T[ilast, ilast] < ZERO
                        if ilschr
                            for j in ifrstm:ilast
                                H[j, ilast] = -H[j, ilast]; T[j, ilast] = -T[j, ilast]
                            end
                        else
                            H[ilast, ilast] = -H[ilast, ilast]; T[ilast, ilast] = -T[ilast, ilast]
                        end
                        if ilz
                            for j in 1:n
                                Z[j, ilast] = -Z[j, ilast]
                            end
                        end
                    end
                    alphar[ilast] = H[ilast, ilast]; alphai[ilast] = ZERO; beta[ilast] = T[ilast, ilast]
                    ilast -= 1
                    if ilast < ilo
                        converged = true; break
                    end
                    iiter = 0; eshift = ZERO
                    if !ilschr
                        ilastm = ilast
                        ifrstm > ilast && (ifrstm = ilo)
                    end
                    continue     # GO TO 350
                end

                # ═══ route 110: QZ step ═══
                iiter += 1
                !ilschr && (ifrstm = ifirst)
                # ── Compute shifts ──
                usedouble = false
                local s1::R, wr::R
                if (iiter ÷ 10) * 10 == iiter
                    # exceptional shift (single)
                    if (R(maxit) * safmin) * abs(H[ilast, ilast - 1]) < abs(T[ilast - 1, ilast - 1])
                        eshift = H[ilast, ilast - 1] / T[ilast - 1, ilast - 1]
                    else
                        eshift = eshift + ONE / (safmin * R(maxit))
                    end
                    s1 = ONE; wr = eshift
                else
                    s1, s2, wr, wr2, wi = _lag2(
                        H[ilast - 1, ilast - 1], H[ilast, ilast - 1], H[ilast - 1, ilast],
                        H[ilast, ilast], T[ilast - 1, ilast - 1], T[ilast - 1, ilast], T[ilast, ilast], safmin * SAFETY
                    )
                    if abs((wr / s1) * T[ilast, ilast] - H[ilast, ilast]) >
                            abs((wr2 / s2) * T[ilast, ilast] - H[ilast, ilast])
                        wr, wr2 = wr2, wr; s1, s2 = s2, s1
                    end
                    wi != ZERO && (usedouble = true)
                end

                if !usedouble
                    # ── Fiddle with shift to avoid overflow ──
                    temp = min(ascale, ONE) * (HALF * safmax)
                    scale = s1 > temp ? temp / s1 : ONE
                    temp = min(bscale, ONE) * (HALF * safmax)
                    abs(wr) > temp && (scale = min(scale, temp / abs(wr)))
                    s1 = scale * s1; wr = scale * wr
                    # ── Two consecutive small subdiagonals ──
                    istart = ifirst
                    for j in (ilast - 1):-1:(ifirst + 1)
                        istart = j
                        temp = abs(s1 * H[j, j - 1])
                        temp2 = abs(s1 * H[j, j] - wr * T[j, j])
                        tempr = max(temp, temp2)
                        if tempr < ONE && tempr != ZERO
                            temp /= tempr; temp2 /= tempr
                        end
                        if abs((ascale * H[j + 1, j]) * temp) <= (ascale * atol) * temp2
                            break
                        end
                        istart = ifirst
                    end
                    # ── Single-shift QZ sweep ──
                    temp = s1 * H[istart, istart] - wr * T[istart, istart]
                    temp2 = s1 * H[istart + 1, istart]
                    c, s, tempr = _lartg(temp, temp2)
                    for j in istart:(ilast - 1)
                        if j > istart
                            c, s, r = _lartg(H[j, j - 1], H[j + 1, j - 1])
                            H[j, j - 1] = r; H[j + 1, j - 1] = ZERO
                        end
                        _grot_rows!(H, j, j + 1, j, ilastm, c, s)
                        _grot_rows!(T, j, j + 1, j, ilastm, c, s)
                        ilq && _grot_cols!(Q, j, j + 1, 1, n, c, s)
                        c, s, r = _lartg(T[j + 1, j + 1], T[j + 1, j])
                        T[j + 1, j + 1] = r; T[j + 1, j] = ZERO
                        _grot_cols!(H, j + 1, j, ifrstm, min(j + 2, ilast), c, s)
                        _grot_cols!(T, j + 1, j, ifrstm, j, c, s)
                        ilz && _grot_cols!(Z, j + 1, j, 1, n, c, s)
                    end
                    continue    # GO TO 350
                end

                # ═══ route 200: Francis double-shift ═══
                if ifirst + 1 == ilast
                    # 2×2 block with complex eigenvalues
                    b22, b11, sr, cr, sl, cl = _lasv2(T[ilast - 1, ilast - 1], T[ilast - 1, ilast], T[ilast, ilast])
                    if b11 < ZERO
                        cr = -cr; sr = -sr; b11 = -b11; b22 = -b22
                    end
                    _grot_rows!(H, ilast - 1, ilast, ilast - 1, ilastm, cl, sl)
                    _grot_cols!(H, ilast - 1, ilast, ifrstm, ilast, cr, sr)
                    ilast < ilastm && _grot_rows!(T, ilast - 1, ilast, ilast + 1, ilastm, cl, sl)
                    ifrstm < ilast - 1 && _grot_cols!(T, ilast - 1, ilast, ifrstm, ifirst, cr, sr)
                    ilq && _grot_cols!(Q, ilast - 1, ilast, 1, n, cl, sl)
                    ilz && _grot_cols!(Z, ilast - 1, ilast, 1, n, cr, sr)
                    T[ilast - 1, ilast - 1] = b11; T[ilast - 1, ilast] = ZERO
                    T[ilast, ilast - 1] = ZERO; T[ilast, ilast] = b22
                    if b22 < ZERO
                        for j in ifrstm:ilast
                            H[j, ilast] = -H[j, ilast]; T[j, ilast] = -T[j, ilast]
                        end
                        if ilz
                            for j in 1:n
                                Z[j, ilast] = -Z[j, ilast]
                            end
                        end
                        b22 = -b22
                    end
                    # recompute shift
                    s1, tmpS2, wr, tmp2, wi = _lag2(
                        H[ilast - 1, ilast - 1], H[ilast, ilast - 1], H[ilast - 1, ilast],
                        H[ilast, ilast], T[ilast - 1, ilast - 1], T[ilast - 1, ilast], T[ilast, ilast], safmin * SAFETY
                    )
                    if wi == ZERO
                        continue      # standardization perturbed shift onto real line → GO TO 350
                    end
                    s1inv = ONE / s1
                    a11 = H[ilast - 1, ilast - 1]; a21 = H[ilast, ilast - 1]
                    a12 = H[ilast - 1, ilast]; a22 = H[ilast, ilast]
                    c11r = s1 * a11 - wr * b11; c11i = -wi * b11
                    c12 = s1 * a12; c21 = s1 * a21
                    c22r = s1 * a22 - wr * b22; c22i = -wi * b22
                    local cz::R, szr::R, szi::R
                    if abs(c11r) + abs(c11i) + abs(c12) > abs(c21) + abs(c22r) + abs(c22i)
                        t1 = _lapy3(c12, c11r, c11i)
                        cz = c12 / t1; szr = -c11r / t1; szi = -c11i / t1
                    else
                        cz = _lapy2(c22r, c22i)
                        if cz <= safmin
                            cz = ZERO; szr = ONE; szi = ZERO
                        else
                            tempr = c22r / cz; tempi = c22i / cz
                            t1 = _lapy2(cz, c21)
                            cz = cz / t1; szr = -c21 * tempr / t1; szi = c21 * tempi / t1
                        end
                    end
                    an = abs(a11) + abs(a12) + abs(a21) + abs(a22)
                    bn = abs(b11) + abs(b22)
                    wabs = abs(wr) + abs(wi)
                    local cq::R, sqr::R, sqi::R
                    if s1 * an > wabs * bn
                        cq = cz * b11; sqr = szr * b22; sqi = -szi * b22
                    else
                        a1r = cz * a11 + szr * a12; a1i = szi * a12
                        a2r = cz * a21 + szr * a22; a2i = szi * a22
                        cq = _lapy2(a1r, a1i)
                        if cq <= safmin
                            cq = ZERO; sqr = ONE; sqi = ZERO
                        else
                            tempr = a1r / cq; tempi = a1i / cq
                            sqr = tempr * a2r + tempi * a2i; sqi = tempi * a2r - tempr * a2i
                        end
                    end
                    t1 = _lapy3(cq, sqr, sqi)
                    cq = cq / t1; sqr = sqr / t1; sqi = sqi / t1
                    tempr = sqr * szr - sqi * szi; tempi = sqr * szi + sqi * szr
                    b1r = cq * cz * b11 + tempr * b22; b1i = tempi * b22
                    b1a = _lapy2(b1r, b1i)
                    b2r = cq * cz * b22 + tempr * b11; b2i = -tempi * b11
                    b2a = _lapy2(b2r, b2i)
                    beta[ilast - 1] = b1a; beta[ilast] = b2a
                    alphar[ilast - 1] = (wr * b1a) * s1inv; alphai[ilast - 1] = (wi * b1a) * s1inv
                    alphar[ilast] = (wr * b2a) * s1inv; alphai[ilast] = -(wi * b2a) * s1inv
                    ilast = ifirst - 1
                    if ilast < ilo
                        converged = true; break
                    end
                    iiter = 0; eshift = ZERO
                    if !ilschr
                        ilastm = ilast
                        ifrstm > ilast && (ifrstm = ilo)
                    end
                    continue    # GO TO 350
                else
                    # Usual case: 3×3 or larger — Francis implicit double shift
                    ad11 = (ascale * H[ilast - 1, ilast - 1]) / (bscale * T[ilast - 1, ilast - 1])
                    ad21 = (ascale * H[ilast, ilast - 1]) / (bscale * T[ilast - 1, ilast - 1])
                    ad12 = (ascale * H[ilast - 1, ilast]) / (bscale * T[ilast, ilast])
                    ad22 = (ascale * H[ilast, ilast]) / (bscale * T[ilast, ilast])
                    u12 = T[ilast - 1, ilast] / T[ilast, ilast]
                    ad11l = (ascale * H[ifirst, ifirst]) / (bscale * T[ifirst, ifirst])
                    ad21l = (ascale * H[ifirst + 1, ifirst]) / (bscale * T[ifirst, ifirst])
                    ad12l = (ascale * H[ifirst, ifirst + 1]) / (bscale * T[ifirst + 1, ifirst + 1])
                    ad22l = (ascale * H[ifirst + 1, ifirst + 1]) / (bscale * T[ifirst + 1, ifirst + 1])
                    ad32l = (ascale * H[ifirst + 2, ifirst + 1]) / (bscale * T[ifirst + 1, ifirst + 1])
                    u12l = T[ifirst, ifirst + 1] / T[ifirst + 1, ifirst + 1]
                    v[1] = (ad11 - ad11l) * (ad22 - ad11l) - ad12 * ad21 + ad21 * u12 * ad11l +
                        (ad12l - ad11l * u12l) * ad21l
                    v[2] = ((ad22l - ad11l) - ad21l * u12l - (ad11 - ad11l) - (ad22 - ad11l) + ad21 * u12) * ad21l
                    v[3] = ad32l * ad21l
                    istart = ifirst
                    tau = _qz_larfg!(v, 3); v[1] = ONE
                    # Sweep
                    for j in istart:(ilast - 2)
                        if j > istart
                            v[1] = H[j, j - 1]; v[2] = H[j + 1, j - 1]; v[3] = H[j + 2, j - 1]
                            tau = _qz_larfg!(v, 3)
                            H[j, j - 1] = v[1]; v[1] = ONE
                            H[j + 1, j - 1] = ZERO; H[j + 2, j - 1] = ZERO
                        end
                        v2 = v[2]; v3 = v[3]
                        t2 = tau * v2; t3 = tau * v3
                        # Apply 3×3 Householder from the LEFT to H, T
                        for jc in j:ilastm
                            temp = H[j, jc] + v2 * H[j + 1, jc] + v3 * H[j + 2, jc]
                            H[j, jc] -= temp * tau; H[j + 1, jc] -= temp * t2; H[j + 2, jc] -= temp * t3
                            temp2 = T[j, jc] + v2 * T[j + 1, jc] + v3 * T[j + 2, jc]
                            T[j, jc] -= temp2 * tau; T[j + 1, jc] -= temp2 * t2; T[j + 2, jc] -= temp2 * t3
                        end
                        if ilq
                            for jr in 1:n
                                temp = Q[jr, j] + v2 * Q[jr, j + 1] + v3 * Q[jr, j + 2]
                                Q[jr, j] -= temp * tau; Q[jr, j + 1] -= temp * t2; Q[jr, j + 2] -= temp * t3
                            end
                        end
                        # Zero j-th column of T (DLAGBC): swap rows to pivot, LU-factor, solve
                        ilpivt = false
                        temp = max(abs(T[j + 1, j + 1]), abs(T[j + 1, j + 2]))
                        temp2 = max(abs(T[j + 2, j + 1]), abs(T[j + 2, j + 2]))
                        local u1::R, u2::R, scale::R, w11::R, w12::R, w21::R, w22::R
                        if max(temp, temp2) < safmin
                            scale = ZERO; u1 = ONE; u2 = ZERO
                        else
                            if temp >= temp2
                                w11 = T[j + 1, j + 1]; w21 = T[j + 2, j + 1]; w12 = T[j + 1, j + 2]; w22 = T[j + 2, j + 2]
                                u1 = T[j + 1, j]; u2 = T[j + 2, j]
                            else
                                w21 = T[j + 1, j + 1]; w11 = T[j + 2, j + 1]; w22 = T[j + 1, j + 2]; w12 = T[j + 2, j + 2]
                                u2 = T[j + 1, j]; u1 = T[j + 2, j]
                            end
                            if abs(w12) > abs(w11)
                                ilpivt = true
                                w12, w11 = w11, w12; w22, w21 = w21, w22
                            end
                            temp = w21 / w11
                            u2 = u2 - temp * u1; w22 = w22 - temp * w12; w21 = ZERO
                            scale = ONE
                            if abs(w22) < safmin
                                scale = ZERO; u2 = ONE; u1 = -w12 / w11
                            else
                                abs(w22) < abs(u2) && (scale = abs(w22 / u2))
                                abs(w11) < abs(u1) && (scale = min(scale, abs(w11 / u1)))
                                u2 = (scale * u2) / w22
                                u1 = (scale * u1 - w12 * u2) / w11
                            end
                        end
                        if ilpivt
                            u1, u2 = u2, u1
                        end
                        t1 = sqrt(scale^2 + u1^2 + u2^2)
                        tau = ONE + scale / t1
                        vs = -ONE / (scale + t1)
                        v[1] = ONE; v[2] = vs * u1; v[3] = vs * u2
                        v2 = v[2]; v3 = v[3]; t2 = tau * v2; t3 = tau * v3
                        # Apply from the RIGHT
                        for jr in ifrstm:min(j + 3, ilast)
                            temp = H[jr, j] + v2 * H[jr, j + 1] + v3 * H[jr, j + 2]
                            H[jr, j] -= temp * tau; H[jr, j + 1] -= temp * t2; H[jr, j + 2] -= temp * t3
                        end
                        for jr in ifrstm:(j + 2)
                            temp = T[jr, j] + v2 * T[jr, j + 1] + v3 * T[jr, j + 2]
                            T[jr, j] -= temp * tau; T[jr, j + 1] -= temp * t2; T[jr, j + 2] -= temp * t3
                        end
                        if ilz
                            for jr in 1:n
                                temp = Z[jr, j] + v2 * Z[jr, j + 1] + v3 * Z[jr, j + 2]
                                Z[jr, j] -= temp * tau; Z[jr, j + 1] -= temp * t2; Z[jr, j + 2] -= temp * t3
                            end
                        end
                        T[j + 1, j] = ZERO; T[j + 2, j] = ZERO
                    end
                    # Last elements: use Givens rotations
                    jl = ilast - 1
                    c, s, r = _lartg(H[jl, jl - 1], H[jl + 1, jl - 1])
                    H[jl, jl - 1] = r; H[jl + 1, jl - 1] = ZERO
                    _grot_rows!(H, jl, jl + 1, jl, ilastm, c, s)
                    _grot_rows!(T, jl, jl + 1, jl, ilastm, c, s)
                    ilq && _grot_cols!(Q, jl, jl + 1, 1, n, c, s)
                    c, s, r = _lartg(T[jl + 1, jl + 1], T[jl + 1, jl])
                    T[jl + 1, jl + 1] = r; T[jl + 1, jl] = ZERO
                    _grot_cols!(H, jl + 1, jl, ifrstm, ilast, c, s)
                    _grot_cols!(T, jl + 1, jl, ifrstm, ilast - 1, c, s)
                    ilz && _grot_cols!(Z, jl + 1, jl, 1, n, c, s)
                    continue    # GO TO 350
                end
            end
            if !converged
                iszero(info) && (info = ilast)
                # NON-CONVERGENCE: alphar/alphai[ilo:ilast] are not eigenvalues (reference LAPACK marks
                # 1:info invalid), and they are arena scratch that `hgeqz!` reads back at every index.
                # Zeroing the range keeps another borrower's bytes out of the caller's `alpha`.
                @inbounds for i in ilo:min(ilast, n)
                    alphar[i] = zero(R); alphai[i] = zero(R)
                end
            end
        end
        # Set eigenvalues 1:ilo-1
        @inbounds for j in 1:(ilo - 1)
            if T[j, j] < ZERO
                if ilschr
                    for jr in 1:j
                        H[jr, j] = -H[jr, j]; T[jr, j] = -T[jr, j]
                    end
                else
                    H[j, j] = -H[j, j]; T[j, j] = -T[j, j]
                end
                if ilz
                    for jr in 1:n
                        Z[jr, j] = -Z[jr, j]
                    end
                end
            end
            alphar[j] = H[j, j]; alphai[j] = ZERO; beta[j] = T[j, j]
        end
        return info
    end
end

"""
    hgeqz!(job, compq, compz, H, T, alpha, beta, Q, Z; ilo=1, ihi=size(H,1)) -> info

QZ iteration on a generalized Hessenberg-triangular pair `(H,T)` (`H` upper Hessenberg, `T` upper
triangular) → generalized Schur form (LAPACK dhgeqz/zhgeqz). `job='E'` eigenvalues only, `'S'` full
Schur (`H→S`, `T→P`). `compq`/`compz` ∈ `'N'`/`'I'`/`'V'` accumulate `Q`/`Z`. Eigenvalues are
`α[i]/β[i]`. Returns `info` (0 = success; `1≤info≤n` = the QZ iteration did not converge, and only
`α[i]/β[i]` for `i > info` are eigenvalues; `n+1` for real and `2n+1`
for complex element types = the search for a negligible entry found no place to stop, as with NaN input). The caller must test it: `H`, `T` are not in Schur form
when it is nonzero.

Throws `ArgumentError` for a `job`/`compq`/`compz` letter other than the uppercase ones above or an
`ilo`/`ihi` outside `1 ≤ ilo`, `ilo-1 ≤ ihi ≤ n`, and `DimensionMismatch` unless `H`, `T` (and `Q`, `Z`
when accumulated) are n×n and `alpha`, `beta` hold at least n elements.

REAL `T<:Real`: `alpha::Vector{<:Complex}` (real+imag parts, conjugate pairs), `beta::Vector{<:Real}`.
COMPLEX `T<:Complex`: `alpha,beta::Vector{T}`.

DUAL numbers (real or complex): the Schur form of the values, corrected to first order, for both `job`
letters. A positive `info` is that of the iteration on the values, or the last row of a diagonal block
whose eigenvalue equals that of an earlier block while the partials couple the two: such an eigenvalue
has no derivative. `alpha` and `beta` are then all zero. In a 2×2 block `T` is diagonal in value and upper
triangular in the partials.
"""
function hgeqz!(
        job::AbstractChar, compq::AbstractChar, compz::AbstractChar, H::AbstractMatrix{R},
        T::AbstractMatrix{R}, alpha::AbstractVector{<:Complex}, beta::AbstractVector{R},
        Q::AbstractMatrix{R}, Z::AbstractMatrix{R}; ilo::Integer = 1, ihi::Integer = size(H, 1)
    ) where {R <: Real}
    Base.require_one_based_indexing(H, T, alpha, beta, Q, Z)
    n = size(H, 1)
    (job == 'E' || job == 'S') || _qz_throw_opt(:hgeqz!, "job", "'E' or 'S'", Char(job))
    wantt = job == 'S'
    wantq = _qz_comp(:hgeqz!, "compq", compq); wantz = _qz_comp(:hgeqz!, "compz", compz)
    _qz_square(:hgeqz!, "H", H, n); _qz_square(:hgeqz!, "T", T, n)
    wantq && _qz_square(:hgeqz!, "Q", Q, n)
    wantz && _qz_square(:hgeqz!, "Z", Z, n)
    length(alpha) >= n || _qz_throw_len(:hgeqz!, "alpha", n, length(alpha))
    length(beta) >= n || _qz_throw_len(:hgeqz!, "beta", n, length(beta))
    _qz_range(:hgeqz!, Int(ilo), Int(ihi), n)
    isnothing(_dualV(R)) || return _gate(_hgeqz_dual!, compq, compz, H, T, Int(ilo), Int(ihi), alpha, beta, Q, Z)::Int
    _qz_init_qz!(compq, Q, n); _qz_init_qz!(compz, Z, n)
    # The real/imag halves of the eigenvalues, split because `_hgeqz!` is the DHGEQZ transcription and
    # writes them separately; they are recombined into `alpha` below. Arena borrows (arena.jl) of exact
    # length n. No fill!: every exit path of `_hgeqz!` assigns both halves at every index — its
    # non-convergence arm, which every failing exit goes through, zeroes ilo:ilast.
    # The scope SPANS BOTH STATEMENTS: `alphar`/`alphai` are written by `_hgeqz!` and read back by the
    # recombination loop, so it cannot close between them.
    # ESCAPE AUDIT: both handles go DOWN into `_hgeqz!` (this file, above) and nowhere else. `_hgeqz!`
    # only indexes them (`alphar[j] = …`, `alphai[i] = …` — every use is a subscript, verified) and
    # never passes them to a callee, stores them in a field, or assigns a global; its own scratch is the
    # stage-1 `@scope` it opens for the length-3 shift vector. The recombination loop reads them into
    # the caller's `alpha`, so what leaves this block is `info` and values copied into caller storage.
    @scope arn begin
        alphar = borrow!(arn, R, n)
        alphai = borrow!(arn, R, n)
        info = _hgeqz!(wantt, wantq, wantz, H, T, Int(ilo), Int(ihi), alphar, alphai, beta, Q, Z)
        @inbounds for i in 1:n
            alpha[i] = Complex(alphar[i], alphai[i])
        end
        return info
    end
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  hgeqz (COMPLEX) — QZ iteration → complex generalized Schur (triangular) form (zhgeqz)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
function _zhgeqz!(
        wantt::Bool, wantq::Bool, wantz::Bool, H::AbstractMatrix{C}, T::AbstractMatrix{C},
        ilo::Int, ihi::Int, alpha::AbstractVector{C}, beta::AbstractVector{C},
        Q::AbstractMatrix{C}, Z::AbstractMatrix{C}
    ) where {C <: Complex}
    R = real(C)
    n = size(H, 1)
    ONE = one(R); ZERO = zero(R); HALF = R(0.5); CZERO = zero(C)
    cabs1(z) = abs(real(z)) + abs(imag(z))
    ilschr = wantt; ilq = wantq; ilz = wantz
    safmin = _qz_safmin(R); ulp = eps(R)
    anorm = _qz_fnorm(H, ilo, ihi); bnorm = _qz_fnorm(T, ilo, ihi)
    atol = max(safmin, ulp * anorm); btol = max(safmin, ulp * bnorm)
    ascale = ONE / max(safmin, anorm); bscale = ONE / max(safmin, bnorm)
    info = 0
    # Set eigenvalues ihi+1:n
    @inbounds for j in (ihi + 1):n
        absb = abs(T[j, j])
        if absb > safmin
            signbc = conj(T[j, j] / absb); T[j, j] = complex(absb)
            if ilschr
                for i in 1:(j - 1)
                    T[i, j] *= signbc
                end
                for i in 1:j
                    H[i, j] *= signbc
                end
            else
                H[j, j] *= signbc
            end
            ilz && (
                for i in 1:n
                    Z[i, j] *= signbc
                end
            )
        else
            T[j, j] = CZERO
        end
        alpha[j] = H[j, j]; beta[j] = T[j, j]
    end
    if ihi >= ilo
        ilast = ihi
        if ilschr
            ifrstm = 1; ilastm = n
        else
            ifrstm = ilo; ilastm = ihi
        end
        iiter = 0; eshift = CZERO; maxit = 30 * (ihi - ilo + 1)
        converged = false
        jiter = 0
        @inbounds while jiter < maxit
            jiter += 1
            # ═══ Split ═══
            route = 0; ifirst = 0
            if ilast == ilo
                route = 60
            elseif cabs1(H[ilast, ilast - 1]) <= max(safmin, ulp * (cabs1(H[ilast, ilast]) + cabs1(H[ilast - 1, ilast - 1])))
                H[ilast, ilast - 1] = CZERO; route = 60
            end
            if route == 0 && abs(T[ilast, ilast]) <= btol
                T[ilast, ilast] = CZERO; route = 50
            end
            if route == 0
                dropped = true
                for j in (ilast - 1):-1:ilo
                    if j == ilo
                        ilazro = true
                    elseif cabs1(H[j, j - 1]) <= max(safmin, ulp * (cabs1(H[j, j]) + cabs1(H[j - 1, j - 1])))
                        H[j, j - 1] = CZERO; ilazro = true
                    else
                        ilazro = false
                    end
                    if abs(T[j, j]) < btol
                        T[j, j] = CZERO
                        ilazr2 = false
                        if !ilazro
                            if cabs1(H[j, j - 1]) * (ascale * cabs1(H[j + 1, j])) <= cabs1(H[j, j]) * (ascale * atol)
                                ilazr2 = true
                            end
                        end
                        if ilazro || ilazr2
                            routed = false
                            for jch in j:(ilast - 1)
                                c, s, r = _zlartg(H[jch, jch], H[jch + 1, jch])
                                H[jch, jch] = r; H[jch + 1, jch] = CZERO
                                _zrot_rows!(H, jch, jch + 1, jch + 1, ilastm, c, s)
                                _zrot_rows!(T, jch, jch + 1, jch + 1, ilastm, c, s)
                                ilq && _zrot_cols!(Q, jch, jch + 1, 1, n, c, conj(s))
                                ilazr2 && (H[jch, jch - 1] = H[jch, jch - 1] * c)
                                ilazr2 = false
                                if cabs1(T[jch + 1, jch + 1]) >= btol
                                    if jch + 1 >= ilast
                                        route = 60
                                    else
                                        ifirst = jch + 1; route = 70
                                    end
                                    routed = true; break
                                end
                                T[jch + 1, jch + 1] = CZERO
                            end
                            routed || (route = 50)
                        else
                            for jch in j:(ilast - 1)
                                c, s, r = _zlartg(T[jch, jch + 1], T[jch + 1, jch + 1])
                                T[jch, jch + 1] = r; T[jch + 1, jch + 1] = CZERO
                                jch < ilastm - 1 && _zrot_rows!(T, jch, jch + 1, jch + 2, ilastm, c, s)
                                _zrot_rows!(H, jch, jch + 1, jch - 1, ilastm, c, s)
                                ilq && _zrot_cols!(Q, jch, jch + 1, 1, n, c, conj(s))
                                c, s, r = _zlartg(H[jch + 1, jch], H[jch + 1, jch - 1])
                                H[jch + 1, jch] = r; H[jch + 1, jch - 1] = CZERO
                                _zrot_cols!(H, jch, jch - 1, ifrstm, jch, c, s)
                                _zrot_cols!(T, jch, jch - 1, ifrstm, jch - 1, c, s)
                                ilz && _zrot_cols!(Z, jch, jch - 1, 1, n, c, s)
                            end
                            route = 50
                        end
                        dropped = false; break
                    elseif ilazro
                        ifirst = j; route = 70; dropped = false; break
                    end
                end
                if dropped
                    info = 2 * n + 1; converged = false; break
                end
            end

            # ═══ route 50: clear H(ilast,ilast-1) ═══
            if route == 50
                c, s, r = _zlartg(H[ilast, ilast], H[ilast, ilast - 1])
                H[ilast, ilast] = r; H[ilast, ilast - 1] = CZERO
                _zrot_cols!(H, ilast, ilast - 1, ifrstm, ilast - 1, c, s)
                _zrot_cols!(T, ilast, ilast - 1, ifrstm, ilast - 1, c, s)
                ilz && _zrot_cols!(Z, ilast, ilast - 1, 1, n, c, s)
                route = 60
            end

            # ═══ route 60: standardize B, set α,β ═══
            if route == 60
                absb = abs(T[ilast, ilast])
                if absb > safmin
                    signbc = conj(T[ilast, ilast] / absb); T[ilast, ilast] = complex(absb)
                    if ilschr
                        for i in ifrstm:(ilast - 1)
                            T[i, ilast] *= signbc
                        end
                        for i in ifrstm:ilast
                            H[i, ilast] *= signbc
                        end
                    else
                        H[ilast, ilast] *= signbc
                    end
                    ilz && (
                        for i in 1:n
                            Z[i, ilast] *= signbc
                        end
                    )
                else
                    T[ilast, ilast] = CZERO
                end
                alpha[ilast] = H[ilast, ilast]; beta[ilast] = T[ilast, ilast]
                ilast -= 1
                if ilast < ilo
                    converged = true; break
                end
                iiter = 0; eshift = CZERO
                if !ilschr
                    ilastm = ilast
                    ifrstm > ilast && (ifrstm = ilo)
                end
                continue
            end

            # ═══ route 70: QZ step ═══
            iiter += 1
            !ilschr && (ifrstm = ifirst)
            local shift::C
            if (iiter ÷ 10) * 10 != iiter
                # Wilkinson complex shift
                u12 = (bscale * T[ilast - 1, ilast]) / (bscale * T[ilast, ilast])
                ad11 = (ascale * H[ilast - 1, ilast - 1]) / (bscale * T[ilast - 1, ilast - 1])
                ad21 = (ascale * H[ilast, ilast - 1]) / (bscale * T[ilast - 1, ilast - 1])
                ad12 = (ascale * H[ilast - 1, ilast]) / (bscale * T[ilast, ilast])
                ad22 = (ascale * H[ilast, ilast]) / (bscale * T[ilast, ilast])
                abi22 = ad22 - u12 * ad21
                abi12 = ad12 - u12 * ad11
                shift = abi22
                ctemp = sqrt(abi12) * sqrt(ad21)
                temp = cabs1(ctemp)
                if ctemp != CZERO
                    x = HALF * (ad11 - shift)
                    temp2 = cabs1(x)
                    temp = max(temp, cabs1(x))
                    y = temp * sqrt((x / temp)^2 + (ctemp / temp)^2)
                    if temp2 > ZERO
                        if real(x / temp2) * real(y) + imag(x / temp2) * imag(y) < ZERO
                            y = -y
                        end
                    end
                    shift = shift - ctemp * _zladiv(ctemp, (x + y))
                end
            else
                # Exceptional shift
                if (iiter ÷ 20) * 20 == iiter && bscale * cabs1(T[ilast, ilast]) > safmin
                    eshift = eshift + (ascale * H[ilast, ilast]) / (bscale * T[ilast, ilast])
                else
                    eshift = eshift + (ascale * H[ilast, ilast - 1]) / (bscale * T[ilast - 1, ilast - 1])
                end
                shift = eshift
            end
            # Two consecutive small subdiagonals
            istart = ifirst
            ctemp = ascale * H[ifirst, ifirst] - shift * (bscale * T[ifirst, ifirst])
            found = false
            for j in (ilast - 1):-1:(ifirst + 1)
                istart = j
                ctemp = ascale * H[j, j] - shift * (bscale * T[j, j])
                temp = cabs1(ctemp)
                temp2 = ascale * cabs1(H[j + 1, j])
                tempr = max(temp, temp2)
                if tempr < ONE && tempr != ZERO
                    temp /= tempr; temp2 /= tempr
                end
                if cabs1(H[j, j - 1]) * temp2 <= temp * atol
                    found = true; break
                end
            end
            if !found
                istart = ifirst
                ctemp = ascale * H[ifirst, ifirst] - shift * (bscale * T[ifirst, ifirst])
            end
            # Implicit single-shift QZ sweep
            ctemp2 = complex(ascale) * H[istart + 1, istart]
            c, s, ctemp3 = _zlartg(ctemp, ctemp2)
            for j in istart:(ilast - 1)
                if j > istart
                    c, s, r = _zlartg(H[j, j - 1], H[j + 1, j - 1])
                    H[j, j - 1] = r; H[j + 1, j - 1] = CZERO
                end
                _zrot_rows!(H, j, j + 1, j, ilastm, c, s)
                _zrot_rows!(T, j, j + 1, j, ilastm, c, s)
                ilq && _zrot_cols!(Q, j, j + 1, 1, n, c, conj(s))
                c, s, r = _zlartg(T[j + 1, j + 1], T[j + 1, j])
                T[j + 1, j + 1] = r; T[j + 1, j] = CZERO
                _zrot_cols!(H, j + 1, j, ifrstm, min(j + 2, ilast), c, s)
                _zrot_cols!(T, j + 1, j, ifrstm, j, c, s)
                ilz && _zrot_cols!(Z, j + 1, j, 1, n, c, s)
            end
            continue
        end
        if !converged && info == 0
            info = ilast
        end
    end
    # Set eigenvalues 1:ilo-1
    @inbounds for j in 1:(ilo - 1)
        absb = abs(T[j, j])
        if absb > safmin
            signbc = conj(T[j, j] / absb); T[j, j] = complex(absb)
            if ilschr
                for i in 1:(j - 1)
                    T[i, j] *= signbc
                end
                for i in 1:j
                    H[i, j] *= signbc
                end
            else
                H[j, j] *= signbc
            end
            ilz && (
                for i in 1:n
                    Z[i, j] *= signbc
                end
            )
        else
            T[j, j] = CZERO
        end
        alpha[j] = H[j, j]; beta[j] = T[j, j]
    end
    return info
end

function hgeqz!(
        job::AbstractChar, compq::AbstractChar, compz::AbstractChar, H::AbstractMatrix{C},
        T::AbstractMatrix{C}, alpha::AbstractVector{C}, beta::AbstractVector{C},
        Q::AbstractMatrix{C}, Z::AbstractMatrix{C}; ilo::Integer = 1, ihi::Integer = size(H, 1)
    ) where {C <: Complex}
    Base.require_one_based_indexing(H, T, alpha, beta, Q, Z)
    n = size(H, 1)
    (job == 'E' || job == 'S') || _qz_throw_opt(:hgeqz!, "job", "'E' or 'S'", Char(job))
    wantt = job == 'S'
    wantq = _qz_comp(:hgeqz!, "compq", compq); wantz = _qz_comp(:hgeqz!, "compz", compz)
    _qz_square(:hgeqz!, "H", H, n); _qz_square(:hgeqz!, "T", T, n)
    wantq && _qz_square(:hgeqz!, "Q", Q, n)
    wantz && _qz_square(:hgeqz!, "Z", Z, n)
    length(alpha) >= n || _qz_throw_len(:hgeqz!, "alpha", n, length(alpha))
    length(beta) >= n || _qz_throw_len(:hgeqz!, "beta", n, length(beta))
    _qz_range(:hgeqz!, Int(ilo), Int(ihi), n)
    isnothing(_dualV(real(C))) || return _gate(_hgeqz_dual!, compq, compz, H, T, Int(ilo), Int(ihi), alpha, beta, Q, Z)::Int
    _qz_init_qz!(compq, Q, n); _qz_init_qz!(compz, Z, n)
    return _zhgeqz!(wantt, wantq, wantz, H, T, Int(ilo), Int(ihi), alpha, beta, Q, Z)
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  Dual numbers: the generalized Schur form of the values, corrected to first order
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# The QZ iteration is not a way to a derivative. It converges on the values: an entry that is negligible
# in value is dropped with its partials, and a bulge can become zero in value while its partials are not.
# The rotation of two such entries is 0/0, and one NaN ends the iteration. Whether it happens depends on
# rounding. For a real or complex dual element type `hgeqz!`, `ggev!` and `gges!` do this instead (geev.jl
# has the same construction for the standard problem):
#   1. A0 = Q0·S0·Z0ᴴ, B0 = Q0·P0·Z0ᴴ := the generalized Schur form of the values, in their arithmetic.
#   2. A := Q0ᴴ·A·Z0, B := Q0ᴴ·B·Z0 in dual arithmetic. The values are S0 and P0; the partials E and F
#      fill both matrices.
#   3. For every pair of diagonal blocks I > J solve, for X and Y with partials only,
#          S0[I,I]·X[I,J] − Y[I,J]·S0[J,J] = −E[I,J] − Σ S0[I,K]·X[K,J] + Σ Y[I,K]·S0[K,J]
#      and the same with P0 and F; the sums run over K > I and K < J.
#   4. A := (I − (Y − Yᴴ))·A·(I + (X − Xᴴ)), B likewise, Q := Q0·(I + Y − Yᴴ), Z := Z0·(I + X − Xᴴ).
#      These factors are unitary to first order, which in dual arithmetic is exact, and they clear the
#      partials below the diagonal blocks.
# The values may be dual numbers themselves: step 1 then calls this same code one level down, so nested
# dual numbers of any depth are covered.
# The callers go through `_gate` (core.jl): without a concrete element type inference would follow that
# recursion through every type it can form.
#
# The equations of step 3 are singular when I and J share an eigenvalue. `_qzfo_solve!` then tells
# whether they still have a solution (the partials do not couple the two blocks); if not, the eigenvalue
# has no derivative and `info` is positive.
#
# `_dualV(T)`: the type of the value of a dual number type `T`, `nothing` for every other type. The pair
# protocol defines it here, the ForwardDiff extension for `Dual` with any partials and any value type.
@inline _dualV(::Type{T}) where {T} = _pairT(T) ? pair_eltype(T) : nothing
@inline _dualvalue(x) = first(pair_parts(x))
@inline _dualvalue(z::Complex) = Complex(_dualvalue(real(z)), _dualvalue(imag(z)))
# x with the value v: its partials are kept as they are.
@inline _setvalue(x::T, v) where {T <: Number} = (x - convert(T, _dualvalue(x))) + convert(T, v)
# Σ|partials| of a number whose value is zero.
@inline _dsize(x::Real) = _dpart(x)
@inline _dsize(z::Complex) = _dsize(real(z)) + _dsize(imag(z))
@inline _qzfo_two(S0, e::Int) = e > 1 && !_valzero(S0[e, e - 1])      # is row e the second of a 2×2 block?

# The power of two that brings the 1-norm of the values of `M` into [1/2, 1), limited so that neither it
# nor its inverse overflows.
function _qzfo_scale(M::AbstractMatrix)
    F = typeof(_l1v(zero(eltype(M))))
    nrm = zero(F)
    for j in axes(M, 2)
        c = zero(F)
        for i in axes(M, 1)
            c += _l1v(M[i, j])
        end
        nrm = max(nrm, c)
    end
    (iszero(nrm) || !isfinite(nrm)) && return one(F)
    return ldexp(one(F), clamp(-(exponent(nrm) + 1), exponent(floatmin(F)) + 1, -(exponent(floatmin(F)) + 1)))
end

# x := a solution of M·x = b for the k×k leading part, by elimination with complete pivoting; `M` and `b`
# are overwritten and `b` has values zero. The matrices behind M have norm about 1 and are known to `tol`,
# so a pivot at or below `tol` is not distinguishable from zero. The system then has a solution only if
# what is left of `b` is zero to its own rounding error `btol`; the unknowns left over are set to zero.
# Returns whether there is a solution.
function _qzfo_solve!(M::AbstractMatrix{T}, b::AbstractVector{T}, x::AbstractVector{T}, jp::AbstractVector{Int}, k::Int, tol, btol) where {T}
    for j in 1:k
        jp[j] = j; x[j] = zero(T)
    end
    r = 0
    while r < k
        ip = r + 1; jq = r + 1; big = _l1v(M[ip, jq])
        for j in (r + 1):k, i in (r + 1):k
            a = _l1v(M[i, j])
            a > big && (big = a; ip = i; jq = j)
        end
        big <= tol && break
        r += 1
        if ip != r
            for j in 1:k
                M[r, j], M[ip, j] = M[ip, j], M[r, j]
            end
            b[r], b[ip] = b[ip], b[r]
        end
        if jq != r
            for i in 1:k
                M[i, r], M[i, jq] = M[i, jq], M[i, r]
            end
            jp[r], jp[jq] = jp[jq], jp[r]
        end
        for i in (r + 1):k
            f = M[i, r] / M[r, r]
            for j in (r + 1):k
                M[i, j] -= f * M[r, j]
            end
            b[i] -= f * b[r]
        end
    end
    for i in (r + 1):k
        _dsize(b[i]) <= btol || return false
    end
    for i in r:-1:1
        t = b[i]
        for j in (i + 1):r
            t -= M[i, j] * x[jp[j]]
        end
        x[jp[i]] = t / M[i, i]
    end
    return true
end

# Step 3. On entry the block-lower parts of A and B hold E and F; on return they hold X and Y. Returns 0,
# or the last row of a block that shares an eigenvalue with an earlier block and is coupled to it.
function _qzfo_sylvester!(A::AbstractMatrix{T}, B::AbstractMatrix{T}, S::AbstractMatrix{T}, P::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    F = typeof(_l1v(zero(T)))
    tol = 16 * n * eps(F)                               # req8-ok: rounding-error bound, not hardware tuning
    pn = zero(F); xmax = zero(F)                        # the 1-norm of E and F, the largest entry of X and Y
    for j in 1:n
        ca = zero(F); cb = zero(F)
        for i in 1:n
            ca += _dsize(A[i, j] - S[i, j]); cb += _dsize(B[i, j] - P[i, j])
        end
        pn = max(pn, ca, cb)
    end
    # Rounding error of a right-hand side: that of the partials and of the sums over solved blocks. When
    # the latter outgrows `bcap`, coupled and uncoupled blocks cannot be told apart and count as coupled.
    bcap = sqrt(sqrt(eps(F))) * pn                      # req8-ok: accuracy limit, not hardware tuning
    @scope arn begin
        M = borrow!(arn, T, 8, 8); b = borrow!(arn, T, 8); x = borrow!(arn, T, 8); jp = borrow!(arn, Int, 8)
        jb = 1
        while jb <= n
            je = (jb < n && _qzfo_two(S, jb + 1)) ? jb + 1 : jb
            nj = je - jb + 1
            if jb > 1 && je < n                         # the sums over K < J
                Y = view(B, (je + 1):n, 1:(jb - 1))
                gemm!(view(A, (je + 1):n, jb:je), Y, view(S, 1:(jb - 1), jb:je); alpha = -one(T), beta = one(T))
                gemm!(view(B, (je + 1):n, jb:je), Y, view(P, 1:(jb - 1), jb:je); alpha = -one(T), beta = one(T))
            end
            e = n
            while e > je
                s = _qzfo_two(S, e) ? e - 1 : e
                ni = e - s + 1
                h = ni * nj; k = 2h                     # unknowns: X[I,J], then Y[I,J], by columns
                for c in 1:k, r in 1:k
                    M[r, c] = zero(T)
                end
                for j in 1:nj, i in 1:ni
                    r = (j - 1) * ni + i
                    for l in 1:ni
                        M[r, (j - 1) * ni + l] = S[s + i - 1, s + l - 1]
                        M[h + r, (j - 1) * ni + l] = P[s + i - 1, s + l - 1]
                    end
                    for l in 1:nj
                        M[r, h + (l - 1) * ni + i] = -S[jb + l - 1, jb + j - 1]
                        M[h + r, h + (l - 1) * ni + i] = -P[jb + l - 1, jb + j - 1]
                    end
                    b[r] = -A[s + i - 1, jb + j - 1]; b[h + r] = -B[s + i - 1, jb + j - 1]
                end
                _qzfo_solve!(M, b, x, jp, k, tol, min(tol * (pn + xmax), bcap)) || return e
                for j in 1:nj, i in 1:ni
                    xr = x[(j - 1) * ni + i]; yr = x[h + (j - 1) * ni + i]
                    A[s + i - 1, jb + j - 1] = xr; B[s + i - 1, jb + j - 1] = yr
                    xmax = max(xmax, _dsize(xr), _dsize(yr))
                end
                for j in jb:je, l in s:e                # the sums over K > I, for the blocks above this one
                    xl = A[l, j]
                    for i in (je + 1):(s - 1)
                        A[i, j] += S[i, l] * xl
                        B[i, j] += P[i, l] * xl
                    end
                end
                e = s - 1
            end
            jb = je + 1
        end
        return 0
    end
end

# M := M·(I + D) for the columns s and e, D = [0 −x; x 0] with x of value zero.
function _qzfo_rotcols!(M::AbstractMatrix, s::Int, e::Int, x)
    for i in axes(M, 1)
        a = M[i, s]; c = M[i, e]
        M[i, s] = a + c * x; M[i, e] = c - a * x
    end
    return M
end

# M := Qᴴ·M·Z with the values of M0.
function _qzfo_project!(M::AbstractMatrix{T}, M0::AbstractMatrix{T}, Q::AbstractMatrix{T}, Z::AbstractMatrix{T}, W::AbstractMatrix{T}) where {T}
    gemm!(W, M, Z; alpha = one(T), beta = zero(T))
    gemm!(M, Q, W; transA = T <: Complex ? 'C' : 'T', alpha = one(T), beta = zero(T))
    for j in axes(M, 2), i in axes(M, 1)
        M[i, j] = _setvalue(M[i, j], _dualvalue(M0[i, j]))
    end
    return M
end

# S, P := the generalized Schur form of (A, B), in place of A and B; alpha, beta := its eigenvalues;
# Q, Z := the Schur vectors when `wantq`, `wantz`. `full`: A and B are general matrices; otherwise they
# are upper Hessenberg and triangular with active block ilo:ihi. Returns `info`: 0, the status of the QZ
# iteration on the values, or the last row of a block without a derivative. When it is not 0, A and B hold
# no Schur form and alpha and beta are all zero.
# In a 2×2 block P is diagonal in value and upper triangular in the partials: the two entries cannot both
# be cleared when the diagonal of P0 holds the same value twice. The eigenvalues of such a block are
# alpha/beta with a beta that has no partials.
function _qz_firstorder!(
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, ilo::Int, ihi::Int, full::Bool,
        alpha::AbstractVector{<:Complex}, beta::AbstractVector{T},
        Q::AbstractMatrix{T}, Z::AbstractMatrix{T}, wantq::Bool, wantz::Bool
    ) where {T <: Number}
    n = size(A, 1)
    R = real(T); V = _dualV(R); C = T <: Complex ? Complex{V} : V
    O = one(T); N0 = zero(T)
    if !full                                            # entries outside the two forms are not part of them
        for j in 1:n
            for i in (j + 1):n
                B[i, j] = N0
                i > j + 1 && (A[i, j] = N0)
            end
        end
    end
    info = 0
    # Arena borrows; none outlives this call, and the callees write through them without keeping them.
    @scope arn begin
        A0 = borrow!(arn, C, n, n); B0 = borrow!(arn, C, n, n)
        Q0 = borrow!(arn, C, n, n); Z0 = borrow!(arn, C, n, n)
        a0 = borrow!(arn, Complex{V}, n); b0 = borrow!(arn, C, n)
        for j in 1:n, i in 1:n
            A0[i, j] = _dualvalue(A[i, j]); B0[i, j] = _dualvalue(B[i, j])
        end
        info = full ? _gges_core!(A0, B0, a0, b0, Q0, Z0) :
            hgeqz!('S', 'I', 'I', A0, B0, a0, b0, Q0, Z0; ilo = ilo, ihi = ihi)
        if iszero(info)
            S = borrow!(arn, T, n, n); P = borrow!(arn, T, n, n)
            W = borrow!(arn, T, n, n); U = borrow!(arn, T, n, n)
            QT = borrow!(arn, T, n, n); ZT = borrow!(arn, T, n, n)
            sa = _qzfo_scale(A0); sb = _qzfo_scale(B0)
            fa = convert(R, sa); fb = convert(R, sb)
            for j in 1:n, i in 1:n
                # The float iteration leaves rounding-level entries below the two forms.
                s0 = i > j + 1 ? zero(C) : A0[i, j]
                p0 = i > j ? zero(C) : B0[i, j]
                S[i, j] = convert(T, s0) * fa; P[i, j] = convert(T, p0) * fb
                QT[i, j] = Q0[i, j]; ZT[i, j] = Z0[i, j]
                A[i, j] *= fa; B[i, j] *= fb
            end
            _qzfo_project!(A, S, QT, ZT, W)
            _qzfo_project!(B, P, QT, ZT, W)
            info = _qzfo_sylvester!(A, B, S, P)
            if iszero(info)
                # W := X − Xᴴ, U := Y − Yᴴ, and the block-lower parts of A and B are cleared.
                for j in 1:n, i in 1:n
                    W[i, j] = N0; U[i, j] = N0
                end
                for j in 1:n, i in (j + 1):n
                    (i == j + 1 && _qzfo_two(S, i)) && continue
                    x = A[i, j]; y = B[i, j]
                    W[i, j] = x; W[j, i] = -conj(x); U[i, j] = y; U[j, i] = -conj(y)
                    A[i, j] = N0; B[i, j] = N0
                end
                gemm!(A, S, W; alpha = O, beta = O); gemm!(A, U, S; alpha = -O, beta = O)
                gemm!(B, P, W; alpha = O, beta = O); gemm!(B, U, P; alpha = -O, beta = O)
                if wantq
                    copyto!(Q, QT); gemm!(Q, QT, U; alpha = O, beta = O)
                end
                if wantz
                    copyto!(Z, ZT); gemm!(Z, ZT, W; alpha = O, beta = O)
                end
                info = _qzfo_finish!(A, B, S, a0, b0, sa, sb, alpha, beta, Q, Z, wantq, wantz)
            end
        end
    end
    iszero(info) || (fill!(alpha, zero(eltype(alpha))); fill!(beta, N0))
    return info
end

# The blocks on the diagonal: what is below them is cleared, B[e,e−1] of a 2×2 block is brought to zero by
# two rotations of partials only, the diagonal of a complex B is made real, and alpha and beta are read
# off. A and B are then multiplied by 1/fa and 1/fb, and so are the eigenvalues. Returns 0, or the last
# row of a 2×2 block whose eigenvalues are equal to rounding error: their square root has no derivative.
function _qzfo_finish!(
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, S::AbstractMatrix{T}, a0, b0, fa, fb, alpha, beta,
        Q::AbstractMatrix{T}, Z::AbstractMatrix{T}, wantq::Bool, wantz::Bool
    ) where {T}
    n = size(A, 1); R = real(T)
    for j in 1:n, i in (j + 1):n
        (i == j + 1 && _qzfo_two(S, i)) && continue
        A[i, j] = zero(T); B[i, j] = zero(T)
    end
    # Inverted as floats: the partials of a dual inverse divide by fa², which underflows.
    ga = convert(R, inv(fa)); gb = convert(R, inv(fb))
    e = n
    while e >= 1
        if T <: Real && _qzfo_two(S, e)
            s = e - 1
            ps = convert(T, _dualvalue(B[s, s])); pe = convert(T, _dualvalue(B[e, e]))
            t = B[e, s] / (ps * ps + pe * pe)
            x = -t * pe; y = t * ps                     # pe·x − ps·y = −B[e,s]
            _qzfo_rotcols!(A, s, e, x); _qzfo_rotcols!(B, s, e, x)
            wantz && _qzfo_rotcols!(Z, s, e, x)
            _qzfo_rotcols!(transpose(A), s, e, y); _qzfo_rotcols!(transpose(B), s, e, y)
            wantq && _qzfo_rotcols!(Q, s, e, y)
            B[e, s] = zero(T)
            s1, _, wr, _, wi = _lag2(A[s, s], A[e, s], A[s, e], A[e, e], B[s, s], B[s, e], B[e, e], _qz_safmin(R) * R(100))
            _valzero(wi) && return e
            for (i, w) in ((s, wi), (e, -wi))
                bi = convert(T, b0[i])
                be = bi * convert(R, fb) / s1
                alpha[i] = Complex(_setvalue(wr * be * ga, real(a0[i])), _setvalue(w * be * ga, imag(a0[i])))
                beta[i] = bi
            end
            e = s
        else
            if T <: Complex && !_valzero(B[e, e])
                θ = -imag(B[e, e]) / real(B[e, e])      # of value zero: 1 + iθ has modulus 1
                u = Complex(one(R), θ)
                for i in 1:e
                    A[i, e] *= u; B[i, e] *= u
                end
                B[e, e] = Complex(real(B[e, e]), zero(R))
                if wantz
                    for i in 1:n
                        Z[i, e] *= u
                    end
                end
            end
            alpha[e] = A[e, e] * ga; beta[e] = B[e, e] * gb
        end
        e -= 1
    end
    for j in 1:n, i in 1:n
        A[i, j] *= ga; B[i, j] *= gb
    end
    return 0
end

# Schur vectors `Ms` into the caller's `M`: 'N' not wanted, 'V' M := M·Ms, 'I' M := Ms.
function _qzfo_accum!(comp::AbstractChar, M::AbstractMatrix{T}, Ms::AbstractMatrix{T}, W::AbstractMatrix{T}) where {T}
    comp == 'N' && return nothing
    if comp == 'V'
        gemm!(W, M, Ms; alpha = one(T), beta = zero(T))
        copyto!(M, W)
    else
        copyto!(M, Ms)
    end
    return nothing
end

# hgeqz! for a dual pair.
function _hgeqz_dual!(
        compq::AbstractChar, compz::AbstractChar, H::AbstractMatrix{T}, Tm::AbstractMatrix{T}, ilo::Int, ihi::Int,
        alpha::AbstractVector{<:Complex}, beta::AbstractVector{T}, Q::AbstractMatrix{T}, Z::AbstractMatrix{T}
    ) where {T <: Number}
    n = size(H, 1)
    info = 0
    @scope arn begin
        Qs = borrow!(arn, T, n, n); Zs = borrow!(arn, T, n, n); W = borrow!(arn, T, n, n)
        info = _qz_firstorder!(H, Tm, ilo, ihi, false, view(alpha, 1:n), view(beta, 1:n), Qs, Zs, compq != 'N', compz != 'N')
        if iszero(info)
            _qzfo_accum!(compq, Q, Qs, W)
            _qzfo_accum!(compz, Z, Zs, W)
        end
    end
    return info
end
