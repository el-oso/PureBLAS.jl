# LAPACK nonsymmetric-eigen SCHUR kernel (second half of the general eigensolver `eigen(A)`):
#   hseqr — Schur decomposition of an upper-Hessenberg matrix via the Francis QR iteration.
# This file holds the public `hseqr!` and the unblocked kernels, Reference-LAPACK dlahqr (real, double
# shift) and zlahqr (complex, single shift). They reduce upper-Hessenberg H to (quasi-)upper-triangular
# Schur form T and accumulate the Schur vectors into Z (H = Z·T·Zᴴ). For a real matrix on unit-stride
# storage `hseqr!` enters through `_dlaqr0!` (laqr.jl), the multishift driver with aggressive early
# deflation, which hands an active block of `_LAQR_NMIN` or fewer rows to `_dlahqr!`.
#
# REAL path (T<:Real): real Schur form — 1×1 diagonal blocks for real eigenvalues, standardized 2×2
# blocks for complex-conjugate pairs (dlanv2). COMPLEX path (T<:Complex): fully upper-triangular T,
# diagonal = eigenvalues. Both follow Reference-LAPACK: the Ahues–Tisseur small-subdiagonal
# deflation test, the Wilkinson double/single shift from the trailing 2×2, the exceptional shift after
# every KEXSH=10 non-converged iterations (magic 0.75 / −0.4375), and the 30·max(10,nh) iteration cap.
#
# Generic over T (s/d/c/z and dual numbers); scalar loops.

# DLAMCH('S') — safe minimum, adjusted so 1/safmin does not overflow (mirrors eigen.jl `_dlamch_safmin`).
@inline function _hqr_safmin(::Type{R}) where {R <: Real}
    sfmin = floatmin(R)
    small = one(R) / floatmax(R)
    small >= sfmin && (sfmin = small * (one(R) + eps(R)))
    return sfmin
end

# ── Deflation with dual numbers ──────────────────────────────────────────────────────────────────────
# Setting a subdiagonal entry to zero also discards its partials, so for a dual element type an entry
# may be dropped only when its partials are negligible as well as its value. `_dpart(x)` is Σ|partials|
# as a plain real: zero for every number without partials. A type of the pair protocol gives them through
# `pair_parts`; the ForwardDiff extension adds the `Dual` method.
# `_pnegl(x, tol)` asks whether the partials of `x` are within `|tol| + Σ|∂tol|`, the same relative bound
# the value test `|x| ≤ tol` applies. An entry that passes the value test only stays in the active block;
# the next sweep then runs with converged shifts, and it reduces the partials of that entry as the
# earlier sweeps reduced its value, so the Schur form is correct to first order when the entry is finally
# dropped. A partial that never becomes negligible (NaN, or an eigenvalue with no derivative) ends in the
# iteration limit and `info > 0`. For `BlasFloat`, `_pnegl` is the constant `true`.
@inline _dpart(x::T) where {T <: Real} = _pairT(T) ? sum(abs, Base.tail(pair_parts(x))) : zero(x)
# Is `T` an IEEE-style float (real or complex), as opposed to a dual or other number type?
_plainfloat(::Type{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) = true
_plainfloat(::Type) = false
@inline function _pnegl(x::Real, tol::Real)
    p = _dpart(x)
    return iszero(p) || p <= _l1v(tol) + _dpart(tol)
end

# Zero everything below the first subdiagonal of the n×n `H` (dhseqr's closing DLASET).
function _hqr_clear_lower!(H::AbstractMatrix{T}, n::Int) where {T}
    for j in 1:(n - 2), i in (j + 2):n
        H[i, j] = zero(T)
    end
    return H
end

# ── 3-element scratch vector for the bulge-chase reflectors ──────────────────────────────────────────
# Three scalar fields behind the `AbstractVector` interface. A `Vector{R}` here would be heap-allocated
# under `--check-bounds=yes`, because the vector escapes into `throw_boundserror`; this type has no
# bounds-check branch to carry it there (an out-of-range index throws with a range, not with `v`), so
# the scratch stays in registers or on the stack under every `--check-bounds` setting.
mutable struct _Vec3{R <: Real} <: AbstractVector{R}
    a::R
    b::R
    c::R
    _Vec3{R}() where {R <: Real} = new{R}(zero(R), zero(R), zero(R))
end
Base.size(::_Vec3) = (3,)
@inline Base.getindex(v::_Vec3, i::Int) =
    i == 1 ? v.a : i == 2 ? v.b : i == 3 ? v.c : throw(BoundsError(Base.OneTo(3), i))
@inline function Base.setindex!(v::_Vec3{R}, x, i::Int) where {R}
    y = convert(R, x)
    i == 1 ? (v.a = y) : i == 2 ? (v.b = y) : i == 3 ? (v.c = y) : throw(BoundsError(Base.OneTo(3), i))
    return v
end

# ‖v[idx]‖₂ as DNRM2 gives it, for the short reflector generators here, in qz.jl and in trsen.jl. The
# plain sum of squares is exact enough whenever it lies in [floatmin/eps, floatmax]; outside that band
# the squares have underflowed or overflowed (entries below ~1e-154 or above ~1e154 — the converging
# subdiagonals of a matrix scaled to LAPACK's 1e-139 band are such entries), and the norm is recomputed
# with `hypot`, which does not square. `idx` must lie in `eachindex(v)`; every caller passes `2:nr` with
# nr ≤ length(v), or `eachindex(v)`.
@inline function _hqr_xnorm(v::AbstractVector{R}, idx) where {R <: Real}
    ss = zero(R)
    @inbounds for i in idx
        ss = muladd(v[i], v[i], ss)
    end
    floatmin(R) / eps(R) <= ss <= floatmax(R) && return sqrt(ss)
    # A zero-valued entry adds nothing, and `hypot` of two zero-valued dual numbers has NaN partials, so
    # such entries are skipped: entries that are all zero in value give `zero(R)` exactly.
    xnorm = zero(R)
    @inbounds for i in idx
        _valzero(v[i]) || (xnorm = hypot(xnorm, v[i]))
    end
    return xnorm
end

# ── DLARFG on a short (nr = 2 or 3) vector, REAL — the bulge-chase reflector generator ────────────────
# Mirrors Reference-LAPACK DLARFG including the KNT rescale for a below-safmin β. On return v[1]=β,
# v[2:nr] hold the essential reflector, and τ is returned (H = I − τ·v·vᵀ, v[1]≡1).
#
# `H, k, smlnum, ulp` are read only when a dual `v` is zero in value in every entry: they give the size
# below which a partial is rounding noise, `_hqr_negltol`. `H = nothing` says `v` is scaled to order one.
@inline _hqr_negltol(::Nothing, k::Int, smlnum::Real, ulp::Real) = ulp
@inline _hqr_negltol(H::AbstractMatrix, k::Int, smlnum::Real, ulp::Real) =
    @inbounds max(smlnum, ulp * (abs(H[k, k]) + abs(H[k + 1, k + 1])))
@inline function _hqr_larfg!(v::AbstractVector{R}, nr::Int, H, k::Int, smlnum::Real, ulp::Real) where {R <: Real}
    nr <= 1 && return zero(R)
    @inbounds begin
        α = v[1]
        xnorm = _hqr_xnorm(v, 2:nr)
        if _valzero(xnorm)
            # The tail is zero in value. If it is exactly zero: β = α, τ = 0, v unchanged. A dual tail
            # with nonzero partials still moves v to first order; the general formula below handles it
            # with ‖tail‖ = 0 (β = −α, τ = 2) as long as α is nonzero in value.
            tailzero = true
            for i in 2:nr
                tailzero &= _exactzero(v[i])
            end
            tailzero && return zero(R)
            if _valzero(α)
                # The whole column is zero in value, so no reflector is a differentiable function of
                # it. Partials at rounding level (an underflowed value keeps them) are dropped like
                # any other negligible entry. Larger ones mean H splits into two blocks that are
                # coupled only through partials, which the bulge chase cannot carry across.
                tol = _hqr_negltol(H, k, smlnum, ulp)
                for i in 2:nr
                    _pnegl(v[i], tol) || throw(ArgumentError("hseqr!: H is block triangular in value with partials that couple the blocks; use geev!/gees!, which accept such a matrix"))
                    v[i] = zero(R)
                end
                return zero(R)
            end
        end
        β = -copysign(hypot(α, xnorm), α)
        safmn = _hqr_safmin(R) / (eps(R) / 2)     # DLAMCH('S')/DLAMCH('E')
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
            xnorm = _hqr_xnorm(v, 2:nr)
            β = -copysign(hypot(α, xnorm), α)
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

# √(a² + b² + c²) as DLAPY3 gives it, with the same in-band fast path as `_hqr_xnorm`.
@inline function _hqr_lapy3(a::R, b::R, c::R) where {R <: Real}
    ss = muladd(a, a, muladd(b, b, c * c))
    floatmin(R) / eps(R) <= ss <= floatmax(R) && return sqrt(ss)
    return hypot(a, b, c)
end

# ── DLARFG on a 2-vector, COMPLEX (scalar form) — zlahqr single-shift reflector ───────────────────────
# Returns (β::real, τ::Complex, v2::Complex essential). β is real by the zlarfg phase convention.
@inline function _zlarfg2(α::T, x2::T) where {T <: Complex}
    R = real(T)
    αr = real(α); αi = imag(α)
    xnorm = abs(x2)
    if xnorm == zero(R) && αi == zero(R)
        return αr, zero(T), zero(T)             # τ = 0, β = αr
    end
    β = -copysign(_hqr_lapy3(αr, αi, xnorm), αr)
    safmn = _hqr_safmin(R) / (eps(R) / 2)
    knt = 0
    if abs(β) < safmn
        rsafmn = one(R) / safmn
        while true
            knt += 1
            x2 *= rsafmn
            β *= rsafmn; αr *= rsafmn; αi *= rsafmn
            (abs(β) < safmn && knt < 20) || break
        end
        xnorm = abs(x2)
        β = -copysign(_hqr_lapy3(αr, αi, xnorm), αr)
    end
    τ = Complex((β - αr) / β, -αi / β)
    v2 = x2 / Complex(αr - β, αi)               # x2 * 1/(α−β)  with the rescaled α
    for _ in 1:knt
        β *= safmn
    end
    return β, τ, v2
end

# ── DLANV2 (Reference-LAPACK verbatim) — standardize a real 2×2 block [a b; c d] to Schur form ────────
# Returns (a,b,c,d, rt1r,rt1i,rt2r,rt2i, cs,sn): the standardized block, its eigenvalue pair, and the
# rotation. If eigenvalues are complex the block is left in the standard [a b; c d] with a=d and b,c of
# opposite sign (b·c < 0). Follows dlanv2.f branch for branch. The structural zero tests are
# `_exactzero`, so a dual entry with value zero and a nonzero partial takes the general branch and its
# partial reaches the eigenvalues.
#
# Two differences for a dual element type, both in the complex-pair case. (1) The rotation that makes
# a = d is computed from the values alone, so it carries no partials. Its angle depends on the ratio
# (a − d)/(b + c), which for a block that is normal or nearly so (every 2×2 block of an orthogonal
# matrix) is a ratio of rounding-level numbers with partials of order 1/ε; applying those would destroy
# the partials of the block and of its rows and columns. A rotation without partials is still an exact
# similarity. The block then has a = d in value only. (2) The eigenvalues are computed from the block
# as passed in, (a+d)/2 ± i·√(−((a−d)/2)² − b·c), which is differentiable wherever the pair is simple.
# `_valonly(x)` is x with its partials removed.
@inline _valonly(x::R) where {R <: Real} = _plainfloat(R) ? x : convert(R, signbit(x) ? -_l1v(x) : _l1v(x))
function _dlanv2(a::R, b::R, c::R, d::R) where {R <: Real}
    Z0 = zero(R); ONE = one(R); HALF = R(0.5); TWO = R(2); MULTPL = R(4)
    a0 = a; b0 = b; c0 = c; d0 = d
    eps_p = eps(R)
    safmin = _hqr_safmin(R)
    # A power of two from the plain value: a dual type need not define `log` or a negative integer power.
    sv = _l1v(safmin / eps_p); tv = oftype(sv, 2)
    safmn2 = R(tv^trunc(Int, log(sv) / log(tv) / 2))
    safmx2 = ONE / safmn2
    cs = ONE; sn = Z0
    if _exactzero(c)
        cs = ONE; sn = Z0
    elseif _exactzero(b)
        cs = Z0; sn = ONE
        temp = d; d = a; a = temp; b = -c; c = Z0
    elseif _exactzero(a - d) && copysign(ONE, b) != copysign(ONE, c)
        cs = ONE; sn = Z0
    else
        temp = a - d
        p = HALF * temp
        bcmax = max(abs(b), abs(c))
        bcmis = min(abs(b), abs(c)) * copysign(ONE, b) * copysign(ONE, c)
        scale = max(abs(p), bcmax)
        z = (p / scale) * p + (bcmax / scale) * bcmis
        if z >= MULTPL * eps_p
            # Real eigenvalues.
            z = p + copysign(sqrt(scale) * sqrt(z), p)
            a = d + z
            d = d - (bcmax / z) * bcmis
            tau = hypot(c, z)
            cs = z / tau
            sn = c / tau
            b = b - c
            c = Z0
        else
            # Complex eigenvalues, or real (almost) equal eigenvalues.
            count = 0
            sigma = b + c
            # `rot` is false when 20 rescalings did not bring `scale` into range (it is zero, or not
            # finite); dlanv2 then leaves the block as it is.
            # The rotation is built from values alone (see the header): a no-op for a float.
            temp = _valonly(temp); sigma = _valonly(sigma)
            rot = true
            while true
                count += 1
                scale = max(abs(temp), abs(sigma))
                if scale >= safmx2
                    sigma *= safmn2; temp *= safmn2
                    count <= 20 && continue
                    rot = false
                elseif scale <= safmn2
                    sigma *= safmx2; temp *= safmx2
                    count <= 20 && continue
                    rot = false
                end
                break
            end
            if rot
                p = HALF * temp
                tau = hypot(sigma, temp)
                cs = sqrt(HALF * (ONE + abs(sigma) / tau))
                sn = -(p / (tau * cs)) * copysign(ONE, sigma)
                aa = a * cs + b * sn
                bb = -a * sn + b * cs
                cc = c * cs + d * sn
                dd = -c * sn + d * cs
                a = aa * cs + cc * sn
                b = (bb * cs) + (dd * sn)
                c = -(aa * sn) + (cc * cs)
                d = -bb * sn + dd * cs
                temp = HALF * (a + d)
                # A dual complex pair keeps its own a and d: they agree in value, not in partials.
                if _plainfloat(R) || _exactzero(c) || _exactzero(b) || copysign(ONE, b) == copysign(ONE, c)
                    a = temp; d = temp
                end
                if !_exactzero(c)
                    if !_exactzero(b)
                        if copysign(ONE, b) == copysign(ONE, c)
                            # Real eigenvalues: reduce to upper triangular form.
                            sab = sqrt(abs(b))
                            sac = sqrt(abs(c))
                            p = copysign(sab * sac, c)
                            tau = ONE / sqrt(abs(b + c))
                            a = temp + p
                            d = temp - p
                            b = b - c
                            c = Z0
                            cs1 = sab * tau
                            sn1 = sac * tau
                            temp2 = cs * cs1 - sn * sn1
                            sn = cs * sn1 + sn * cs1
                            cs = temp2
                        end
                    else
                        b = -c
                        c = Z0
                        temp2 = cs
                        cs = -sn
                        sn = temp2
                    end
                end
            end
        end
    end
    rt1r = a; rt2r = d
    if _exactzero(c)
        rt1i = Z0; rt2i = Z0
    else
        rt1i = sqrt(abs(b)) * sqrt(abs(c))
        rt2i = -rt1i
        if !_plainfloat(R)
            p0 = HALF * (a0 - d0)
            w = -(p0 * p0 + b0 * c0)
            if !_valzero(w) && w > Z0
                rt1r = HALF * (a0 + d0); rt2r = rt1r
                rt1i = sqrt(w); rt2i = -rt1i
            end
        end
    end
    return a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn
end

# DROT(n): x' = c·x + s·y, y' = c·y − s·x, applied to two strided lanes of a matrix.
@inline function _drot_rows!(H::AbstractMatrix{R}, r1::Int, r2::Int, jlo::Int, jhi::Int, c::R, s::R) where {R <: Real}
    return @inbounds for j in jlo:jhi
        t = H[r1, j]; u = H[r2, j]
        H[r1, j] = c * t + s * u
        H[r2, j] = c * u - s * t
    end
end
@inline function _drot_cols!(H::AbstractMatrix{R}, c1::Int, c2::Int, ilo::Int, ihi::Int, c::R, s::R) where {R <: Real}
    return @inbounds for i in ilo:ihi
        t = H[i, c1]; u = H[i, c2]
        H[i, c1] = c * t + s * u
        H[i, c2] = c * u - s * t
    end
end

# ── DLAHQR (Reference-LAPACK verbatim), REAL double-shift Francis QR ───────────────────────────────────
# H (n×n, upper Hessenberg on ilo:ihi) → (quasi-)upper-triangular Schur T in place. wr,wi get the
# eigenvalues on ilo:ihi. Z (n×n) accumulates the Schur rotations over rows iloz:ihiz if wantz.
# Returns info: 0 on success; i>0 = failed to converge (eigenvalues i+1:ihi are correct, ilo:i are not).
function _dlahqr!(
        wantt::Bool, wantz::Bool, H::AbstractMatrix{R}, ilo::Int, ihi::Int,
        wr::AbstractVector{R}, wi::AbstractVector{R}, iloz::Int, ihiz::Int,
        Z::AbstractMatrix{R}
    ) where {R <: Real}
    Z0 = zero(R); ONE = one(R); TWO = R(2)
    DAT1 = R(3) / R(4); DAT2 = R(-0.4375); KEXSH = 10
    info = 0
    n = size(H, 1)
    n == 0 && return info
    if ilo == ihi
        @inbounds wr[ilo] = H[ilo, ilo]; @inbounds wi[ilo] = Z0
        return info
    end
    # ==== clear out the trash ====
    @inbounds for j in ilo:(ihi - 3)
        H[j + 2, j] = Z0
        H[j + 3, j] = Z0
    end
    ilo <= ihi - 2 && (@inbounds H[ihi, ihi - 2] = Z0)

    nh = ihi - ilo + 1
    safmin = _hqr_safmin(R)
    ulp = eps(R)                                   # DLAMCH('P')
    smlnum = safmin * (R(nh) / ulp)

    i1 = 1; i2 = n
    itmax = 30 * max(10, nh)
    kdefl = 0
    v = _Vec3{R}()

    i = ihi
    @inbounds while i >= ilo
        l = ilo
        converged_split = false
        its = 0
        while its <= itmax
            # ---- look for a single small subdiagonal element ----
            # `defl` is dlahqr's value test; `_pnegl` adds the test on the partials of a dual entry.
            k = i
            while k >= l + 1
                sub = abs(H[k, k - 1])
                defl = sub <= smlnum && _pnegl(sub, smlnum)
                if !defl
                    tst = abs(H[k - 1, k - 1]) + abs(H[k, k])
                    if _valzero(tst)
                        k - 2 >= ilo && (tst += abs(H[k - 1, k - 2]))
                        k + 1 <= ihi && (tst += abs(H[k + 1, k]))
                    end
                    if sub <= ulp * tst && _pnegl(sub, ulp * tst)
                        ab = max(sub, abs(H[k - 1, k]))
                        ba = min(sub, abs(H[k - 1, k]))
                        aa = max(abs(H[k, k]), abs(H[k - 1, k - 1] - H[k, k]))
                        bb = min(abs(H[k, k]), abs(H[k - 1, k - 1] - H[k, k]))
                        s = aa + ab
                        defl = ba * (ab / s) <= max(smlnum, ulp * (bb * (aa / s)))
                    end
                end
                defl && break
                k -= 1
            end
            l = k
            if l > ilo
                H[l, l - 1] = Z0
            end
            # exit if a submatrix of order 1 or 2 has split off
            if l >= i - 1
                converged_split = true
                break
            end
            kdefl += 1
            if !wantt
                i1 = l; i2 = i
            end

            local h11, h21, h12, h22
            if kdefl % (2 * KEXSH) == 0
                s = abs(H[i, i - 1]) + abs(H[i - 1, i - 2])
                h11 = DAT1 * s + H[i, i]; h12 = DAT2 * s; h21 = s; h22 = h11
            elseif kdefl % KEXSH == 0
                s = abs(H[l + 1, l]) + abs(H[l + 2, l + 1])
                h11 = DAT1 * s + H[l, l]; h12 = DAT2 * s; h21 = s; h22 = h11
            else
                h11 = H[i - 1, i - 1]; h21 = H[i, i - 1]; h12 = H[i - 1, i]; h22 = H[i, i]
            end
            s = abs(h11) + abs(h12) + abs(h21) + abs(h22)
            local rt1r, rt1i, rt2r, rt2i
            if _valzero(s)
                rt1r = Z0; rt1i = Z0; rt2r = Z0; rt2i = Z0
            else
                h11 /= s; h21 /= s; h12 /= s; h22 /= s
                tr = (h11 + h22) / TWO
                det = (h11 - tr) * (h22 - tr) - h12 * h21
                rtdisc = sqrt(abs(det))
                if det >= Z0
                    rt1r = tr * s; rt2r = rt1r; rt1i = rtdisc * s; rt2i = -rt1i
                else
                    rt1r = tr + rtdisc; rt2r = tr - rtdisc
                    if abs(rt1r - h22) <= abs(rt2r - h22)
                        rt1r *= s; rt2r = rt1r
                    else
                        rt2r *= s; rt1r = rt2r
                    end
                    rt1i = Z0; rt2i = Z0
                end
            end

            # ---- look for two consecutive small subdiagonal elements ----
            mfound = l
            mm = i - 2
            while mm >= l
                h21s = H[mm + 1, mm]
                s = abs(H[mm, mm] - rt2r) + abs(rt2i) + abs(h21s)
                h21s = H[mm + 1, mm] / s
                v[1] = h21s * H[mm, mm + 1] + (H[mm, mm] - rt1r) * ((H[mm, mm] - rt2r) / s) - rt1i * (rt2i / s)
                v[2] = h21s * (H[mm, mm] + H[mm + 1, mm + 1] - rt1r - rt2r)
                v[3] = h21s * H[mm + 2, mm + 1]
                s = abs(v[1]) + abs(v[2]) + abs(v[3])
                v[1] /= s; v[2] /= s; v[3] /= s
                if mm == l
                    mfound = mm; break
                end
                lhs = abs(H[mm, mm - 1]) * (abs(v[2]) + abs(v[3]))
                rhs = ulp * abs(v[1]) * (abs(H[mm - 1, mm - 1]) + abs(H[mm, mm]) + abs(H[mm + 1, mm + 1]))
                if lhs <= rhs && _pnegl(lhs, rhs)
                    mfound = mm; break
                end
                mfound = mm
                mm -= 1
            end
            m = mfound

            # ---- double-shift QR sweep: chase the bulge from row m to i−1 ----
            for k in m:(i - 1)
                nr = min(3, i - k + 1)
                if k > m
                    for r in 1:nr
                        v[r] = H[k + r - 1, k - 1]
                    end
                end
                # At k == m, v is the shift vector, scaled to order one; later it is a column of H.
                t1 = k > m ? _hqr_larfg!(v, nr, H, k, smlnum, ulp) : _hqr_larfg!(v, nr, nothing, k, smlnum, ulp)
                if k > m
                    H[k, k - 1] = v[1]
                    H[k + 1, k - 1] = Z0
                    k < i - 1 && (H[k + 2, k - 1] = Z0)
                elseif m > l
                    # avoid a bug when v[2],v[3] underflow
                    H[k, k - 1] = H[k, k - 1] * (ONE - t1)
                end
                v2 = v[2]
                t2 = t1 * v2
                if nr == 3
                    v3 = v[3]
                    t3 = t1 * v3
                    for j in k:i2
                        sum = H[k, j] + v2 * H[k + 1, j] + v3 * H[k + 2, j]
                        H[k, j] -= sum * t1
                        H[k + 1, j] -= sum * t2
                        H[k + 2, j] -= sum * t3
                    end
                    for j in i1:min(k + 3, i)
                        sum = H[j, k] + v2 * H[j, k + 1] + v3 * H[j, k + 2]
                        H[j, k] -= sum * t1
                        H[j, k + 1] -= sum * t2
                        H[j, k + 2] -= sum * t3
                    end
                    if wantz
                        # The iterations are independent. `ivdep` says so for a `PtrMatrix`, whose loads and
                        # stores the compiler cannot tell apart from those of another array.
                        @simd ivdep for j in iloz:ihiz
                            sum = Z[j, k] + v2 * Z[j, k + 1] + v3 * Z[j, k + 2]
                            Z[j, k] -= sum * t1
                            Z[j, k + 1] -= sum * t2
                            Z[j, k + 2] -= sum * t3
                        end
                    end
                elseif nr == 2
                    for j in k:i2
                        sum = H[k, j] + v2 * H[k + 1, j]
                        H[k, j] -= sum * t1
                        H[k + 1, j] -= sum * t2
                    end
                    for j in i1:i
                        sum = H[j, k] + v2 * H[j, k + 1]
                        H[j, k] -= sum * t1
                        H[j, k + 1] -= sum * t2
                    end
                    if wantz
                        @simd ivdep for j in iloz:ihiz
                            sum = Z[j, k] + v2 * Z[j, k + 1]
                            Z[j, k] -= sum * t1
                            Z[j, k + 1] -= sum * t2
                        end
                    end
                end
            end
            its += 1
        end

        if !converged_split
            info = i          # failure to converge
            return info
        end

        # ---- a submatrix of order 1 or 2 has split off at rows l:i ----
        if l == i
            wr[i] = H[i, i]; wi[i] = Z0
        elseif l == i - 1
            a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn =
                _dlanv2(H[i - 1, i - 1], H[i - 1, i], H[i, i - 1], H[i, i])
            H[i - 1, i - 1] = a; H[i - 1, i] = b; H[i, i - 1] = c; H[i, i] = d
            wr[i - 1] = rt1r; wi[i - 1] = rt1i; wr[i] = rt2r; wi[i] = rt2i
            if wantt
                i2 > i && _drot_rows!(H, i - 1, i, i + 1, i2, cs, sn)
                _drot_cols!(H, i - 1, i, i1, i - 2, cs, sn)
            end
            if wantz
                _drot_cols!(Z, i - 1, i, iloz, ihiz, cs, sn)
            end
        end
        kdefl = 0
        i = l - 1
    end
    return info
end

# ── ZLAHQR (Reference-LAPACK verbatim), COMPLEX single-shift Francis QR ───────────────────────────────
# Fully upper-triangular Schur T; w[ilo:ihi] = diagonal eigenvalues. Keeps subdiagonals real throughout
# (the phase-normalization passes) so the resulting T is a valid complex Schur form for trevc.
function _zlahqr!(
        wantt::Bool, wantz::Bool, H::AbstractMatrix{T}, ilo::Int, ihi::Int,
        w::AbstractVector{T}, iloz::Int, ihiz::Int, Z::AbstractMatrix{T}
    ) where {T <: Complex}
    R = real(T)
    Z0 = zero(T); ONE = one(T)
    RZERO = zero(R); RHALF = R(0.5); DAT1 = R(3) / R(4); KEXSH = 10
    cabs1(z) = abs(real(z)) + abs(imag(z))
    info = 0
    n = size(H, 1)
    n == 0 && return info
    if ilo == ihi
        @inbounds w[ilo] = H[ilo, ilo]
        return info
    end
    # ==== clear out the trash ====
    @inbounds for j in ilo:(ihi - 3)
        H[j + 2, j] = Z0; H[j + 3, j] = Z0
    end
    ilo <= ihi - 2 && (@inbounds H[ihi, ihi - 2] = Z0)

    # ==== ensure that subdiagonal entries are real ====
    jlo = wantt ? 1 : ilo
    jhi = wantt ? n : ihi
    @inbounds for ii in (ilo + 1):ihi
        if imag(H[ii, ii - 1]) != RZERO
            sc = H[ii, ii - 1] / cabs1(H[ii, ii - 1])
            sc = conj(sc) / abs(sc)
            H[ii, ii - 1] = Complex(abs(H[ii, ii - 1]), RZERO)
            for j in ii:jhi
                H[ii, j] *= sc
            end              # ZSCAL row ii, cols ii:jhi
            for r in jlo:min(jhi, ii + 1)
                H[r, ii] *= conj(sc)
            end  # ZSCAL col ii, rows jlo:min(jhi,ii+1)
            if wantz
                for r in iloz:ihiz
                    Z[r, ii] *= conj(sc)
                end
            end
        end
    end

    nh = ihi - ilo + 1
    safmin = _hqr_safmin(R)
    ulp = eps(R)
    smlnum = safmin * (R(nh) / ulp)

    i1 = 1; i2 = n
    itmax = 30 * max(10, nh)
    kdefl = 0
    v1 = Z0; v2 = Z0

    i = ihi
    @inbounds while i >= ilo
        l = ilo
        converged = false
        its = 0
        while its <= itmax
            # ---- look for a single small subdiagonal element ----
            k = i
            while k >= l + 1
                if cabs1(H[k, k - 1]) <= smlnum
                    break
                end
                tst = cabs1(H[k - 1, k - 1]) + cabs1(H[k, k])
                if tst == RZERO
                    k - 2 >= ilo && (tst += abs(real(H[k - 1, k - 2])))
                    k + 1 <= ihi && (tst += abs(real(H[k + 1, k])))
                end
                if abs(real(H[k, k - 1])) <= ulp * tst
                    ab = max(cabs1(H[k, k - 1]), cabs1(H[k - 1, k]))
                    ba = min(cabs1(H[k, k - 1]), cabs1(H[k - 1, k]))
                    aa = max(cabs1(H[k, k]), cabs1(H[k - 1, k - 1] - H[k, k]))
                    bb = min(cabs1(H[k, k]), cabs1(H[k - 1, k - 1] - H[k, k]))
                    s = aa + ab
                    if ba * (ab / s) <= max(smlnum, ulp * (bb * (aa / s)))
                        break
                    end
                end
                k -= 1
            end
            l = k
            l > ilo && (H[l, l - 1] = Z0)
            if l >= i
                converged = true
                break
            end
            kdefl += 1
            if !wantt
                i1 = l; i2 = i
            end

            local t::T
            if kdefl % (2 * KEXSH) == 0
                s = DAT1 * abs(real(H[i, i - 1]))
                t = Complex(s, RZERO) + H[i, i]
            elseif kdefl % KEXSH == 0
                s = DAT1 * abs(real(H[l + 1, l]))
                t = Complex(s, RZERO) + H[l, l]
            else
                t = H[i, i]
                u = sqrt(H[i - 1, i]) * sqrt(H[i, i - 1])
                s = cabs1(u)
                if s != RZERO
                    x = RHALF * (H[i - 1, i - 1] - t)
                    sx = cabs1(x)
                    s = max(s, cabs1(x))
                    y = s * sqrt((x / s)^2 + (u / s)^2)
                    if sx > RZERO
                        if real(x / sx) * real(y) + imag(x / sx) * imag(y) < RZERO
                            y = -y
                        end
                    end
                    t = t - u * (u / (x + y))
                end
            end

            # ---- look for two consecutive small subdiagonal elements ----
            m = l
            found_m = false
            mm = i - 1
            while mm >= l + 1
                h11 = H[mm, mm]
                h22 = H[mm + 1, mm + 1]
                h11s = h11 - t
                h21 = real(H[mm + 1, mm])
                s = cabs1(h11s) + abs(h21)
                h11s = h11s / s
                h21 = h21 / s
                v1 = h11s; v2 = Complex(h21, RZERO)
                h10 = real(H[mm, mm - 1])
                if abs(h10) * abs(h21) <= ulp * (cabs1(h11s) * (cabs1(h11) + cabs1(h22)))
                    m = mm; found_m = true; break
                end
                mm -= 1
            end
            if !found_m
                m = l
                h11 = H[l, l]; h22 = H[l + 1, l + 1]
                h11s = h11 - t
                h21 = real(H[l + 1, l])
                s = cabs1(h11s) + abs(h21)
                h11s = h11s / s; h21 = h21 / s
                v1 = h11s; v2 = Complex(h21, RZERO)
            end

            # ---- single-shift QR sweep ----
            for k in m:(i - 1)
                if k > m
                    v1 = H[k, k - 1]; v2 = H[k + 1, k - 1]
                end
                β, t1, v2n = _zlarfg2(v1, v2)
                if k > m
                    H[k, k - 1] = Complex(β, RZERO)
                    H[k + 1, k - 1] = Z0
                end
                v2 = v2n
                t2 = real(t1 * v2)
                for j in k:i2
                    sum = conj(t1) * H[k, j] + t2 * H[k + 1, j]
                    H[k, j] -= sum
                    H[k + 1, j] -= sum * v2
                end
                for j in i1:min(k + 2, i)
                    sum = t1 * H[j, k] + t2 * H[j, k + 1]
                    H[j, k] -= sum
                    H[j, k + 1] -= sum * conj(v2)
                end
                if wantz
                    @simd ivdep for j in iloz:ihiz
                        sum = t1 * Z[j, k] + t2 * Z[j, k + 1]
                        Z[j, k] -= sum
                        Z[j, k + 1] -= sum * conj(v2)
                    end
                end
                if k == m && m > l
                    # extra scaling so H(m+1,m) stays real
                    temp = ONE - t1
                    temp = temp / abs(temp)
                    H[m + 1, m] = H[m + 1, m] * conj(temp)
                    m + 2 <= i && (H[m + 2, m + 1] = H[m + 2, m + 1] * temp)
                    for j in m:i
                        if j != m + 1
                            i2 > j && (
                                for c in (j + 1):i2
                                    H[j, c] *= temp
                                end
                            )
                            for r in i1:(j - 1)
                                H[r, j] *= conj(temp)
                            end
                            if wantz
                                for r in iloz:ihiz
                                    Z[r, j] *= conj(temp)
                                end
                            end
                        end
                    end
                end
            end

            # ---- ensure H(i,i-1) is real ----
            temp = H[i, i - 1]
            if imag(temp) != RZERO
                rtemp = abs(temp)
                H[i, i - 1] = Complex(rtemp, RZERO)
                temp = temp / rtemp
                i2 > i && (
                    for c in (i + 1):i2
                        H[i, c] *= conj(temp)
                    end
                )
                for r in i1:(i - 1)
                    H[r, i] *= temp
                end
                if wantz
                    for r in iloz:ihiz
                        Z[r, i] *= temp
                    end
                end
            end
            its += 1
        end

        if !converged
            info = i
            return info
        end
        w[i] = H[i, i]
        kdefl = 0
        i = l - 1
    end
    return info
end

# The real QR iteration behind `hseqr!`. `_dlaqr0!` (laqr.jl) is the multishift driver with aggressive
# early deflation; it hands an active block of `_LAQR_NMIN` or fewer rows to `_dlahqr!`, so it is the
# entry for every unit-stride matrix.
#
# Both kernels apply each reflection to three adjacent ROWS across many columns. When the column stride
# is a multiple of a quarter of an L1 way those entries share a few cache sets and the row walks miss L1
# (`_gehrd_needs_pad`, hessenberg.jl, is the same test for the same reason). The iteration then runs on a
# copy with the alias-free leading dimension `_offway_ld` and the result is copied back: two n² copies
# against an O(n³) iteration.
# MEASURED on Zen4, hseqr eigenvalues only on randn(n, n), the same matrix stored with leading
# dimension n + 8 against n, 3 seeds:   n=128 0.90 | 256 0.84 | 512 0.65 | 1000 1.01 | 1024 0.61
# `_EXPINT[19] = 1` runs in place for an A/B.
# ESCAPE AUDIT (@scope arn): `b` reaches `_dlaqr0!` and its callees, which read and write it
# elementwise or pass it to `gemm!` as an operand; none keeps it. The copy back is inside the block.
function _hseqr_real!(
        wantt::Bool, wantz::Bool, H::AbstractMatrix{T}, ilo::Int, ihi::Int,
        wr::AbstractVector{T}, wi::AbstractVector{T}, Z::AbstractMatrix{T}
    ) where {T <: Real}
    n = size(H, 1)
    _strided1(H) || return _dlahqr!(wantt, wantz, H, ilo, ihi, wr, wi, 1, n, Z)
    if T <: BlasReal && _gehrd_needs_pad(H, ihi - ilo + 1) && iszero(@inbounds _EXPINT[19])
        @scope arn begin
            ldb = _offway_ld(n, T)
            b = borrow!(arn, T, n, n, ldb)
            ldh = stride(H, 2); sz = sizeof(T)
            GC.@preserve H b begin
                ph = pointer(H); pb = pointer(b)
                for j in 0:(n - 1)
                    unsafe_copyto!(pb + (j * ldb) * sz, ph + (j * ldh) * sz, n)
                end
                info = _dlaqr0!(wantt, wantz, b, ilo, ihi, wr, wi, 1, n, Z)
                for j in 0:(n - 1)
                    unsafe_copyto!(ph + (j * ldh) * sz, pb + (j * ldb) * sz, n)
                end
            end
            return info
        end
    end
    return _dlaqr0!(wantt, wantz, H, ilo, ihi, wr, wi, 1, n, Z)
end

"""
    hseqr!(job, compz, H, ilo, ihi, w, Z) -> info

Schur decomposition of an upper-Hessenberg matrix by the Francis QR iteration (LAPACK `dhseqr`/`zhseqr`).
A real `H` on unit-stride storage whose active block has more than `_LAQR_NMIN` rows takes the multishift
iteration with aggressive early deflation (`dlaqr0`); every other case takes the double-shift `dlahqr`
(real) or single-shift `zlahqr` (complex). `H` (n×n, upper Hessenberg on `ilo:ihi`, upper triangular
outside) is overwritten; `w` (length ≥ n, complex) receives the eigenvalues; `Z` (n×n unless
`compz='N'`) accumulates the Schur vectors so that (for `job='S'`, `compz∈{'I','V'}`) `H₀ = Z·T·Zᴴ`.

- `job`  : `'E'` eigenvalues only, `'S'` full Schur form `T`. With `'S'` (and after a failure) every entry
  below the first subdiagonal is zero on return.
- `compz`: `'N'` no vectors, `'I'` `Z := I` then accumulate, `'V'` accumulate into the given `Z`.

Returns `info`, which the caller must check: 0 = success; `i>0` = the iteration limit was reached,
`w[i+1:ihi]` are the converged eigenvalues and `w[ilo:i]` are set to zero. `geev!` and `gees!` throw
`LAPACKException(info)` in that case. Throws `ArgumentError` unless `1 ≤ ilo ≤ ihi ≤ n`.
Generic over `T<:Real` (real Schur form, 2×2 blocks for complex-conjugate pairs) and `T<:Complex`
(triangular T). For real `T`, `w::AbstractVector{<:Complex}`.
"""
@gated function hseqr!(
        job::AbstractChar, compz::AbstractChar, H::AbstractMatrix{T}, ilo::Integer,
        ihi::Integer, w::AbstractVector, Z::AbstractMatrix{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(H, w, Z)
    n = size(H, 1)
    size(H, 2) == n || throw(DimensionMismatch("hseqr!: H must be square"))
    job = _upper_ascii(Char(job)); compz = _upper_ascii(Char(compz))
    (job === 'E' || job === 'S') || throw(ArgumentError("hseqr!: job must be 'E' or 'S'"))
    (compz === 'N' || compz === 'I' || compz === 'V') ||
        throw(ArgumentError("hseqr!: compz must be 'N', 'I' or 'V'"))
    wantt = job === 'S'
    wantz = compz !== 'N'
    _hseqr_check(n, ilo, ihi, w, Z, wantz)
    iszero(n) && return 0
    if compz === 'I'
        fill!(Z, zero(T))
        @inbounds for i in 1:n
            Z[i, i] = one(T)
        end
    end
    # A dual H: the Schur form of the values, corrected to first order (geev.jl).
    _eig_firstorder(T) && return _hseqr_firstorder!(wantz, compz === 'V', H, Int(ilo), Int(ihi), w, Z)
    # Arena borrows (arena.jl): the real/imaginary halves of the eigenvalue staging, live SIMULTANEOUSLY
    # across the whole QR call, so two borrows. No fill! on entry (see the info>0 branch below); hseqr!
    # is on the geev hot path, so the borrow is taken at entry and the scope spans the rest of the body.
    # ESCAPE AUDIT: `wr`/`wi` reach exactly one callee, `_dlahqr!`, which writes them through its arguments
    # (`wr[i] = …` at the deflation and 2×2-block sites) and returns an `Int`; it stores neither in a field,
    # a global or a closure, and passes neither further down. Nothing borrowed here is returned — the return
    # value is the scalar `info`, and the eigenvalues leave through the caller's own `w`.
    @scope arn begin
        wr = borrow!(arn, T, n)
        wi = borrow!(arn, T, n)
        ilo = Int(ilo); ihi = Int(ihi)
        @inbounds for i in 1:(ilo - 1)
            wr[i] = H[i, i]; wi[i] = zero(T)
        end
        @inbounds for i in (ihi + 1):n
            wr[i] = H[i, i]; wi[i] = zero(T)
        end
        info = _hseqr_real!(wantt, wantz, H, ilo, ihi, wr, wi, Z)
        # NON-CONVERGENCE: the QR kernels leave ilo:info unwritten, yet the loop below forms w[i] for ALL
        # i, and the borrowed staging holds whatever the previous occupant of those arena bytes wrote.
        # That range is zeroed so the caller never reads stale values; `info` is what reports the failure.
        if info > 0
            @inbounds for i in ilo:min(info, n)
                wr[i] = zero(T); wi[i] = zero(T)
            end
        end
        (wantt || info != 0) && _hqr_clear_lower!(H, n)
        @inbounds for i in 1:n
            w[i] = Complex(wr[i], wi[i])
        end
        return info
    end
end

@gated function hseqr!(
        job::AbstractChar, compz::AbstractChar, H::AbstractMatrix{T}, ilo::Integer,
        ihi::Integer, w::AbstractVector{T}, Z::AbstractMatrix{T}
    ) where {T <: Complex}
    Base.require_one_based_indexing(H, w, Z)
    n = size(H, 1)
    size(H, 2) == n || throw(DimensionMismatch("hseqr!: H must be square"))
    job = _upper_ascii(Char(job)); compz = _upper_ascii(Char(compz))
    (job === 'E' || job === 'S') || throw(ArgumentError("hseqr!: job must be 'E' or 'S'"))
    (compz === 'N' || compz === 'I' || compz === 'V') ||
        throw(ArgumentError("hseqr!: compz must be 'N', 'I' or 'V'"))
    wantt = job === 'S'
    wantz = compz !== 'N'
    _hseqr_check(n, ilo, ihi, w, Z, wantz)
    iszero(n) && return 0
    if compz === 'I'
        fill!(Z, zero(T))
        @inbounds for i in 1:n
            Z[i, i] = one(T)
        end
    end
    ilo = Int(ilo); ihi = Int(ihi)
    @inbounds for i in 1:(ilo - 1)
        w[i] = H[i, i]
    end
    @inbounds for i in (ihi + 1):n
        w[i] = H[i, i]
    end
    info = _zlahqr!(wantt, wantz, H, ilo, ihi, w, 1, n, Z)
    # As in the real method: an unconverged eigenvalue slot never keeps the caller's old contents.
    if info > 0
        for i in ilo:min(info, n)
            w[i] = zero(T)
        end
    end
    (wantt || !iszero(info)) && _hqr_clear_lower!(H, n)
    return info
end

# Argument checks shared by both `hseqr!` methods; every index the kernels use follows from these.
function _hseqr_check(n::Int, ilo::Integer, ihi::Integer, w::AbstractVector, Z::AbstractMatrix, wantz::Bool)
    _chk_ilohi("hseqr!", n, ilo, ihi)
    length(w) >= n || throw(DimensionMismatch(lazy"hseqr!: length(w) = $(length(w)) < n = $n"))
    (!wantz || (size(Z, 1) == n && size(Z, 2) == n)) ||
        throw(DimensionMismatch(lazy"hseqr!: Z must be $n×$n, got $(size(Z, 1))×$(size(Z, 2))"))
    return nothing
end
