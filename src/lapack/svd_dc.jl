# Divide-and-conquer SVD of a real upper bidiagonal matrix, with singular vectors: LAPACK dbdsdc
# (COMPQ = 'I') and the routines under it, written from the Reference-LAPACK Fortran sources.
#
#   _bdsdc_info!   dbdsdc   scaling to unit max-norm, splitting at negligible e, final ordering
#   _lasd0!        dlasd0   the divide tree (as a recursion), base case below `_BDSDC_SMLSIZ`
#   _lasdq!        dlasdq   base case: QR iteration (`_bdsqr_core!`, dbdsqr) on an n×(n+sqre) block
#   _lasd1!        dlasd1   one merge: scale, deflate (_lasd2!), solve and update (_lasd3!)
#   _lasd2!        dlasd2   deflation and the column-type grouping of the vectors
#   _lasd3!        dlasd3   secular roots, recomputed z (Gu and Eisenstat), vectors, gemm updates
#   _lasd4!        dlasd4   one root of the secular equation (Ren-Cang Li's rational interpolation)
#   _lasd5!        dlasd5   the 2×2 secular equation
#   _laed6         dlaed6   the three-pole step (also used by `_laed4!` in eigen_dc.jl)
#
# One convention differs from the Fortran: the right singular vectors are held as COLUMNS (V, not
# VT), so every rotation, copy and product on them runs down contiguous columns, and the two vector
# updates of a merge have the same shape, X[:, 1:k] = X2 * Q.
#
# The secular solves and the base cases are serial, and the products go through `gemm!`, whose
# result does not depend on the thread count; so neither does the result here.

# PDM: Literal — LAPACK's SMLSIZ (ILAENV ispec 9 = 25): a subproblem of at most this many rows is
# solved by the QR iteration instead of being divided. It is the same constant as `_STEDC_NB`.
const _BDSDC_SMLSIZ = 25   # req8-ok: LAPACK dbdsdc SMLSIZ, base case of the divide tree

@noinline _throw_dc_root(i::Int, n::Int) =
    throw(ArgumentError(lazy"secular equation: root index $i is outside 1:$n"))
@noinline _throw_bdsdc_smlsiz(s::Int) =
    throw(ArgumentError(lazy"bdsdc!: the base-case size must be at least 3, got $s"))
@noinline _throw_dc_len(name::Symbol, need::Int, got::Int) =
    throw(DimensionMismatch(lazy"secular equation: $name must have length at least $need, got $got"))

# Euclidean norm of x[1:k], scaled by the largest magnitude so that the squares neither overflow nor
# underflow (the secular vectors have entries z/(d² − σ²) with a very small denominator).
@inline function _dc_nrm(x::AbstractVector{T}, k::Int) where {T <: Real}
    length(x) >= k || _throw_dc_len(:x, k, length(x))
    mx = zero(T)
    @inbounds @simd for i in 1:k
        a = abs(x[i])
        mx = ifelse(a > mx, a, mx)
    end
    (_valzero(mx) || !isfinite(mx)) && return mx
    r = one(T) / mx
    s = zero(T)
    if isfinite(r)
        @inbounds @simd for i in 1:k
            t = x[i] * r
            s += t * t
        end
    else
        @inbounds @simd for i in 1:k
            t = x[i] / mx
            s += t * t
        end
    end
    return mx * sqrt(s)
end

# dst[lo:hi, jd] = src[lo:hi, js]
@inline function _dc_copycol!(dst::AbstractMatrix, jd::Int, src::AbstractMatrix, js::Int, lo::Int, hi::Int)
    @boundscheck (checkbounds(dst, lo:hi, jd); checkbounds(src, lo:hi, js))
    @inbounds @simd for i in lo:hi
        dst[i, jd] = src[i, js]
    end
    return dst
end

# ── dlaed6: the root closest to the origin of rho + z1/(d1−x) + z2/(d2−x) + z3/(d3−x) ────────────
# `finit` is the value at x = 0. With `orgati` the root lies between d2 and d3, otherwise between d1
# and d2. Returns (tau, info); info = 1 when the 40 iterations did not converge.
@inline _laed6_small(::Type{T}) where {T <: AbstractFloat} = ldexp(one(T), exponent(floatmin(T)) ÷ 3)
@inline _laed6_small(::Type{T}) where {T <: Real} = T(_laed6_small(Float64))

@inline function _laed6_quad(a::T, b::T, c::T) where {T <: Real}
    temp = max(abs(a), abs(b), abs(c))
    a /= temp; b /= temp; c /= temp
    if _valzero(c)
        return b / a
    elseif a <= 0
        return (a - sqrt(abs(a * a - 4 * b * c))) / (2 * c)
    else
        return 2 * b / (a + sqrt(abs(a * a - 4 * b * c)))
    end
end

function _laed6(
        kniter::Int, orgati::Bool, rho::T, d1::T, d2::T, d3::T, z1::T, z2::T, z3::T, finit::T
    ) where {T <: Real}
    if orgati
        lbd = d2; ubd = d3
    else
        lbd = d1; ubd = d2
    end
    if finit < 0
        lbd = zero(T)
    else
        ubd = zero(T)
    end
    tau = zero(T)
    if kniter == 2
        if orgati
            temp = (d3 - d2) / 2
            c = rho + z1 / ((d1 - d2) - temp)
            a = c * (d2 + d3) + z2 + z3
            b = c * d2 * d3 + z2 * d3 + z3 * d2
        else
            temp = (d1 - d2) / 2
            c = rho + z3 / ((d3 - d2) - temp)
            a = c * (d1 + d2) + z1 + z2
            b = c * d1 * d2 + z1 * d2 + z2 * d1
        end
        tau = _laed6_quad(a, b, c)
        (tau < lbd || tau > ubd) && (tau = (lbd + ubd) / 2)
        if d1 == tau || d2 == tau || d3 == tau
            tau = zero(T)
        else
            temp = finit + tau * z1 / (d1 * (d1 - tau)) + tau * z2 / (d2 * (d2 - tau)) +
                tau * z3 / (d3 * (d3 - tau))
            if temp <= 0
                lbd = tau
            else
                ubd = tau
            end
            abs(finit) <= abs(temp) && (tau = zero(T))
        end
    end
    epsv = eps(T) / 2
    small1 = _laed6_small(T); sminv1 = one(T) / small1
    small2 = small1 * small1; sminv2 = sminv1 * sminv1
    temp = orgati ? min(abs(d2 - tau), abs(d3 - tau)) : min(abs(d1 - tau), abs(d2 - tau))
    scale = temp <= small1
    sclinv = one(T)
    if scale
        if temp <= small2
            sclfac = sminv2; sclinv = small2
        else
            sclfac = sminv1; sclinv = small1
        end
        d1 *= sclfac; d2 *= sclfac; d3 *= sclfac
        z1 *= sclfac; z2 *= sclfac; z3 *= sclfac
        tau *= sclfac; lbd *= sclfac; ubd *= sclfac
    end
    t1 = one(T) / (d1 - tau); t2 = one(T) / (d2 - tau); t3 = one(T) / (d3 - tau)
    fc = z1 * t1 / d1 + z2 * t2 / d2 + z3 * t3 / d3
    df = z1 * t1 * t1 + z2 * t2 * t2 + z3 * t3 * t3
    ddf = z1 * t1 * t1 * t1 + z2 * t2 * t2 * t2 + z3 * t3 * t3 * t3
    f = finit + tau * fc
    info = 0
    if !_valzero(f)
        if f <= 0
            lbd = tau
        else
            ubd = tau
        end
        info = 1
        for _ in 2:40
            if orgati
                temp1 = d2 - tau; temp2 = d3 - tau
            else
                temp1 = d1 - tau; temp2 = d2 - tau
            end
            a = (temp1 + temp2) * f - temp1 * temp2 * df
            b = temp1 * temp2 * f
            c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf
            eta = _laed6_quad(a, b, c)
            f * eta >= 0 && (eta = -f / df)
            tau += eta
            (tau < lbd || tau > ubd) && (tau = (lbd + ubd) / 2)
            if d1 == tau || d2 == tau || d3 == tau     # landed on a pole: tau is the answer
                info = 0
                break
            end
            t1 = one(T) / (d1 - tau); t2 = one(T) / (d2 - tau); t3 = one(T) / (d3 - tau)
            f1 = z1 * t1 / d1; f2 = z2 * t2 / d2; f3 = z3 * t3 / d3
            fc = f1 + f2 + f3
            erretm = abs(f1) + abs(f2) + abs(f3)
            df = z1 * t1 * t1 + z2 * t2 * t2 + z3 * t3 * t3
            ddf = z1 * t1 * t1 * t1 + z2 * t2 * t2 * t2 + z3 * t3 * t3 * t3
            f = finit + tau * fc
            erretm = 8 * (abs(finit) + abs(tau) * erretm) + abs(tau) * df
            if abs(f) <= 4 * epsv * erretm || (ubd - lbd) <= 4 * epsv * abs(tau)
                info = 0
                break
            end
            if f <= 0
                lbd = tau
            else
                ubd = tau
            end
        end
    end
    scale && (tau *= sclinv)
    return tau, info
end

# ── dlasd5: the 2×2 secular equation. Returns sigma; delta[j] = d[j] − sigma, work[j] = d[j] + sigma.
function _lasd5!(
        i::Int, d::AbstractVector{T}, z::AbstractVector{T}, delta::AbstractVector{T}, rho::T,
        work::AbstractVector{T}
    ) where {T <: Real}
    del = d[2] - d[1]
    delsq = del * (d[2] + d[1])
    if i == 1
        w = 1 + 4 * rho * (z[2] * z[2] / (d[1] + 3 * d[2]) - z[1] * z[1] / (3 * d[1] + d[2])) / del
        if w > 0
            b = delsq + rho * (z[1] * z[1] + z[2] * z[2])
            c = rho * z[1] * z[1] * delsq
            tau = 2 * c / (b + sqrt(abs(b * b - 4 * c)))      # tau = sigma² − d[1]²
            tau = tau / (d[1] + sqrt(d[1] * d[1] + tau))      # tau = sigma − d[1]
            delta[1] = -tau
            delta[2] = del - tau
            work[1] = 2 * d[1] + tau
            work[2] = (d[1] + tau) + d[2]
            return d[1] + tau
        end
        b = -delsq + rho * (z[1] * z[1] + z[2] * z[2])
        c = rho * z[2] * z[2] * delsq
        tau = b > 0 ? -2 * c / (b + sqrt(b * b + 4 * c)) : (b - sqrt(b * b + 4 * c)) / 2
        tau = tau / (d[2] + sqrt(abs(d[2] * d[2] + tau)))
    else
        b = -delsq + rho * (z[1] * z[1] + z[2] * z[2])
        c = rho * z[2] * z[2] * delsq
        tau = b > 0 ? (b + sqrt(b * b + 4 * c)) / 2 : 2 * c / (-b + sqrt(b * b + 4 * c))
        tau = tau / (d[2] + sqrt(d[2] * d[2] + tau))
    end
    delta[1] = -(del + tau)
    delta[2] = -tau
    work[1] = d[1] + tau + d[2]
    work[2] = 2 * d[2] + tau
    return d[2] + tau
end

# ── dlasd4 kernels. With work_j = d_j + sigma, delta_j = d_j − sigma and t_j = z_j²/(work_j·delta_j):
#   _lasd4_sum    Σ t_j over lo:hi at sigma = dorg + tau, nothing stored
#   _lasd4_pass!  moves work and delta over lo:hi to a new sigma and returns
#                 (Σ t_j, Σ (z_j/(work_j·delta_j))², Σ of the partial sums of t_j)
# dlasd4 fills WORK and DELTA in one loop and sums in a second; here each pole is visited once per
# step. The sum of partial sums is dlasd4's rounding-error bound ERRETM; it is formed as a weighted
# sum, which lets the loop vectorize: `up` takes the partial sums upward from lo (weights hi − j + 1),
# otherwise downward from hi (weights j − lo + 1).
# `first` is the first pass at an origin, work_j = d_j + dorg + tau; later passes add the step,
# work_j += eta. delta_j = (d_j − dorg) − tau in both, which keeps the small differences accurate.
@inline function _lasd4_sum(z, d, lo::Int, hi::Int, dorg, tau)
    s = zero(eltype(z))
    @inbounds @simd for j in lo:hi
        s += z[j] * z[j] / (((d[j] + dorg) + tau) * ((d[j] - dorg) - tau))
    end
    return s
end
@inline function _lasd4_move!(delta, work, d, j::Int, dorg, tau, eta, first::Bool)
    @inbounds begin
        wk = first ? (d[j] + dorg) + tau : work[j] + eta
        dl = (d[j] - dorg) - tau
        work[j] = wk; delta[j] = dl
    end
    return wk * dl
end
@inline function _lasd4_pass!(z, d, delta, work, lo::Int, hi::Int, dorg, tau, eta, first::Bool, up::Bool)
    T = eltype(z)
    s = zero(T); ds = zero(T); err = zero(T)
    @inbounds @simd for j in lo:hi
        wk = first ? (d[j] + dorg) + tau : work[j] + eta
        dl = (d[j] - dorg) - tau
        work[j] = wk; delta[j] = dl
        t = z[j] / (wk * dl)
        zt = z[j] * t
        s += zt; ds += t * t; err += zt * (up ? hi - j + 1 : j - lo + 1)
    end
    return s, ds, err
end

# Moves work and delta to sigma = d[n] + tau and returns the secular function there, for the last
# root (i = n).
@inline function _lasd4_eval_last!(z, d, delta, work, n::Int, rhoinv, tau, eta, first::Bool)
    @inbounds dn = d[n]
    psi, dpsi, erretm = _lasd4_pass!(z, d, delta, work, 1, n - 1, dn, tau, eta, first, true)
    erretm = abs(erretm)
    @inbounds temp = z[n] / _lasd4_move!(delta, work, d, n, dn, tau, eta, first)
    @inbounds phi = z[n] * temp
    dphi = temp * temp
    erretm = 8 * (-phi - psi) + erretm - phi + rhoinv
    w = rhoinv + phi + psi
    return w, dpsi, dphi, erretm
end

# The same for an interior root with origin d[ii]. `w0` leaves the term of pole ii out.
@inline function _lasd4_eval!(z, d, delta, work, ii::Int, n::Int, rhoinv, tau, eta, first::Bool)
    @inbounds dii = d[ii]
    psi, dpsi, erretm = _lasd4_pass!(z, d, delta, work, 1, ii - 1, dii, tau, eta, first, true)
    erretm = abs(erretm)
    dd = _lasd4_move!(delta, work, d, ii, dii, tau, eta, first)
    phi, dphi, e2 = _lasd4_pass!(z, d, delta, work, ii + 1, n, dii, tau, eta, first, false)
    erretm += e2
    w0 = rhoinv + phi + psi
    @inbounds temp = z[ii] / dd
    dw = dpsi + dphi + temp * temp
    @inbounds temp = z[ii] * temp
    w = w0 + temp
    erretm = 8 * (phi - psi) + erretm + 2 * rhoinv + 3 * abs(temp)
    return w, w0, dw, psi, dpsi, phi, dphi, erretm
end

# The step of dlasd4's two-pole interpolation (poles i and i+1). `tii` is z[ii]/(work[ii]·delta[ii]).
@inline function _lasd4_eta2(
        swtch::Bool, orgati::Bool, w::T, dw::T, dpsi::T, dphi::T, dtisq::T, dtipsq::T, delsq::T,
        zi::T, zip1::T, tii::T
    ) where {T <: Real}
    if !swtch
        if orgati
            q = zi / dtisq
            c = w - dtipsq * dw + delsq * (q * q)
        else
            q = zip1 / dtipsq
            c = w - dtisq * dw - delsq * (q * q)
        end
    else
        if orgati
            dpsi += tii * tii
        else
            dphi += tii * tii
        end
        c = w - dtisq * dpsi - dtipsq * dphi
    end
    a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw
    b = dtipsq * dtisq * w
    if _valzero(c)
        if _valzero(a)
            if !swtch
                a = orgati ? zi * zi + dtipsq * dtipsq * (dpsi + dphi) :
                    zip1 * zip1 + dtisq * dtisq * (dpsi + dphi)
            else
                a = dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi
            end
        end
        return b / a
    elseif a <= 0
        return (a - sqrt(abs(a * a - 4 * b * c))) / (2 * c)
    else
        return 2 * b / (a + sqrt(abs(a * a - 4 * b * c)))
    end
end

# ── dlasd4: the i-th root sigma of 1 + rho·Σ z_j²/(d_j² − sigma²) = 0, for 0 ≤ d[1] < … < d[n],
# rho > 0 and ‖z‖ = 1; d[i] < sigma < d[i+1], and sigma > d[n] for i = n. Returns (sigma, info) and
# fills delta[j] = d[j] − sigma and work[j] = d[j] + sigma, both formed from the distance to the
# nearer pole, which keeps the small differences accurate. info = 1 when 400 iterations did not
# converge; every loop is bounded, so a NaN ends there too.
function _lasd4!(
        n::Int, i::Int, d::AbstractVector{T}, z::AbstractVector{T}, delta::AbstractVector{T}, rho::T,
        work::AbstractVector{T}
    ) where {T <: Real}
    Base.require_one_based_indexing(d, z, delta, work)
    length(d) >= n || _throw_dc_len(:d, n, length(d))
    length(z) >= n || _throw_dc_len(:z, n, length(z))
    length(delta) >= n || _throw_dc_len(:delta, n, length(delta))
    length(work) >= n || _throw_dc_len(:work, n, length(work))
    (1 <= i <= n) || _throw_dc_root(i, n)
    if n == 1
        sigma = sqrt(d[1] * d[1] + rho * z[1] * z[1])
        delta[1] = one(T); work[1] = one(T)
        return (sigma, 0)
    end
    n == 2 && return (_lasd5!(i, d, z, delta, rho, work), 0)
    maxit = 400
    epsv = eps(T) / 2
    rhoinv = one(T) / rho
    if i == n
        dn = d[n]; dn1 = d[n - 1]; zn = z[n]; zn1 = z[n - 1]
        temp = rho / 2
        temp1 = temp / (dn + sqrt(dn * dn + temp))
        psi = _lasd4_sum(z, d, 1, n - 2, dn, temp1)
        c = rhoinv + psi
        w = c + zn1 * zn1 / (((dn1 - dn) - temp1) * ((dn1 + dn) + temp1)) +
            zn * zn / (-temp1 * ((dn + dn) + temp1))
        tau = rho
        quad = true
        if w <= 0
            temp1 = sqrt(dn * dn + rho)
            temp = zn1 * zn1 / ((dn1 + temp1) * (dn - dn1 + rho / (dn + temp1))) + zn * zn / rho
            quad = !(c <= temp)
        end
        if quad
            delsq = (dn - dn1) * (dn + dn1)
            a = -c * delsq + zn1 * zn1 + zn * zn
            b = zn * zn * delsq
            tau2 = a < 0 ? 2 * b / (sqrt(a * a + 4 * b * c) - a) : (a + sqrt(a * a + 4 * b * c)) / (2 * c)
            tau = tau2 / (dn + sqrt(dn * dn + tau2))
        end
        sigma = dn + tau
        w, dpsi, dphi, erretm = _lasd4_eval_last!(z, d, delta, work, n, rhoinv, tau, zero(T), true)
        for niter in 2:maxit
            abs(w) <= epsv * erretm && return (sigma, 0)
            dtnsq1 = work[n - 1] * delta[n - 1]
            dtnsq = work[n] * delta[n]
            c = w - dtnsq1 * dpsi - dtnsq * dphi
            a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi)
            b = dtnsq * dtnsq1 * w
            niter == 2 && c < 0 && (c = abs(c))
            if niter == 2 && _valzero(c)
                eta = rho - sigma * sigma
            elseif a >= 0
                eta = (a + sqrt(abs(a * a - 4 * b * c))) / (2 * c)
            else
                eta = 2 * b / (a - sqrt(abs(a * a - 4 * b * c)))
            end
            # eta is a step in sigma², and must be negative when w > 0; otherwise take a Newton step.
            w * eta > 0 && (eta = -w / (dpsi + dphi))
            temp = eta - dtnsq
            if niter == 2
                temp > rho && (eta = rho + dtnsq)
            else
                temp <= 0 && (eta = eta / 2)
            end
            eta = eta / (sigma + sqrt(eta + sigma * sigma))
            tau += eta
            sigma += eta
            w, dpsi, dphi, erretm = _lasd4_eval_last!(z, d, delta, work, n, rhoinv, tau, eta, false)
        end
        return (sigma, 1)
    end

    ip1 = i + 1
    di = d[i]; dip1 = d[ip1]; zi = z[i]; zip1 = z[ip1]
    delsq = (dip1 - di) * (dip1 + di)
    delsq2 = delsq / 2
    sq2 = sqrt((di * di + dip1 * dip1) / 2)
    temp = delsq2 / (di + sq2)
    psi = _lasd4_sum(z, d, 1, i - 1, di, temp)
    phi = _lasd4_sum(z, d, i + 2, n, di, temp)
    c = rhoinv + psi + phi
    w = c + zi * zi / (((di + di) + temp) * -temp) +
        zip1 * zip1 / (((dip1 + di) + temp) * ((dip1 - di) - temp))
    geomavg = false
    if w > 0
        # the root is closer to d[i]: origin at i
        orgati = true
        ii = i
        sglb = zero(T)
        sgub = delsq2 / (di + sq2)
        a = c * delsq + zi * zi + zip1 * zip1
        b = zi * zi * delsq
        tau2 = a > 0 ? 2 * b / (a + sqrt(abs(a * a - 4 * b * c))) : (a - sqrt(abs(a * a - 4 * b * c))) / (2 * c)
        tau = tau2 / (di + sqrt(di * di + tau2))
        temp = sqrt(epsv)
        if di <= temp * dip1 && abs(zi) <= temp && di > 0
            tau = min(10 * di, sgub)
            geomavg = true
        end
    else
        orgati = false
        ii = ip1
        sglb = -delsq2 / (dip1 + sq2)
        sgub = zero(T)
        a = c * delsq - zi * zi - zip1 * zip1
        b = zip1 * zip1 * delsq
        tau2 = a < 0 ? 2 * b / (a - sqrt(abs(a * a + 4 * b * c))) : -(a + sqrt(abs(a * a + 4 * b * c))) / (2 * c)
        tau = tau2 / (dip1 + sqrt(abs(dip1 * dip1 + tau2)))
    end
    dii = d[ii]
    sigma = dii + tau
    iim1 = ii - 1; iip1 = ii + 1
    w, w0, dw, psi, dpsi, phi, dphi, erretm = _lasd4_eval!(z, d, delta, work, ii, n, rhoinv, tau, zero(T), true)
    # Three poles (ii−1, ii, ii+1) when the two outer sums do not bracket the root on their own.
    swtch3 = (orgati ? w0 < 0 : w0 > 0) && ii != 1 && ii != n
    swtch = false
    for niter in 2:maxit
        abs(w) <= epsv * erretm && return (sigma, 0)
        if w <= 0
            sglb = max(sglb, tau)
        else
            sgub = min(sgub, tau)
        end
        dtipsq = work[ip1] * delta[ip1]
        dtisq = work[i] * delta[i]
        dd2 = work[ii] * delta[ii]
        tii = z[ii] / dd2
        if !swtch3
            eta = _lasd4_eta2(swtch, orgati, w, dw, dpsi, dphi, dtisq, dtipsq, delsq, zi, zip1, tii)
        else
            dtiim = work[iim1] * delta[iim1]
            dtiip = work[iip1] * delta[iip1]
            temp = rhoinv + psi + phi
            if swtch
                c = temp - dtiim * dpsi - dtiip * dphi
                zz1 = dtiim * dtiim * dpsi
                zz3 = dtiip * dtiip * dphi
            elseif orgati
                temp1 = z[iim1] / dtiim
                temp1 *= temp1
                c = (temp - dtiip * (dpsi + dphi)) - (d[iim1] - d[iip1]) * (d[iim1] + d[iip1]) * temp1
                zz1 = z[iim1] * z[iim1]
                zz3 = dpsi < temp1 ? dtiip * dtiip * dphi : dtiip * dtiip * ((dpsi - temp1) + dphi)
            else
                temp1 = z[iip1] / dtiip
                temp1 *= temp1
                c = (temp - dtiim * (dpsi + dphi)) - (d[iip1] - d[iim1]) * (d[iim1] + d[iip1]) * temp1
                zz1 = dphi < temp1 ? dtiim * dtiim * dpsi : dtiim * dtiim * (dpsi + (dphi - temp1))
                zz3 = z[iip1] * z[iip1]
            end
            eta, info6 = _laed6(niter, orgati, c, dtiim, dd2, dtiip, zz1, z[ii] * z[ii], zz3, w)
            if info6 != 0
                swtch3 = false
                eta = _lasd4_eta2(swtch, orgati, w, dw, dpsi, dphi, dtisq, dtipsq, delsq, zi, zip1, tii)
            end
        end
        # eta is a step in sigma² and must have the sign opposite to w; otherwise take a Newton step.
        w * eta >= 0 && (eta = -w / dw)
        eta = eta / (sigma + sqrt(sigma * sigma + eta))
        temp = tau + eta
        if temp > sgub || temp < sglb
            eta = w < 0 ? (sgub - tau) / 2 : (sglb - tau) / 2
            if geomavg
                if w < 0
                    tau > 0 && (eta = sqrt(sgub * tau) - tau)
                else
                    sglb > 0 && (eta = sqrt(sglb * tau) - tau)
                end
            end
        end
        prew = w
        tau += eta
        sigma += eta
        w, w0, dw, psi, dpsi, phi, dphi, erretm = _lasd4_eval!(z, d, delta, work, ii, n, rhoinv, tau, eta, false)
        if niter == 2
            swtch = orgati ? -w > abs(prew) / 10 : w > abs(prew) / 10
        elseif w * prew > 0 && abs(w) > abs(prew) / 10
            swtch = !swtch
        end
    end
    return (sigma, 1)
end

# ── dlasdq: SVD of one n×(n+sqre) upper bidiagonal block by the QR iteration ─────────────────────
# U (n×n) and V (m×m, m = n+sqre) are set to the singular vectors, d to the singular values in
# DESCENDING order (dlasdq returns them ascending; `idxq` records the ascending order instead), and
# e is destroyed. With sqre = 1 the extra column is first rotated away from the right, which leaves
# a lower bidiagonal n×n matrix and puts the null vector of the block in column m of V.
function _lasdq!(
        sqre::Int, d::AbstractVector{T}, e::AbstractVector{T}, U::AbstractMatrix{T},
        V::AbstractMatrix{T}, idxq::AbstractVector{Int}
    ) where {T <: Real}
    n = length(d); m = n + sqre
    fill!(U, zero(T)); fill!(V, zero(T))
    for i in 1:n
        U[i, i] = one(T)
    end
    for i in 1:m
        V[i, i] = one(T)
    end
    if sqre == 1
        for i in 1:n
            cs, sn, r = _lartg(d[i], e[i])
            d[i] = r
            if i < n
                e[i] = sn * d[i + 1]
                d[i + 1] = cs * d[i + 1]
            else
                e[i] = zero(T)
            end
            _rot_cols!(V, i, i + 1, cs, sn)
        end
    end
    info = _bdsqr_core!(sqre == 1, d, view(e, 1:(n - 1)), _colacc(V), _colacc(U), nothing)
    for j in 1:n
        idxq[j] = n + 1 - j
    end
    return info
end

# ── dlasd2: deflation ───────────────────────────────────────────────────────────────────────────
# On entry d[1:nl] and d[nl+2:n] hold the singular values of the two children, U and V their vectors
# in the two diagonal blocks, and idxq the ascending order of each child. The merged matrix is
#     U · [z'; diag(d)] · V'   (the row z' is row nl+1 of B expressed in the columns of V)
# and this routine removes from the secular problem every entry with a negligible z and one of each
# pair of nearly equal d (rotating the pair), as dlasd2 does. It returns (k, ctot1, ctot2, ctot3):
#   dsigma[1:k]   the poles of the secular equation, ascending, dsigma[1] = 0
#   z[1:k]        the matching entries of z
#   d[k+1:n], U[:, k+1:n], V[:, k+1:n]   the deflated singular values and vectors, final
#   U2[:, 2:k], V2[:, 1:k]   the vectors that enter the update, grouped by type: ctot1 columns that
#                 are nonzero only in the upper block (rows 1:nl of U, 1:nl+1 of V), ctot2 only in the
#                 lower block, ctot3 in both. Only the nonzero rows of types 1 and 2 are copied.
#   idxc[2:k]     position in dsigma order of each grouped column
#   V2[:, 1]      the column of V that pairs with dsigma[1]; for sqre = 1, V[:, m] is the new null vector
function _lasd2!(
        nl::Int, nr::Int, sqre::Int, d::AbstractVector{T}, z::AbstractVector{T}, alpha::T, beta::T,
        U::AbstractMatrix{T}, V::AbstractMatrix{T}, dsigma::AbstractVector{T}, zw::AbstractVector{T},
        U2::AbstractMatrix{T}, V2::AbstractMatrix{T}, idxp::AbstractVector{Int},
        idxc::AbstractVector{Int}, idxq::AbstractVector{Int}, coltyp::AbstractVector{Int},
        col::AbstractVector{Int}
    ) where {T <: Real}
    n = nl + nr + 1; m = n + sqre
    nlp1 = nl + 1; nlp2 = nl + 2
    z1 = alpha * V[nlp1, nlp1]
    zm = m > n ? beta * V[nlp2, m] : zero(T)

    # Merge the two ascending runs: sorted position j (2:n) takes column col[j] of U and V.
    il = 1; ir = 1; j = 2
    while il <= nl && ir <= nr
        cl = idxq[il]; cr = nlp1 + idxq[nlp1 + ir]
        if d[cl] <= d[cr]
            col[j] = cl; il += 1
        else
            col[j] = cr; ir += 1
        end
        j += 1
    end
    while il <= nl
        col[j] = idxq[il]; il += 1; j += 1
    end
    while ir <= nr
        col[j] = nlp1 + idxq[nlp1 + ir]; ir += 1; j += 1
    end
    for j in 2:n
        cj = col[j]
        dsigma[j] = d[cj]
        if cj <= nl
            z[j] = alpha * V[nlp1, cj]; coltyp[j] = 1
        else
            z[j] = beta * V[nlp2, cj]; coltyp[j] = 2
        end
    end
    for j in 2:n
        d[j] = dsigma[j]
    end

    tol = 64 * (eps(T) / 2) * max(abs(d[n]), abs(alpha), abs(beta))

    # idxp[2:k] collects the positions that stay, idxp[k+1:n] the deflated ones (largest d first).
    k = 1; k2 = n + 1
    jprev = 0
    j = 2
    while j <= n
        if abs(z[j]) <= tol
            k2 -= 1; idxp[k2] = j; coltyp[j] = 4
            j += 1
        else
            jprev = j
            break
        end
    end
    if jprev != 0
        j = jprev
        while true
            j += 1
            j > n && break
            if abs(z[j]) <= tol
                k2 -= 1; idxp[k2] = j; coltyp[j] = 4
            elseif d[j] - d[jprev] <= tol
                # Two singular values this close: rotate so that z[jprev] becomes zero and deflate it.
                s = z[jprev]; c = z[j]
                tau = hypot(c, s)
                c /= tau; s = -s / tau
                z[j] = tau; z[jprev] = zero(T)
                _rot_cols!(U, col[jprev], col[j], c, s)
                _rot_cols!(V, col[jprev], col[j], c, s)
                coltyp[j] != coltyp[jprev] && (coltyp[j] = 3)
                coltyp[jprev] = 4
                k2 -= 1
                for jp in jprev:(j - 1)      # jprev goes below the entries deflated since it was kept
                    idxp[k2 + j - 1 - jp] = jp
                end
                jprev = j
            else
                k += 1
                zw[k] = z[jprev]; dsigma[k] = d[jprev]; idxp[k] = jprev
                jprev = j
            end
        end
        k += 1
        zw[k] = z[jprev]; dsigma[k] = d[jprev]; idxp[k] = jprev
    end

    # Group the columns by type; type 4 (deflated) comes last, in idxp order.
    ctot1 = 0; ctot2 = 0; ctot3 = 0
    for j in 2:n
        ct = coltyp[j]
        ct == 1 ? (ctot1 += 1) : ct == 2 ? (ctot2 += 1) : ct == 3 ? (ctot3 += 1) : nothing
    end
    p1 = 2; p2 = 2 + ctot1; p3 = p2 + ctot2; p4 = p3 + ctot3
    for j in 2:n
        ct = coltyp[idxp[j]]
        if ct == 1
            idxc[p1] = j; p1 += 1
        elseif ct == 2
            idxc[p2] = j; p2 += 1
        elseif ct == 3
            idxc[p3] = j; p3 += 1
        else
            idxc[p4] = j; p4 += 1
        end
    end
    for j in 2:n
        dsigma[j] = d[idxp[j]]
        js = idxp[idxc[j]]
        cj = col[js]; ct = coltyp[js]
        if ct == 1
            _dc_copycol!(U2, j, U, cj, 1, nl)
            _dc_copycol!(V2, j, V, cj, 1, nlp1)
        elseif ct == 2
            _dc_copycol!(U2, j, U, cj, nlp2, n)
            _dc_copycol!(V2, j, V, cj, nlp2, m)
        else
            _dc_copycol!(U2, j, U, cj, 1, n)
            _dc_copycol!(V2, j, V, cj, 1, m)
        end
    end

    dsigma[1] = zero(T)
    hlftol = tol / 2
    abs(dsigma[2]) <= hlftol && (dsigma[2] = hlftol)
    c = one(T); s = zero(T)
    if m > n
        z[1] = hypot(z1, zm)
        if z[1] <= tol
            z[1] = tol
        else
            c = z1 / z[1]; s = zm / z[1]
        end
    else
        z[1] = abs(z1) <= tol ? tol : z1
    end
    for j in 2:k
        z[j] = zw[j]
    end

    if m > n
        # Rotate the two null vectors (column nl+1 of the upper block, column m of the lower) into the
        # vector that pairs with dsigma[1] and the null vector of the merged matrix.
        for i in 1:nlp1
            t = V[i, nlp1]
            V[i, m] = -s * t
            V2[i, 1] = c * t
        end
        for i in nlp2:m
            t = V[i, m]
            V2[i, 1] = s * t
            V[i, m] = c * t
        end
    else
        _dc_copycol!(V2, 1, V, nlp1, 1, m)
    end
    for j in (k + 1):n
        d[j] = dsigma[j]
        _dc_copycol!(U, j, U2, j, 1, n)
        _dc_copycol!(V, j, V2, j, 1, m)
    end
    return k, ctot1, ctot2, ctot3
end

# Column i of Q = column i of the secular vectors X[1:k, 1:k], normalized, with its rows in grouped
# order: Q[1, i] = X[1, i]/‖x‖ and Q[j, i] = X[idxc[j], i]/‖x‖. The reciprocal of the norm is formed
# once and multiplied in (dlasd3 divides each entry); the norm is at least 1 for the left vectors,
# whose first entry is −1. The caller has checked that X and Q hold 1:k × 1:k and that
# idxc[2:k] lies in 1:k (`_lasd3_chk`); the loop runs k² times per merge without bounds checks.
@inline function _lasd3_gather!(
        Q::AbstractMatrix{T}, X::AbstractMatrix{T}, idxc::AbstractVector{Int}, k::Int, i::Int
    ) where {T <: Real}
    rinv = one(T) / _dc_nrm(view(X, 1:k, i), k)
    @inbounds Q[1, i] = X[1, i] * rinv
    @inbounds for j in 2:k
        Q[j, i] = X[idxc[j], i] * rinv
    end
    return
end
function _lasd3_chk(Q::AbstractMatrix, X::AbstractMatrix, idxc::AbstractVector{Int}, k::Int)
    checkbounds(Q, 1:k, 1:k); checkbounds(X, 1:k, 1:k); checkbounds(idxc, 1:k)
    for j in 2:k
        (1 <= idxc[j] <= k) || _throw_dc_root(idxc[j], k)
    end
    return
end

# ── dlasd3: secular roots, vectors of the secular problem, and the update of U and V ─────────────
# U[1:k, 1:k] and V[1:k, 1:k] are scratch for d_j − σ_i and d_j + σ_i until the products overwrite
# the first k columns of U and V. `Q` is k×k. The work is in two parts: `_lasd3_secular!` (roots,
# recomputed z, vectors of the secular problem) and `_lasd3_products!` (U2·Q and V2·Q).
function _lasd3!(
        nl::Int, nr::Int, sqre::Int, k::Int, d::AbstractVector{T}, Q::AbstractMatrix{T},
        dsigma::AbstractVector{T}, U::AbstractMatrix{T}, U2::AbstractMatrix{T}, V::AbstractMatrix{T},
        V2::AbstractMatrix{T}, idxc::AbstractVector{Int}, ctot1::Int, ctot2::Int, ctot3::Int,
        z::AbstractVector{T}, zw::AbstractVector{T}
    ) where {T <: Real}
    n = nl + nr + 1; m = n + sqre
    if k == 1
        d[1] = abs(z[1])
        _dc_copycol!(V, 1, V2, 1, 1, m)
        for i in 1:n
            U[i, 1] = zero(T)
        end
        U[nl + 1, 1] = z[1] > 0 ? one(T) : -one(T)
        return 0
    end
    info = _lasd3_secular!(k, d, Q, dsigma, U, V, idxc, z, zw)
    iszero(info) || return info
    _lasd3_products!(nl, nr, sqre, k, Q, U, U2, V, V2, idxc, ctot1, ctot2, ctot3)
    return 0
end

# The k roots (into d[1:k]), the recomputed z, and the unnormalized vectors of the secular problem,
# left in U[1:k, 1:k] (left) and V[1:k, 1:k] (right); Q receives the normalized left vectors with
# rows in grouped order. Needs k ≥ 2.
function _lasd3_secular!(
        k::Int, d::AbstractVector{T}, Q::AbstractMatrix{T}, dsigma::AbstractVector{T},
        U::AbstractMatrix{T}, V::AbstractMatrix{T}, idxc::AbstractVector{Int},
        z::AbstractVector{T}, zw::AbstractVector{T}
    ) where {T <: Real}
    # The secular equation wants ‖z‖ = 1; zw keeps the signs of z.
    for i in 1:k
        zw[i] = z[i]
    end
    rho = _dc_nrm(z, k)
    for i in 1:k
        z[i] /= rho
    end
    rho *= rho
    for j in 1:k
        sigma, info = _lasd4!(k, j, dsigma, z, view(U, 1:k, j), rho, view(V, 1:k, j))
        iszero(info) || return 1
        d[j] = sigma
    end

    # Recompute z from the computed roots (Gu and Eisenstat): the matrix that has exactly these roots.
    # With these z the vectors below are orthogonal to working accuracy however close the roots are.
    #   z_i² = (σ_k² − d_i²) · Π_{j<i} (σ_j² − d_i²)/(d_j² − d_i²) · Π_{j≥i, j<k} (σ_j² − d_i²)/(d_{j+1}² − d_i²)
    # taken column by column, so each factor reads one column of the scratch.
    length(dsigma) >= k || _throw_dc_len(:dsigma, k, length(dsigma))
    length(z) >= k || _throw_dc_len(:z, k, length(z))
    checkbounds(U, 1:k, 1:k); checkbounds(V, 1:k, 1:k)
    _lasd3_chk(Q, U, idxc, k)
    @inbounds @simd for i in 1:k
        z[i] = U[i, k] * V[i, k]
    end
    for j in 1:(k - 1)
        dj = dsigma[j]; dj1 = dsigma[j + 1]
        @inbounds @simd for i in 1:j
            z[i] *= U[i, j] * V[i, j] / ((dsigma[i] - dj1) * (dsigma[i] + dj1))
        end
        @inbounds @simd for i in (j + 1):k
            z[i] *= U[i, j] * V[i, j] / ((dsigma[i] - dj) * (dsigma[i] + dj))
        end
    end
    for i in 1:k
        z[i] = copysign(sqrt(abs(z[i])), zw[i])
    end

    # Column i: right vector v_j = z_j/(d_j² − σ_i²) (left in V), left vector u_1 = −1,
    # u_j = d_j·v_j (left in U). Q receives the normalized left vectors with rows in grouped order.
    for i in 1:k
        @inbounds @simd for j in 1:k
            v = z[j] / (U[j, i] * V[j, i])
            V[j, i] = v
            U[j, i] = dsigma[j] * v
        end
        U[1, i] = -one(T)
        _lasd3_gather!(Q, U, idxc, k, i)
    end
    return 0
end

# U[:, 1:k] = U2[:, 1:k]·Q for the left vectors that `_lasd3_secular!` left in Q, then the same for
# the right vectors, whose unnormalized form is in V[1:k, 1:k].
function _lasd3_products!(
        nl::Int, nr::Int, sqre::Int, k::Int, Q::AbstractMatrix{T}, U::AbstractMatrix{T},
        U2::AbstractMatrix{T}, V::AbstractMatrix{T}, V2::AbstractMatrix{T}, idxc::AbstractVector{Int},
        ctot1::Int, ctot2::Int, ctot3::Int
    ) where {T <: Real}
    n = nl + nr + 1; m = n + sqre
    nlp1 = nl + 1; nlp2 = nl + 2

    # U[:, 1:k] = U2[:, 1:k]·Q, block by block. Column 1 of U2 is the unit vector e_{nl+1}; type-1
    # columns are zero below row nl and type-2 columns above row nl+2.
    kt3 = 2 + ctot1 + ctot2                     # first type-3 column
    if ctot1 > 0
        gemm!(view(U, 1:nl, 1:k), view(U2, 1:nl, 2:(1 + ctot1)), view(Q, 2:(1 + ctot1), 1:k))
        ctot3 > 0 && gemm!(
            view(U, 1:nl, 1:k), view(U2, 1:nl, kt3:(kt3 + ctot3 - 1)), view(Q, kt3:(kt3 + ctot3 - 1), 1:k);
            beta = one(T)
        )
    elseif ctot3 > 0
        gemm!(view(U, 1:nl, 1:k), view(U2, 1:nl, kt3:(kt3 + ctot3 - 1)), view(Q, kt3:(kt3 + ctot3 - 1), 1:k))
    else
        fill!(view(U, 1:nl, 1:k), zero(T))
    end
    for i in 1:k
        U[nlp1, i] = Q[1, i]
    end
    kt = 2 + ctot1
    ct = ctot2 + ctot3
    if ct > 0
        gemm!(view(U, nlp2:n, 1:k), view(U2, nlp2:n, kt:(kt + ct - 1)), view(Q, kt:(kt + ct - 1), 1:k))
    else
        fill!(view(U, nlp2:n, 1:k), zero(T))
    end

    _lasd3_chk(Q, V, idxc, k)
    # Q now receives the normalized right vectors, rows in grouped order, and V[:, 1:k] = V2[:, 1:k]·Q.
    # Column 1 of V2 is nonzero in both blocks; the lower block takes it as column `kt`, which
    # overwrites a type-1 column that the lower block does not read.
    for i in 1:k
        _lasd3_gather!(Q, V, idxc, k, i)
    end
    gemm!(view(V, 1:nlp1, 1:k), view(V2, 1:nlp1, 1:(1 + ctot1)), view(Q, 1:(1 + ctot1), 1:k))
    ctot3 > 0 && gemm!(
        view(V, 1:nlp1, 1:k), view(V2, 1:nlp1, kt3:(kt3 + ctot3 - 1)), view(Q, kt3:(kt3 + ctot3 - 1), 1:k);
        beta = one(T)
    )
    kt = ctot1 + 1
    if kt > 1
        for i in 1:k
            Q[kt, i] = Q[1, i]
        end
        _dc_copycol!(V2, kt, V2, 1, nlp2, m)
    end
    ct = 1 + ctot2 + ctot3
    gemm!(view(V, nlp2:m, 1:k), view(V2, nlp2:m, kt:(kt + ct - 1)), view(Q, kt:(kt + ct - 1), 1:k))
    return nothing
end

# Ascending order of d[1:n] from its two sorted runs, d[1:k] ascending and d[k+1:n] descending
# (dlamrg with strides 1 and −1).
function _lasd_order!(idxq::AbstractVector{Int}, d::AbstractVector, k::Int, n::Int)
    i1 = 1; i2 = n; p = 1
    while i1 <= k && i2 > k
        if d[i1] <= d[i2]
            idxq[p] = i1; i1 += 1
        else
            idxq[p] = i2; i2 -= 1
        end
        p += 1
    end
    while i1 <= k
        idxq[p] = i1; i1 += 1; p += 1
    end
    while i2 > k
        idxq[p] = i2; i2 -= 1; p += 1
    end
    return idxq
end

# ── dlasd1: merge two solved children joined by row nl+1 = (…, alpha, beta, …) ───────────────────
# The merge scratch in `ws` is shared by every level of the tree. That is sound because `_lasd0!`
# finishes both children before it calls this, so no two merges are live at once.
function _lasd1!(
        nl::Int, nr::Int, sqre::Int, d::AbstractVector{T}, alpha::T, beta::T, U::AbstractMatrix{T},
        V::AbstractMatrix{T}, idxq::AbstractVector{Int}, ws::SVDWorkspace{T}
    ) where {T <: Real}
    n = nl + nr + 1; m = n + sqre
    z = view(ws.dc_z, 1:m); dsigma = view(ws.dc_dsig, 1:n); zw = view(ws.dc_zw, 1:n)
    idxp = view(ws.dc_idxp, 1:n); idxc = view(ws.dc_idxc, 1:n)
    coltyp = view(ws.dc_coltyp, 1:n); col = view(ws.dc_col, 1:n)
    U2 = view(ws.dc_U2, 1:n, 1:n); V2 = view(ws.dc_V2, 1:m, 1:m)

    # Scale to unit max-norm (dlascl): the deflation tolerance is relative to the largest entry.
    orgnrm = max(abs(alpha), abs(beta))
    d[nl + 1] = zero(T)
    for i in 1:n
        orgnrm = max(orgnrm, abs(d[i]))
    end
    for i in 1:n
        d[i] /= orgnrm
    end
    alpha /= orgnrm; beta /= orgnrm

    k, ctot1, ctot2, ctot3 = _lasd2!(
        nl, nr, sqre, d, z, alpha, beta, U, V, dsigma, zw, U2, V2, idxp, idxc, idxq, coltyp, col
    )
    Q = view(ws.dc_Q, 1:k, 1:k)
    info = _lasd3!(nl, nr, sqre, k, d, Q, dsigma, U, U2, V, V2, idxc, ctot1, ctot2, ctot3, z, zw)
    iszero(info) || return info
    for i in 1:n
        d[i] *= orgnrm
    end
    _lasd_order!(idxq, d, k, n)
    return 0
end

# ── dlasd0: SVD of an n×(n+sqre) upper bidiagonal block, n = length(d) ───────────────────────────
# d: diagonal, e: the n−1+sqre entries to its right. U is n×n and V is m×m, m = n+sqre; only their
# diagonal blocks are written below this level, so both must be zero outside them on entry (the
# driver zero-fills). On return B = U·[diag(d) 0]·V', d is in no particular order and idxq sorts it
# ascending. The tree splits at row nl+1, nl = n÷2: the upper child is nl×(nl+1), the lower child
# takes this node's sqre (dlasdt builds the same tree level by level).
function _lasd0!(
        sqre::Int, d::AbstractVector{T}, e::AbstractVector{T}, U::AbstractMatrix{T},
        V::AbstractMatrix{T}, idxq::AbstractVector{Int}, ws::SVDWorkspace{T}, smlsiz::Int
    ) where {T <: Real}
    n = length(d)
    n <= smlsiz && return _lasdq!(sqre, d, e, U, V, idxq)::Int
    nl = n >> 1; nr = n - nl - 1
    ic = nl + 1; m = n + sqre
    info = _lasd0!(
        1, view(d, 1:nl), view(e, 1:nl), view(U, 1:nl, 1:nl), view(V, 1:ic, 1:ic), view(idxq, 1:nl),
        ws, smlsiz
    )::Int
    iszero(info) || return info
    info = _lasd0!(
        sqre, view(d, (ic + 1):n), view(e, (ic + 1):(n - 1 + sqre)), view(U, (ic + 1):n, (ic + 1):n),
        view(V, (ic + 1):m, (ic + 1):m), view(idxq, (ic + 1):n), ws, smlsiz
    )::Int
    iszero(info) || return info
    return _lasd1!(nl, nr, sqre, d, d[ic], e[ic], U, V, idxq, ws)::Int
end

"""
    bdsdc!(d, e, Lvec, Rvec) -> d

Singular value decomposition of the real upper bidiagonal matrix `B` with diagonal `d` and
superdiagonal `e`, by the divide-and-conquer method of LAPACK's `dbdsdc`. `d` is overwritten with the
singular values in descending order, and the `n×n` matrices `Lvec` and `Rvec` with the left and right
singular vectors as columns, so that `B = Lvec * Diagonal(d) * Rvec'`. `e` is not modified.

The method with a workspace argument, `bdsdc!(d, e, Lvec, Rvec, ws)`, uses the scratch in `ws`, which
`_svd_grow_dc!(ws, n)` must have sized.

Throws `LAPACKException(info)` if a singular value does not converge, or if `d` or `e` holds a `NaN`
or an infinity. Throws `DimensionMismatch` for arguments of the wrong size.
"""
function bdsdc!(
        d::AbstractVector{Float64}, e::AbstractVector{Float64},
        Lvec::AbstractMatrix{Float64}, Rvec::AbstractMatrix{Float64}
    )
    Base.require_one_based_indexing(d, e, Lvec, Rvec)
    ws = _svdws()
    _svd_grow_dc!(ws, length(d))
    bdsdc!(d, e, Lvec, Rvec, ws)
    return d
end

function bdsdc!(
        d::AbstractVector{Float64}, e::AbstractVector{Float64},
        Lvec::AbstractMatrix{Float64}, Rvec::AbstractMatrix{Float64}, ws::SVDWorkspace{Float64}
    )
    Base.require_one_based_indexing(d, e, Lvec, Rvec)
    info = _bdsdc_info!(d, e, Lvec, Rvec, ws)
    iszero(info) || throw(LAPACKException(info))
    return
end

@noinline _throw_bdsdc_dim(name::Symbol, n::Int, r::Int, c::Int) =
    throw(DimensionMismatch(lazy"bdsdc!: $name must be $n×$n, got $r×$c"))
@noinline _throw_bdsdc_len(n::Int, got::Int) =
    throw(DimensionMismatch(lazy"bdsdc!: e must have length at least $(n - 1), got $got"))
@noinline _throw_bdsdc_ws(n::Int) =
    throw(ArgumentError(lazy"bdsdc!: the workspace does not hold n = $n; grow it with _svd_grow_dc!"))

@inline _bdsdc_ws_ok(ws::SVDWorkspace, n::Int) =
    length(ws.dc_diag) >= n && length(ws.dc_subdiag) >= n && length(ws.dc_z) >= n + 1 &&
    length(ws.dc_dsig) >= n && length(ws.dc_zw) >= n && length(ws.dc_idxq) >= n &&
    length(ws.dc_idxp) >= n && length(ws.dc_idxc) >= n && length(ws.dc_coltyp) >= n &&
    length(ws.dc_col) >= n && size(ws.dc_U2, 1) >= n && size(ws.dc_U2, 2) >= n &&
    size(ws.dc_V2, 1) >= n && size(ws.dc_V2, 2) >= n && size(ws.dc_Q, 1) >= n && size(ws.dc_Q, 2) >= n

# The same as `bdsdc!`, returning LAPACK's `info` instead of throwing it: 0 on success, 1 when a
# base-case QR iteration or a secular root did not converge, or when d or e is not finite (dbdsdc
# reports that as an illegal argument; here it is a positive info, so that the drivers treat it like
# any other failure). On a nonzero return d, Lvec and Rvec hold no result. Size errors throw.
function _bdsdc_info!(
        d::AbstractVector{Float64}, e::AbstractVector{Float64},
        Lvec::AbstractMatrix{Float64}, Rvec::AbstractMatrix{Float64}, ws::SVDWorkspace{Float64}
    )
    Base.require_one_based_indexing(d, e, Lvec, Rvec)
    n = length(d)
    length(e) >= n - 1 || _throw_bdsdc_len(n, length(e))
    size(Lvec) == (n, n) || _throw_bdsdc_dim(:Lvec, n, size(Lvec, 1), size(Lvec, 2))
    size(Rvec) == (n, n) || _throw_bdsdc_dim(:Rvec, n, size(Rvec, 1), size(Rvec, 2))
    _bdsdc_ws_ok(ws, n) || _throw_bdsdc_ws(n)
    iszero(n) && return 0
    return _bdsdc_core!(d, e, Lvec, Rvec, ws, _BDSDC_SMLSIZ)
end

# dbdsdc, UPLO = 'U', COMPQ = 'I', on working copies of d and e. `smlsiz ≥ 3` is the base-case size.
function _bdsdc_core!(
        d::AbstractVector{T}, e::AbstractVector{T}, Lvec::AbstractMatrix{T}, Rvec::AbstractMatrix{T},
        ws::SVDWorkspace{T}, smlsiz::Int
    ) where {T <: Real}
    n = length(d)
    smlsiz >= 3 || _throw_bdsdc_smlsiz(smlsiz)
    orgnrm = zero(T)
    finite = true
    for i in 1:n
        finite &= isfinite(d[i])
        orgnrm = max(orgnrm, abs(d[i]))
    end
    for i in 1:(n - 1)
        finite &= isfinite(e[i])
        orgnrm = max(orgnrm, abs(e[i]))
    end
    finite || return 1
    fill!(Lvec, zero(T)); fill!(Rvec, zero(T))
    if n == 1
        Lvec[1, 1] = copysign(one(T), d[1]); Rvec[1, 1] = one(T)
        d[1] = abs(d[1])
        return 0
    end
    dw = view(ws.dc_diag, 1:n); ew = view(ws.dc_subdiag, 1:(n - 1))
    for i in 1:n
        dw[i] = d[i]
    end
    for i in 1:(n - 1)
        ew[i] = e[i]
    end
    if n <= smlsiz
        # `_bdsqr_info!` scales an out-of-range matrix itself and returns d descending.
        for i in 1:n
            Lvec[i, i] = one(T); Rvec[i, i] = one(T)
        end
        info = _bdsqr_info!(dw, ew, Lvec, Rvec)
        iszero(info) || return 1
        for i in 1:n
            d[i] = dw[i]
        end
        return 0
    end
    if _valzero(orgnrm)
        for i in 1:n
            Lvec[i, i] = one(T); Rvec[i, i] = one(T)
            d[i] = zero(T)
        end
        return 0
    end

    # dlascl to unit max-norm. One division per entry is exact enough at any scale, subnormal or near
    # overflow, because every quotient has magnitude at most 1.
    for i in 1:n
        dw[i] /= orgnrm
    end
    for i in 1:(n - 1)
        ew[i] /= orgnrm
    end
    epsv = T(0.9) * (eps(T) / 2)
    for i in 1:n
        abs(dw[i]) < epsv && (dw[i] = copysign(epsv, dw[i]))
    end

    # Split at each negligible e and solve the blocks independently.
    idxq = view(ws.dc_idxq, 1:n)
    start = 1
    for i in 1:(n - 1)
        if abs(ew[i]) < epsv || i == n - 1
            if i < n - 1
                stop = i
            elseif abs(ew[i]) >= epsv
                stop = n
            else
                # the last row is a 1×1 block of its own
                stop = i
                Lvec[n, n] = copysign(one(T), dw[n]); Rvec[n, n] = one(T)
                dw[n] = abs(dw[n])
            end
            r = start:stop
            info = _lasd0!(
                0, view(dw, r), view(ew, start:(stop - 1)), view(Lvec, r, r), view(Rvec, r, r),
                view(idxq, r), ws, smlsiz
            )::Int
            iszero(info) || return 1
            start = i + 1
        end
    end

    # Unscale, and put the values in descending order: an index vector is sorted, and then every
    # vector column moves once, cycle by cycle.
    for i in 1:n
        d[i] = dw[i] * orgnrm
        idxq[i] = i
    end
    sort!(idxq, QuickSort, Base.Order.Perm(Base.Order.Reverse, d))
    _dc_permute!(d, Lvec, Rvec, idxq, view(ws.dc_z, 1:n), view(ws.dc_zw, 1:n))
    return 0
end

# In place: new d[i] = old d[p[i]], and the same for the columns of L and R. `p` must be a
# permutation of 1:n and is left as the identity; `tl` and `tr` hold one column each.
function _dc_permute!(
        d::AbstractVector, L::AbstractMatrix, R::AbstractMatrix, p::AbstractVector{Int},
        tl::AbstractVector, tr::AbstractVector
    )
    n = length(d)
    for s in 1:n
        p[s] == s && continue
        ds = d[s]
        for r in 1:n
            tl[r] = L[r, s]; tr[r] = R[r, s]
        end
        i = s
        while true
            j = p[i]; p[i] = i
            j == s && break
            d[i] = d[j]
            _dc_copycol!(L, i, L, j, 1, n)
            _dc_copycol!(R, i, R, j, 1, n)
            i = j
        end
        d[i] = ds
        for r in 1:n
            L[r, i] = tl[r]; R[r, i] = tr[r]
        end
    end
    return
end
