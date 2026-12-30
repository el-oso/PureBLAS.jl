# Symmetric TRIDIAGONAL eigensolver via Cuppen divide-and-conquer (LAPACK dstedc/dlaed0-4), generic
# over T<:Real, with a plain dlaed1-style rank-1 tear (ONE Q).
# The n≤_STEDC_NB base case
# recurses to the module's own T-generic _steqr! (src/eigen.jl). Powers M-E2/M-E3 eigenvector paths
# (_syev!/_heev! jobz='V'); the crossover is algorithm-intrinsic (LAPACK SMLSIZ), not a perf tuning knob.
#
# The zhat Löwner product and the merge z/rho setup follow Reference-LAPACK dlaed1.f/dlaed2.f/dlaed3.f/
# dlaed4.f. The deflation tolerance is 8× dlaed2's (see the merge).

# --- generic column rotation (BLAS DROT convention: x←c·x+s·y, y←−s·x+c·y). Kept LOCAL to
# this D&C (deflation rotations), distinct from svd.jl's _rot_cols! (different sign convention).
@inline function _drot_cols!(M::AbstractMatrix{T}, j1::Int, j2::Int, c::T, s::T) where {T <: Real}
    @inbounds @simd for i in 1:size(M, 1)
        a = M[i, j1]; b = M[i, j2]
        M[i, j1] = c * a + s * b
        M[i, j2] = -s * a + c * b
    end
    return M
end

# ── Secular equation of the symmetric rank-one update (LAPACK dlaed4, dlaed5; dlaed6 is `_laed6` in
# svd_dc.jl): the roots λ of 1 + rho·Σ z_j²/(d_j − λ) = 0 for d[1] < … < d[n] and rho > 0.

# dlaed4 kernels. With t_j = z_j²/delta_j:
#   _laed4_sum  Σ t_j over lo:hi
#   _laed4_lo   over 1:hi: (Σ t_j, Σ (z_j/delta_j)², Σ of the partial sums of t taken upward)
#   _laed4_hi   over lo:n: the same with the partial sums taken downward from n
# The sums of partial sums are dlaed4's rounding-error bound ERRETM, formed as weighted sums so that
# the loops vectorize.
@inline function _laed4_sum(z, delta, lo::Int, hi::Int)
    s = zero(eltype(z))
    @inbounds @simd for j in lo:hi
        s += z[j] * z[j] / delta[j]
    end
    return s
end
@inline function _laed4_lo(z, delta, hi::Int)
    T = eltype(z)
    psi = zero(T); dpsi = zero(T); err = zero(T)
    @inbounds @simd for j in 1:hi
        t = z[j] / delta[j]
        zt = z[j] * t
        psi += zt; dpsi += t * t; err += zt * (hi - j + 1)
    end
    return psi, dpsi, err
end
@inline function _laed4_hi(z, delta, lo::Int, n::Int)
    T = eltype(z)
    phi = zero(T); dphi = zero(T); err = zero(T)
    @inbounds @simd for j in lo:n
        t = z[j] / delta[j]
        zt = z[j] * t
        phi += zt; dphi += t * t; err += zt * (j - lo + 1)
    end
    return phi, dphi, err
end

# The secular function at d[n] + tau for the last root.
@inline function _laed4_eval_last(z, delta, n::Int, rhoinv, tau)
    psi, dpsi, erretm = _laed4_lo(z, delta, n - 1)
    erretm = abs(erretm)
    @inbounds temp = z[n] / delta[n]
    @inbounds phi = z[n] * temp
    dphi = temp * temp
    erretm = 8 * (-phi - psi) + erretm - phi + rhoinv + abs(tau) * (dpsi + dphi)
    w = rhoinv + phi + psi
    return w, dpsi, dphi, erretm
end

# The secular function at d[ii] + tau for an interior root. `w0` leaves the term of pole ii out.
@inline function _laed4_eval(z, delta, ii::Int, n::Int, rhoinv, tau)
    psi, dpsi, erretm = _laed4_lo(z, delta, ii - 1)
    erretm = abs(erretm)
    phi, dphi, e2 = _laed4_hi(z, delta, ii + 1, n)
    erretm += e2
    w0 = rhoinv + phi + psi
    @inbounds temp = z[ii] / delta[ii]
    dw = dpsi + dphi + temp * temp
    @inbounds temp = z[ii] * temp
    w = w0 + temp
    erretm = 8 * (phi - psi) + erretm + 2 * rhoinv + 3 * abs(temp) + abs(tau) * dw
    return w, w0, dw, psi, dpsi, phi, dphi, erretm
end

# dlaed5: the 2×2 problem. Returns the i-th root; `delta` receives the normalized EIGENVECTOR (not the
# differences d[j] − λ), as dlaed5 does.
function _laed5!(
        i::Int, d::AbstractVector{T}, z::AbstractVector{T}, delta::AbstractVector{T}, rho::T
    ) where {T <: Real}
    del = d[2] - d[1]
    zz = z[1] * z[1] + z[2] * z[2]
    if i == 1 && 1 + 2 * rho * (z[2] * z[2] - z[1] * z[1]) / del > 0
        b = del + rho * zz
        c = rho * z[1] * z[1] * del
        tau = 2 * c / (b + sqrt(abs(b * b - 4 * c)))
        dlam = d[1] + tau
        delta[1] = -z[1] / tau
        delta[2] = z[2] / (del - tau)
    else
        b = -del + rho * zz
        c = rho * z[2] * z[2] * del
        if i == 1
            tau = b > 0 ? -2 * c / (b + sqrt(b * b + 4 * c)) : (b - sqrt(b * b + 4 * c)) / 2
        else
            tau = b > 0 ? (b + sqrt(b * b + 4 * c)) / 2 : 2 * c / (-b + sqrt(b * b + 4 * c))
        end
        dlam = d[2] + tau
        delta[1] = -z[1] / (del + tau)
        delta[2] = -z[2] / tau
    end
    temp = sqrt(delta[1] * delta[1] + delta[2] * delta[2])
    delta[1] /= temp
    delta[2] /= temp
    return dlam
end

# dlaed4: the i-th root, d[i] < λ < d[i+1] (λ > d[n] for i = n), by rational interpolation of the
# secular function. Returns (λ, info). For n ≥ 3, delta[j] = d[j] − λ, formed from the distance to the
# nearer pole so that the small differences are accurate; for n = 2 `delta` is the eigenvector and
# for n = 1 it is 1 (dlaed4's contract). info = 1 when 400 iterations did not converge; every loop is
# bounded, so a NaN ends there too.
function _laed4!(
        n::Int, i::Int, d::AbstractVector{T}, z::AbstractVector{T}, delta::AbstractVector{T}, rho::T
    ) where {T <: Real}
    Base.require_one_based_indexing(d, z, delta)
    length(d) >= n || _throw_dc_len(:d, n, length(d))
    length(z) >= n || _throw_dc_len(:z, n, length(z))
    length(delta) >= n || _throw_dc_len(:delta, n, length(delta))
    (1 <= i <= n) || _throw_dc_root(i, n)
    if n == 1
        delta[1] = one(T)
        return (d[1] + rho * z[1] * z[1], 0)
    end
    n == 2 && return (_laed5!(i, d, z, delta, rho), 0)
    maxit = 400
    epsv = eps(T) / 2
    rhoinv = one(T) / rho
    if i == n
        dn = d[n]; zn = z[n]; zn1 = z[n - 1]
        midpt = rho / 2
        @inbounds @simd for j in 1:n
            delta[j] = (d[j] - dn) - midpt
        end
        psi = _laed4_sum(z, delta, 1, n - 2)
        c = rhoinv + psi
        w = c + zn1 * zn1 / delta[n - 1] + zn * zn / delta[n]
        del = dn - d[n - 1]
        tau = rho
        quad = true
        if w <= 0
            temp = zn1 * zn1 / (del + rho) + zn * zn / rho
            quad = !(c <= temp)
            dltlb = midpt; dltub = rho
        else
            dltlb = zero(T); dltub = midpt
        end
        if quad
            a = -c * del + zn1 * zn1 + zn * zn
            b = zn * zn * del
            tau = a < 0 ? 2 * b / (sqrt(a * a + 4 * b * c) - a) : (a + sqrt(a * a + 4 * b * c)) / (2 * c)
        end
        @inbounds @simd for j in 1:n
            delta[j] = (d[j] - dn) - tau
        end
        w, dpsi, dphi, erretm = _laed4_eval_last(z, delta, n, rhoinv, tau)
        for niter in 2:maxit
            abs(w) <= epsv * erretm && return (dn + tau, 0)
            if w <= 0
                dltlb = max(dltlb, tau)
            else
                dltub = min(dltub, tau)
            end
            dn1 = delta[n - 1]; dnn = delta[n]
            c = w - dn1 * dpsi - dnn * dphi
            a = (dn1 + dnn) * w - dn1 * dnn * (dpsi + dphi)
            b = dn1 * dnn * w
            niter == 2 && c < 0 && (c = abs(c))
            if niter == 2 && _valzero(c)
                eta = -w / (dpsi + dphi)
            elseif a >= 0
                eta = (a + sqrt(abs(a * a - 4 * b * c))) / (2 * c)
            else
                eta = 2 * b / (a - sqrt(abs(a * a - 4 * b * c)))
            end
            # eta must be negative when w > 0 and positive when w < 0; otherwise take a Newton step.
            w * eta > 0 && (eta = -w / (dpsi + dphi))
            temp = tau + eta
            if temp > dltub || temp < dltlb
                eta2 = w < 0 ? (dltub - tau) / 2 : (dltlb - tau) / 2
                eta = eta2
                if niter == 2
                    eta1 = -w / (dpsi + dphi)
                    temp = tau + eta1
                    if dltlb <= temp <= dltub
                        eta = copysign(one(T), eta1) * sqrt(abs(eta1)) * sqrt(abs(eta2))
                    end
                end
            end
            tau += eta
            @inbounds @simd for j in 1:n
                delta[j] = (d[j] - dn) - tau
            end
            w, dpsi, dphi, erretm = _laed4_eval_last(z, delta, n, rhoinv, tau)
        end
        return (dn + tau, 1)
    end

    ip1 = i + 1
    di = d[i]; zi = z[i]; zip1 = z[ip1]
    del = d[ip1] - di
    midpt = del / 2
    @inbounds @simd for j in 1:n
        delta[j] = (d[j] - di) - midpt
    end
    psi = _laed4_sum(z, delta, 1, i - 1)
    phi = _laed4_sum(z, delta, i + 2, n)
    c = rhoinv + psi + phi
    w = c + zi * zi / delta[i] + zip1 * zip1 / delta[ip1]
    if w > 0
        # the root is closer to d[i]: origin at i
        orgati = true
        ii = i
        a = c * del + zi * zi + zip1 * zip1
        b = zi * zi * del
        tau = a > 0 ? 2 * b / (a + sqrt(abs(a * a - 4 * b * c))) : (a - sqrt(abs(a * a - 4 * b * c))) / (2 * c)
        dltlb = zero(T); dltub = midpt
    else
        orgati = false
        ii = ip1
        a = c * del - zi * zi - zip1 * zip1
        b = zip1 * zip1 * del
        tau = a < 0 ? 2 * b / (a - sqrt(abs(a * a + 4 * b * c))) : -(a + sqrt(abs(a * a + 4 * b * c))) / (2 * c)
        dltlb = -midpt; dltub = zero(T)
    end
    dii = d[ii]
    @inbounds @simd for j in 1:n
        delta[j] = (d[j] - dii) - tau
    end
    iim1 = ii - 1; iip1 = ii + 1
    w, w0, dw, psi, dpsi, phi, dphi, erretm = _laed4_eval(z, delta, ii, n, rhoinv, tau)
    # Three poles (ii−1, ii, ii+1) when the two outer sums do not bracket the root on their own.
    swtch3 = (orgati ? w0 < 0 : w0 > 0) && ii != 1 && ii != n
    swtch = false
    for niter in 2:maxit
        abs(w) <= epsv * erretm && return (dii + tau, 0)
        if w <= 0
            dltlb = max(dltlb, tau)
        else
            dltub = min(dltub, tau)
        end
        if !swtch3
            eta = _lasd4_eta2(
                swtch, orgati, w, dw, dpsi, dphi, delta[i], delta[ip1], del, zi, zip1, z[ii] / delta[ii]
            )
        else
            dm = delta[iim1]; dp = delta[iip1]
            temp = rhoinv + psi + phi
            if swtch
                c = temp - dm * dpsi - dp * dphi
                zz1 = dm * dm * dpsi
                zz3 = dp * dp * dphi
            elseif orgati
                temp1 = z[iim1] / dm
                temp1 *= temp1
                c = temp - dp * (dpsi + dphi) - (d[iim1] - d[iip1]) * temp1
                zz1 = z[iim1] * z[iim1]
                zz3 = dp * dp * ((dpsi - temp1) + dphi)
            else
                temp1 = z[iip1] / dp
                temp1 *= temp1
                c = temp - dm * (dpsi + dphi) - (d[iip1] - d[iim1]) * temp1
                zz1 = dm * dm * (dpsi + (dphi - temp1))
                zz3 = z[iip1] * z[iip1]
            end
            eta, info6 = _laed6(niter, orgati, c, dm, delta[ii], dp, zz1, z[ii] * z[ii], zz3, w)
            iszero(info6) || return (dii + tau, 1)
        end
        # eta must have the sign opposite to w; otherwise take a Newton step.
        w * eta >= 0 && (eta = -w / dw)
        temp = tau + eta
        if temp > dltub || temp < dltlb
            eta2 = w < 0 ? (dltub - tau) / 2 : (dltlb - tau) / 2
            eta = eta2
            if niter > 2
                eta1 = -w / dw
                temp = tau + eta1
                if dltlb <= temp <= dltub
                    eta = copysign(one(T), eta1) * sqrt(abs(eta1)) * sqrt(abs(eta2))
                end
            end
        end
        prew = w
        tau += eta
        @inbounds @simd for j in 1:n
            delta[j] = (d[j] - dii) - tau
        end
        w, w0, dw, psi, dpsi, phi, dphi, erretm = _laed4_eval(z, delta, ii, n, rhoinv, tau)
        if niter == 2
            swtch = orgati ? -w > abs(prew) / 10 : w > abs(prew) / 10
        elseif w * prew > 0 && abs(w) > abs(prew) / 10
            swtch = !swtch
        end
    end
    return (dii + tau, 1)
end

# PDM: Literal — LAPACK's SMLSIZ: algorithm-intrinsic, machine-independent. tuning.md §4.
const _STEDC_NB = 25   # req8-ok: LAPACK dstedc SMLSIZ — algorithm-intrinsic base-case crossover (NOT a
# hardware tuning knob; machine-independent). steqr↔D&C switch.

# --- owned scratch for the D&C recursion -----------------------------------------------------------
# Every buffer below was a per-call `Vector`/`Matrix` inside `_dc_eigen!`/`_stedc!`; together they were
# MEASURED at 231 416 B/call at n=64 (75% of `_syev!`'s 308 024 B), which is what kept sygvd!/hegvd! out
# of the strict contract.
#
# ONE workspace serves every recursion level, exactly as the merge scratch of `_lasd1!` (svd_dc.jl) does for the SVD
# D&C, and for the same structural reason: `_dc_eigen!` recurses on the two halves FIRST and only then
# touches the merge scratch, so a parent's merge cannot be live while a child runs. The base-case `ec`
# sits below any recursion. Buffers are therefore sized for the ROOT n and sub-viewed per level. If that
# recurse-then-merge order is ever broken, this aliases — the same failure class as the `trsm_tmp` and
# `rpack` self-alias bugs, so keep merge scratch strictly after the recursive calls.
#
# GKH ownership: const owner per element type, resolved at compile time (never a runtime registry). Only
# real T ever reaches here — `_heev!` runs the REAL `_stedc!` on its tridiagonal.
mutable struct _EDCWork{T}
    n::Int
    ec::Vector{T}; z::Vector{T}; dsort::Vector{T}; zsort::Vector{T}
    dlambda::Vector{T}; w::Vector{T}; lam::Vector{T}
    zhat::Vector{T}; dtmp::Vector{T}; dout::Vector{T}
    ord::Vector{Int}; coltyp::Vector{Int}; srcmap::Vector{Int}
    gperm::Vector{Int}; ord2::Vector{Int}; surv::Vector{Int}
    defl::Vector{Bool}
    Zsort::Matrix{T}; R::Matrix{T}; V::Matrix{T}; B::Matrix{T}; Vg::Matrix{T}; Ztmp::Matrix{T}
end

_EDCWork{T}() where {T} = _EDCWork{T}(
    0,
    T[], T[], T[], T[], T[], T[], T[], T[], T[], T[],
    Int[], Int[], Int[], Int[], Int[], Int[],
    Bool[],
    Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0),
    Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0), Matrix{T}(undef, 0, 0),
)

# Grow to fit a root problem of size n. Pure scratch — every slot is written before it is read on each
# level, so growth just reallocates when too small and preserves nothing.
@noinline function _edc_grow!(ws::_EDCWork{T}, n::Int) where {T}
    ws.n >= n && return ws
    m = max(n, 1)
    fv() = Vector{T}(undef, m); iv() = Vector{Int}(undef, m)
    ws.ec = fv(); ws.z = fv(); ws.dsort = fv(); ws.zsort = fv()
    ws.dlambda = fv(); ws.w = fv(); ws.lam = fv()
    ws.zhat = fv(); ws.dtmp = fv(); ws.dout = fv()
    ws.ord = iv(); ws.coltyp = iv(); ws.srcmap = iv()
    ws.gperm = iv(); ws.ord2 = iv(); ws.surv = iv()
    ws.defl = Vector{Bool}(undef, m)
    ws.Zsort = Matrix{T}(undef, m, m); ws.R = Matrix{T}(undef, m, m)
    ws.V = Matrix{T}(undef, m, m); ws.B = Matrix{T}(undef, m, m)
    ws.Vg = Matrix{T}(undef, m, m); ws.Ztmp = Matrix{T}(undef, m, m)
    ws.n = m
    return ws
end

# One workspace per thread (written during the call) — see `_l3ws`.
const _EDCWS_F64 = Base.OncePerTask{_EDCWork{Float64}}(_EDCWork{Float64})
const _EDCWS_F32 = Base.OncePerTask{_EDCWork{Float32}}(_EDCWork{Float32})
const _EDCWS_OTHER = Base.OncePerTask{IdDict{DataType, Any}}(IdDict{DataType, Any})
@inline _edcws(::Type{Float64}) = _opt(_EDCWS_F64)
@inline _edcws(::Type{Float32}) = _opt(_EDCWS_F32)
_edcws(::Type{T}) where {T} = get!(() -> _EDCWork{T}(), _EDCWS_OTHER(), T)::_EDCWork{T}

# --- recursive D&C driver (dlaed0 recursion + dlaed1 merge + dlaed2 deflation + dlaed3 secular solve)
# d (diag) → eigenvalues ascending; e (subdiag, length n-1) destroyed; Z (n×n) → eigenvectors (Z=I on
# entry not required — the base case / n==1 seed Z themselves; parent slots are zeroed before recursing).
# Indices where `deflated` is false, without `findall(!, deflated)`.
#
# `findall` with a PREDICATE goes down a generic path that reaches Base's eagerly-interpolated error
# string, so `juliac --trim=safe` rejects it (req#4) — the same Base-owned `_str_sizehint(::Any)` /
# `print(::IOBuffer, ::Any)` pair that non-scalar `getindex`, `falses`, and typed matrix literals
# reach. (Bare `findall(v::Vector{Bool})` is fine; it is the f-predicate form that is rejected.)
# Two passes so the result is exactly sized, matching what `findall` returned.
# Writes into a caller-owned buffer and returns the exactly-sized VIEW (was an allocating `Vector{Int}`).
function _dc_survivors!(out::AbstractVector{Int}, deflated::AbstractVector{Bool})
    n = length(deflated)
    c = 0
    @inbounds for i in 1:n
        if !deflated[i]
            c += 1
            out[c] = i
        end
    end
    return view(out, 1:c)
end

function _dc_eigen!(
        d::AbstractVector{T}, e::AbstractVector{T}, Z::AbstractMatrix{T},
        nb::Int, ws::_EDCWork{T}
    ) where {T <: Real}
    n = length(d)
    iszero(n) && return 0
    if n == 1
        Z[1, 1] = one(T)
        return 0
    end
    if n <= nb
        # in-house T-generic steqr base (compz='I' fills Z=I then accumulates eigenvectors; d ← ascending
        # eigenvalues in place). e is copied to scratch since _steqr! destroys its subdiagonal.
        fill!(view(Z, 1:n, 1:n), zero(T))
        @inbounds for i in 1:n
            Z[i, i] = one(T)
        end
        ec = view(ws.ec, 1:max(n - 1, 1))       # owned: base case sits below any recursion
        @inbounds for i in 1:(n - 1)
            ec[i] = e[i]
        end
        return _steqr!('I', view(d, 1:n), view(ec, 1:max(n - 1, 0)), view(Z, 1:n, 1:n))
    end

    k = n ÷ 2
    d1 = view(d, 1:k); e1 = view(e, 1:(k - 1))
    d2 = view(d, (k + 1):n); e2 = view(e, (k + 1):(n - 1))
    Z1 = view(Z, 1:k, 1:k); Z2 = view(Z, (k + 1):n, (k + 1):n)
    fill!(Z, zero(T))

    # --- dlaed1 tear: T = blkdiag(T1',T2') + rho·v·vᵀ, v = e_k ± e_{k+1}; boundary diagonal entries
    # of the two subproblems get rho subtracted BEFORE recursing.
    rho_raw = e[k]
    absr = abs(rho_raw)
    d[k] -= absr
    d[k + 1] -= absr
    info = _dc_eigen!(d1, e1, Z1, nb, ws)
    info += _dc_eigen!(d2, e2, Z2, nb, ws)
    info > 0 && return info                     # a base case did not converge: nothing valid to merge
    n2 = n - k
    # EVERYTHING below is merge scratch, and is only reached once BOTH children have returned — that is
    # what makes one shared workspace safe across recursion levels. Do not hoist any of it above.

    # z = [last row of Q1 ; first row of Q2], sign-flip 2nd half if rho_raw<0, unit-normalize
    # (raw norm is exactly √2 — two unit rows of orthogonal matrices); rho := 2·|rho_raw|.
    z = view(ws.z, 1:n)
    @inbounds for j in 1:k
        z[j] = Z1[k, j]
    end
    @inbounds for j in 1:n2
        z[k + j] = Z2[1, j]
    end
    if rho_raw < 0
        @inbounds for j in (k + 1):n
            z[j] = -z[j]
        end
    end
    invs2 = one(T) / sqrt(T(2))
    @inbounds for j in 1:n
        z[j] *= invs2
    end
    rho = T(2) * absr

    # --- dlaed2: physically sort (d,z,Q-columns) into global ascending d order.
    # Owned identity + `QuickSort` under `Perm`, NOT `sortperm`/`sortperm!` — see the measured note in
    # stebz.jl:173: Base's adaptive default allocates a scratch buffer, and `sortperm!`'s
    # `axes(ix) != axes(A)` guard interpolates an `Any` that `juliac --trim=safe` rejects. `Perm` breaks
    # ties by index, so the permutation is identical to the default's.
    ord = view(ws.ord, 1:n)
    @inbounds for t in 1:n
        ord[t] = t
    end
    sort!(ord, QuickSort, Base.Order.Perm(Base.Order.Forward, d))
    # Gathered elementwise, NOT with `d[ord]` / `Z[:, ord]`. A non-scalar `getindex` routes through
    # Base's `_unsafe_getindex` → `throw_checksize_error` (multidimensional.jl), whose message is
    # eagerly interpolated, so `print_to_string` — and with it `_str_sizehint(::Any)` /
    # `print(::IOBuffer, ::Any)` — becomes reachable and `juliac --trim=safe` rejects the call tree
    # (req#4). The string is Base's, not ours; the fancy index is what reaches it. Same class as the
    # `typed_hvcat` matrix literals in trsyl.jl. Linear-range `v[1:k]` and `view(...)` are fine.
    dsort = view(ws.dsort, 1:n); zsort = view(ws.zsort, 1:n); Zsort = view(ws.Zsort, 1:n, 1:n)
    @inbounds for j in 1:n
        oj = ord[j]
        dsort[j] = d[oj]; zsort[j] = z[oj]
        for r in 1:n
            Zsort[r, j] = Z[r, oj]
        end
    end
    # dlaed2 COLTYP: sorted column i originates from Q1 (rows 1:k → type 1) or Q2 (rows k+1:n → type 3);
    # a cross-block Givens (rule b) turns the survivor DENSE (type 2). Drives the dlaed3 two-gemm split.
    coltyp = view(ws.coltyp, 1:n)
    @inbounds for i in 1:n
        coltyp[i] = ord[i] <= k ? 1 : 3
    end

    # Deflation tolerance 32·eps·max = 64·DLAMCH('E')·max, with DLAMCH('E') = eps(T)/2. That is dlasd2's
    # constant; dlaed2's is 8·DLAMCH('E')·max, so this merge deflates 8× more readily than dlaed2.
    dmax = maximum(abs, dsort); zmax = maximum(abs, zsort)
    tol = T(32) * eps(T) * max(dmax, zmax)

    deflated = view(ws.defl, 1:n)   # owned; explicitly zeroed (was `fill(false, n)` — falses() is
    fill!(deflated, false)          # --trim=safe rejected, and the buffer is reused across levels)
    @inbounds for i in 1:n
        if rho * abs(zsort[i]) <= tol
            deflated[i] = true    # rule (a): negligible z ⇒ already an exact eigenpair (e_i, dsort[i])
        end
    end
    survivors = _dc_survivors!(ws.surv, deflated)
    if length(survivors) >= 2
        pj = survivors[1]
        @inbounds for idx in 2:length(survivors)
            nj = survivors[idx]
            s = zsort[pj]; c = zsort[nj]
            tau = hypot(c, s)
            if tau == 0
                pj = nj; continue
            end
            cc = c / tau; ss = -s / tau
            tdiff = dsort[nj] - dsort[pj]
            if abs(tdiff * cc * ss) <= tol
                # rule (b): near-equal poles ⇒ Givens-zero pj's z, chain nj forward carrying τ
                zsort[nj] = tau; zsort[pj] = zero(T)
                _drot_cols!(Zsort, pj, nj, cc, ss)
                if coltyp[pj] != coltyp[nj]
                    coltyp[nj] = 2       # cross-block mix ⇒ survivor nj now dense (dlaed2 type 2)
                end
                newpj = dsort[pj] * cc * cc + dsort[nj] * ss * ss
                newnj = dsort[pj] * ss * ss + dsort[nj] * cc * cc
                dsort[pj] = newpj; dsort[nj] = newnj
                deflated[pj] = true
                pj = nj
            else
                pj = nj
            end
        end
    end
    # Safe to reuse `ws.surv`: `survivors` above is fully consumed by the Givens loop before this point.
    survivor_idx = _dc_survivors!(ws.surv, deflated)
    K = length(survivor_idx)

    # Eigenvalues in sorted-column order: deflated slots keep dsort; survivor slots overwritten by the
    # secular roots below. `srcmap[i]` routes sorted-column i to its final eigenvector source in the
    # single assembly pass at the end: j>0 ⇒ R[:,j] (secular combine), 0 ⇒ Zsort[:,i] (deflated column).
    # This replaces the old `Qout = copy(Zsort)` + per-survivor scatter + `Qout[:,ord2]` resort — THREE
    # O(n²) Q-copies/allocs per merge — with ONE write pass into Z (LAPACK dlaed2/dlaed3 assemble-once).
    Dout = view(ws.dout, 1:n)
    for i in 1:n        # elementwise: `copyto!(view, view)` carries an alias-check `copy` path
        Dout[i] = dsort[i]
    end
    srcmap = view(ws.srcmap, 1:n); fill!(srcmap, 0)
    R = view(ws.R, 1:n, 1:max(K, 0))       # survivor eigenvectors B·V (0 cols if none)

    if K > 0
        dlambda = view(ws.dlambda, 1:K); w = view(ws.w, 1:K)
        @inbounds for i in 1:K
            si = survivor_idx[i]
            dlambda[i] = dsort[si]; w[i] = zsort[si]
        end
        # dlaed3: the roots, with column j of V receiving dlambda[i] − λⱼ from the root finder.
        lam = view(ws.lam, 1:K)
        V = view(ws.V, 1:K, 1:K)
        for j in 1:K
            lamj, info4 = _laed4!(K, j, dlambda, w, view(V, 1:K, j), rho)
            iszero(info4) || return 1
            lam[j] = lamj
        end
        # For K ≤ 2 the root finder has already left the eigenvectors in V (1, or dlaed5's 2-vector).
        if K > 2
            # ẑ from the computed roots (Gu and Eisenstat): ẑᵢ² = −(dᵢ − λᵢ)·Π_{j≠i} (dᵢ − λⱼ)/(dᵢ − dⱼ).
            # With ẑ in place of z the vectors below are orthogonal however close the roots are.
            zhat = view(ws.zhat, 1:K)
            @inbounds for i in 1:K
                zhat[i] = V[i, i]
            end
            for j in 1:K
                dj = dlambda[j]
                @inbounds @simd for i in 1:(j - 1)
                    zhat[i] *= V[i, j] / (dlambda[i] - dj)
                end
                @inbounds @simd for i in (j + 1):K
                    zhat[i] *= V[i, j] / (dlambda[i] - dj)
                end
            end
            @inbounds for i in 1:K
                zhat[i] = copysign(sqrt(max(-zhat[i], zero(T))), w[i])
            end
            # eigenvectors of D + ρzzᵀ on the survivors: vⱼ(i) = ẑᵢ/(dᵢ − λⱼ), normalized
            for j in 1:K
                @inbounds @simd for i in 1:K
                    V[i, j] = zhat[i] / V[i, j]
                end
                nrm = _dc_nrm(view(V, 1:K, j), K)
                ninv = _valzero(nrm) ? zero(T) : one(T) / nrm
                @inbounds @simd for i in 1:K
                    V[i, j] *= ninv
                end
            end
        end
        # dlaed3 TWO-GEMM combine: survivors grouped by COLTYP as [type1|type2|type3]. Type-1 basis columns
        # are zero in rows k+1:n, type-3 zero in rows 1:k, so the top row-block (1:k) needs only type-1∪2
        # columns and the bottom (k+1:n) only type-2∪3 → TWO half-height gemms instead of one n×K×K, ~halving
        # the dominant combine flops. B is gathered and V's rows permuted into grouped order (gperm); V's
        # COLUMNS (output eigenvectors, j) stay ascending, so the assembly below is unchanged. (De-risked:
        # full-length B gather retained — half-length packing of the zero halves is a follow-up.)
        gperm = view(ws.gperm, 1:K)          # secular index (1:K) reordered to [type1;type2;type3]
        c1 = 0; c2 = 0; c3 = 0
        @inbounds for tp in 1:3, i in 1:K
            if coltyp[survivor_idx[i]] == tp
                gperm[c1 + c2 + c3 + 1] = i
                tp == 1 ? (c1 += 1) : tp == 2 ? (c2 += 1) : (c3 += 1)
            end
        end
        N12 = c1 + c2; N23 = c2 + c3
        B = view(ws.B, 1:n, 1:K); Vg = view(ws.Vg, 1:K, 1:K)
        @inbounds for gp in 1:K
            sc = survivor_idx[gperm[gp]]
            for r in 1:n
                B[r, gp] = Zsort[r, sc]
            end
            for jj in 1:K
                Vg[gp, jj] = V[gperm[gp], jj]
            end
        end
        if N12 > 0                           # top block R[1:k,:] ← type-1∪2 columns
            gemm!(view(R, 1:k, 1:K), view(B, 1:k, 1:N12), view(Vg, 1:N12, 1:K))
        else
            @inbounds for j in 1:K, r in 1:k
                R[r, j] = zero(T)
            end
        end
        if N23 > 0                           # bottom block R[k+1:n,:] ← type-2∪3 columns
            gemm!(view(R, (k + 1):n, 1:K), view(B, (k + 1):n, (c1 + 1):K), view(Vg, (c1 + 1):K, 1:K))
        else
            @inbounds for j in 1:K, r in (k + 1):n
                R[r, j] = zero(T)
            end
        end
        @inbounds for j in 1:K
            pos = survivor_idx[j]
            Dout[pos] = lam[j]; srcmap[pos] = j
        end
    end

    # final ascending re-sort merging deflated + secular eigenvalues, so the invariant ("d ascending
    # on return") holds for the parent's z-extraction (last row of Q1 / first row of Q2). Assemble Z's
    # columns in the ascending order directly from R (survivors) / Zsort (deflated) — one O(n²) pass.
    ord2 = view(ws.ord2, 1:n)               # owned identity + QuickSort/Perm — see the `ord` note above
    @inbounds for t in 1:n
        ord2[t] = t
    end
    sort!(ord2, QuickSort, Base.Order.Perm(Base.Order.Forward, Dout))
    @inbounds for p in 1:n
        d[p] = Dout[ord2[p]]
    end
    @inbounds for p in 1:n
        i = ord2[p]; j = srcmap[i]
        if j > 0
            for r in 1:n
                Z[r, p] = R[r, j]
            end
        else
            for r in 1:n
                Z[r, p] = Zsort[r, i]
            end
        end
    end
    return 0
end

# Public entry point. d (diag, length n) → eigenvalues ascending; e (subdiag, length n-1) destroyed;
# Z (n×n) → eigenvectors (columns). Generic over T<:Real (Float64 and Float32).
# Returns `info`: 0 on success; > 0 when a `_steqr!` base case did not converge (the sum of its counts
# over the blocks), in which case `d` and `Z` are not eigenpairs.
#
# Mirrors LAPACK dstedc: split at negligible off-diagonals into INDEPENDENT submatrices, and DLASCL each
# unreduced block to UNIT max-norm before the divide-and-conquer, unscaling its eigenvalues after. Without
# this, the deflation tolerance `32·eps·max(|d|,|z|)` has an absolute floor (z is unit-normalized ⇒ zmax~1)
# that spuriously deflates genuine couplings when ‖T‖ ≪ 1 — perfectly orthonormal eigenvectors of the WRONG
# matrix (resid/‖A‖ → O(1) at ‖A‖=1e-14). The _syev! anrm-prescale can't cover it (its band admits ‖A‖=1e-10
# unscaled). Blocks are decoupled, so Z is block-diagonal; a final global sort restores ascending order.
function _stedc!(
        d::AbstractVector{T}, e::AbstractVector{T}, Z::AbstractMatrix{T};
        nb::Int = _STEDC_NB
    ) where {T <: Real}
    n = length(d)
    size(Z) == (n, n) || throw(DimensionMismatch("_stedc!: Z must be n×n"))
    (n == 0 || length(e) >= n - 1) || throw(DimensionMismatch("_stedc!: e too short"))
    iszero(n) && return 0
    ws = _edcws(T); _edc_grow!(ws, n)        # one owned workspace for the whole recursion
    fill!(Z, zero(T))
    epsT = eps(T)
    info = 0
    lo = 1
    @inbounds while lo <= n
        # find the end of this unreduced submatrix (split at |e[m]| ≤ eps·√(|d[m]·d[m+1]|), dsteqr's test)
        hi = lo
        while hi < n
            if abs(e[hi]) <= epsT * sqrt(abs(d[hi])) * sqrt(abs(d[hi + 1]))
                e[hi] = zero(T); break
            end
            hi += 1
        end
        m = hi - lo + 1
        if m == 1
            Z[lo, lo] = one(T)                                   # 1×1 block: eigenvalue = d[lo], vector = eₗₒ
        else
            db = view(d, lo:hi); eb = view(e, lo:(hi - 1)); Zb = view(Z, lo:hi, lo:hi)
            orgnrm = zero(T)                                     # DLASCL norm = max(|d|, |e|) over the block
            for i in lo:hi
                orgnrm = max(orgnrm, abs(d[i]))
            end
            for i in lo:(hi - 1)
                orgnrm = max(orgnrm, abs(e[i]))
            end
            if orgnrm != zero(T)
                for i in lo:hi
                    d[i] /= orgnrm
                end
                for i in lo:(hi - 1)
                    e[i] /= orgnrm
                end
            end
            info += _dc_eigen!(db, eb, Zb, nb, ws)               # solve the unit-scaled block (fills Zb)
            if orgnrm != zero(T)
                for i in lo:hi
                    d[i] *= orgnrm
                end              # unscale eigenvalues (vectors are scale-free)
            end
        end
        lo = hi + 1
    end

    # global ascending sort of eigenvalues + eigenvector columns (blocks are each ascending but interleaved).
    if !issorted(view(d, 1:n))
        ord = view(ws.ord, 1:n)             # owned identity + QuickSort/Perm — see the `_dc_eigen!` note
        @inbounds for t in 1:n
            ord[t] = t
        end
        sort!(ord, QuickSort, Base.Order.Perm(Base.Order.Forward, view(d, 1:n)))
        # Gathered elementwise for the same reason as the `dsort`/`Zsort` permutation above: `d[ord]`
        # and `Z[:, ord]` are non-scalar getindex, which reaches Base's interpolated
        # `throw_checksize_error` and is --trim=safe rejected.
        dtmp = view(ws.dtmp, 1:n); Ztmp = view(ws.Ztmp, 1:size(Z, 1), 1:n)
        @inbounds for p in 1:n
            op = ord[p]
            dtmp[p] = d[op]
            for r in axes(Z, 1)
                Ztmp[r, p] = Z[r, op]
            end
        end
        # Elementwise, not `copyto!(view, X)` (its alias check carries a `copy` path) and not slice-assign
        # (setindex_shape_check --trim-unsafe).
        for p in 1:n
            d[p] = dtmp[p]
        end
        for p in 1:n, r in axes(Z, 1)
            Z[r, p] = Ztmp[r, p]
        end
    end
    return info
end
