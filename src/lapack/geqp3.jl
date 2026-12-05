# Column-pivoted QR (LAPACK geqp3 / geqpf):  A·P = Q·R, with P chosen so the R diagonal is
# non-increasing in magnitude (|R[1,1]| ≥ |R[2,2]| ≥ …) — rank-revealing. This is the UNBLOCKED
# core (LAPACK dgeqpf/zgeqpf; dgeqp3's blocked trailing update is a perf refinement over the SAME
# numerics), composed from PureBLAS's own Householder reflector kernels `_larfg!`/`_house_left!`
# (svd.jl, standard LAPACK τ convention) plus `_nrm2` (level1.jl, lassq-safe — req#6) for the
# partial-column-norm downdating. Generic over Float32/Float64/ComplexF32/ComplexF64.
#
# tau is standard LAPACK (H_i = I − τ_i·v_i·v_iᴴ, v_i[i]=1 implicit + essential below the diagonal
# of column i, R in the upper triangle) — the SAME convention `LinearAlgebra.LAPACK.geqp3!` returns.
# jpvt is 1-based: jpvt[k] = original index of the column now sitting in position k (so A_in[:,jpvt]
# = Q·R). Pivoting is the classic max-partial-norm rule with the dlaqps √-tolerance recompute test.

# op(H)-apply coefficient for a single reflector: for Qᴴ apply conj(τ) on complex (matches LAPACK
# zlarf w/ CONJG(TAU)); real is symmetric so τ passes through.
@inline _geqp3_tau_Qh(τ::T) where {T <: BlasReal} = τ
@inline _geqp3_tau_Qh(τ::T) where {T <: BlasComplex} = conj(τ)

# ── real-strided fast path for the unblocked loop ────────────────────────────────────────────────
# Phase decomposition of the n=32 call (Zen4 freq-locked, in-situ time_ns accumulators, 2026-08-02)
# put the reflector apply at ~41% (6.6 GF/s) and the norm DOWNDATE at ~25% — the downdate is two
# scalar divides + a sqrt per trailing column (≈20 cyc latency each visit), pure scalar throughput
# next to zero flops. The fix below: the apply pass collects each updated head A[i,j] into a
# contiguous buffer, and the downdate becomes ONE SIMD pass (vdivpd/vsqrtpd are full-width) with a
# scalar fixup chunk only where the tol3z recompute test fires (rare). IEEE div/sqrt vectorize
# exactly, so results are BITWISE identical to the scalar order. Measured (same harness): n=32
# 13.8→11.2 µs (1.23×), n=8 1.07× — the shipped path LOST the n=32 gate cell to AOCL at 0.848.

# Scalar downdate of one column: the LAPACK dlaqp2/dlaqps formula, verbatim (recompute via lassq-safe
# _nrm2, req#6). `h` is the just-updated head A[i,jj].
@inline function _geqp3_dd1!(A, i::Int, m::Int, jj::Int, h::T, vn1, vn2, tol3z::T) where {T <: BlasReal}
    @inbounds if !iszero(vn1[jj])
        temp = one(T) - (abs(h) / vn1[jj])^2
        temp = max(temp, zero(T))
        temp2 = temp * (vn1[jj] / vn2[jj])^2
        if temp2 <= tol3z
            if i < m
                nrm = _nrm2(m - i, view(A, (i + 1):m, jj), 1); vn1[jj] = nrm; vn2[jj] = nrm
            else
                vn1[jj] = zero(T); vn2[jj] = zero(T)
            end
        else
            vn1[jj] = vn1[jj] * sqrt(temp)
        end
    end
    return
end

# One reflector step of the unblocked loop: apply H = I − τ·v·vᵀ (v = A[i:m,i], head ≡ 1, holds β —
# never read) to the trailing columns AND downdate vn1/vn2. Per column the apply is the same
# _dot_simd/_axpy_simd! pair `_house_left!`'s SIMD branch issues (bitwise-identical results); the
# downdate runs as the SIMD pass described above. Below 2·_vwidth trailing columns there is at most
# one full vector + tail, so the two-pass structure has nothing to amortize — the downdate stays
# fused scalar per column instead (derived cutoff: pure ISA width, no tuning literal; this is also
# what keeps n=8 ahead of the old code, measured 0.91×→1.07×).
function _geqp3_house_dd!(
        A::AbstractMatrix{T}, i::Int, m::Int, n::Int, τ::T,
        # `AbstractVector`, not `Vector`: these arrive as arena `PtrVector` borrows (they were contiguous
        # workspace views before). A `::Vector{T}` annotation would not match either, so the call would
        # fail to dispatch rather than silently deoptimise — but widen it deliberately, and note the fast
        # paths downstream gate on `_strided1`/`_dense1`. A contiguous view satisfies `_dense1` by being
        # a `StridedVector`; a `PtrVector` satisfies it only through the explicit method in ptrmat.jl —
        # without that it would take the SCALAR path here, silently.
        hbuf::AbstractVector{T}, vn1::AbstractVector{T}, vn2::AbstractVector{T}, tol3z::T
    ) where {T <: BlasReal}
    len = m - i + 1; nc = n - i
    W = _vwidth(T)
    sz = sizeof(T)
    GC.@preserve A hbuf begin
        pa = pointer(A); ld = stride(A, 2)
        pv = pa + ((i - 1) * ld + (i - 1)) * sz          # column i, row i: the reflector v
        if nc < 2 * W
            @inbounds for j in (i + 1):n
                cp = pa + ((j - 1) * ld + (i - 1)) * sz
                c1 = unsafe_load(cp, 1)
                w = iszero(τ) ? zero(T) : τ * (c1 + _dot_simd(len - 1, cp + sz, pv + sz, T))
                c1new = c1 - w
                unsafe_store!(cp, c1new, 1)
                iszero(w) || _axpy_simd!(len - 1, -w, pv + sz, cp + sz)
                _geqp3_dd1!(A, i, m, j, c1new, vn1, vn2, tol3z)
            end
            return
        end
        @inbounds for j in (i + 1):n
            cp = pa + ((j - 1) * ld + (i - 1)) * sz
            c1 = unsafe_load(cp, 1)
            w = iszero(τ) ? zero(T) : τ * (c1 + _dot_simd(len - 1, cp + sz, pv + sz, T))
            c1new = c1 - w
            unsafe_store!(cp, c1new, 1)
            hbuf[j - i] = c1new                          # contiguous heads for the SIMD downdate
            iszero(w) || _axpy_simd!(len - 1, -w, pv + sz, cp + sz)
        end
    end
    V = Vec{W, T}
    j = 1
    # POINTER form, not SIMD.jl's array form. `vload(V, vn1, k)` only accepts the `DenseVector` /
    # contiguous-`SubArray` union, so it MethodErrors on the `PtrVector` these now arrive as — a hard
    # failure, not a deoptimisation, and it is the shape the C-ABI would have hit too if it ever reached
    # this kernel (it does not: `_geqp3_house_dd!` is only called from `geqp3!`, which is why the
    # container was never exercised). `pointer(x, k)` is defined for Vector, contiguous SubArray and
    # PtrVector alike, and lowers to the same address arithmetic the array form does internally.
    GC.@preserve vn1 vn2 hbuf @inbounds begin
        while j + W - 1 <= nc
            v1 = vload(V, pointer(vn1, i + j)); v2 = vload(V, pointer(vn2, i + j))
            h = vload(V, pointer(hbuf, j))
            q = abs(h) / v1
            temp = max(one(T) - q * q, zero(T))
            r = v1 / v2
            t2 = temp * (r * r)
            zero1 = v1 == zero(T)                        # vn1==0 lanes: q=Inf ⇒ temp=0 ⇒ t2=0 would
            flag = (t2 <= tol3z) & !zero1                # false-flag; mask them (they stay 0)
            if any(flag)
                for l in 0:(W - 1)                       # exact LAPACK path for the whole chunk
                    _geqp3_dd1!(A, i, m, i + j + l, hbuf[j + l], vn1, vn2, tol3z)
                end
            else
                vstore(vifelse(zero1, v1, v1 * sqrt(temp)), pointer(vn1, i + j))
            end
            j += W
        end
        while j <= nc
            _geqp3_dd1!(A, i, m, i + j, hbuf[j], vn1, vn2, tol3z)
            j += 1
        end
    end
    return
end

# Initial column norms, real-strided fast path: one plain-SIMD sum-of-squares pass per (contiguous)
# column with the lassq-safe _nrm2 as the over/underflow fallback — the SAME guard pattern _larfg!'s
# fast path uses (reroute when ss is non-finite or below floatmin; req#6 honoured via the fallback).
# 32 separate _nrm2 entries were ~14% of the n=32 call (measured); this pass is ~4×.
function _geqp3_norms!(A::AbstractMatrix{T}, m::Int, n::Int, vn1, vn2) where {T <: BlasReal}
    @inbounds for j in 1:n
        ss = zero(T)
        @simd for r in 1:m
            ss = muladd(A[r, j], A[r, j], ss)
        end
        nrm = sqrt(ss)
        if !isfinite(nrm) || ss < floatmin(T)
            nrm = _nrm2(m, view(A, :, j), 1)
        end
        vn1[j] = nrm; vn2[j] = nrm
    end
    return
end

# Which real strided operands take the blocked dlaqps panels, and how the panels are laid out.
#
# LAYOUT. A panel runs only while at least 2·nbmin pivots are left and takes at most half of them, so
# every panel has a trailing block at least as wide as itself; the unblocked loop factors the rest.
# `nbmin` is the narrowest panel `_qr_nb` hands out. A panel that leaves fewer columns than it factors
# costs more than the unblocked loop does on those columns. Against a layout that runs a full panel
# whenever more than nb pivots are left, time of that layout ÷ this one (Zen4, Float64):
#   500×12 1.19    500×17 1.17    500×20 1.08    500×26 1.08     2000×17 1.15    17×500 1.07
#   65×65 1.02     81×81 1.01     100×100 1.01   5000×60 1.04    20000×24 1.21   20000×40 1.18
# and 1.00 where nb = nbmin divides min(m, n), where both layouts are the same panels.
#
# ENTRY. The panels are used when min(m, n) ≥ 2·nbmin and (m − 2nb)·(n − nbmin) ≥ `_GEQP3_BLK_AREA`:
# the rows past two panel widths times the columns past one, nb being `_qr_nb`'s width for the shape.
# Zen4, `geqp3!` with each path forced through `PUREBLAS_FORCE_geqp3_blk_area`, blocked time ÷
# unblocked time, above 1 where the unblocked loop is faster (Chairmarks, median over 3 to 11 fresh
# processes):
#   Float64 m \ n    16    32    48    64    80    96   128   320  1000
#             16   1.29  1.22  1.16  1.13  1.11  1.10  1.09  1.06  1.04
#             32   1.28  1.30  1.19  1.13  1.11  1.10  1.09  1.03  1.01
#             48   1.24  1.22  1.18  1.11  1.08  1.06  1.03  0.98  0.96
#             64   1.22  1.16  1.12  1.10  1.06  1.03  0.99  0.94  0.92
#             80   1.21  1.11  1.06  1.02  1.00  0.98  0.94  0.89  0.87
#             96   1.18  1.07  1.02  0.97  0.95  0.93  0.90  0.85  0.85
#            128   1.14  1.03  0.95  0.90  0.88  0.87  0.85  0.81  0.81
#            320   0.97  0.81  0.73  0.69  0.67  0.66  0.64  0.64
#           1000   0.94  0.78  0.71  0.67  0.65  0.63  0.61
#   Float32 m \ n    16    32    48    64    80    96   128   320  1000
#             16   1.18  1.01  1.09  1.07  1.05  1.04  1.03  1.01  1.00
#             32   1.19  1.10  1.10  1.11  1.08  1.06  1.04  0.99  0.98
#             48   1.20  1.10  1.10  1.07  1.06  1.03  1.01  0.97  0.95
#             64   1.16  1.06  1.06  1.05  1.02  1.01  1.00  0.93  0.93
#             80   1.16  1.05  1.02  1.01  1.01  0.99  0.97  0.91  0.89
#             96   1.14  1.03  1.00  0.98  0.98  0.97  0.95  0.88  0.86
#            128   1.13  1.02  0.97  0.94  0.92  0.91  0.89  0.83  0.83
#            320   1.03  0.90  0.82  0.77  0.75  0.73  0.71  0.69
#           1000   0.95  0.80  0.72  0.68  0.66  0.64  0.62
# The rule picks the faster path, or one within 3% of it, in every cell of both tables and of a second
# lattice sharing no dimension with them (12, 24, 40, 56, 72, 88, 112, 160, 500, 2000). A bound on
# max(m, n) cannot: the best one, 96, is 14% off at 128×16.
# nb and nbmin are derived; the area is fitted. Any area from 4240 to 4480 holds those cells within
# 3%, and Float32 and Float64 cross along the same curve, so neither matrix bytes against a cache size
# nor the SIMD lane count sets it. On Zen3, where nbmin is 16, the rule sends a square to the panels
# from n = 91; a square Float64 A measured there crosses between 80 and 96.
# Separate from `_QR_UNBLK_MAX`, which is geqrf's.
# PDM: Literal — geqp3 takes the panels once (m − 2nb)·(n − nbmin) reaches this area; fitted on Zen4, where 4240 to 4480 keeps every measured cell within 3% of the faster path, and with Zen3's nb it puts a square's crossover at 91 against a measured 80 to 96 | tune: none
const _GEQP3_BLK_AREA = 4360   # req8-ok: fitted on the tables above
# `PUREBLAS_FORCE_geqp3_blk_area` replaces the area for one process, so the two paths can be timed
# against each other through `geqp3!` itself: 0 takes the panels wherever the layout runs one, and an
# area no shape reaches keeps the unblocked loop.
@inline _geqp3_blk_area() = (f = _FKR_geqp3_blk_area[]; f >= 0 ? f : _GEQP3_BLK_AREA)
# The narrowest panel `_qr_nb` hands out: its ramp is nondecreasing in m·n.
@inline _geqp3_nbmin() = _qr_nb(1, 1)
@inline function _geqp3_blocked(m::Int, n::Int, nb::Int)
    area = _geqp3_blk_area(); nbmin = _geqp3_nbmin()
    return min(m, n) >= 2nbmin && (iszero(area) || (m - 2nb) * (n - nbmin) >= area)
end

function geqp3!(
        A::AbstractMatrix{T}, jpvt::AbstractVector{<:Integer},
        tau::AbstractVector{T}
    ) where {T <: BlasFloat}
    Base.require_one_based_indexing(A, jpvt, tau)
    m, n = size(A); k = min(m, n); R = real(T)
    length(jpvt) >= n || _throw_len_jpvt(:geqp3!, n)
    length(tau) >= k || _throw_len_tau_mn(:geqp3!, k)
    @inbounds for j in 1:n
        jpvt[j] = j
    end
    n == 0 && return A, jpvt, tau
    tol3z = sqrt(eps(R))                                   # dlaqps recompute threshold (√ machine-eps)
    # ONE scope for the whole routine. vn1/vn2/hbuf are REAL and are borrowed together because all three
    # are needed on EVERY path; the blocked-panel trio is borrowed from the SAME token further down,
    # inside the blocked arm, so it costs nothing on the paths that never take it. Being REAL next to
    # element-typed borrows needs no argument now — one arena, disjoint byte ranges — where the fields
    # needed "they live on a different `_l3ws` owner".
    # ESCAPE AUDIT: every handle is passed into `_geqp3_norms!` / `_laqps!` / `_geqp3_house_dd!` and
    # written through; `geqp3!` returns `A, jpvt, tau`, all caller-owned.
    @scope arn begin
        vn1 = borrow!(arn, R, n)
        vn2 = borrow!(arn, R, n)
        hbuf = borrow!(arn, R, n)
        if T <: BlasReal && R === T && _strided1(A)
            _geqp3_norms!(A, m, n, vn1, vn2)                   # fused fast pass, _nrm2 fallback guard
        else
            @inbounds for j in 1:n
                nrm = _nrm2(m, view(A, :, j), 1); vn1[j] = nrm; vn2[j] = nrm
            end
        end
        # blocked dlaqps panels (laqps.jl) — real strided where `_geqp3_blocked` says they pay; unblocked
        # loop below factors the tail and remains the fallback (also the complex / non-strided path).
        j0 = 1
        if T <: BlasReal && R === T && _strided1(A)
            nb = clamp(_qr_nb(m, n), 1, k)
            if _geqp3_blocked(m, n, nb)
                # Blocked-panel scratch, borrowed from the enclosing scope. Reached only on the blocked
                # path, which is why an allocation audit at a single small n cannot see it (F/auxv/wrow
                # are ~94% of the bytes at n=129). ABOVE the `while` panel loop, where it already sat —
                # the shape does not depend on the panel index, so nothing needed hoisting. `F` is
                # EXACTLY n×nb (`ld == n`), matching the incumbent field's unpadded stride policy.
                F = borrow!(arn, T, n, nb)
                auxv = borrow!(arn, T, nb)
                wrow = borrow!(arn, T, n)
                # Each panel takes at most half of the pivots that are left, so its trailing block is at
                # least as wide as the panel; below 2·nbmin pivots the unblocked loop finishes.
                nbmin = _geqp3_nbmin()
                while k - j0 + 1 >= 2nbmin
                    jb = min(nb, (k - j0 + 1) >> 1)
                    fjb = _laqps!(
                        m, n - j0 + 1, j0 - 1, jb, view(A, 1:m, j0:n),
                        view(jpvt, j0:n), view(tau, j0:k),
                        view(vn1, j0:n), view(vn2, j0:n), auxv, view(F, 1:(n - j0 + 1), 1:jb), wrow
                    )
                    fjb <= 0 && break
                    j0 += fjb
                end
            end
        end
        if T <: BlasReal && R === T && _strided1(A)
            # fast unblocked loop: same pivot/swap/larfg, apply+downdate via _geqp3_house_dd! (SIMD
            # downdate, bitwise-identical results — see the kernel header for the measurements).
            @inbounds for i in j0:k
                pvt = i; maxn = vn1[i]
                for j in (i + 1):n
                    if vn1[j] > maxn
                        maxn = vn1[j]; pvt = j
                    end
                end
                if pvt != i
                    for r in 1:m
                        t = A[r, i]; A[r, i] = A[r, pvt]; A[r, pvt] = t
                    end
                    jpvt[i], jpvt[pvt] = jpvt[pvt], jpvt[i]
                    vn1[pvt] = vn1[i]; vn2[pvt] = vn2[i]
                end
                β, τ = _larfg!(view(A, i:m, i)); tau[i] = τ
                A[i, i] = β                                    # _larfg! leaves x[1]=α; place R's diagonal
                i < n && _geqp3_house_dd!(A, i, m, n, τ, hbuf, vn1, vn2, tol3z)
            end
            return A, jpvt, tau
        end
        @inbounds for i in j0:k
            # ---- pivot: column of maximal partial norm over i:n → swap to position i ----
            pvt = i; maxn = vn1[i]
            for j in (i + 1):n
                if vn1[j] > maxn
                    maxn = vn1[j]; pvt = j
                end
            end
            if pvt != i
                for r in 1:m
                    t = A[r, i]; A[r, i] = A[r, pvt]; A[r, pvt] = t
                end
                jpvt[i], jpvt[pvt] = jpvt[pvt], jpvt[i]
                vn1[pvt] = vn1[i]; vn2[pvt] = vn2[i]
            end
            # ---- reflector for column i (rows i:m); β lands on the diagonal ----
            β, τ = _larfg!(view(A, i:m, i)); tau[i] = τ
            A[i, i] = β                                        # _larfg! leaves x[1]=α; place R's diagonal
            # ---- apply H_iᴴ to the trailing columns; then downdate their partial norms ----
            if i < n
                _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), _geqp3_tau_Qh(τ))
                for j in (i + 1):n
                    if !iszero(vn1[j])
                        temp = one(R) - (abs(A[i, j]) / vn1[j])^2
                        temp = max(temp, zero(R))
                        temp2 = temp * (vn1[j] / vn2[j])^2
                        if temp2 <= tol3z                      # downdated norm degraded → recompute exactly
                            if i < m
                                nrm = _nrm2(m - i, view(A, (i + 1):m, j), 1); vn1[j] = nrm; vn2[j] = nrm
                            else
                                vn1[j] = zero(R); vn2[j] = zero(R)
                            end
                        else
                            vn1[j] = vn1[j] * sqrt(temp)
                        end
                    end
                end
            end
        end
        return A, jpvt, tau
    end
end

# Convenience: allocate jpvt + tau, return (A overwritten, jpvt, tau).
function geqp3!(A::AbstractMatrix{T}) where {T <: BlasFloat}
    Base.require_one_based_indexing(A)
    m, n = size(A)
    jpvt = Vector{Int}(undef, n); tau = Vector{T}(undef, min(m, n))
    geqp3!(A, jpvt, tau)
    return A, jpvt, tau
end
