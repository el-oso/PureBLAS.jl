# LAPACK QR (geqrf) — Householder, no pivoting. Port of faer 0.24.1's unblocked panel reduction
# (el-oso/BlazingPorts.jl `src/Factorizations.jl`) onto PureBLAS's SIMD.jl layer, driven by a blocked
# compact-WY (LAPACK dlarft/dlarfb) loop whose trailing update is PureBLAS's gated `gemm!` — so faer's
# bespoke packed BLIS gemm is unneeded (we have one). faer convention: H_k = I − v_k v_kᵀ/τ_k, τ_k=Inf ⇒
# identity; on output the upper triangle of A is R, the essential v_k (implicit v_k[k]=1) sit below the
# diagonal of column k, τ[k] the coefficient. The blocked driver is generic over `T<:Real`; the SIMD panel
# (Cholesky helpers _CVF/_CHOLW/_clidx/_cvptr from lapack.jl) is Float64, every other real gets the dgeqr2
# panel and rides the same blocked trailing update (a Dual through the planar dual L3 route).

# ‖A[col+1:m, col]‖₂. The SIMD sum of squares is exact unless it under- or overflows: entries below
# √floatmin (≈1.5e-154) square into the subnormal range or to zero, entries above √floatmax square to Inf.
# Either case takes the scaled recompute, as `_larfg!` (svd.jl) does. NaN and Inf propagate.
@inline function _qr_tailnorm_f64(p::Ptr{Float64}, m::Int, col::Int, ld::Int)
    i = col + 1; acc = _CVF(0.0)                                   # vector accumulator: one horizontal reduction
    @inbounds while i + _CHOLW - 1 <= m
        x = vload(_CVF, _cvptr(p, i, col, ld)); acc = muladd(x, x, acc); i += _CHOLW
    end
    tn = sum(acc)
    @inbounds while i <= m
        x = unsafe_load(p, _clidx(i, col, ld)); tn = muladd(x, x, tn); i += 1
    end
    floatmin(Float64) <= tn < Inf && return sqrt(tn)
    return _qr_tailnorm_scaled_f64(p, m, col, ld)
end
@noinline function _qr_tailnorm_scaled_f64(p::Ptr{Float64}, m::Int, col::Int, ld::Int)
    scale = 0.0
    @inbounds for i in (col + 1):m
        scale = max(scale, abs(unsafe_load(p, _clidx(i, col, ld))))
    end
    (iszero(scale) || !isfinite(scale)) && return scale
    ss = 0.0
    @inbounds for i in (col + 1):m
        t = unsafe_load(p, _clidx(i, col, ld)) / scale; ss = muladd(t, t, ss)
    end
    return scale * sqrt(ss)
end
# Multiply A[col:m, col] by 2^k, which is exact. A column whose norm is below floatmin needs this before
# its reflector is formed: 1/(head ± ‖x‖) overflows there. v and τ do not change under the scaling; only β
# does, and the caller scales it back. The caller recomputes ‖x‖ from the scaled column: the norm computed
# before scaling was rounded to the subnormal grid, and τ formed from it no longer matches v.
@noinline function _qr_rescale_col!(p::Ptr{Float64}, m::Int, col::Int, ld::Int, nrm::Float64)
    k = -exponent(nrm)
    @inbounds for i in col:m
        unsafe_store!(p, ldexp(unsafe_load(p, _clidx(i, col, ld)), k), _clidx(i, col, ld))
    end
    return k
end
# Compute the Householder reflector of column `col` in place (faer convention: H=I−τ·v·vᵀ, v[col]=1
# implicit + essential below, R diagonal = β on output). Returns tinv (=τ), or Inf for a trivial reflector.
@inline function _qr_reflect_f64!(p::Ptr{Float64}, m::Int, col::Int, ld::Int)
    tail = _qr_tailnorm_f64(p, m, col, ld); @inbounds head = unsafe_load(p, _clidx(col, col, ld))
    iszero(tail) && return Inf
    nrm = hypot(abs(head), tail); k = 0
    if nrm < floatmin(Float64)
        k = _qr_rescale_col!(p, m, col, ld, nrm)
        head = ldexp(head, k); tail = _qr_tailnorm_f64(p, m, col, ld); nrm = hypot(abs(head), tail)
    end
    sn = head >= 0.0 ? nrm : -nrm; hwb = head + sn; hi = 1.0 / hwb; vi = _CVF(hi)
    i = col + 1
    @inbounds while i + _CHOLW - 1 <= m
        b = _cvptr(p, i, col, ld); vstore(vload(_CVF, b) * vi, b); i += _CHOLW
    end
    @inbounds while i <= m
        unsafe_store!(p, unsafe_load(p, _clidx(i, col, ld)) * hi, _clidx(i, col, ld)); i += 1
    end
    @inbounds unsafe_store!(p, iszero(k) ? -sn : ldexp(-sn, -k), _clidx(col, col, ld))
    return 1.0 / (0.5 * (1.0 + (tail * abs(hi))^2))              # tinv = 1/τ
end
# Apply a single reflector H_col (rank-1) to trailing column j: A[:,j] += (−tinv·v_colᵀA[:,j])·v_col.
@inline function _qr_apply1_f64!(p::Ptr{Float64}, m::Int, col::Int, j::Int, ld::Int, tinv::Float64)
    return @inbounds begin
        acc = _CVF(0.0); dot = unsafe_load(p, _clidx(col, j, ld)); i = col + 1
        while i + _CHOLW - 1 <= m
            acc = muladd(vload(_CVF, _cvptr(p, i, col, ld)), vload(_CVF, _cvptr(p, i, j, ld)), acc); i += _CHOLW
        end
        dot += sum(acc)
        while i <= m
            dot = muladd(unsafe_load(p, _clidx(i, col, ld)), unsafe_load(p, _clidx(i, j, ld)), dot); i += 1
        end
        kk = -dot * tinv; unsafe_store!(p, unsafe_load(p, _clidx(col, j, ld)) + kk, _clidx(col, j, ld)); vk = _CVF(kk); i = col + 1
        while i + _CHOLW - 1 <= m
            bj = _cvptr(p, i, j, ld); vstore(muladd(vk, vload(_CVF, _cvptr(p, i, col, ld)), vload(_CVF, bj)), bj); i += _CHOLW
        end
        while i <= m
            unsafe_store!(p, muladd(kk, unsafe_load(p, _clidx(i, col, ld)), unsafe_load(p, _clidx(i, j, ld))), _clidx(i, j, ld)); i += 1
        end
    end
end
# Pass-fusion helpers (Fable 2026-07-15): split reflect into norm-head (no scale) + a fused scale-and-dot,
# so the reflector's SCALE pass and the H0-apply's DOT pass become ONE tail pass over col+1:m (was two).
# Numerically equivalent to reflect+apply1 but not bit-identical (dot now sums the just-scaled v0). Used only
# in the PAIR path; singles keep _qr_reflect_f64! (which scales). Returns (hi, tinv); tinv=Inf ⇒ trivial (NO
# scale done — column untouched, caller must treat as a trivial reflector, exactly as _qr_reflect_f64! does).
@inline function _qr_norm_head_f64!(p::Ptr{Float64}, m::Int, col::Int, ld::Int)
    tail = _qr_tailnorm_f64(p, m, col, ld); @inbounds head = unsafe_load(p, _clidx(col, col, ld))
    iszero(tail) && return (0.0, Inf)
    nrm = hypot(abs(head), tail); k = 0
    if nrm < floatmin(Float64)
        k = _qr_rescale_col!(p, m, col, ld, nrm)
        head = ldexp(head, k); tail = _qr_tailnorm_f64(p, m, col, ld); nrm = hypot(abs(head), tail)
    end
    sn = head >= 0.0 ? nrm : -nrm; hi = 1.0 / (head + sn)
    @inbounds unsafe_store!(p, iszero(k) ? -sn : ldexp(-sn, -k), _clidx(col, col, ld))
    return (hi, 1.0 / (0.5 * (1.0 + (tail * abs(hi))^2)))
end
# Fused SCALE(col by hi) + DOT(v0ᵀ·A[:,j]): one pass over col+1:m — scale each v0_i = A[i,col]·hi (store) AND
# accumulate v0_i·A[i,j]. dot includes the head A[col,j] (v0[col]=1 implicit). Returns v0ᵀ·A[:,j].
@inline function _qr_scale_dot_f64!(p::Ptr{Float64}, m::Int, col::Int, j::Int, ld::Int, hi::Float64)
    @inbounds begin
        vi = _CVF(hi); dacc = _CVF(0.0); dot = unsafe_load(p, _clidx(col, j, ld)); i = col + 1
        while i + _CHOLW - 1 <= m
            b = _cvptr(p, i, col, ld); v = vload(_CVF, b) * vi; vstore(v, b)
            dacc = muladd(v, vload(_CVF, _cvptr(p, i, j, ld)), dacc); i += _CHOLW
        end
        dot += sum(dacc)
        while i <= m
            v = unsafe_load(p, _clidx(i, col, ld)) * hi; unsafe_store!(p, v, _clidx(i, col, ld))
            dot = muladd(v, unsafe_load(p, _clidx(i, j, ld)), dot); i += 1
        end
        return dot
    end
end
# axpy tail of H_col applied to column j: A[:,j] += kk·v_col (head A[col,j] += kk since v[col]=1).
@inline function _qr_axpy1_f64!(p::Ptr{Float64}, m::Int, col::Int, j::Int, ld::Int, kk::Float64)
    return @inbounds begin
        unsafe_store!(p, unsafe_load(p, _clidx(col, j, ld)) + kk, _clidx(col, j, ld))
        vk = _CVF(kk); i = col + 1
        while i + _CHOLW - 1 <= m
            bj = _cvptr(p, i, j, ld); vstore(muladd(vk, vload(_CVF, _cvptr(p, i, col, ld)), vload(_CVF, bj)), bj); i += _CHOLW
        end
        while i <= m
            unsafe_store!(p, muladd(kk, unsafe_load(p, _clidx(i, col, ld)), unsafe_load(p, _clidx(i, j, ld))), _clidx(i, j, ld)); i += 1
        end
    end
end
# Unblocked panel reduction (faer port). RANK-2: factor columns in PAIRS — the two reflectors + the H0→col+1
# cross-apply are the rank-1 path, but the BULK trailing columns (j≥col+2) get a FUSED rank-2 apply (one read
# pass for both dots + one read/write pass for the rank-2 axpy) instead of two rank-1 sweeps, halving the
# level-2 trailing traffic. g=v0ᵀv1 (once/pair) decouples the 2nd dot. Measured Zen3 panel +57-74% (18→31
# GFlops), bit-identical to rank-1. Odd tail column / trivial reflectors fall back to rank-1.
function qr_unblocked!(A::AbstractMatrix{Float64}, tau::AbstractVector{Float64})
    Base.require_one_based_indexing(A, tau)
    # The pointer panel addresses each column as contiguous memory. Any other layout (a view with a row
    # step, a non-strided wrapper) takes the indexed panel.
    if !_strided1(A)
        _qr_unblocked_generic!(A, tau)
        return true
    end
    m, n = size(A); ld = stride(A, 2); k = min(m, n)
    GC.@preserve A begin
        p = pointer(A); col = 1
        @inbounds while col <= k
            if col + 1 > k                                          # last single column → full reflect (scales)
                t0 = _qr_reflect_f64!(p, m, col, ld); tau[col] = isinf(t0) ? Inf : 1.0 / t0
                col += 1; continue
            end
            hi0, t0 = _qr_norm_head_f64!(p, m, col, ld); tau[col] = isinf(t0) ? Inf : 1.0 / t0
            if isinf(t0)                                            # trivial H0: column untouched, nothing to apply
                col += 1; continue
            end
            begin
                dot0 = _qr_scale_dot_f64!(p, m, col, col + 1, ld, hi0)  # FUSED reflect0-scale + apply1-dot (1 pass)
                _qr_axpy1_f64!(p, m, col, col + 1, ld, -dot0 * t0)      # H0 → col+1 (axpy)
                t1 = _qr_reflect_f64!(p, m, col + 1, ld); tau[col + 1] = isinf(t1) ? Inf : 1.0 / t1
                if isinf(t1)
                    for j in (col + 2):n
                        _qr_apply1_f64!(p, m, col, j, ld, t0)
                    end
                else
                    g = unsafe_load(p, _clidx(col + 1, col, ld)); gacc = _CVF(0.0); i = col + 2   # g = v0ᵀv1
                    while i + _CHOLW - 1 <= m
                        gacc = muladd(vload(_CVF, _cvptr(p, i, col, ld)), vload(_CVF, _cvptr(p, i, col + 1, ld)), gacc); i += _CHOLW
                    end
                    g += sum(gacc)
                    while i <= m
                        g = muladd(unsafe_load(p, _clidx(i, col, ld)), unsafe_load(p, _clidx(i, col + 1, ld)), g); i += 1
                    end
                    v10 = unsafe_load(p, _clidx(col + 1, col, ld))                        # v0[col+1]
                    for j in (col + 2):n                                                      # FUSED rank-2 apply
                        a0 = unsafe_load(p, _clidx(col, j, ld)); a1 = unsafe_load(p, _clidx(col + 1, j, ld))
                        d0 = muladd(v10, a1, a0); d1 = a1; ac0 = _CVF(0.0); ac1 = _CVF(0.0); i = col + 2
                        while i + _CHOLW - 1 <= m
                            aj = vload(_CVF, _cvptr(p, i, j, ld))
                            ac0 = muladd(vload(_CVF, _cvptr(p, i, col, ld)), aj, ac0); ac1 = muladd(vload(_CVF, _cvptr(p, i, col + 1, ld)), aj, ac1); i += _CHOLW
                        end
                        d0 += sum(ac0); d1 += sum(ac1)
                        while i <= m
                            aj = unsafe_load(p, _clidx(i, j, ld)); d0 = muladd(unsafe_load(p, _clidx(i, col, ld)), aj, d0); d1 = muladd(unsafe_load(p, _clidx(i, col + 1, ld)), aj, d1); i += 1
                        end
                        kk0 = -d0 * t0; kk1 = -(d1 + kk0 * g) * t1
                        unsafe_store!(p, a0 + kk0, _clidx(col, j, ld))
                        unsafe_store!(p, muladd(kk0, v10, a1) + kk1, _clidx(col + 1, j, ld))
                        vk0 = _CVF(kk0); vk1 = _CVF(kk1); i = col + 2
                        while i + _CHOLW - 1 <= m
                            bj = _cvptr(p, i, j, ld)
                            vstore(muladd(vk1, vload(_CVF, _cvptr(p, i, col + 1, ld)), muladd(vk0, vload(_CVF, _cvptr(p, i, col, ld)), vload(_CVF, bj))), bj); i += _CHOLW
                        end
                        while i <= m
                            unsafe_store!(p, muladd(kk1, unsafe_load(p, _clidx(i, col + 1, ld)), muladd(kk0, unsafe_load(p, _clidx(i, col, ld)), unsafe_load(p, _clidx(i, j, ld)))), _clidx(i, j, ld)); i += 1
                        end
                    end
                end
                col += 2
            end
        end
    end
    return true
end

# Complex Householder reflector of column `col` (LAPACK zlarfg convention: Hⱼ = I − τⱼ·vⱼ·vⱼᴴ, τ COMPLEX,
# β REAL on the diagonal = −sign(re α)·‖col‖, vⱼ[col]=1 implicit + scaled essential below). Returns τ
# (zero(T) ⇒ trivial reflector, H=I). `p` = Ptr{Complex{R}} to A[1,1] of the view; `ld` = col stride.
@inline function _zqr_reflect!(p::Ptr{Complex{R}}, m::Int, col::Int, ld::Int, csz::Int) where {R}
    mt0 = m - col                                                  # tail length (rows col+1:m)
    # ‖tail‖ via _nrm2 (SIMD sum-of-squares fast path + lassq fallback — robust AND fast; req#6). The old
    # per-element hypot(xnorm, abs(xᵢ)) did TWO transcendentals/element (abs is itself a hypot).
    xnorm = mt0 > 0 ? _nrm2(mt0, p + ((col - 1) * ld + col) * csz, 1) : zero(R)
    @inbounds alpha = unsafe_load(p, _clidx(col, col, ld))
    (xnorm == 0 && imag(alpha) == 0) && return zero(Complex{R})    # trivial reflector
    beta = -copysign(hypot(abs(alpha), xnorm), real(alpha))
    vp = p + ((col - 1) * ld + col) * csz                          # &A[col+1, col]
    knt = 0                                                        # zlarfg's rescale, as in `_larfg!` (svd.jl)
    if abs(beta) < _larfg_safmin(R)
        rs = inv(_larfg_safmin(R))
        while true
            knt += 1
            @inbounds for i in col:m
                unsafe_store!(p, unsafe_load(p, _clidx(i, col, ld)) * rs, _clidx(i, col, ld))
            end
            beta *= rs
            (abs(beta) < _larfg_safmin(R) && knt < 20) || break
        end
        xnorm = mt0 > 0 ? _nrm2(mt0, vp, 1) : zero(R)
        @inbounds alpha = unsafe_load(p, _clidx(col, col, ld))
        beta = -copysign(hypot(abs(alpha), xnorm), real(alpha))
    end
    tau = complex((beta - real(alpha)) / beta, -imag(alpha) / beta)
    sc = one(Complex{R}) / (alpha - beta)                          # v_essential = tail / (α − β)
    mt0 > 0 && _scal_cmplx_simd!(mt0, real(sc), imag(sc), vp)
    for _ in 1:knt
        beta *= _larfg_safmin(R)
    end
    @inbounds unsafe_store!(p, complex(beta, zero(R)), _clidx(col, col, ld))
    return tau
end
# Apply a single reflector H_col (v[col]=1 + essential below) to trailing column j with coefficient
# tc = conj(τ): C[:,j] := C[:,j] − tc·(vᴴ·C[:,j])·v. SIMD dotc + axpy over the tail rows col+1:m.
@inline function _zqr_apply1!(p::Ptr{Complex{R}}, m::Int, col::Int, j::Int, ld::Int, csz::Int, tc::Complex{R}) where {R}
    mt = m - col; vp = p + ((col - 1) * ld + col) * csz; cjp = p + ((j - 1) * ld + col) * csz
    @inbounds w = unsafe_load(p, _clidx(col, j, ld))               # w = vᴴ·C[:,j] (v[col]=1)
    mt > 0 && (w += _dot_cmplx_simd(mt, vp, cjp, R, Val(true)))    # + Σ conj(v)·C[:,j]
    twc = tc * w
    @inbounds unsafe_store!(p, unsafe_load(p, _clidx(col, j, ld)) - twc, _clidx(col, j, ld))
    return mt > 0 && _axpy_cmplx_simd!(mt, -real(twc), -imag(twc), vp, cjp)
end
# Complex unblocked QR of a matrix whose columns fit ONE `Vec{2W}` (m ≤ W complex rows, W = the real
# vector width): zgeqr2 with each column processed as a whole vector, lane pair e holding row e.
# At this size the routine is bound by the dependency between consecutive columns — reflector j+1 needs
# column j+1 after reflector j has been applied to it — so that path is kept short:
#   * β = −sign(re α)·√(|α|² + ‖x‖²) from one fused sum of squares and one square root;
#   * Hᴴ is applied in the unscaled form Hᴴ·c = c + u·(uᴴ·c)/(β·(α−β)), u = (α−β; x), which needs β but
#     neither τ nor the scaled vector x/(α−β); those two are computed for storage only;
#   * the next column stays in a register between its update and its own reflector.
# Stores the same τ, β and essential vectors as `_zqr_reflect!` up to rounding. A column whose
# |α|² + ‖x‖² is outside [√floatmin, √floatmax/16], or is NaN, takes `_zqr_reflect!`/`_zqr_apply1!`,
# which scale; inside that range β, 1/(β·(α−β)) and v are normal numbers. The range is tested before the
# sum is compared with zero, because the squares of a small nonzero tail underflow to zero. The products
# uᴴ·c and g·u depend on the scale of the trailing column too. `_zqr_tiny_range` admits a matrix only
# when the largest entry of every column lies where neither can leave the normal numbers; reflectors keep
# the norm of a column, so one look at the input is enough.
# PDM: Derived — rows: one `Vec{2W}` per column; registers: eight live `Vec{2W}` (two registers each)
# need `_NVREG` ≥ 32. | tune: n/a
@inline _zqr_tiny_ok(::Type{R}, m::Int) where {R} = _NVREG >= 32 && m <= _vwidth(R)
@inline _zq_ld(::Type{V}, q::Ptr, full::Bool, msk) where {V} = full ? vload(V, q) : vload(V, q, msk)
@inline _zq_st!(v, q::Ptr, full::Bool, msk) = full ? vstore(v, q) : vstore(v, q, msk)
# |u| lies in [floatmin^¼, floatmax^¼/2] for a reflector `_zqr_tiny!` forms itself, and |g| ~ |c|/|u|. So
# with every |cᵢ| ≤ floatmax·floatmin^¼/64 no product overflows, and with one |cᵢ| ≥ floatmin^¾/eps in
# each column none that matters underflows. False for a zero column and for NaN or Inf.
@inline function _zqr_tiny_range(p::Ptr{Complex{R}}, m::Int, n::Int, ld::Int, ::Val{W}) where {R, W}
    V2 = Vec{2W, R}; q = sqrt(sqrt(floatmin(R)))
    lo = V2(floatmin(R) / q / eps(R)); hi = V2(floatmax(R) * q / 64)
    mrow = Vec{2W, Int}(ntuple(identity, Val(2W))) <= 2m
    pr = Ptr{R}(p); ok = true
    for j in 0:(n - 1)
        c = abs(vload(V2, pr + j * ld * 2 * sizeof(R), mrow))
        ok &= any(c >= lo) & all(c <= hi)
    end
    return ok
end
@generated function _zqr_tiny!(p::Ptr{Complex{R}}, m::Int, n::Int, ld::Int, tau::AbstractVector{Complex{R}}, ::Val{W}) where {R, W}
    L = 2W; V2 = Vec{L, R}
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(L - 1))...)
    clane_t = Expr(:tuple, ((l + 1) >> 1 for l in 1:L)...)        # row held by real lane l
    re_t = Expr(:tuple, (isodd(l) for l in 1:L)...)               # the real slot of each pair
    sg_t = Expr(:tuple, (isodd(l) ? -one(R) : one(R) for l in 1:L)...)
    lo = sqrt(floatmin(R)); hi = sqrt(floatmax(R)) / 16
    return quote
        k = min(m, n)
        k == 0 && return nothing
        pr = Ptr{$R}(p); cb = ld * $(2 * sizeof(R)); csz = $(2 * sizeof(R))
        clane = Vec{$L, Int}($clane_t); isre = Vec{$L, Bool}($re_t); sg = $V2($sg_t); z = zero($V2)
        full = m == $W; mrow = clane <= m
        cur = _zq_ld($V2, pr, full, mrow)                          # column `col`, rows 1:m
        for col in 1:k
            pc = pr + (col - 1) * cb
            mt = (clane > col) & mrow                              # rows col+1:m
            x = vifelse(mt, cur, z)
            ar = cur[2col - 1]; ai = cur[2col]
            f = _fold2_cmplx(x * x); ss = f[1] + f[2]
            tot = muladd(ar, ar, muladd(ai, ai, ss))
            nxt = col < n ? _zq_ld($V2, pc + cb, full, mrow) : z   # column col+1
            if !($lo <= tot <= $hi)
                t0 = _zqr_reflect!(p, m, col, ld, csz); tau[col] = t0
                if t0 != zero(Complex{$R})
                    for j in (col + 1):n
                        _zqr_apply1!(p, m, col, j, ld, csz, conj(t0))
                    end
                end
                cur = col < n ? _zq_ld($V2, pc + cb, full, mrow) : z
                continue
            end
            if ss == 0 && ai == 0                                  # H = I, as zlarfg
                tau[col] = zero(Complex{$R}); cur = nxt
                continue
            end
            beta = -copysign(sqrt(tot), ar)
            dr = ar - beta; di = ai                                # α − β; no cancellation in dr
            r = inv(muladd(dr, dr, di * di)); rb = inv(beta)
            xs = shufflevector(x, Val($swp))
            v = muladd(x, $V2(dr * r), xs * ($V2(-di * r) * sg))   # x/(α−β)
            dg = vifelse(isre, $V2(beta), z)
            _zq_st!(vifelse(mt, v, vifelse(clane == col, dg, cur)), pc, full, mrow)   # rows < col keep R
            tau[col] = complex((beta - ar) * rb, -ai * rb)
            q = r * rb; cfr = dr * q; cfi = -di * q                # 1/(β·(α−β))
            u = vifelse(clane == col, vifelse(isre, $V2(dr), $V2(di)), x)
            us = shufflevector(u, Val($swp))
            mh = (clane >= col) & mrow                             # rows col:m
            for j in (col + 1):n
                pj = pr + (j - 1) * cb
                c = j == col + 1 ? nxt : _zq_ld($V2, pj, full, mrow)
                ch = vifelse(mh, c, z)
                pf = _fold2_cmplx(u * ch); qf = _fold2_cmplx(u * shufflevector(ch, Val($swp)))
                wr = pf[1] + pf[2]; wi = qf[1] - qf[2]             # uᴴ·c
                gr = wr * cfr - wi * cfi; gi = wr * cfi + wi * cfr
                cn = muladd(us, $V2(gi) * sg, muladd(u, $V2(gr), ch))
                cn = vifelse(mh, cn, c)
                _zq_st!(cn, pj, full, mrow)
                j == col + 1 && (nxt = cn)
            end
            cur = nxt
        end
        return nothing
    end
end
# Complex unblocked QR panel — LAPACK zgeqr2 + zlarfg. RANK-2 (mirror of the real path): factor columns in
# PAIRS. The two reflectors + the H0→col+1 cross-apply are rank-1; the BULK trailing columns (j≥col+2) get a
# FUSED rank-2 apply (one c-read pass for both dotc's + one read/write pass for the rank-2 axpy) instead of
# two rank-1 sweeps — halving the level-2 trailing traffic. g = v1ᴴ·v0 (once/pair) decouples the 2nd dot.
# Apply uses CONJ(τ) (the zgeqr2 convention — the τ-vs-conj(τ) placement is the bug magnet). Odd tail column /
# trivial reflectors fall back to rank-1. Matches LinearAlgebra.qr reconstruction.
function qr_unblocked!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T <: BlasComplex}
    Base.require_one_based_indexing(A, tau)
    # The pointer panel addresses each column as contiguous memory. Any other layout takes the indexed
    # zgeqr2 (`_geqr2!`, gels.jl), which stores the same LAPACK τ.
    if !_strided1(A)
        _geqr2!(A, tau)
        return true
    end
    m, n = size(A); R = real(T); ld = stride(A, 2); csz = sizeof(T); k = min(m, n)
    if _zqr_tiny_ok(R, m) && GC.@preserve A _zqr_tiny_range(pointer(A), m, n, ld, Val(_vwidth(R)))
        GC.@preserve A _zqr_tiny!(pointer(A), m, n, ld, tau, Val(_vwidth(R)))
        return true
    end
    return _zqr_pairs!(A, tau, m, n, ld, csz, k)
end
# The pair-wise panel described above `qr_unblocked!`, for a matrix with contiguous columns.
function _zqr_pairs!(A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, n::Int, ld::Int, csz::Int, k::Int) where {T <: BlasComplex}
    R = real(T)
    GC.@preserve A begin
        p = pointer(A); col = 1                                   # Ptr{Complex{R}}; SIMD helpers take complex Ptr
        @inbounds while col <= k
            t0 = _zqr_reflect!(p, m, col, ld, csz); tau[col] = t0
            if col + 1 <= k && t0 != zero(T)
                _zqr_apply1!(p, m, col, col + 1, ld, csz, conj(t0))    # H0 → col+1
                t1 = _zqr_reflect!(p, m, col + 1, ld, csz); tau[col + 1] = t1
                if t1 == zero(T)
                    for j in (col + 2):n
                        _zqr_apply1!(p, m, col, j, ld, csz, conj(t0))
                    end
                else
                    tc0 = conj(t0); tc1 = conj(t1)
                    w10 = unsafe_load(p, _clidx(col + 1, col, ld))     # v0[col+1] essential
                    mt2 = m - (col + 1)                               # rows col+2:m
                    v0p = p + ((col - 1) * ld + (col + 1)) * csz      # &A[col+2, col]
                    v1p = p + (col * ld + (col + 1)) * csz            # &A[col+2, col+1]
                    g = w10                                          # g = v1ᴴ·v0 = w10 + Σ conj(v1)·v0
                    mt2 > 0 && (g += _dot_cmplx_simd(mt2, v1p, v0p, R, Val(true)))
                    for j in (col + 2):n                                  # FUSED rank-2 apply
                        cp = p + ((j - 1) * ld + (col + 1)) * csz     # &A[col+2, j]
                        a0 = unsafe_load(p, _clidx(col, j, ld)); a1 = unsafe_load(p, _clidx(col + 1, j, ld))
                        d0 = a0 + conj(w10) * a1; d1 = a1                # heads: d0 += conj(v0[col+1])·C[col+1,j]
                        if mt2 > 0
                            e0, e1 = _qr_dot2c_cmplx(mt2, v0p, v1p, cp, R)
                            d0 += e0; d1 += e1
                        end
                        k0 = -tc0 * d0; k1 = -tc1 * (d1 + k0 * g)
                        unsafe_store!(p, a0 + k0, _clidx(col, j, ld))
                        unsafe_store!(p, muladd(k0, w10, a1) + k1, _clidx(col + 1, j, ld))
                        mt2 > 0 && _qr_axpy2_cmplx!(mt2, real(k0), imag(k0), real(k1), imag(k1), v0p, v1p, cp)
                    end
                end
                col += 2
            else
                for j in (col + 1):n
                    t0 == zero(T) || _zqr_apply1!(p, m, col, j, ld, csz, conj(t0))
                end
                col += 1
            end
        end
    end
    return true
end
# Blocked-QR panel width (real), DERIVED (req#8; was a flat literal 32). The unblocked panel is BLAS-2
# (cost ∝ m·nb²/panel); the blocked trailing update is gemm. The panel wants the SMALLEST nb that keeps
# the trailing gemm efficient, growing as the matrix spills L2 and re-streams from DRAM (sweep ∝ k/nb).
# CRITICAL — the floor keys on REGISTER COUNT, not vector width, because the µarch relationship INVERTS:
# fewer vector registers (AVX2's 16 vs AVX-512's 32) ⇒ a smaller gemm microkernel tile ⇒ the trailing
# update needs a DEEPER panel to amortize it, so nb_floor ∝ 1/_NVREG. Fleet-calibrated scale 256 (=
# measured Zen4 floor 8 · _NVREG 32): Zen4/Zen5 (32 regs) → floor 8, Zen3 (16 regs) → floor 16. Grow one
# floor per L2-overflow of the matrix; cap 32 (µarch-invariant: floor·(_NVREG÷8) = 32 both ISAs — the
# BLAS-2 panel share ≈0.75·nb/n bites there; also = old flat value, so tall/large-m·n caps at 32 = no
# regression, [[pureblas-getrf-campaign]]). MEASURED-VALIDATED Zen4 (8→16→32) + Zen3 (16→24→32),
# formula reproduces both within ~5% (req#8b). Zen5 predicted = Zen4 (same NVREG/vw/L2) — needs confirm.
#
# FLAT nb = 4·_vwidth IS FALSIFIED ON BOTH BOXES — do not re-propose it. Branch `geqrf-nb-derived`
# argued this growth term was a complex-path artifact (the complex trailing larfb rides Karatsuba-3M
# gemm materializing ~3× scratch, relieved ∝ k/nb; the REAL trailing larfb is plain packed gemm with no
# scratch, so L3 should not enter) and proposed a flat 4·_vwidth. Measured 2026-08-06, both boxes
# freq-locked, in plots.jl's `sweep_heavy` regime, 3 rotated rounds with the incumbent duplicated as the
# noise floor (0.0-0.7%). flat/growth, >1 meaning flat is faster:
#     Zen4 (flat=32)   256 0.920 | 512 0.982 | ≥768 formulas COINCIDE (growth caps at 32 = 4·W)
#     Zen3 (flat=16)   256 COINCIDE | 512 1.009 | 768 0.977 | 1024 0.969 | 1536 0.844 | 2048 0.803
#                     4096 0.792 | tall 4096×512 0.935
# So the ramp is worth 8% at Zen4's small end and up to 21% at Zen3's large end; flat's only win is
# Zen3 n=512 at +0.9%. The reason the branch saw the opposite is chronology, not measurement: its tip is
# 2026-07-15 10:33 and it was arguing against the ¼L3-divisor/4×-cap form that picked nb=64/128, which
# `bcd04fd` (15:48) and `a71e9eb` (16:04) replaced the SAME DAY with the L2-divisor/32-cap form above.
# The complex-path root cause it identified is still sound — it is simply already fixed by the cap.
# What remains genuinely unconfirmed is only the SMALL-n end on Zen5 (whether the 8→16 ramp beats a flat
# 32 there, as it does on Zen4), NOT the large-n growth the branch measured.
#
# The ramp is an L2-RESIDENCY criterion in BYTES, so the element width enters as `sizeof(T)` (req#8): a
# `Dual{Tag,Float64,1}` is 16 B and spills L2 at half the m·n a Float64 does. The two-arg form is the
# Float64 ramp every other blocked driver (getrf/sytrd/gehrd/geqp3/band) keys on; unchanged.
@inline _qr_nb(::Type{T}, m::Int, n::Int) where {T} = (
    fl = 256 ÷ _NVREG;
    clamp(fl * cld(m * n * sizeof(T), _L2_BYTES), fl, 32)
)
@inline _qr_nb(m::Int, n::Int) = _qr_nb(Float64, m, n)
# Panel width of the real `geqrf!`. With the matrix coprocessor the trailing update is a product with
# `nb` rows, and a product runs there only from two register tiles in each extent (`_sme_tile_ok`).
# So the ramp of `_qr_nb` starts at `2·_SME_MR` and doubles once when the matrix leaves L2. Under
# `8·_SME_MR` rows or columns too few trailing updates reach the coprocessor, and the `_qr_nb` width stays.
# Without the coprocessor this is `_qr_nb`.
#
# Measured on an Apple M-series part with SME (`_SME_MR` = 16, 20 MiB L2), one thread, time at the
# `_qr_nb` width over time at nb, square n and two rectangles (median of 5 rounds; a second process
# start agrees within 0.05):
#     n       96   100   128   200   256   512  1000  1024  1536  2048  2000x200  200x2000
#     nb=32  1.06  0.98  1.18  1.33  1.63  2.26  2.70  2.82  3.02  2.48    1.17      2.56
#     nb=48  0.92  0.77  0.93  1.05  1.30  1.94  2.43  2.61  2.97  2.60    0.95      2.25
#     nb=64  0.67  0.74  0.83  0.85  1.12  1.70  2.20  2.41  2.87  2.77    0.77      2.29
# 1536² is the largest of these inside L2 and the last where nb = 32 is the fastest.
@inline _geqrf_nb(::Type{T}, m::Int, n::Int) where {T} =
    (_SME_F64 && T === Float64 && min(m, n) >= 8 * _SME_MR) ?
    clamp(2 * _SME_MR * cld(m * n * sizeof(T), _L2_BYTES), 2 * _SME_MR, 4 * _SME_MR) :
    _qr_nb(T, m, n)
# Delayed trailing update (`_geqrf_wyd!`): outer panel width `nbo` and chunk width `cw`.
# PDM: Derived — L3 residency. `_L3_BYTES ÷ (m·sizeof(T))` columns of full height fit L3. The V of
# an outer panel takes a quarter of them and a chunk of the trailing matrix the rest, so a chunk and
# V are in L3 together while every block of the panel is applied to the chunk, and the trailing
# matrix comes from memory once per outer panel.
#
# `_qr_nbo` returns 0, which selects the plain loop,
#   - when the matrix is not larger than `_QR_DELAY_BYTES`, below: little comes from memory then, and the
#     plain loop makes fewer calls;
#   - when the quarter is narrower than three inner widths: every block packs its V twice per chunk,
#     and a chunk under nine inner widths does not pay that back;
#   - for every element type but Float64, the only one measured.
#
# Measured on Zen5 (256-bit datapath, 16 MiB L3, clock locked at 1.99 GHz), one thread, speed of
# `_geqrf_wyd!` relative to the plain loop at nb = 32, as nbo:cw (bench/probes/qr_large_ab.jl):
#     4096²  (quarter = 128 columns)   64:192 1.033 | 128:128 1.025 | 128:256 1.035 | 128:384 1.039
#                                      192:384 1.039 | 256:512 1.035 | 128:512 1.032 | 128:1024 1.004
#     2100²  (249)   64:192 1.005 | 128:384 1.014 | 192:384 1.019 | 128:512 1.019 | 128:1024 1.013
#     3000²  (174)   160:539 1.020         5000²  (104)   96:323 1.009
#     4096×1024 128:384 1.018 | 4096×2048 128:384 1.030 | 2048×8192 256:768 1.059
#     8192×1024  (64)  32:96 0.994 | 64:192 0.994      16384×1024  (32)  32:96 0.966 | 64:192 0.980
#     1000² (fits L3) 128:512 0.997
# The gain goes when panel and chunk together exceed L3 (128:1024 at 4096² is 36 MiB) and is flat in
# the split between the two. The factor three in the second condition is the one number here that
# comes from this table (96 columns gain at 5000², 64 lose at 8192×1024) and not from a cache size.
#
# The start is L3. Where no L3 size is reported, `_L3_BYTES` is the size of L2 and a larger system cache sits
# behind it (Apple silicon, see cpuinfo.jl); the start is twice that value there. Delayed against plain:
#     Zen4 (16 MiB L3)      1500² 1.012 | 1700² 1.020 | 1900² 1.030 | 2048² 1.048 | 2100² 1.035
#     Apple (L2 of 20 MiB)  1700² 0.985 | 2048² 0.994, on six threads 0.956 | 0.963; 3000² 1.42
# PDM: Derived — L3 residency of the matrix. | tune: n/a
const _QR_DELAY_BYTES = _L3_BYTES > _L2_BYTES ? _L3_BYTES : 2 * _L3_BYTES
@inline function _qr_nbo(::Type{T}, m::Int, n::Int, nb::Int) where {T}
    (T === Float64 && m * n * sizeof(T) > _QR_DELAY_BYTES) || return 0
    nbo = ((_L3_BYTES ÷ (m * sizeof(T))) ÷ (4 * nb)) * nb   # req8-ok: the quarter; flat in the table above
    return nbo >= 3 * nb ? nbo : 0                          # req8-ok: measured crossover, table above
end
@inline _qr_cw(::Type{T}, m::Int, nbo::Int, nb::Int) where {T} = max(nb, _L3_BYTES ÷ (m * sizeof(T)) - nbo)
# Unblocked→blocked crossover (real): the SIMD rank-2 unblocked panel beats the blocked WY path only while
# the matrix is TINY (measured n≤32 on Zen4) — blocked-nb is efficient enough to win from n≈48 up. Pinned
# at 32 = the old flat _QR_NB, PRESERVING master's n≤32 unblocked crossover on every µarch (decoupled from
# the now-variable nb). Dim-wise (not m·n) so a tall-skinny front stays unblocked. Kept fixed rather than
# vwidth-scaled: the per-µarch unblocked crossover is unmeasured off Zen4 (a separate minor lever), and a
# vw-scaled 16 would shrink Zen3's proven master range n≤32→16 with no data. ponytail: derive when fleet
# unblocked-crossover data exists; preserving validated behavior beats an unvalidated formula here (req#8b).
# PDM: Literal — unblocked/blocked crossover, unmeasured off Zen4; pinned flat deliberately. tuning.md §4.
const _QR_UNBLK_MAX = 32
# Complex panel width: the unblocked complex panel (SIMD zlarf: dotc+axpy per trailing col) is per-column-
# call-bound, so a narrow panel hands the O(n²k) trailing update to the gating blocked complex gemm sooner.
# Keyed via Preferences per box (Zen4 sweet spot measured).
# PDM: Literal — complex QR panel; the Zen4 sweet spot, keyed per box via Preferences. | tune: candidate
const _QR_NB_C = @load_preference("qr_nb_c", 32)::Int
@inline _fh_qr_nb_c() = (f = _FKR_qr_nb_c[]; f >= 0 ? f : _QR_NB_C)
# `_NARROW_SIMD` asks "is this the AVX2-class complex path?" — a datapath question, and NOT "does
# complex gemm take the 3M route", which it does at every width. Keying the crossover below on the 3M
# route instead moves it from ½·L3 to 2·L2 on AVX-512, against the Zen5 measurement recorded there.
#
# Honest tiering: `_NARROW_SIMD` is a datapath-gated literal, i.e. Measure-tier debt by req#8b. It is
# the predicate the Zen5/Zen3 numbers below were measured against.
const _NARROW_SIMD = _W64 == 4      # AVX2-class complex path — NOT "3M is enabled"
#
# Unblocked→blocked crossover (COMPLEX). The SIMD rank-2 unblocked panel (qr_unblocked!) is BLAS-2 but
# strong — it BEATS the blocked WY path while the matrix stays cache-resident (its O(n³) re-streams hit cache,
# not DRAM). req#8: derive from residency, not a size literal. On the wide-SIMD box (AVX-512)
# unblocked wins to matrix ≈ ½L3 (Zen5: single to n≈700, collapses n≥1536). On the AVX2-complex
# box the BLAS-2 panel is bandwidth-bound AND the chunked blocked path is efficient from small n,
# so unblocked only wins while the matrix is ~L2-resident (≤2·L2 ⇒ Zen3 n≤256; n≥320 must reach blocked).
@inline _zqr_unblk_max(::Type{T}) where {T} = _NARROW_SIMD ? 2 * _L2_BYTES : _L3_BYTES ÷ 2
# Blocked panel width (COMPLEX), derived: the trailing gemm C−=V·W contracts over pb=nb, and once the matrix
# spills cache each panel re-streams the trailing matrix from DRAM (total sweep traffic ∝ k/nb). Grow nb with
# how many times the matrix exceeds ¼L3 so DRAM-sweep bytes stay bounded, capped where the BLAS-2 panel
# share (≈0.75·nb/n) starts to bite. Measured Zen3: 32 (n≤512) → 64 (768) → 96 (1024) → 128 (≥1280), gating
# the whole range (nb=32 dips at n≥896, nb=64 dips at n≈320). Overridable base "qr_nb_c".
# With 8 lanes the cap is 2×: time at nb = 128 over time at nb = 64, one thread, on Zen4 1.06 (n = 1000 and
# 1024) and 1.02 (2048), on Zen5 1.05, 1.05 and 1.03.
# PDM: Literal — the cap is measured per lane count; 2 lanes (Apple) are unmeasured and keep 4×. | tune: candidate
const _QR_NB_C_CAP = _W64 == 8 ? 2 : 4 # req8-ok: measured, see the table above
@inline _zqr_nb(::Type{T}, m::Int, n::Int) where {T} =
    clamp(_fh_qr_nb_c() * cld(m * n * sizeof(T), _L3_BYTES ÷ 4), _fh_qr_nb_c(), _QR_NB_C_CAP * _fh_qr_nb_c())
# Complex blocked-QR workspace: an owned per-task pool (V m×nb, Tm/G nb×nb, Wb nb×n) for ComplexF64 ONLY.
# The pool's element type is fixed, so every other complex type borrows from the arena in `geqrf!`.
const _QR_WS_C = Base.OncePerTask{Base.RefValue{NTuple{4, Matrix{ComplexF64}}}}(
    () -> Ref{NTuple{4, Matrix{ComplexF64}}}(ntuple(_ -> Matrix{ComplexF64}(undef, 0, 0), 4))
)
# Grow-only in each of m, n and nb: the new set keeps the largest extent seen in every dimension, so
# calls that alternate between a tall and a wide matrix stop reallocating after one of each. The loop
# takes `view`s of these buffers and does not read their sizes.
@noinline function _qr_ws_c_grow!(r::Base.RefValue{NTuple{4, Matrix{ComplexF64}}}, m::Int, n::Int, nb::Int)
    V0, _, _, Wb0 = r[]
    m = max(m, size(V0, 1)); nb = max(nb, size(V0, 2)); n = max(n, size(Wb0, 2))
    V = Matrix{ComplexF64}(undef, m, nb); Tm = Matrix{ComplexF64}(undef, nb, nb)
    G = Matrix{ComplexF64}(undef, nb, nb); Wb = Matrix{ComplexF64}(undef, nb, n)
    r[] = (V, Tm, G, Wb)
    return V, Tm, G, Wb
end
@inline function _qr_ws_c(m::Int, n::Int, nb::Int)
    r = _opt(_QR_WS_C)
    V, Tm, G, Wb = r[]
    if size(V, 1) < m || size(V, 2) < nb || size(Tm, 1) < nb || size(Wb, 2) < n
        return _qr_ws_c_grow!(r, m, n, nb)
    end
    return V, Tm, G, Wb
end
# Complex blocked QR (zgeqrf): per nb-panel qr_unblocked! (complex zlarfg), build V + the LAPACK compact-WY
# T (zlarft: T[c,c]=τ, T[1:c-1,c] = T[1:c-1,1:c-1]·(−τ·G[1:c-1,c]), G=VᴴV), then apply the block Qᴴ to the
# trailing: C −= V·(Tᴴ·(Vᴴ·C)) — the two big products via complex gemm ('C' = compile-time conj signs).
@gated ptr function geqrf!(A::AbstractMatrix{T}, tau::AbstractVector{T}; nb::Int = 0) where {T <: BlasComplex}
    Base.require_one_based_indexing(A, tau)
    m, n = size(A); k = min(m, n)
    k == 0 && return A
    length(tau) >= k || throw(DimensionMismatch("geqrf!: length(tau) < min(size(A))"))
    # Single unblocked panel while the matrix is cache-resident (BLAS-2 rank-2 panel beats the blocked WY path
    # there); blocked only once re-streaming would spill to DRAM. Subsumes the tiny k≤nb case (no workspace).
    # A layout the pointer panel cannot address is factored unblocked as a whole.
    # ponytail: unblocked for such views; stage through the arena if a row-stepped view is ever perf-gated.
    if m * n * sizeof(T) <= _zqr_unblk_max(T) || !_strided1(A)
        qr_unblocked!(view(A, 1:m, 1:n), view(tau, 1:k)); return A
    end
    nb = clamp(nb > 0 ? nb : _zqr_nb(T, m, n), 1, k)
    if T === ComplexF64
        V, Tm, G, Wb = _qr_ws_c(m, n, nb)
        _zgeqrf_wy!(A, tau, m, n, k, nb, V, Tm, G, Wb)
    else
        @scope arn begin
            V = borrow!(arn, T, m, nb); Tm = borrow!(arn, T, nb, nb); G = borrow!(arn, T, nb, nb)
            Wb = borrow!(arn, T, nb, n)
            _zgeqrf_wy!(A, tau, m, n, k, nb, V, Tm, G, Wb)
        end
    end
    return A
end

# The complex blocked compact-WY loop over a supplied workspace: `V` m×nb, `Tm`/`G` nb×nb, `Wb` nb×n,
# all with element type `T`.
@inline function _zgeqrf_wy!(
        A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, n::Int, k::Int, nb::Int, V, Tm, G, Wb
    ) where {T <: BlasComplex}
    pc = 1
    @inbounds while pc <= k
        pb = min(nb, k - pc + 1)
        qr_unblocked!(view(A, pc:m, pc:(pc + pb - 1)), view(tau, pc:(pc + pb - 1)))
        jt0 = pc + pb
        if jt0 <= n
            mp = m - pc + 1; nt = n - jt0 + 1
            Vv = view(V, 1:mp, 1:pb)
            for c in 1:pb, i in 1:mp
                Vv[i, c] = i == c ? one(T) : (i > c ? A[pc + i - 1, pc + c - 1] : zero(T))
            end
            Gv = view(G, 1:pb, 1:pb)
            herk!(Gv, Vv; uplo = 'U', trans = 'C', alpha = true, beta = false)  # G = Vᴴ V (upper only —
            # dlarft reads Gv[kk,c], kk<c; half flops)
            Tv = view(Tm, 1:pb, 1:pb)                                       # LAPACK zlarft T
            for c in 1:pb
                τc = tau[pc + c - 1]; Tv[c, c] = τc
                for r in 1:(c - 1)                                              # T[r,c] = Σ_{kk≥r} T[r,kk]·(−τc·G[kk,c])
                    s = zero(T)
                    # `s += a*b`, NOT muladd(a,b,s): the explicit complex Base.muladd(::Complex,::Complex,::Complex)
                    # is un-devirtualizable by juliac's --trim verifier when the c/z (ComplexF32/F64) instances
                    # union-merge (reachability-limit union-split via cgeqrt/cgels/cggev). mul+add avoids it.
                    for kk in r:(c - 1)
                        s += Tv[r, kk] * (-τc * Gv[kk, c])
                    end
                    Tv[r, c] = s
                end
            end
            # nc-CHUNK the trailing update over columns. The two trailing complex gemms route through
            # Karatsuba-3M, which materializes O(mp·nt) real split/product scratch (~3× the
            # trailing matrix) — for nt≈mp≈n that spills L3 exactly when the matrix ITSELF fits L3 (the Zen3
            # n≈768–1100 dip band). Chunking columns bounds that scratch to ≤½L3 AND fuses each Cj's V·W downdate
            # while its Vᴴ·C is still L3-hot (read+write once vs ~5–6 matrix passes).
            # req#8: ncb from the 3M live-set residency ≤ ½·L3,
            # live set ≈ (sizeof(T) + 3·sizeof(real(T)))·mp·ncb (C chunk + its real split/product buffers).
            #
            # The chunking is the right shape on every width by the argument above, but it is MEASURED
            # only on AVX2 (Zen3); zgeqrf on AVX-512 (Zen4/Zen5) has not been gated with it.
            ncb = clamp(((_L3_BYTES ÷ 2) ÷ ((sizeof(T) + 3 * sizeof(real(T))) * mp)) & ~7, min(4 * _CNR, nt), nt)
            jj = jt0
            while jj <= n
                cw = min(ncb, n - jj + 1)
                Cj = view(A, pc:m, jj:(jj + cw - 1))
                Wv = view(Wb, 1:pb, 1:cw); gemm!(Wv, Vv, Cj; transA = 'C', alpha = true, beta = false)  # W = Vᴴ Cj
                trmm!(Wv, Tv; side = 'L', uplo = 'U', transA = 'C')        # W := Tᴴ W (SIMD trmm)
                gemm!(Cj, Vv, Wv; alpha = -1, beta = true)                 # Cj −= V·(Tᴴ W)
                jj += cw
            end
        end
        pc += pb
    end
    return nothing
end
@gated function geqrf!(A::StridedMatrix{T}) where {T <: BlasComplex}
    Base.require_one_based_indexing(A)
    tau = Vector{T}(undef, min(size(A)...))
    geqrf!(A, tau)
    return A, tau
end

# Blocked compact-WY QR. Reduce each nb-panel (qr_unblocked!), build V (unit-lower-trapezoid) + the
# compact-WY T (dlarft), then apply Qᵀ to the trailing block: C −= V·(Tᵀ·(Vᵀ·C)) — the two big gemms via
# PureBLAS's cache-blocked gemm! (VᵀV and the trailing get gemm; Y=TᵀW is tiny → scalar).
# Cached blocked-QR workspace (V m×nb, Tm/G nb×nb, Wb nb×n) — a fresh per-call alloc of these
# dominated geqrf at n=32–64. Regrown on demand; single-thread (like the other L3/LAPACK scratches).
const _QR_WS = Base.OncePerTask{Base.RefValue{NTuple{4, Matrix{Float64}}}}(
    () -> Ref{NTuple{4, Matrix{Float64}}}(ntuple(_ -> Matrix{Float64}(undef, 0, 0), 4))
)
# Grow-only in each of m, n and nb: the new set keeps the largest extent seen in every dimension, so
# calls that alternate between a tall and a wide matrix stop reallocating after one of each. The loop
# takes `view`s of these buffers and does not read their sizes.
@noinline function _qr_ws_grow!(r::Base.RefValue{NTuple{4, Matrix{Float64}}}, m::Int, n::Int, nb::Int)
    V0, _, _, Wb0 = r[]
    m = max(m, size(V0, 1)); nb = max(nb, size(V0, 2)); n = max(n, size(Wb0, 2))
    V = Matrix{Float64}(undef, m, nb); Tm = Matrix{Float64}(undef, nb, nb)
    G = Matrix{Float64}(undef, nb, nb); Wb = Matrix{Float64}(undef, nb, n)
    r[] = (V, Tm, G, Wb)
    return V, Tm, G, Wb
end
@inline function _qr_ws(m::Int, n::Int, nb::Int)
    r = _opt(_QR_WS)
    V, Tm, G, Wb = r[]
    if size(V, 1) < m || size(V, 2) < nb || size(Tm, 1) < nb || size(Wb, 2) < n
        return _qr_ws_grow!(r, m, n, nb)
    end
    return V, Tm, G, Wb
end
@inline _qr_ws(::Type{Float64}, m::Int, n::Int, nb::Int) = _qr_ws(m, n, nb)
# Any other real T (Float32, Dual, BigFloat, …) has no owned pool — the GKH pool is one Ref per CONCRETE type
# and this signature is open — and BORROWS its workspace from the arena inside `geqrf!` instead. The per-call
# `Matrix{T}` workspace that used to live here was the one allocating LAPACK bang entry (18 736 B per dual
# `geqrf!` at n=64); "O(m·nb) against an O(m·n·k) factorization" is exactly the rationalisation the
# no-allocation rule forbids.
# GENERIC UNBLOCKED QR (LAPACK dgeqr2) for any `T <: Real` that is not Float64 — req#3, so a
# ForwardDiff.Dual matrix can reach QR at all. The Float64 `qr_unblocked!` above is a pointer/SIMD
# kernel with no generic path, so this is a separate implementation rather than a widened signature —
# but it is assembly, not invention: both primitives it needs are ALREADY generic over `T<:Real`.
#   * `_larfg!` (svd.jl) returns `(β, τ)`, leaves `x[1]` at α and writes the essential `v` into `x[2:]`.
#   * `_house_left!` (svd.jl) applies `H = I − τ·v·vᵀ` from the left and treats `v[1] ≡ 1` IMPLICITLY,
#     so the column view is passed whole and `x[1]`'s actual value is ignored. Its own comment records
#     that its scalar arm exists for "non-BlasReal T (Dual/AD, req: the scalar path stays
#     differentiable)" — this is the caller that makes that arm reachable for QR.
# This is the PANEL of the blocked driver below (generic over `T<:Real` since 2026-09-13 — before that
# every non-Float64 real ran this unblocked for the whole matrix, and a Dual geqrf was 0.45× generic at
# n=256 while every other dual factorization amortised a BLAS-3 trailing update; docs/src/dual_lp.md §3).
# ⚠ THIS FILE'S `tau` IS THE **faer** CONVENTION, NOT LAPACK'S. The Float64 path stores τ_f such that
#   H = I − v·vᵀ / τ_f      with  τ_f = Inf  meaning "identity, column already zero"
# whereas `_larfg!` (svd.jl, shared with gebrd/geqlf) returns LAPACK's τ_L with
#   H = I − τ_L·v·vᵀ        with  τ_L = 0    meaning identity.
# They are reciprocals: τ_f = 1/τ_L, and τ_L = 0 ↔ τ_f = Inf. `test/lapack_tests.jl`'s `recon` states
# the faer form explicitly, and `bench`'s own consumers read it that way.
#
# STORING LAPACK τ HERE WOULD MAKE THE CONVENTION DEPEND ON THE ELEMENT TYPE — Float64 faer, everything
# else LAPACK — which is the invisible-landmine class that got the faer-τ/orgqr mismatch retracted in
# `4b5454c`. So: APPLY with τ_L (what `_house_left!` wants) and STORE 1/τ_L (what every geqrf consumer
# in this repo reads).
function qr_unblocked!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T <: Real}
    Base.require_one_based_indexing(A, tau)
    return _qr_unblocked_generic!(A, tau)
end
# The indexed panel. Also the Float64 panel for a layout the pointer kernel cannot address.
function _qr_unblocked_generic!(A::AbstractMatrix{T}, tau::AbstractVector{T}) where {T <: Real}
    m, n = size(A); k = min(m, n)
    @inbounds for i in 1:k
        β, τL = _larfg!(view(A, i:m, i))
        _larfg_chk(:geqrf!, :column, i, τL, view(A, i:m, i))    # R[i,i] = ±‖column‖ has no derivative at 0
        i < n && _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), τL)
        tau[i] = _valzero(τL) ? convert(T, Inf) : one(T) / τL   # faer τ; Inf ⇒ identity reflector
        A[i, i] = β
    end
    return A
end

# ONE blocked driver for every `T<:Real` (req#3). Float64 gets the SIMD rank-2 panel + the owned workspace;
# any other real gets the generic panel above and a per-call workspace, and its
# trailing update goes through `syrk!`/`trmm!`/`gemm!` — which on a `Dual` are the planar real-kernel
# compositions of dual_l3.md, so a dual QR rides the same BLAS-3 amortisation as potrf/getrf.
@gated ptr function geqrf!(A::AbstractMatrix{T}, tau::AbstractVector{T}; nb::Int = 0, nbo::Int = -1) where {T <: Real}
    Base.require_one_based_indexing(A, tau)
    m, n = size(A); k = min(m, n)
    k == 0 && return A
    length(tau) >= k || throw(DimensionMismatch("geqrf!: length(tau) < min(size(A))"))
    # Tiny matrix → single unblocked panel (BLAS-2 rank-2 beats the blocked WY path there; no workspace).
    # A layout without contiguous columns is also factored unblocked, by the indexed panel.
    # ponytail: unblocked for such views; stage through the arena if a row-stepped view is ever perf-gated.
    if (k <= _QR_UNBLK_MAX && n <= _QR_UNBLK_MAX) || !_strided1(A)
        qr_unblocked!(view(A, 1:m, 1:n), view(tau, 1:k))
        return A
    end
    nb = clamp(nb > 0 ? nb : _geqrf_nb(T, m, n), 1, k)  # nb>0 = caller override (tuning); else derive
    # Outer panel width of the delayed update; 0 selects the plain loop. nbo ≥ 0 = caller override.
    nbo = nbo >= 0 ? nbo : _qr_nbo(T, m, n, nb)
    nbo > 0 && return _geqrf_delayed!(A, tau, m, n, k, nb, clamp(nbo, nb, k))
    if T === Float64                                  # the owned GKH pool
        V, Tm, G, Wb = _qr_ws(m, n, nb)
        _geqrf_wy!(A, tau, m, n, k, nb, V, Tm, G, Wb)
    else
        # Every other T borrows from the arena (arena.jl): a `!` routine must not allocate.
        @scope arn begin
            V = borrow!(arn, T, m, nb); Tm = borrow!(arn, T, nb, nb); G = borrow!(arn, T, nb, nb)
            Wb = borrow!(arn, T, nb, n)
            _geqrf_wy!(A, tau, m, n, k, nb, V, Tm, G, Wb)
        end
    end
    return A
end

# Workspace and call of the delayed update. `@noinline`: with this arena scope inside `geqrf!` the
# plain loop measured 1 % slower at n ≤ 128 (bench/probes/qr_small_ab.jl).
@noinline function _geqrf_delayed!(
        A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, n::Int, k::Int, nb::Int, nbo::Int
    ) where {T <: Real}
    cw = _qr_cw(T, m, nbo, nb)
    @scope arn begin
        V = borrow!(arn, T, m, nbo, _offway_ld(m, T)); Tm = borrow!(arn, T, nb, nbo)
        G = borrow!(arn, T, nb, nb); Wb = borrow!(arn, T, nb, max(nbo, cw))
        _geqrf_wyd!(A, tau, m, n, k, nbo, nb, cw, V, Tm, G, Wb)
    end
    return A
end

# The blocked compact-WY loop over a supplied workspace: `V` m×nb, `Tm`/`G` nb×nb, `Wb` nb×n.
# `@inline` so the Float64 instantiation compiles to the same body it had when this loop sat in
# `geqrf!` itself.
@inline function _geqrf_wy!(
        A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, n::Int, k::Int, nb::Int, V, Tm, G, Wb
    ) where {T <: Real}
    pc = 1
    @inbounds while pc <= k
        pb = min(nb, k - pc + 1)
        qr_unblocked!(view(A, pc:m, pc:(pc + pb - 1)), view(tau, pc:(pc + pb - 1)))
        jt0 = pc + pb
        if jt0 <= n
            mp = m - pc + 1; nt = n - jt0 + 1
            Vv = view(V, 1:mp, 1:pb)
            for c in 1:pb, i in 1:mp
                Vv[i, c] = i == c ? one(T) : (i > c ? A[pc + i - 1, pc + c - 1] : zero(T))
            end
            Gv = view(G, 1:pb, 1:pb)
            syrk!(Gv, Vv; uplo = 'U', trans = 'T', alpha = true, beta = false)  # G = Vᵀ V (upper only — dlarft
            # reads Gv[kk,c], kk<c; half the flops)
            Tv = view(Tm, 1:pb, 1:pb)                                       # compact-WY T (dlarft), λ=1/τ
            for c in 1:pb
                tc = tau[pc + c - 1]; λ = isfinite(tc) ? one(T) / tc : zero(T)
                Tv[c, c] = λ
                for r in 1:(c - 1)
                    s = zero(T)
                    for kk in r:(c - 1)
                        s = muladd(Tv[r, kk], Gv[kk, c], s)
                    end
                    Tv[r, c] = -λ * s
                end
            end
            C = view(A, pc:m, jt0:n)
            Wv = view(Wb, 1:pb, 1:nt)
            # W = Vᵀ·C THROUGH `gemm!`, UNCONDITIONALLY, AND IT IS THE DOMINANT PHASE. This used to
            # route a prebuilt Vᵀ into `_gemm_unpacked!` for most shapes, on a measured µarch split:
            # the packed transA skinny gemm was recorded collapsing at large mp (16-28 GF against
            # unpacked 30-42). That gemm has since moved — it now measures 46-53 GF/s serially, which
            # is 0.90-1.0x of unpacked — so the premise the split rested on no longer holds, while the
            # cost of the split does: `_gemm_unpacked!` has NO pool path, and at six workers this phase
            # was 82-86% of geqrf's threaded wall time and never threaded. Amdahl on a 0.78 serial
            # fraction gives exactly the 1.6x self-speedup observed flat from n=512 to 4096.
            #
            # Measured, Zen4, six workers, controlled A/B in one process: 20.15 -> 9.60 ms at n=1024
            # (2.10x), 156.6 -> 62.5 at 2048 (2.51x), 1267 -> 495 at 4096 (2.56x), self-speedup to
            # 3.3-4.0x. Serial cost 1.00x at 1024 and 0.97x at 2048, against cached serial margins of
            # 1.181 and 1.394, so no serial cell flips.
            #
            # UNCONDITIONAL IS A req#11 REQUIREMENT, not a simplification: routing by thread count
            # would make a one-thread call and a six-thread call take different kernels, and they do
            # not agree bit for bit. This way they take the same one.
            gemm!(Wv, Vv, C; transA = 'T', alpha = true, beta = false)
            trmm!(Wv, Tv; side = 'L', uplo = 'U', transA = 'T')            # W := Tᵀ W (was a scalar latency-bound
            # triple loop — SIMD trmm instead)
            gemm!(C, Vv, Wv; alpha = -1, beta = true)                     # C −= V·(Tᵀ W)
        end
        pc += pb
    end
    return nothing
end

# Blocked loop with a delayed trailing update, for a matrix that does not fit the cache.
#
# The columns are taken in outer panels of `nbo`. Inside a panel every `nb`-block is factored and
# applied to the rest of the panel at once, and its V and T are kept. The columns
# right of the panel are then updated in chunks of `cw` columns: each chunk receives all blocks of
# the panel, one after the other, before the next chunk is touched. A chunk and the panel's V fit
# the cache together, so the trailing matrix comes from memory once per `nbo` columns; applied block
# by block over its whole width it would come three times per `nb` columns.
#
# Every element still receives the same block reflectors in the same order. `cw` and `nbo` are
# functions of the shape alone, so the result does not depend on the thread count.
#
# Workspace: `V` m×nbo (block `i` of a panel occupies its own columns, from its first row down),
# `Tm` nb×nbo (one T per block, side by side), `G` nb×nb, `Wb` nb×max(nbo, cw).
#
# Factoring a wide panel by narrow blocks before one sweep of the trailing matrix follows faer
# 0.24.4's `qr_in_place_blocked`, which does it by recursion. The update here is this file's own
# compact-WY step, applied chunk by chunk.
function _geqrf_wyd!(
        A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, n::Int, k::Int, nbo::Int, nb::Int,
        cw::Int, V, Tm, G, Wb
    ) where {T <: Real}
    pc = 1
    while pc <= k
        je = pc + min(nbo, k - pc + 1) - 1                 # last column of this outer panel
        q = pc
        while q <= je
            pb = min(nb, je - q + 1); o = q - pc
            qr_unblocked!(view(A, q:m, q:(q + pb - 1)), view(tau, q:(q + pb - 1)))
            if q + pb <= n
                Vv = view(V, (o + 1):(m - pc + 1), (o + 1):(o + pb)); Tv = view(Tm, 1:pb, (o + 1):(o + pb))
                _qr_wy_vt!(A, tau, m, q, pb, Vv, Tv, view(G, 1:pb, 1:pb))
                q + pb <= je && _qr_wy_apply!(A, m, q, q + pb, je, Vv, Tv, Wb)
            end
            q += pb
        end
        j = je + 1
        while j <= n
            j2 = min(n, j + cw - 1)
            q = pc
            while q <= je
                pb = min(nb, je - q + 1); o = q - pc
                _qr_wy_apply!(
                    A, m, q, j, j2, view(V, (o + 1):(m - pc + 1), (o + 1):(o + pb)),
                    view(Tm, 1:pb, (o + 1):(o + pb)), Wb
                )
                q += pb
            end
            j = j2 + 1
        end
        pc = je + 1
    end
    return nothing
end

# V and T of the factored panel A[pc:m, pc:pc+pb-1]: `Vv` (m-pc+1 × pb) becomes the unit lower
# trapezoid copy of the panel, `Tv` (pb×pb) the compact-WY T (dlarft, λ = 1/τ). `Gv` is pb×pb scratch.
@inline function _qr_wy_vt!(
        A::AbstractMatrix{T}, tau::AbstractVector{T}, m::Int, pc::Int, pb::Int, Vv, Tv, Gv
    ) where {T <: Real}
    mp = m - pc + 1
    @inbounds for c in 1:pb
        for i in 1:(c - 1)
            Vv[i, c] = zero(T)
        end
        Vv[c, c] = one(T)
        for i in (c + 1):mp
            Vv[i, c] = A[pc + i - 1, pc + c - 1]
        end
    end
    syrk!(Gv, Vv; uplo = 'U', trans = 'T', alpha = true, beta = false)  # G = Vᵀ V; only the upper triangle is read
    # T[1:c-1, c] = −λ_c · T[1:c-1, 1:c-1] · G[1:c-1, c], accumulated one column of T at a time so the
    # inner loop runs down contiguous memory.
    @inbounds for c in 1:pb
        tc = tau[pc + c - 1]; λ = isfinite(tc) ? one(T) / tc : zero(T)
        for r in 1:(c - 1)
            Tv[r, c] = zero(T)
        end
        for kk in 1:(c - 1)
            g = Gv[kk, c]
            @simd for r in 1:kk
                Tv[r, c] = muladd(Tv[r, kk], g, Tv[r, c])
            end
        end
        for r in 1:(c - 1)
            Tv[r, c] *= -λ
        end
        Tv[c, c] = λ
    end
    return nothing
end

# C −= V·(Tᵀ·(Vᵀ·C)) for C = A[pc:m, j1:j2], with `Vv` and `Tv` from `_qr_wy_vt!` for the panel that
# starts at (pc, pc). `Wb` is scratch with at least size(Tv, 1) rows and j2-j1+1 columns.
@inline function _qr_wy_apply!(
        A::AbstractMatrix{T}, m::Int, pc::Int, j1::Int, j2::Int, Vv, Tv, Wb
    ) where {T <: Real}
    C = view(A, pc:m, j1:j2)
    Wv = view(Wb, 1:size(Tv, 1), 1:(j2 - j1 + 1))
    # W = Vᵀ·C goes through `gemm!` for every shape and thread count: a route chosen by thread count
    # would make a one-thread call and a six-thread call take different kernels, which do not agree
    # bit for bit.
    gemm!(Wv, Vv, C; transA = 'T', alpha = true, beta = false)
    trmm!(Wv, Tv; side = 'L', uplo = 'U', transA = 'T')            # W := Tᵀ W
    gemm!(C, Vv, Wv; alpha = -1, beta = true)                     # C −= V·(Tᵀ W)
    return nothing
end

# Convenience: allocate tau, return (A overwritten with R + reflectors, tau).
@gated ptr function geqrf!(A::AbstractMatrix{T}) where {T <: Real}
    Base.require_one_based_indexing(A)
    tau = Vector{T}(undef, min(size(A)...))
    geqrf!(A, tau)
    return A, tau
end

"""
    geqrf_tau_lapack!(tau) -> tau

Convert real `geqrf!`'s τ in place from the faer convention (`H = I − v·vᵀ/τ`, `Inf` ⇒ identity) to
LAPACK's (`H = I − τ·v·vᵀ`, `0` ⇒ identity), which is what [`orgqr!`] and [`ormqr!`] take. The two
are reciprocals. A no-op on complex τ, which `geqrf!` already stores in LAPACK form.
"""
function geqrf_tau_lapack!(tau::AbstractVector{T}) where {T <: Real}
    Base.require_one_based_indexing(tau)
    @inbounds for i in eachindex(tau)
        t = tau[i]
        tau[i] = (isfinite(t) && !iszero(t)) ? one(T) / t : zero(T)
    end
    return tau
end
function geqrf_tau_lapack!(tau::AbstractVector{<:Complex})
    Base.require_one_based_indexing(tau)
    return tau
end

# ── Argument checks shared by the apply-Q routines (ormqr/ormlq/ormql/ormrq/ormrz and the unm* names) ──
# Their loops index under `@inbounds`, so every size they rely on is checked here, before the first write.
@noinline _throw_orm_dim(op::Symbol, what::String, got::Int, bound::String, lim::Int) =
    throw(DimensionMismatch(lazy"$op: $what = $got exceeds $bound = $lim"))
@noinline _throw_orm_eq(op::Symbol, what::String, got::Int, nq::Int) =
    throw(DimensionMismatch(lazy"$op: $what = $got must equal the order of Q, $nq (rows of C for side='L', columns for 'R')"))
@noinline _throw_orm_ctrans(op::Symbol) =
    throw(ArgumentError(lazy"$op: trans='T' is not valid for a complex element type; use 'C'"))
# `side` is 'L' or 'R'. `trans` is 'N', 'T' or 'C'; on a real type 'T' and 'C' are the same operation, on a
# complex type only 'N' and 'C' exist. The public entries uppercase the letters before this check.
@inline function _orm_chars(op::Symbol, side::Char, trans::Char, ::Type{T}) where {T}
    (side == 'L' || side == 'R') || _throw_side_lr(op, side)
    (trans == 'N' || trans == 'T' || trans == 'C') || _throw_trans_ntc(op, trans)
    (T <: Complex && trans == 'T') && _throw_orm_ctrans(op)
    return nothing
end

# ── orgqr / ungqr — form Q from geqrf reflectors (LAPACK dorg2r/zung2r, unblocked) ─────────────────────
# A (m×n, m≥n on entry) holds the geqrf reflectors (standard LAPACK τ — the C-ABI dgeqrf_64_ shim already
# converts faer's stored 1/τ back to this convention). `k` reflectors H(1)…H(k) are used (k≤n≤m); on exit
# the first n columns of A hold Q's first n columns (orthonormal). Reuses `_house_left!`/`_larfg!`'s
# convention exactly as geqp3.jl does (v = view(A,i:m,i); v[1] ignored/implicit-1 by `_house_left!`).
"""
    orgqr!(A, tau, k=length(tau)) -> A    (real)
    ungqr!(A, tau, k=length(tau)) -> A    (complex)

Form `Q` (LAPACK dorgqr/zungqr, unblocked dorg2r/zung2r) from the `k` geqrf reflectors stored in `A`
(standard LAPACK τ convention). Overwrites `A`'s leading `n` columns with `Q`'s leading `n` columns.

⚠ REAL `geqrf!` DOES NOT RETURN THIS τ. It stores faer's `1/τ`; pass it through [`geqrf_tau_lapack!`]
first. Complex `geqrf!` already returns LAPACK τ and needs no conversion.
"""
function orgqr!(A::AbstractMatrix{T}, tau::AbstractVector{T}, k::Int = length(tau)) where {T}
    Base.require_one_based_indexing(A, tau)
    m, n = size(A)
    (0 <= k <= n <= m) || throw(DimensionMismatch("orgqr!: requires k ≤ n ≤ m"))
    k <= length(tau) || _throw_orm_dim(:orgqr!, "k", k, "length(tau)", length(tau))
    # Fail fast on faer's τ rather than returning a NaN Q: LAPACK τ is always finite (0 ⇒ identity),
    # while faer marks an identity reflector with Inf.
    all(isfinite, tau) || _throw_orgqr_tau(:orgqr!, k)
    return _orgqr!(A, tau, k)
end
@noinline _throw_orgqr_tau(::Symbol, ::Int) = throw(
    ArgumentError(
        "orgqr!: τ contains a non-finite entry. Real `geqrf!` stores faer τ (1/τ_LAPACK, Inf ⇒ " *
            "identity); convert it with `geqrf_tau_lapack!(tau)` before calling."
    )
)
# Q on checked arguments: 0 ≤ k ≤ n ≤ m, k ≤ length(tau), tau finite.
function _orgqr!(A::AbstractMatrix{T}, tau::AbstractVector{T}, k::Int) where {T}
    m, n = size(A)
    @inbounds begin
        for j in (k + 1):n
            for l in 1:m
                A[l, j] = zero(T)
            end
            A[j, j] = one(T)
        end
        for i in k:-1:1
            τ = tau[i]
            i < n && _house_left!(view(A, i:m, (i + 1):n), view(A, i:m, i), τ)
            for l in (i + 1):m
                A[l, i] *= -τ
            end
            A[i, i] = one(T) - τ
            for l in 1:(i - 1)
                A[l, i] = zero(T)
            end
        end
    end
    return A
end
const ungqr! = orgqr!

# ── ormqr / unmqr — apply Q (or Qᴴ) from geqrf reflectors (LAPACK dorm2r/zunm2r, unblocked) ────────────
# Q's order (nq) is ALWAYS A's row count (mA), for both side='L' and side='R' (matches LinearAlgebra's own
# ormqr! dimension check: `side=='L' ? m==mA : n==mA`). Reflector i has essential v=A[i:mA,i] (length
# mA-i+1), applied via `_house_left!` (side='L') / `_larf_right!` (side='R', hessenberg.jl).
"""
    ormqr!(side, trans, A, tau, C) -> C    (real: trans ∈ {'N','T'})
    unmqr!(side, trans, A, tau, C) -> C    (complex: trans ∈ {'N','C'})

Apply `Q` (geqrf reflectors in `A`, standard τ) to `C`: side='L' → `C := op(Q)·C`, side='R' → `C :=
C·op(Q)`. `op` = `Q` (trans='N') or `Qᴴ`/`Qᵀ` (trans='C'/'T'). LAPACK dorm2r/zunm2r.
"""
@gated function ormqr!(
        side::Char, trans::Char, A::AbstractMatrix{T}, tau::AbstractVector{T},
        C::AbstractMatrix{T}
    ) where {T}
    Base.require_one_based_indexing(A, tau, C)
    mA = size(A, 1); k = length(tau)
    side = _upper_ascii(side); trans = _upper_ascii(trans)
    _orm_chars(:ormqr!, side, trans, T)
    left = side == 'L'; notran = trans == 'N'
    nq = left ? size(C, 1) : size(C, 2)
    nq == mA || _throw_orm_eq(:ormqr!, "size(A, 1)", mA, nq)
    k <= size(A, 2) || _throw_orm_dim(:ormqr!, "length(tau)", k, "size(A, 2)", size(A, 2))
    k <= nq || _throw_orm_dim(:ormqr!, "length(tau)", k, "the order of Q", nq)
    if (left && !notran) || (!left && notran)
        i1, i2, i3 = 1, k, 1
    else
        i1, i2, i3 = k, 1, -1
    end
    @inbounds begin
        i = i1
        while i3 > 0 ? i <= i2 : i >= i2
            τ = notran ? tau[i] : conj(tau[i])          # conj is a no-op for T<:Real
            v = view(A, i:mA, i)
            if left
                _house_left!(view(C, i:mA, :), v, τ)
            else
                _larf_right!(view(C, :, i:mA), v, τ)
            end
            i += i3
        end
    end
    return C
end
const unmqr! = ormqr!
