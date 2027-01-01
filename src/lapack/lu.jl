# LAPACK LU (getrf) — partial pivoting, blocked right-looking. FROM SCRATCH (BlazingPorts has no LU
# source — only bench data), but the same recipe as the faer ports: a simple panel kernel + PureBLAS's
# gated trsm!/gemm! for the trailing. A = P·L·U (L unit-lower, U upper; ipiv[i] = global row swapped to
# position i, LAPACK convention). Float64. ponytail: generic/AD LU deferred (pivoting is data-dependent).

# PDM: Literal — panel block width; the optimum is not residency-shaped, so no cache formula places it.
const _LU_NB = 48       # blocked panel width base (small nb trims the panel/trsm BLAS-2 cost; large nb fattens
# the rank-nb trailing gemm toward peak). At small n the panel factor dominates → nb=48; at large n the gemm
# dominates → grow nb so k=nb isn't a skinny gemm. req#8 (2026-07-16): fleet nb-sweep (Zen4+Zen3, full nb×n
# grid) shows this is a FLAT, roughly µarch-INVARIANT optimum — NOT a clean cache-residency scale:
#   • FLOOR 48 — VALIDATED: n=256 wants exactly 48 on BOTH boxes (a real dip, nb64 is +2.4% Zen4 / +4.4% Zen3).
#   • SLOPE ÷8 / CAP 128 — VALIDATED: for n≥384 nb∈[96,192] are all within ~1% (flat band); 128 sits in it on
#     both boxes. The curve is parity-BUMPY (multiples of 64 win; e.g. 128,192 beat 168), so it does NOT track
#     a residency formula: the derived `_l1_block(F64,_MR·W)` (=128 Zen4 / 168 Zen3, the A-micropanel ½·L1
#     bound) was FLEET-FALSIFIED — 168 is a trough on Zen3 (+0.4–2.6% vs 128), worse than the literal. The true
#     large-n optimum is 64-aligned + per-µarch (Zen4 256, Zen3 192) — no clean formula hits it, and it's only
#     ~0.5% (Zen4) / ~1.5% (Zen3, n≥1536) above 128. A formula here would add spurious variation (req#8(b)).
# So: measured-validated literals kept. (The old "+4–5% large-n → BLASFEO parity" note stands as the win vs a
# flat nb=48; this sweep confirms 128 is near the flat optimum, not that a bigger derived cap would help.)
_lu_nb(n::Int) = clamp((n ÷ 8) & ~15, _LU_NB, 128)

# Complex getrf panel width. Grows with n so the trailing rank-nb zgemm is compute-bound — measured
# (Zen3): a rank-k zgemm gates only at k≳96 on AVX2 (k=48 → 0.85), so the complex panel must grow faster
# than the real one (÷5 vs ÷8) — and is CAPPED at the complex-gemm kc micropanel `_clu_cap` (== `_CKC` for
# ComplexF64: L1-residency `kc·nr·sizeof(T) ≤ ½L1`, per-T via `_l1_block`), beyond which the trailing zgemm
# re-blocks k internally anyway. Floor keeps the panel lean at small n (the rank-2 panel factor dominates
# there). Reproduces the rank-2-panel nb-sweep optima (Zen3/AVX2): 32@128, 48@256, 96@512, cap@≥1024.
@inline _clu_cap(::Type{T}) where {T <: BlasComplex} = _l1_block(_HW, T, max(_CNR, _CNR_SMALL))
@inline _clu_nb(n::Int, ::Type{T}) where {T <: BlasComplex} = clamp((n ÷ 5) & ~15, 32, _clu_cap(T))

# Panels wider than this recurse (see _getf2_blocked!). The flat rank-1 sweep below rewrites the trailing
# panel once per pivot column → O(pb²·mp) stores (store-bound BLAS-2, ~40% of getrf(256) on AVX2). A
# single split does the cross-half update ONCE via BLAS-3 gemm, halving that store traffic.
# PDM: Literal — store-traffic algorithm switch, invariant of cache size. tuning.md §4.
const _GETF2_BASE = 16   # ≤ this ⇒ store-bound rank-1 sweep; above ⇒ BLAS-3 split. 24→16: +2-4.5% at n=64-384 (less store-bound rank-1 in the cliff zone). req#8: INVARIANT — a store-traffic algorithm-switch crossover (not a cache-residency block), validated-by-gate (getrf gates vs OB+AOCL); the complex sibling `_CGETF2_BASE` is sizeof-derived. Literal retained (a residency formula would add spurious variation; cf. falsified _LU_NB/_TRMM_RPACK derivations).
# Complex base is WIDER than the real one, by the complex/real element-size ratio (=2): the complex base
# is a rank-2 SIMD sweep (already halves the store traffic the recursion's cross-half gemm targets), so the
# BLAS-3 split's benefit shrinks while its cost (skinny-k zgemm/ztrsm cross-updates on a TALL panel) grows,
# pushing the flat/recurse crossover ~2× wider. Measured (Zen3): 32 beats both 16 and 64 for zgetrf 256/
# 1024 (panel 0.91→0.96 at m=1024). Derived from sizeof so cgetf2 (ComplexF32) tracks the same criterion.
const _CGETF2_BASE = _GETF2_BASE * (sizeof(ComplexF64) ÷ sizeof(Float64))   # = 32

# Complex izamax SIMD/scalar crossover — see the measured table at its use site in `_clu_fact1!`.
# PDM: Literal — cost-ratio crossover between two ALGORITHMS (fixed SIMD setup vs per-element scalar
# scan); no cache or ISA quantity to derive from. `max(4W, ...)` keeps the SIMD kernel's OOB-lane
# precondition explicit rather than implied by the constant happening to be large.
# NOTE the single-line spelling: `test/knob_registry.jl` matches `@load_preference("key", …)` with a
# SINGLE-LINE regex, so a wrapped call is silently invisible to the registry that exists to enumerate
# every knob. Keep it on one line.
# PDM: Literal — algorithm cost-ratio crossover (fixed SIMD setup vs per-element scalar scan); µarch-
# INVARIANT (~128 on Zen3/Zen4/Zen5 alike), so no `_vwidth` formula can express it. tuning.md §4.
const _CIAMAX_SIMD_MIN = @load_preference("ciamax_simd_min", max(4 * _vwidth(Float64), 128))::Int   # req8-ok: fleet-measured crossover ~128, table at use site

# Apply the sequential row interchanges recorded in ipiv[ip0+1 : ip0+np] to columns j1:j2 of panel view V,
# LOCAL to V (ipiv holds GLOBAL rows = roff + local). Pivot t swaps V-row (rowbase+t) ↔ V-row (ipiv[ip0+t]
# - roff). Used only inside _getf2_blocked! for the cross-half swaps; the flat base does its own swaps.
@inline function _laswp_local!(V, ipiv, ip0::Int, np::Int, rowbase::Int, j1::Int, j2::Int, roff::Int)
    return @inbounds for t in 1:np
        pos = rowbase + t; r = ipiv[ip0 + t] - roff
        if r != pos
            for j in j1:j2
                V[pos, j], V[r, j] = V[r, j], V[pos, j]
            end
        end
    end
end

# Blocked (recursive) panel LU: split the pb columns once, factor the left half, propagate its pivots to
# the right half, solve U12 = L11⁻¹A12 (trsm) and downdate A22 -= L21·U12 (gemm — the BLAS-3 cross-half
# update that replaces pb1 rank-1 passes), factor the right half, then propagate its pivots to the left
# half. Net result is bit-identical to the flat sweep; only the store traffic is halved. Pivoting is a
# correctness boundary — the two _laswp_local! calls carry the interchanges the flat sweep applied inline.
# dgetf2 scales a column by 1/pivot only when |pivot| ≥ sfmin (floatmin); below that 1/pivot overflows
# and the column is divided instead. The pivot is the column's largest entry, so the quotients stay ≤ 1.
# Complex callers pass |re|+|im| (`_l1v`) rather than the modulus: it costs no hypot, and |re|+|im| ≥
# floatmin still bounds 1/|pivot| by √2/floatmin < floatmax.
@inline _piv_recip_ok(a::AbstractFloat) = a >= floatmin(a)
@inline _piv_recip_ok(a) = true

function _getf2_blocked!(A, mp::Int, pb::Int, roff::Int, ipiv, ioff::Int)
    _base = eltype(A) <: BlasComplex ? _CGETF2_BASE : _GETF2_BASE      # complex base is wider (flat rank-2)
    pb <= _base && return _getf2!(A, mp, pb, roff, ipiv, ioff)         # base: flat rank-1/rank-2 sweep
    pb1 = pb ÷ 2; pb2 = pb - pb1
    info = _getf2_blocked!(view(A, :, 1:pb1), mp, pb1, roff, ipiv, ioff)     # factor left half
    _laswp_local!(A, ipiv, ioff, pb1, 0, pb1 + 1, pb, roff)                  # left pivots → right cols
    trsm!(
        view(A, 1:pb1, (pb1 + 1):pb), view(A, 1:pb1, 1:pb1);
        side = 'L', uplo = 'L', transA = 'N', diag = 'U', alpha = true
    )    # U12 = L11⁻¹ A12
    gemm!(
        view(A, (pb1 + 1):mp, (pb1 + 1):pb), view(A, (pb1 + 1):mp, 1:pb1), view(A, 1:pb1, (pb1 + 1):pb);
        alpha = -1, beta = true
    )                                          # A22 -= L21 U12
    info2 = _getf2_blocked!(view(A, (pb1 + 1):mp, (pb1 + 1):pb), mp - pb1, pb2, roff + pb1, ipiv, ioff + pb1)
    (info == 0 && info2 != 0) && (info = info2)                             # factor right half
    _laswp_local!(A, ipiv, ioff + pb1, pb2, pb1, 1, pb1, roff)              # right pivots → left cols
    return info
end

# Unblocked panel LU with partial pivoting (LAPACK dgetf2) on an mp×pb panel whose rows are global
# (offset roff). Fills ipiv[ioff+1 : ioff+pb] with GLOBAL 1-based pivot rows. Returns the first
# zero-pivot global column. Float64 contiguous-column panel → SIMD via PureBLAS's layer (vectorized
# column scale + rank-1 update over contiguous rows; scalar argmax); else the generic fallback.
# Pivoting is a correctness boundary — do not simplify.
function _getf2!(A, mp::Int, pb::Int, roff::Int, ipiv, ioff::Int)
    _base = eltype(A) <: BlasComplex ? _CGETF2_BASE : _GETF2_BASE            # complex base is wider (rank-2)
    # `_strided1`, NOT the inline `A isa StridedMatrix && stride(A,1)==1`. `StridedMatrix` is a CLOSED
    # union that `PtrMatrix` is not in and cannot join, and `getrf!` is handed a `PtrMatrix` by every
    # C-ABI entry — `{s,d,c,z}getrf_64_`, `dgesv_64_`, and gesvx.jl's shim — while `_getrf_core!` slices
    # this panel out of it with a `(range, range)` view, which stays a `PtrMatrix`. All THREE gates below
    # failed together for those callers, so the panel fell past the BLAS-3 split AND both SIMD kernels to
    # the scalar tail underneath: scalar argmax, scalar row swap, scalar column scale, on every Mode-1 /
    # LBT `getrf`. Nothing failed and no gate cell moved, because the sweep never calls through the
    # pointer container. See kb `strided-gates-drop-pointer-operands-to-scalar`.
    if pb > _base && _strided1(A) &&                                          # wide → BLAS-3 split (generic:
            (eltype(A) === Float64 || eltype(A) <: BlasComplex)               # rides trsm!/gemm!, incl. complex)
        return _getf2_blocked!(A, mp, pb, roff, ipiv, ioff)
    end
    if _strided1(A) && eltype(A) === Float64
        return GC.@preserve A _getf2_simd!(pointer(A), stride(A, 2), mp, pb, roff, ipiv, ioff)
    end
    if _strided1(A) && eltype(A) <: BlasComplex
        return GC.@preserve A _cgetf2_simd!(pointer(A), stride(A, 2), mp, pb, roff, ipiv, ioff)
    end
    info = 0
    @inbounds for jl in 1:pb
        # The largest magnitude in column jl, rows jl:mp, by value: comparing Dual numbers would let the
        # partials break a tie, and the pivots would depend on the seed.
        piv = jl; pmax = _l1v(A[jl, jl])
        for il in (jl + 1):mp
            a = _l1v(A[il, jl]); a > pmax && (pmax = a; piv = il)
        end
        ipiv[ioff + jl] = roff + piv
        if !_valzero(A[piv, jl])                          # judged on the value: see `_valzero` (core.jl)
            if piv != jl                                # swap rows jl ↔ piv across the panel
                for jc in 1:pb
                    A[jl, jc], A[piv, jc] = A[piv, jc], A[jl, jc]
                end
            end
            # `one(eltype(A))`, not `1.0` — this tail is the path a Dual/BigFloat matrix takes, and a
            # Float64 literal here would silently narrow the reciprocal before the multiply below.
            if _piv_recip_ok(_l1v(A[jl, jl]))
                d = one(eltype(A)) / A[jl, jl]
                for il in (jl + 1):mp
                    A[il, jl] *= d
                end     # scale column below the diagonal
            else
                for il in (jl + 1):mp
                    A[il, jl] /= A[jl, jl]
                end
            end
        elseif info == 0
            info = roff + jl
        end
        for jc in (jl + 1):pb                             # rank-1 update of the panel trailing
            ajc = A[jl, jc]
            for il in (jl + 1):mp
                A[il, jc] -= A[il, jl] * ajc
            end
        end
    end
    return info
end

const _LU_IOFF = Vec{_CHOLW, Int}(ntuple(k -> k - 1, _CHOLW))    # lane row offsets for the SIMD idamax

# SIMD partial-pivot argmax: index of max |·| over rows jl:mp of column jl (LAPACK: first max on ties).
@inline function _idamax_col(p::Ptr{Float64}, ld::Int, mp::Int, jl::Int)
    vm = _CVF(-1.0); vi = Vec{_CHOLW, Int}(jl); i = jl
    @inbounds while i + _CHOLW - 1 <= mp
        v = abs(vload(_CVF, _cvptr(p, i, jl, ld))); idx = _LU_IOFF + Vec{_CHOLW, Int}(i)
        gt = v > vm; vm = vifelse(gt, v, vm); vi = vifelse(gt, idx, vi); i += _CHOLW
    end
    m = -1.0; piv = jl
    @inbounds for l in 1:_CHOLW
        (vm[l] > m) && (m = vm[l]; piv = vi[l])
    end   # lane reduce (first max)
    @inbounds while i <= mp
        a = abs(unsafe_load(p, _clidx(i, jl, ld))); a > m && (m = a; piv = i); i += 1
    end
    return piv
end

# factor column jl: SIMD argmax + swap rows jl↔piv across the whole panel + scale below diagonal. Returns
# true on a zero pivot. Pivoting is a correctness boundary — do not simplify.
@inline function _lu_fact1!(p::Ptr{Float64}, ld::Int, mp::Int, jl::Int, pb::Int, roff::Int, ipiv, ioff::Int)
    piv = _idamax_col(p, ld, mp, jl); ipiv[ioff + jl] = roff + piv
    zero_piv = unsafe_load(p, _clidx(piv, jl, ld)) == 0.0
    @inbounds if piv != jl
        for c in 1:pb
            a = unsafe_load(p, _clidx(jl, c, ld))
            unsafe_store!(p, unsafe_load(p, _clidx(piv, c, ld)), _clidx(jl, c, ld)); unsafe_store!(p, a, _clidx(piv, c, ld))
        end
    end
    @inbounds if !zero_piv && !_piv_recip_ok(abs(unsafe_load(p, _clidx(jl, jl, ld))))
        d = unsafe_load(p, _clidx(jl, jl, ld))
        for i in (jl + 1):mp
            unsafe_store!(p, unsafe_load(p, _clidx(i, jl, ld)) / d, _clidx(i, jl, ld))
        end
    elseif !zero_piv
        invd = 1.0 / unsafe_load(p, _clidx(jl, jl, ld)); vinv = _CVF(invd); i = jl + 1
        while i + _CHOLW - 1 <= mp
            b = _cvptr(p, i, jl, ld); vstore(vload(_CVF, b) * vinv, b); i += _CHOLW
        end
        while i <= mp
            unsafe_store!(p, unsafe_load(p, _clidx(i, jl, ld)) * invd, _clidx(i, jl, ld)); i += 1
        end
    end
    return zero_piv
end

# SIMD panel (Float64) — RANK-2 blocked with SIMD idamax. Bit-identical pivots/result to the flat rank-1
# sweep, but the trailing update touches each element ONCE per 2 columns (the rank-1 sweep is store-bound
# BLAS-2, ~40% of getrf(256)) and the pivot argmax is vectorized (was ~30% scalar). Measured +48–82% on the
# base (Zen3). Columns processed in pairs: factor jl, update col jl+1 by jl, factor jl+1, then one fused
# rank-2 update of the trailing (with the U[jl+1,·] row correction). Pivoting is a correctness boundary.
function _getf2_simd!(p::Ptr{Float64}, ld::Int, mp::Int, pb::Int, roff::Int, ipiv, ioff::Int)
    info = 0; jl = 1
    @inbounds while jl <= pb
        if jl == pb
            _lu_fact1!(p, ld, mp, jl, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl); break
        end
        _lu_fact1!(p, ld, mp, jl, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl)
        u = -unsafe_load(p, _clidx(jl, jl + 1, ld)); vu = _CVF(u); i = jl + 1     # update col jl+1 by jl
        while i + _CHOLW - 1 <= mp
            bj = _cvptr(p, i, jl + 1, ld); vstore(muladd(vu, vload(_CVF, _cvptr(p, i, jl, ld)), vload(_CVF, bj)), bj); i += _CHOLW
        end
        while i <= mp
            unsafe_store!(p, muladd(u, unsafe_load(p, _clidx(i, jl, ld)), unsafe_load(p, _clidx(i, jl + 1, ld))), _clidx(i, jl + 1, ld)); i += 1
        end
        _lu_fact1!(p, ld, mp, jl + 1, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl + 1)
        for jc in (jl + 2):pb                                                    # fused rank-2 trailing update
            u0 = -unsafe_load(p, _clidx(jl, jc, ld))
            u1c = unsafe_load(p, _clidx(jl + 1, jc, ld)) + u0 * unsafe_load(p, _clidx(jl + 1, jl, ld))  # U[jl+1,jc]
            unsafe_store!(p, u1c, _clidx(jl + 1, jc, ld)); u1 = -u1c
            vu0 = _CVF(u0); vu1 = _CVF(u1); i = jl + 2
            while i + _CHOLW - 1 <= mp
                bj = _cvptr(p, i, jc, ld); acc = vload(_CVF, bj)
                acc = muladd(vu0, vload(_CVF, _cvptr(p, i, jl, ld)), acc); acc = muladd(vu1, vload(_CVF, _cvptr(p, i, jl + 1, ld)), acc)
                vstore(acc, bj); i += _CHOLW
            end
            while i <= mp
                s = unsafe_load(p, _clidx(i, jc, ld)); s = muladd(u0, unsafe_load(p, _clidx(i, jl, ld)), s); s = muladd(u1, unsafe_load(p, _clidx(i, jl + 1, ld)), s); unsafe_store!(p, s, _clidx(i, jc, ld)); i += 1
            end
        end
        jl += 2
    end
    return info
end

# factor complex column jl: SIMD izamax (cabs1, LAPACK's izamax metric) + swap rows jl↔piv across the whole
# panel + scale below diagonal by 1/pivot. Returns true on a zero pivot. Pivoting is a correctness boundary.
@inline function _clu_fact1!(p::Ptr{Tc}, ld::Int, mp::Int, jl::Int, pb::Int, roff::Int, ipiv, ioff::Int) where {Tc <: BlasComplex}
    R = real(Tc); csz = sizeof(Tc)
    lidx(i, k) = (k - 1) * ld + i
    cptr(i, k) = p + ((k - 1) * ld + (i - 1)) * csz
    nrows = mp - jl + 1
    # ALGORITHM-SWITCH CROSSOVER, not a residency block. `4*_vwidth(R)` (= 32 on AVX-512, 16 on AVX2)
    # was far too low: it only ever encoded the SIMD kernel's OOB-lane requirement (n >= 4W), never
    # where the SIMD kernel actually becomes FASTER. `_iamax_cmplx_simd!` carries ~197 cycles of fixed
    # setup (horizontal argmax reduction + frame), so at panel lengths the scalar cabs1 argmax WINS —
    # by 3.2x at n=32 and 2.0x at n=64. Measured Zen4 (ns/call, SIMD vs scalar):
    #     n=  32   78.9 / 24.9      n= 256   161.0 / 242.6   <- SIMD ahead from here
    #     n=  64  105.9 / 54.0      n=1024   443.8 / 1001.4
    #     n= 128  119.4 / 116.8     n=4096  1564.8 / 4042.5
    # izamax was 35% of the zgetrf(50) panel (2.87 us of 8.11) at 7.3 cycles per complex element.
    # req8-ok: a cost-ratio crossover between two ALGORITHMS with no cache or ISA quantity to derive
    # from — same classification as `_GETF2_BASE` above; literal validated by the table. Still >= 4W,
    # so the OOB-lane precondition the old guard enforced continues to hold by a wide margin.
    # FLEET-VALIDATED 2026-08-27, and the crossover is µarch-INVARIANT — it does NOT scale with W,
    # which is why no formula over `_vwidth` can express it (SIMD/scalar time ratio, >1 = scalar wins):
    #     nrows      32     64    128     256
    #     Zen3 W=4  1.86   1.28   0.98    0.84
    #     Zen4 W=8  3.17   1.96   1.02    0.66
    #     Zen5 W=8  3.36   1.38   0.94    0.66
    # Note the OLD guard was WORSE on the wider box (4W = 16 on AVX2, 32 on AVX-512), so AVX-512 took
    # the slow path over a wider band — which reads as "AVX-512 buys nothing" and invites a hunt for a
    # vectorisation defect that does not exist. On Zen3 every column of a 50-row panel was on it.
    rel = if nrows >= _CIAMAX_SIMD_MIN                              # >= 4W always, see above
        _iamax_cmplx_simd!(nrows, Ptr{R}(cptr(jl, jl)))
    else
        b = 1; m = -one(R)                                          # scalar cabs1 argmax (LAPACK izamax metric)
        for t in 1:nrows
            v = unsafe_load(p, lidx(jl - 1 + t, jl)); a = abs(real(v)) + abs(imag(v))
            a > m && (m = a; b = t)
        end
        b
    end
    piv = jl - 1 + rel
    ipiv[ioff + jl] = roff + piv
    zero_piv = unsafe_load(p, lidx(piv, jl)) == zero(Tc)
    @inbounds if piv != jl                                          # swap rows jl ↔ piv across the panel
        for jc in 1:pb
            a = unsafe_load(p, lidx(jl, jc))
            unsafe_store!(p, unsafe_load(p, lidx(piv, jc)), lidx(jl, jc)); unsafe_store!(p, a, lidx(piv, jc))
        end
    end
    @inbounds if !zero_piv && !_piv_recip_ok(_l1v(unsafe_load(p, lidx(jl, jl))))
        d = unsafe_load(p, lidx(jl, jl))
        for i in (jl + 1):mp
            unsafe_store!(p, unsafe_load(p, lidx(i, jl)) / d, lidx(i, jl))
        end
    elseif !zero_piv
        mt = mp - jl
        r = _crecip(unsafe_load(p, lidx(jl, jl)))                   # 1/pivot; scale column below the diagonal
        mt > 0 && _scal_cmplx_simd!(mt, real(r), imag(r), cptr(jl + 1, jl))
    end
    return zero_piv
end

# Complex SIMD panel (zgetf2) — RANK-2 blocked (mirror of the real _getf2_simd!): SIMD izamax argmax
# (`_iamax_cmplx_simd!`), and the trailing update touches each element ONCE per 2 columns via the fused
# 2-source complex axpy (`_qr_axpy2_cmplx!`) instead of two rank-1 passes — halving the store traffic that
# dominates the store-bound BLAS-2 panel. Columns in pairs: factor jl, update col jl+1 by jl, factor jl+1,
# then one fused rank-2 update of the trailing (with the U[jl+1,·] row correction). Bit-equivalent pivots/
# result to the flat rank-1 sweep. Pivoting is a correctness boundary — do not simplify.
function _cgetf2_simd!(p::Ptr{Tc}, ld::Int, mp::Int, pb::Int, roff::Int, ipiv, ioff::Int) where {Tc <: BlasComplex}
    csz = sizeof(Tc); info = 0
    lidx(i, k) = (k - 1) * ld + i
    cptr(i, k) = p + ((k - 1) * ld + (i - 1)) * csz
    jl = 1
    @inbounds while jl <= pb
        if jl == pb                                                # odd tail: single column
            _clu_fact1!(p, ld, mp, jl, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl); break
        end
        _clu_fact1!(p, ld, mp, jl, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl)
        u = unsafe_load(p, lidx(jl, jl + 1)); mt = mp - jl          # update col jl+1 by jl (rank-1 axpy)
        mt > 0 && _axpy_cmplx_simd!(mt, -real(u), -imag(u), cptr(jl + 1, jl), cptr(jl + 1, jl + 1))
        _clu_fact1!(p, ld, mp, jl + 1, pb, roff, ipiv, ioff) && info == 0 && (info = roff + jl + 1)
        mt2 = mp - jl - 1
        # Fused rank-2 trailing update, in TWO passes rather than one call per column.
        # Pass 1 computes U[jl+1, jc] exactly as before and stores it; pass 2 applies the rank-2
        # update to ALL trailing columns in ONE kernel call. Splitting this way is what lets the
        # kernel read u0/u1 straight out of rows jl and jl+1 (pass 1 has already put them there),
        # so no scratch is needed. Arithmetic per column is UNCHANGED and in the same order, so the
        # result stays bit-identical to the flat sweep — `_getf2_blocked!` depends on that.
        # Motivation: the per-column form cost 18.7 cycles of call overhead x ~240 calls per
        # zgetrf(50) panel (measured by fitting t = a + b*n over the 18-48 element range the panel
        # actually uses). See `_qr_axpy2_cols_cmplx!`.
        for jc in (jl + 2):pb
            a0 = unsafe_load(p, lidx(jl, jc))
            uc = unsafe_load(p, lidx(jl + 1, jc)) - a0 * unsafe_load(p, lidx(jl + 1, jl))  # U[jl+1,jc]
            unsafe_store!(p, uc, lidx(jl + 1, jc))
        end
        if mt2 > 0 && pb >= jl + 2
            _qr_axpy2_cols_cmplx!(
                mt2, pb - jl - 1,
                cptr(jl, jl + 2), cptr(jl + 1, jl + 2),
                cptr(jl + 2, jl), cptr(jl + 2, jl + 1), cptr(jl + 2, jl + 2), ld
            )
        end
        jl += 2
    end
    return info
end

# Apply row interchanges ipiv[k1:k2] to columns j1:j2 (LAPACK dlaswp), in sequence. Size-adaptive:
# small m → column-outer (each contiguous column is L1-resident through all its swaps); large m → 32-col
# blocked, pivots inner (each block ≤½ L2, pivot index/branch hoisted across it). Measured: small n wants
# column-outer, large n wants blocked.
function _laswp!(A, ipiv, k1::Int, k2::Int, j1::Int, j2::Int)
    j1 > j2 && return
    return if size(A, 1) < 1024
        @inbounds for j in j1:j2
            for i in k1:k2
                ip = ipiv[i]
                if ip != i
                    A[i, j], A[ip, j] = A[ip, j], A[i, j]
                end
            end
        end
    else
        @inbounds for jb in j1:32:j2
            je = min(jb + 31, j2)
            for i in k1:k2
                ip = ipiv[i]
                if ip != i
                    for j in jb:je
                        A[i, j], A[ip, j] = A[ip, j], A[i, j]
                    end
                end
            end
        end
    end
end

# Whether every pivot in ipiv[1:n] names a row in 1:m. `ipiv` holds at least n entries: `_check_ipiv`
# tests that, and a C entry wraps exactly n. The scan has no early exit, so valid pivots cost one pass of
# compares and no per-swap bounds check, and `@inbounds` lets the loop vectorize. On Zen4 the scan of 32
# pivots takes 5 ns vectorized and 27 ns as a scalar loop, 8 % of a getrs! with one right side.
@inline function _ipiv_ok(ipiv::AbstractVector{<:Integer}, n::Int, m::Int)
    bad = false; um = unsigned(m)
    @inbounds @simd for i in 1:n
        bad |= unsigned(Int(ipiv[i]) - 1) >= um            # one compare for p < 1 and p > m
    end
    return !bad
end
# Throw unless they do, for a native entry.
@inline function _check_ipiv(routine::Symbol, ipiv::AbstractVector{<:Integer}, n::Int, m::Int)
    checkbounds(ipiv, 1:n)
    _ipiv_ok(ipiv, n, m) || _throw_ipiv(routine, m)
    return nothing
end
@noinline _throw_ipiv(routine::Symbol, m::Int) =
    throw(ArgumentError(lazy"$routine: ipiv holds a row index outside 1:$m"))
# The same for the Bunch-Kaufman pivots of an n×n matrix. A 2×2 block is marked by two adjacent equal
# negative entries. The solvers step over both, so a negative entry without its partner would lead them
# to a row outside the matrix.
#
# A list is valid if every entry is in range and every negative entry equals exactly one of its two
# neighbors: equal negative entries then come in groups of two. That test vectorizes (32 pivots on Zen4:
# 15 ns, against 54 ns for the exact scan, which is 8 % of a sytrs! with one right side). Two neighboring
# blocks may share a pivot row, and then the test fails on a valid list, so `_ipiv_bk_valid` decides.
# `@inbounds` is covered by the n entries `ipiv` holds, as for `_ipiv_ok`, and the loop range 2:n-1.
@inline function _ipiv_bk_ok(ipiv::AbstractVector{<:Integer}, n::Int)
    n < 1 && return true
    un = unsigned(n)
    @inbounds begin
        a = Int(ipiv[1]); z = Int(ipiv[n])
        odd = (unsigned(abs(a) - 1) >= un) | (unsigned(abs(z) - 1) >= un)      # one compare for 1 <= |p| <= n
        odd |= (a < 0) & (n == 1 || ipiv[2] != a)
        odd |= (z < 0) & (n == 1 || ipiv[n - 1] != z)
        @simd for i in 2:(n - 1)
            p = Int(ipiv[i])
            odd |= (unsigned(abs(p) - 1) >= un) | ((p < 0) & ((p == ipiv[i - 1]) == (p == ipiv[i + 1])))
        end
    end
    return !odd || _ipiv_bk_valid(ipiv, n)
end
@inline function _check_ipiv_bk(routine::Symbol, ipiv::AbstractVector{<:Integer}, n::Int)
    checkbounds(ipiv, 1:n)
    _ipiv_bk_ok(ipiv, n) || _throw_ipiv_bk(routine, n)
    return nothing
end
@noinline function _ipiv_bk_valid(ipiv::AbstractVector{<:Integer}, n::Int)
    bad = false; second = false; prev = 0                 # `second`: entry i belongs to the block of i-1
    for i in 1:n
        p = Int(ipiv[i])
        bad |= iszero(p) | (p > n) | (p < -n) | (second & (p != prev))
        second = (p < 0) & !second; prev = p
    end
    return !(bad | second)
end
@noinline _throw_ipiv_bk(routine::Symbol, n::Int) =
    throw(ArgumentError(lazy"$routine: ipiv holds a row index outside 1:$n or half of a 2×2 block"))

# Reusable padded scratch (like Cholesky): a po2 / stride%512==0 leading dim aliases cache sets, slowing
# the panel + laswp at large n; factor in an ld=m+8 buffer and copy back.
#
# PER TASK, NOT PER THREAD — and this one is load-bearing, not tidiness. `getrf!` holds this buffer
# across its trailing `gemm!`, which THREADS, and whose join yields. A yielded task usually resumes on a
# DIFFERENT thread (measured on Zen4: 39863 of 48000 yields migrated), so a per-thread owner hands the
# resumed driver a different buffer while the original thread is free for another task to claim the one
# it is still using. Measured before this change: 24 concurrent `getrf!` calls gave **20/96 wrong
# results, some NaN**, against 0/96 serial. The driver is now pinned to its thread across that join
# (gemm.jl), which is what makes the nesting ARENA safe — but a plain Ref owner like this one is a
# single role, and another task landing on the pinned thread during the yield would claim the same Ref
# while the workers still read it; so it stays per-task.
# Cost is nil here: `_lu_needs_pad` requires m >= 512, so the extra ~13 ns lookup lands only on calls
# already in the millisecond range.
const _LU_PAD = Base.OncePerTask{Base.RefValue{Matrix{Float64}}}(() -> Ref(Matrix{Float64}(undef, 0, 0)))
@noinline _lu_pad_grow!(pad::Base.RefValue{Matrix{Float64}}, R::Int, n::Int) = (pad[] = Matrix{Float64}(undef, R, n))
@inline _lu_needs_pad(A, m) = m >= 512 && stride(A, 2) % 512 == 0

# Blocked right-looking LU (LAPACK dgetrf's algorithm — the reference, faster here than a recursive LU
# which over-decomposes into many small gemm! calls). Factor each nb-panel (getf2), swap the rest of the
# rows (laswp), solve the row panel (trsm, L11⁻¹·A12), downdate the trailing (gemm, A22 −= L21·U12).
# The cheap unblocked panel + ONE big rank-nb trailing gemm per step is the win. Returns (A, ipiv, info).
# GENERIC OVER `T <: Real`, not `Float64` — req#3: one implementation covers the whole family, and the
# generic scalar path is what makes Mode 2 differentiable. A `ForwardDiff.Dual` matrix reaches the same
# blocked algorithm; only the two hardware fast paths are gated away from it:
#   * the pad scratch below is a Float64 GKH buffer (`_LU_PAD`) driven by raw `unsafe_copyto!`, so it is
#     gated on `A isa StridedMatrix{Float64}` — which is also STRICTER than before, since the old
#     signature let a non-strided Float64 matrix reach `_lu_needs_pad`'s `stride(A, 2)` and throw;
#   * `_getf2!` already routes Float64-strided to `_getf2_simd!`, complex to `_cgetf2_simd!`, and
#     everything else to its scalar tail — no change needed there.
# `_getrf_core!`, `_getf2!` and `_laswp!` were all already untyped, so the blocked driver, the panel
# factorisation and the row swaps are shared verbatim. Float64 keeps every fast path it had: with
# `T === Float64` the guard below is a compile-time constant and folds away.
@gated ptr function getrf!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}; nb::Int = _lu_nb(min(size(A)...))) where {T <: Real}
    Base.require_one_based_indexing(A, ipiv)
    m, n = size(A); k = min(m, n)
    k == 0 && return A, ipiv, 0
    length(ipiv) >= k || throw(DimensionMismatch("getrf!: length(ipiv) < min(size(A))"))
    # `_strided1(A) && T === Float64` rather than `A isa StridedMatrix{Float64}`: same reason as `_getf2!`
    # above — the C-ABI hands this a `PtrMatrix{Float64}`, which failed the `isa` and so skipped the pad
    # entirely, factoring straight onto a 512-aliased leading dimension for m >= 512. `_strided1`
    # short-circuits before any `stride` call, preserving the property the original guard was picked for.
    if T === Float64 && _strided1(A)
        _lu_needs_pad(A, m) && return _getrf_padded!(A, ipiv, m, n, nb)
        # One flat panel: what `_getrf_core!` would run for this shape, without its panel loop.
        if n <= m && n <= min(nb, _GETF2_BASE)
            info = GC.@preserve A _getf2_simd!(pointer(A), stride(A, 2), m, n, 0, ipiv, 0)
            return A, ipiv, info
        end
    end
    return _getrf_core!(A, ipiv, nb)
end

# `getrf!` in a scratch copy whose leading dimension (m + 8) does not alias. Out of line, so that a small
# `getrf!` does not carry its frame.
@noinline function _getrf_padded!(A::AbstractMatrix{Float64}, ipiv::AbstractVector{<:Integer}, m::Int, n::Int, nb::Int)
    R = m + 8
    pad = _opt(_LU_PAD)
    b = pad[]
    # Grow each dimension to the largest seen, so alternating tall and wide shapes settle on one
    # buffer instead of replacing it on every call.
    (size(b, 1) < R || size(b, 2) < n) && (b = _lu_pad_grow!(pad, max(R, size(b, 1)), max(n, size(b, 2))))
    # The buffer is REUSED whenever it is already big enough, so after a larger call it is WIDER
    # than m+8 — and `Mw` below strides by `size(b, 1)`, not by `R`. Copying at stride `R` then
    # writes the columns to different addresses than `_getrf_core!` reads them from: a SILENT wrong
    # factorization (measured: 1024 then 512 in one task gave relerr 140 on ‖PLU − A‖). Take the
    # buffer's true leading dimension so the two can never disagree. Reallocating down to exactly
    # `m+8` on every descent would also be correct, and would throw the buffer away each time.
    # ponytail: a REUSED width is some earlier `m'+8`, and that is 512-aliased when `m' ≡ 504 (mod
    # 512)` — reachable only from a view whose row count is not its leading dimension, since the
    # predicate keys on `stride(A,2)`. That shape loses the pad's de-aliasing (perf, not
    # correctness) and is equally reachable on a FIRST call, so it is pre-existing, not new here.
    # Fix by choosing a pad that is never aliased if a gate cell ever lands on it.
    R = size(b, 1)
    Mw = view(b, 1:m, 1:n)
    ld = stride(A, 2)
    # Both copies go through the pool in column bands: at n=1024 the pair is 1.3 ms of a 9.6 ms
    # three-worker call on Zen4, and it does not shrink with the worker count unless it is split.
    info = GC.@preserve A b begin
        pA = pointer(A); pB = pointer(b)
        _copy2d_mt!(pB, R, pA, ld, m, n)                   # contiguous per-column copy in (A → scratch)
        (_, _, i3) = _getrf_core!(Mw, ipiv, nb)
        _copy2d_mt!(pA, ld, pB, R, m, n)                   # and back
        i3
    end
    return A, ipiv, info
end

# Panel width for the panel starting with `rem` columns left: a tail narrower than one vector of T
# (`_vwidth(T)` elements) is FOLDED into this panel instead of becoming its own. What the merge removes is
# the PREVIOUS panel's trailing trsm (nrhs = r) and gemm (n = r) at r < one vector — shapes that run only
# edge/remainder kernels and pay their entry cost for almost no work — plus one loop iteration.
# Paired A/B, nb=n / nb=48 (bench/probes/tail_merge_crossover.jl), tail r = n − 48:
#   Zen4 W=8:  r=1 0.952  2 0.919  4 0.878  7 0.894 | 8 0.982  12 0.964  16 0.940  24 1.009  40 1.015
#   Zen3 W=4:  r=1 0.954  2 0.977  4 0.970  7 0.994 | 8 1.021  12 1.206  24 1.197  40 1.141
# Wider merges win on Zen4 and lose up to 20% on Zen3, so the bound is one vector, not a fraction of nb.
# (Measured Float64 only; complex/F32 take the same one-vector bound in their own element width.)
# BOTH loops in `_getrf_core!` must use this — the deferred laswp replays the same partition.
@inline _lu_pb(rem::Int, nb::Int, ::Type{T}) where {T} = rem < nb + _vwidth(T) ? rem : nb

# The pool jobs carry `ipiv` as a raw `Ptr{Int}`, so only a container whose storage IS a dense run
# of `Int` may reach them. `pointer(::Vector{Int32})` converts to `Ptr{Int}` without complaint and
# the job then reads twice as far as the vector extends — measured as a segfault inside the
# look-ahead job at n=1024. Any other container keeps every path serial.
@inline _lu_ipiv_ok(ipiv) = ipiv isa Union{Vector{Int}, PtrVector{Int}}

# Workers for getrf's data movement — row swaps and the pad copy — which touch `rows` rows of each of
# `nc` columns, every element read once and written once. The admission is the BLAS-1 byte floor
# (`_l1_workers`), the right one because these loops are memory passes with no flops to amortise a
# join against; the cap is one `_NR` column block per worker, the band granularity `_gemm_chunk`
# deals in. Data movement only, so the split is bit-identical at any worker count by construction.
@inline function _lu_move_workers(rows::Int, nc::Int, ::Type{T}) where {T}
    nw = _l1_workers(2 * rows * nc * sizeof(T), nc, T)
    return nw > 1 ? max(1, min(nw, cld(nc, _NR))) : 1
end

# `_laswp!` over columns `j1:j2`, in column bands across the pool when the shape earns it.
function _laswp_mt!(A, ipiv, k1::Int, k2::Int, j1::Int, j2::Int)
    j1 > j2 && return
    T = eltype(A)
    nw = (T <: BlasReal && _strided1(A) && _lu_ipiv_ok(ipiv)) ?
        _lu_move_workers(k2 - k1 + 1, j2 - j1 + 1, T) : 1
    nw > 1 || return _laswp!(A, ipiv, k1, k2, j1, j2)
    Aj = view(A, 1:size(A, 1), j1:j2)
    r = _root(Aj)
    GC.@preserve r ipiv begin
        C = _pm(Aj)
        lup = LuPanel{T}(Ptr{T}(0), 1, 0, k2 - k1 + 1, pointer(ipiv), 0, k1 - 1, -1)
        _gemm_threaded!(
            C, C, C, one(T), zero(T), false, false, false, false, nw,
            _MT_KIND_LASWP, false, false, false, lup
        )
    end
    return
end

# `dst[:, 1:n] .= src[:, 1:n]` for `m`-row columns at leading dimensions `ldd`/`lds`, in column bands
# across the pool when the shape earns it. The caller holds both buffers alive.
function _copy2d_mt!(dst::Ptr{T}, ldd::Int, src::Ptr{T}, lds::Int, m::Int, n::Int) where {T <: BlasReal}
    nw = _lu_move_workers(m, n, T)
    nw > 1 || return _copy2d!(dst, ldd, src, lds, m, n)
    S = PtrMatrix{T}(src, m, n, lds)
    _gemm_threaded!(
        PtrMatrix{T}(dst, m, n, ldd), S, S, one(T), zero(T), false, false, false, false,
        nw, _MT_KIND_COPY2D
    )
    return nothing
end

"""
    _getrf_lookahead!(A, ipiv, m, n, k, pc, pb, jt0, nb) -> Int

Apply panel `pc`'s trailing update and, where it pays, factor the NEXT panel alongside it. Returns
that panel's `info`, or `-1` when it did not factor one and the caller must.

The update is split by COLUMNS into the next panel's own columns and the remainder. The narrow half
runs first, because the next panel cannot be factored until its columns carry this update — the same
precondition the unsplit loop enforced by finishing the whole update before the next `_getf2!`. The
remainder is then dispatched together with that factorization as one pool job: worker 1 takes the
panel, the rest take the columns.

WHY THE SPLIT IS BIT-IDENTICAL TO THE SINGLE UPDATE IT REPLACES. A column split leaves every
element's k chain untouched, so narrow-then-wide computes what one wide call computes, PROVIDED both
halves take the same route — hence `wid`, the full trailing width, passed as the route token to both.
Without it the narrow half would route on its own width and could pick a different algorithm.

AND WHY THE ONE-THREAD PATH TAKES IT TOO. At `nw == 1` this still issues narrow-then-wide, not one
call. The serial path must be the threaded call structure with the worker count set to one, or the
two differ in bits and the thread-count invariance gate (req#11) fails on the very first size where
look-ahead engages.
"""
function _getrf_lookahead!(A, ipiv, m::Int, n::Int, k::Int, pc::Int, pb::Int, jt0::Int, nb::Int)
    T = eltype(A)
    wid = n - jt0 + 1                                   # the full trailing width, the route token
    L21 = view(A, (pc + pb):m, pc:(pc + pb - 1))
    C = view(A, (pc + pb):m, jt0:n)
    U12 = view(A, pc:(pc + pb - 1), jt0:n)
    pb2 = jt0 <= k ? _lu_pb(k - jt0 + 1, nb, T) : 0     # the next panel's width, 0 if there is none
    mo = -one(T); bo = one(T)
    # THE CALL STRUCTURE IS THE SAME AT EVERY WORKER COUNT, and that is what this shape is for. The
    # worker count decides only whether the WIDE half runs threaded and whether the next panel rides
    # along with it — never how many gemm calls there are, nor which route they take. Choosing one
    # `gemm!` at one thread and two `_gemm_core!`s at six put Strassen on one side and the classical
    # kernel on the other, and the same call then returned different bits at different thread counts:
    # correct to 1e-14, identical pivots, and a reproducibility failure all the same.
    splittable = pb2 > 0 && wid > pb2 && T <: BlasReal && _strided1(A) && _lu_ipiv_ok(ipiv) &&
        jt0 + pb2 <= n
    if !splittable
        _gemm_core!(C, L21, U12, mo, bo, false, false, false, false, (-1, wid, -1))
        return -1
    end
    # The narrow half: the next panel's own columns, routed from the whole width. It is threaded in
    # its own right — it is a full rank-`pb` update of `m-pc-pb+1` rows and running it on one worker
    # costs more than the panel it exists to uncover.
    Cn = view(C, :, 1:pb2); Un = view(U12, :, 1:pb2)
    nwn = _gemm_workers(m - pc - pb + 1, pb2, pb)
    if nwn > 1
        rAn = _root(L21); rUn = _root(Un); rCn = _root(Cn)
        GC.@preserve rAn rUn rCn begin
            lupn = LuPanel{T}(Ptr{T}(0), 1, 0, 0, Ptr{Int}(0), 0, 0, wid)
            _gemm_threaded!(
                _pm(Cn), _pm(L21), _pm(Un), mo, bo, false, false, false, false,
                nwn, _MT_KIND_GEMM, false, false, false, lupn
            )
        end
    else
        _gemm_core!(Cn, L21, Un, mo, bo, false, false, false, false, (-1, wid, -1))
    end
    Cw = view(C, :, (pb2 + 1):wid)
    Uw = view(U12, :, (pb2 + 1):wid)
    nw = _gemm_workers(m - pc - pb + 1, wid - pb2, pb)
    if nw <= 1
        _gemm_core!(Cw, L21, Uw, mo, bo, false, false, false, false, (-1, wid, -1))
        return -1
    end
    # The wide half, fused with the next panel's factorization.
    Pn = view(A, jt0:m, jt0:(jt0 + pb2 - 1))
    rA = _root(A); rU = _root(Uw); rC = _root(Cw); rP = _root(Pn)
    GC.@preserve rA rU rC rP ipiv begin
        lup = LuPanel{T}(
            pointer(Pn), stride(Pn, 2), m - jt0 + 1, pb2,
            pointer(ipiv), jt0 - 1, jt0 - 1, wid
        )
        # The panel's `info` is the return value, read inside the claim (or by a loser from its own
        # panel); the pool field belongs to the next job once the claim is released.
        pinfo = _gemm_threaded!(
            _pm(Cw), _pm(L21), _pm(Uw), mo, bo, false, false, false, false,
            nw, _MT_KIND_LUAHEAD, false, false, false, lup
        )
    end
    return Int(pinfo)
end

# ── ONE PANEL STEP AS ONE JOB, SPLIT BY CACHE GROUP ──────────────────────────────────────────────
# With workers in more than one cache group (`_MT_G0`, gemm.jl) the job-by-job step in
# `_getrf_core!` loses time to data crossing between groups: every job in it — swaps (`_laswp_mt!`),
# solve (`trsm!`), narrow update and look-ahead (`_getrf_lookahead!`) — re-deals the
# trailing columns over all workers, the packed panel is shared by all of them, and each join waits
# for the slowest reader. Measured on Zen3, six workers, n=1024: 4.02 ms inside one group, 5.17 ms
# split three and three.
#
# Here the step is a single job and a column band belongs to one worker for all of it: that worker
# swaps the band's rows, solves its part of U12 and applies the update to it, packing the panel for
# itself. The bands are laid out by group. The driver's group ("local") takes the next panel's
# columns and the columns after them; the other workers ("remote") take the rightmost columns and
# touch nothing else. So the next panel is updated, factored and read back inside one group, a
# trailing column changes group at most once in the whole factorization (when the local share
# reaches it), and the only data a step sends across is the current panel, read once by each remote
# worker.
#
#   columns of the trailing block:  | next panel (pb2) |   local wide (Lw)   |  remote (R)  |
#   local workers, first:             all, in sub-bands
#   then, after meeting:              worker 1 factors    1: first c1 | rest     —
#   remote workers:                         —                  —             own band, start to end
#
# THE ARITHMETIC IS THE SERIAL STEP'S. Swaps move data. Every column of the solve is independent and
# routes from the whole trailing width (`_trsm_left!`'s `nroute`), which is what `trsm!` does when
# `_trsm_plain_L` holds. Every column's update is one rank-`pb` product routed from the whole width,
# as both halves of `_getrf_lookahead!` are. Band boundaries are whole `_NR` blocks from the block's
# first column, so no column changes kernel. The next panel is factored after every local worker has
# finished its columns, the precondition the look-ahead has always had.
#
# ONE CACHE GROUP: every worker is local and there is no remote band. The job-by-job step makes three
# passes over the trailing block (swaps, solve, update); this one makes one pass per column band, so a
# band's swapped rows are solved and updated by the worker that just swapped them.
#
# MEASURED on Zen3, clock locked, threads pinned one per core, ms, job-by-job step -> this one:
#   3 + 3 workers       n=512 1.131 -> 0.951   1024 5.160 -> 4.653   1000 4.578 -> 3.997   2048 29.16 -> 26.95
#   5 + 1 workers       n=512 1.075 -> 0.869   1024 5.070 -> 4.321   1000 4.459 -> 3.827   2048 29.93 -> 27.36
#   6 + 6 workers       n=512 1.003 -> 0.815   1024 4.090 -> 3.543   1000 3.544 -> 2.939   2048 19.92 -> 17.62
#   6 in one group      n=512 0.808            1024 4.021            1000 3.560            2048 27.78
# The form itself costs nothing: forced onto six workers that share one group it reads 0.786 / 4.108 /
# 3.617 / 27.16 against the last row.
#
# The deferred left swaps at the end of `_getrf_core!` stay spread over every worker: keeping them
# in the local group, whose data they move, measured slower (3 + 3, n=1024: 5.045 against 4.692).
struct LuStep{T}
    a::Ptr{T}        # A[1, 1]
    ld::Int
    m::Int           # rows of A
    n::Int           # columns of A
    pb::Int          # current panel width
    jt0::Int         # first trailing column
    pb2::Int         # next panel width
    ipiv::Ptr{Int}
    g0::Int          # participants in the driver's group, the driver included
    iv::Ptr{T}       # inverse of the panel's unit lower block (leading dimension `_L3_NB`), or null
end
# The step as the pool job carries it: `C` is the whole of A, `lup` is the next panel as the
# look-ahead job describes it, with the local participant count in the slot that job uses for the
# panel's row count (which is `m - jt0 + 1` here and needs no slot).
@inline _lustep(C::PtrMatrix{T}, pb::Int, lup::LuPanel{T}) where {T} =
    LuStep{T}(C.ptr, C.ld, C.m, C.n, pb, lup.roff + 1, lup.nb, lup.ipiv, lup.m, lup.ptr)
@inline _lustep(p::GemmPool{T}) where {T} =
    LuStep{T}(p.Cp, p.ldc, p.m, p.n, p.k, p.laroff + 1, p.lanb, p.laipiv, p.lam, p.lap)

# Swap, solve and update trailing columns `j0+1 : j0+len` (counted from `jt0`).
@inline function _lustep_band!(s::LuStep{T}, j0::Int, len::Int) where {T}
    len > 0 || return nothing
    sz = sizeof(T); pc = s.jt0 - s.pb
    wid = s.n - s.jt0 + 1
    col = s.a + (s.jt0 - 1 + j0) * s.ld * sz
    _laswp!(PtrMatrix{T}(col, s.m, len, s.ld), PtrVector{Int}(s.ipiv, s.jt0 - 1), pc, s.jt0 - 1, 1, len)
    pan = s.a + (pc - 1) * s.ld * sz
    U = PtrMatrix{T}(col + (pc - 1) * sz, s.pb, len, s.ld)
    if s.iv == C_NULL
        _trsm_left!(false, false, false, true, PtrMatrix{T}(pan + (pc - 1) * sz, s.pb, s.pb, s.ld), U, wid)
    else
        # The product `_trsm_base_invL!` runs for the unsplit solve, with the inverse the driver
        # computed once for every band.
        @scope arn begin
            tmp = borrow!(arn, T, s.pb, len)
            _gemm_core!(
                tmp, PtrMatrix{T}(s.iv, s.pb, s.pb, _L3_NB), U, one(T), zero(T),
                false, false, false, false, (-1, wid, -1)
            )
            for j in 1:len, i in 1:s.pb
                U[i, j] = tmp[i, j]
            end
        end
    end
    mt = s.m - s.jt0 + 1
    mt > 0 || return nothing
    # A private pack of the panel (`nw = 1`): a shared one would be written by one group and read
    # by the other.
    # ponytail: every worker of a group reads the whole panel for its own pack. A pack shared
    # within each group would read it once per group; it needs a barrier counter and a shared
    # buffer per group, which the pool has one of each.
    _gemm_core!(
        PtrMatrix{T}(col + (s.jt0 - 1) * sz, mt, len, s.ld),
        PtrMatrix{T}(pan + (s.jt0 - 1) * sz, mt, s.pb, s.ld), U,
        -one(T), one(T), false, false, false, false, (-1, wid, -1), _STR_OFF, 1, 1
    )
    return nothing
end

@inline function _lustep_panel!(s::LuStep{T}) where {T}
    mt = s.m - s.jt0 + 1
    Pn = PtrMatrix{T}(s.a + (s.jt0 - 1 + (s.jt0 - 1) * s.ld) * sizeof(T), mt, s.pb2, s.ld)
    return _getf2!(Pn, mt, s.pb2, s.jt0 - 1, PtrVector{Int}(s.ipiv, s.jt0 - 1 + s.pb2), s.jt0 - 1)
end

# The whole step on one thread, in the serial order; returns the next panel's `info`.
function _lustep_serial!(s::LuStep{T}) where {T}
    _lustep_band!(s, 0, s.pb2)
    info = _lustep_panel!(s)
    _lustep_band!(s, s.pb2, s.n - s.jt0 + 1 - s.pb2)
    return info
end

# The local group's wide columns `Lw` for a step of trailing width `wid`, or -1 when the remote
# workers would not get a whole `_NR` block each.
#
# PDM: DERIVE — flop weights, no literal, the same accounting as `_luahead_split`: an update column
# is one unit and the panel `pb2/2` of them, so the step is `wid + pb2/2` units and a worker's share
# a `1/nw` of that. The local group owes the next panel's columns (`pb2`), the panel, and `Lw`; `Lw`
# is what brings it to `g0` shares, snapped down to whole `_NR` blocks and never below zero.
#
# At zero the local group is over its share — worker 1's sub-band of the next panel's columns plus
# the panel is the step's longest path — and the step is grouped all the same. Declining those steps
# for the ungrouped form, which spreads the next panel's columns over every worker, was measured
# and is slower (Zen3, three workers in each of two groups, ms): n=512 1.028 against 0.956, n=1024
# 4.862 against 4.676, n=1000 4.137 against 3.977.
@inline function _lustep_local(wid::Int, pb2::Int, nw::Int, g0::Int)
    # All workers local: there is no remote band to take the columns a whole-`_NR` snap leaves over.
    g0 >= nw && return wid - pb2
    Lw = max(0, (((g0 * (2 * wid + pb2)) ÷ (2 * nw) - (3 * pb2) ÷ 2) ÷ _NR) * _NR)
    return wid - pb2 - Lw >= (nw - g0) * _NR ? Lw : -1
end

# Chunks `1 : g0-1` and the driver's chunk `nw` are the local group; `g0 : nw-1` are remote — the
# order `_MT_TIDS` gives the pool's workers.
@noinline function _lustep_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    s = _lustep(p)
    g0 = s.g0; pb2 = s.pb2
    wid = s.n - s.jt0 + 1
    Lw = _lustep_local(wid, pb2, nw, g0)
    if g0 <= i < nw
        j0, len = _gemm_chunk(wid - pb2 - Lw, nw - g0, i - g0 + 1)
        _lustep_band!(s, pb2 + Lw + j0, len)
        return nothing
    end
    li = i == nw ? g0 : i
    j0, len = _gemm_chunk(pb2, g0, li)
    _lustep_band!(s, j0, len)
    _pool_barrier(p, g0) || return nothing
    c1 = _luahead_split(Lw, pb2, g0)
    if li == 1
        p.lainfo = _lustep_panel!(s)
        _lustep_band!(s, pb2, c1)
    else
        j0, len = _gemm_chunk(Lw - c1, g0 - 1, li - 1)
        _lustep_band!(s, pb2 + c1 + j0, len)
    end
    return nothing
end

# Run the step that follows panel `pc` as one grouped job. Returns the next panel's `info`, or `-2`
# when the step is not eligible and the caller must run it job by job.
function _lustep_try!(A, ipiv, m::Int, n::Int, k::Int, pc::Int, pb::Int, jt0::Int, nb::Int)
    T = eltype(A)
    (T <: BlasReal && _MT_NTHREADS[] > 1 && pc + pb <= m && jt0 <= k) || return -2
    wid = n - jt0 + 1
    pb2 = _lu_pb(k - jt0 + 1, nb, T)
    (wid > pb2 && iszero(pb2 % _NR) && jt0 + pb2 <= n) || return -2
    (_strided1(A) && _lu_ipiv_ok(ipiv) && _trsm_plain_L(pb, wid, T)) || return -2
    # The worker count the look-ahead's wide half would use, so the two forms engage together.
    nw = _gemm_workers(m - pc - pb + 1, wid - pb2, pb)
    # Every worker is local when the pool has one cache group (`_MT_G0` is then `typemax`) or when
    # the driver's group holds them all. The step is the same job with no remote band: one pass per
    # column band (swap, solve, update) instead of three passes over the whole trailing block.
    g0 = min(_MT_G0[], nw)
    (nw > 1 && _lustep_local(wid, pb2, nw, g0) >= 0) || return -2
    # `g0` and the chunk roles are true for a driver on the pool creator's thread only.
    Threads.threadid() == _MT_HOME[] || return -2
    r = _root(A)
    info = GC.@preserve r ipiv @scope arn begin
        C = _pm(A); sz = sizeof(T)
        # Where the solve of the whole row block is one inverse and one product
        # (`_tri_sme_leaf`), the inverse is computed here once and every band multiplies by it.
        # The tests are those of `_trsm_left!`, in its order: a solve the one-pass route owns
        # (`_sme_trsm_owns`) is one pass in every band too, so the step computes what `trsm!`
        # computes for the whole block at one thread.
        L11 = PtrMatrix{T}(C.ptr + (pc - 1) * (C.ld + 1) * sz, pb, pb, C.ld)
        U = PtrMatrix{T}(C.ptr + ((jt0 - 1) * C.ld + pc - 1) * sz, pb, wid, C.ld)
        ivM = borrow!(arn, T, _L3_NB, _L3_NB)
        leaf = !_sme_trsm_owns(true, pb, wid, L11, U) && _tri_sme_leaf(pb, wid, L11, U, true)
        leaf && _trtri!(view(ivM, 1:pb, 1:pb), L11, pb, false, true)
        lup = LuPanel{T}(leaf ? pointer(ivM) : Ptr{T}(0), 1, g0, pb2, pointer(ipiv), jt0 - 1, jt0 - 1, wid)
        Threads.atomic_add!(_MT_LUSTEPS, 1)
        _gemm_threaded!(
            C, PtrMatrix{T}(C.ptr, C.m, pb, C.ld), C, -one(T), one(T),
            false, false, false, false, nw, _MT_KIND_LUSTEP, false, false, false, lup
        )
    end
    return Int(info)
end

function _getrf_core!(A, ipiv, nb::Int)
    m, n = size(A); k = min(m, n)
    nb = clamp(nb, 1, k)
    info = 0; pc = 1
    # `ahead` is the `info` of a panel the PREVIOUS iteration already factored, or `-1` when this
    # iteration must factor its own. Look-ahead factors panel k+1 inside iteration k's update, so
    # without this the panel would be factored twice — the second time on rows that already carry
    # their own L and U, which is not merely wasted work but a different factorization.
    ahead = -1
    @inbounds while pc <= k
        pb = _lu_pb(k - pc + 1, nb, eltype(A)); mp = m - pc + 1
        pinfo = ahead >= 0 ? ahead :
            _getf2!(view(A, pc:m, pc:(pc + pb - 1)), mp, pb, pc - 1, ipiv, pc - 1)
        ahead = -1
        (info == 0 && pinfo != 0) && (info = pinfo)
        jt0 = pc + pb
        # The whole step as one job when the workers span cache groups; `-2` when it does not apply.
        grouped = jt0 <= n ? _lustep_try!(A, ipiv, m, n, k, pc, pb, jt0, nb) : -2
        if grouped != -2
            ahead = grouped
        elseif jt0 <= n
            _laswp_mt!(A, ipiv, pc, pc + pb - 1, jt0, n)             # swap trailing columns (needed now)
            trsm!(
                view(A, pc:(pc + pb - 1), jt0:n), view(A, pc:(pc + pb - 1), pc:(pc + pb - 1));
                side = 'L', uplo = 'L', transA = 'N', diag = 'U', alpha = true
            )   # U12 = L11⁻¹ A12
            if pc + pb <= m
                # A22 −= L21·U12, SPLIT so the next panel can be factored while the rest is updated.
                #
                # The split is by COLUMNS into the next panel's own columns and the remainder. Both
                # halves route from the FULL trailing width, so the pair computes exactly what the
                # single update computed: each element's k chain is untouched by a column split, and
                # routing from the whole keeps both halves on the same algorithm. `_getrf_lookahead!`
                # then factors the next panel on one worker while the rest apply the remainder.
                #
                # The narrow half must land FIRST. The next panel cannot be factored until its own
                # columns carry this panel's update, which is the same precondition the unsplit loop
                # enforced by doing the whole update before the next iteration's `_getf2!`.
                ahead = _getrf_lookahead!(A, ipiv, m, n, k, pc, pb, jt0, nb)
            end
        end
        pc += pb
    end
    # DEFERRED left-block pivots: each panel's columns get the LATER pivots, applied once at the end
    # (cache-friendly — the in-loop version re-touched cold left columns at every subsequent panel, the
    # large-n laswp killer). Same permutation, reordered: column j gets ipiv from panels after its own.
    pc = 1
    @inbounds while pc <= k
        pb = _lu_pb(k - pc + 1, nb, eltype(A)); jt0 = pc + pb
        jt0 <= k && _laswp_mt!(A, ipiv, jt0, k, pc, pc + pb - 1)
        pc += pb
    end
    return A, ipiv, info
end

# Complex padded scratch (mirror of the real `_LU_PAD`): a po2 leading dim aliases cache sets — the L1 page
# is 4096 B, so `stride·sizeof(T) % 4096 == 0` maps every column onto the same set, thrashing the per-pivot
# row-swaps + trsm/gemm view reads. MEASURED (Zen3): a sharp dip at n=256 (0.94 vs 1.02 at n=252/260) and
# n=1024 (0.97 vs 1.10 at n=1020/1028) — exactly the po2 sizes; the non-po2 neighbours gate. Factor in an
# ld=m+8 buffer (breaks the aliasing) and copy back. Per-type owned scratch (GKH ownership; trim-safe).
const _CLU_PAD64 = Base.OncePerTask{Base.RefValue{Matrix{ComplexF64}}}(() -> Ref(Matrix{ComplexF64}(undef, 0, 0)))
const _CLU_PAD32 = Base.OncePerTask{Base.RefValue{Matrix{ComplexF32}}}(() -> Ref(Matrix{ComplexF32}(undef, 0, 0)))
@noinline _clu_pad_grow!(pad::Base.RefValue{Matrix{T}}, R::Int, n::Int) where {T} = (pad[] = Matrix{T}(undef, R, n))
@inline _clu_pad(::Type{ComplexF64}) = _opt(_CLU_PAD64)
@inline _clu_pad(::Type{ComplexF32}) = _opt(_CLU_PAD32)
@inline _clu_needs_pad(A, m, ::Type{T}) where {T} =
    m >= 256 && _strided1(A) && (stride(A, 2) * sizeof(T)) % 4096 == 0   # `_strided1`: see `_getf2!` above

# Complex LU (zgetrf): identical structure — no conj anywhere in L·U. `_getf2!`'s rank-2 SIMD panel pivots
# on |·| (cabs1 = LAPACK izamax) and divides by the complex pivot correctly; `_getrf_core!` rides complex
# trsm!/gemm! (the 3M path) for the trailing update. Pad-scratch dodges po2 lda aliasing (see `_clu_pad`).
# (Oracle tests compare the PA=LU residual, not entries.)
# ── SMALL n: ONE FLAT SWEEP, NOT BLOCKED LU ────────────────────────────────────────────────────────────
# AOCL's zgetrf does not call ztrsm or zgemm at these sizes. Its libflame routes m,n ≤ 84 to one flat
# whole-matrix SIMD right-looking LU (`fla_zgetrf_small_avx512`), and recurses down to that same kernel up
# to ~1629 (read from the shipped artifact by Fable, 2026-09-14). The blocked path here was losing to it at
# n=50/100 (Zen4 0.83/0.84) because at 32-wide panels the blocked update's trsm + gemm are small calls with
# a large fixed cost. `_cgetf2_simd!` already IS a flat sweep — it swaps rows across all `pb` columns and
# applies its fused rank-2 update out to column `pb` — so `pb = n` factors the whole matrix.
#
# MEASURED, paired in-process (ABKit ABBA), flat time / shipped blocked time, < 1 ⇒ flat wins:
#     n      36   44   50   60   72   80   90  100  110  120  128
#   Zen4    .80  .82  .79  .87  .94  .96  .86  .90  .92  .98 1.53
#   Zen3    .85  .92  .89  .97  .98 1.01  .97 1.02  .99 1.07 1.52
# PDM: Literal — an ALGORITHM-SWITCH crossover (store-bound flat sweep vs blocked BLAS-3 update), with no
# cache or ISA quantity it is a function of: the residency candidate `isqrt(L1 ÷ sizeof(T))` = 45 is
# FALSIFIED by flat winning at 50..110 on Zen4. Same classification as `_GETF2_BASE`/`_CIAMAX_SIMD_MIN`.
# 112 takes every Zen4 win including n=100 and bounds Zen3's regret at ~1.5% (n=100, whose gate is 1.04).
# req8-ok: fleet table above; Zen5 to be validated once its frequency lock holds
const _CLU_FLAT_MAX = @load_preference("clu_flat_max", 112)::Int
# Same-process A/B switch (the `_TRSM_FUSED_ON` pattern). ponytail: exists for controlled A/B.
const _CLU_FLAT_ON = Ref(true)
# Leading-dimension ALIASING, which is why n=64 and n=96 lost where their neighbours won. A column is
# ld·sizeof(T) bytes, so columns fall into the same L1 set every p = WAY ÷ gcd(ld·sizeof(T), WAY) columns;
# the flat sweep re-reads every trailing column at every pivot, so once more than `assoc` of them share a
# set they evict each other. Confirmed, not inferred: at n=64 the SAME values stored at ld=72 ran 21%
# (Zen4) / 15% (Zen3) faster than at ld=64. The criterion reproduces every measured size — n=64 puts 16
# columns in a set, n=96 12, both > 8 ways; n=48/80 put 5 or fewer. PDM: Derived from `_L1_WAY_BYTES`
# and `_L1D_ASSOC`; on Zen5 (48 KiB, 12-way) it predicts n=96 does NOT alias — a falsifiable check.
@inline function _clu_flat_aliased(ld::Int, n::Int, ::Type{T}) where {T}
    p = _L1_WAY_BYTES ÷ gcd(ld * sizeof(T), _L1_WAY_BYTES)
    return cld(n, p) > _L1D_ASSOC
end
# ponytail: an aliased size falls back to the blocked path (measured faster than aliased-flat at 64/96).
# Flat on a de-aliased ld=n+pad copy would win a further ~17% there — add it if 64/96 ever matter.

@gated ptr function getrf!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}; nb::Int = _clu_nb(min(size(A)...), T)) where {T <: BlasComplex}
    Base.require_one_based_indexing(A, ipiv)
    m, n = size(A); k = min(m, n)
    k == 0 && return A, ipiv, 0
    length(ipiv) >= k || throw(DimensionMismatch("getrf!: length(ipiv) < min(size(A))"))
    # Tall or square only: `_cgetf2_simd!` factors `pb` columns and swaps across exactly those, so a wide
    # matrix (n > m) would need its trailing columns swapped too — it keeps the blocked path.
    if _CLU_FLAT_ON[] && n <= m && m <= _CLU_FLAT_MAX && _strided1(A) && !_clu_flat_aliased(stride(A, 2), n, T)
        info = GC.@preserve A _cgetf2_simd!(Ptr{T}(pointer(A)), stride(A, 2), m, n, 0, ipiv, 0)
        return A, ipiv, info
    end
    if _clu_needs_pad(A, m, T)                            # factor in a non-conflicting scratch
        R = m + 8                                          # +8 breaks the set-aliasing (measured: offset ≥8 saturates)
        pref = _clu_pad(T); b = pref[]
        (size(b, 1) < R || size(b, 2) < n) && (b = _clu_pad_grow!(pref, max(R, size(b, 1)), max(n, size(b, 2))))
        R = size(b, 1)                                     # true width of the REUSED buffer — see the real twin
        Mw = view(b, 1:m, 1:n)
        ld = stride(A, 2); sz = sizeof(T)
        info = GC.@preserve A b begin
            pA = pointer(A); pB = pointer(b)
            @inbounds for j in 0:(n - 1)                       # contiguous per-column copy in (A → scratch)
                unsafe_copyto!(pB + j * R * sz, pA + j * ld * sz, m)
            end
            (_, _, i3) = _getrf_core!(Mw, ipiv, nb)
            @inbounds for j in 0:(n - 1)                       # and back
                unsafe_copyto!(pA + j * ld * sz, pB + j * R * sz, m)
            end
            i3
        end
        return A, ipiv, info
    end
    return _getrf_core!(A, ipiv, nb)
end
# Convenience: allocate ipiv, return (A overwritten with L\U, ipiv, info).
# `AbstractMatrix{<:Real}` to match the two-argument method — a Dual/BigFloat caller should not have to
# hand-allocate ipiv just because its element type is not Float64.
@gated ptr function getrf!(A::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(A)
    ipiv = Vector{Int}(undef, min(size(A)...))
    return getrf!(A, ipiv)
end
@gated function getrf!(A::StridedMatrix{T}) where {T <: BlasComplex}
    Base.require_one_based_indexing(A)
    ipiv = Vector{Int}(undef, min(size(A)...))
    return getrf!(A, ipiv)
end
