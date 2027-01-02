# LAPACK triangular Sylvester solver (backs `sylvester`/`lyap`):
#   trsyl — solve  op(A)·X ± X·op(B) = scale·C  for the (quasi-)upper-triangular Schur factors A, B.
# Port of Reference-LAPACK dtrsyl (real) / ztrsyl (complex): the same block order and overflow scaling,
# with each right-hand side's sums applied along columns (gemv, axpy) rather than as dots along rows. The
# real path solves its blocks with the dlaln2 (1×1 / 2×1 / 1×2) and dlasy2 (2×2) small-block solves
# verbatim; the complex path is purely 1×1 (A, B are fully triangular) with a guarded scalar divide.
#
# Self-contained (local dlaln2 / dlasy2 / safmin ports under `_syl_*` names; hseqr.jl and trevc.jl carry
# their own dlanv2/dlaln2 copies). Included by PureBLAS.jl ahead of trsen.jl, which calls `_dtrsyl!` /
# `_ztrsyl!`; the C-ABI `?trsyl_` shims call `_trsyl_info!`.

# (The 2x2 `_syl_vb2` RHS builder that used to live here is gone: `_syl_dlasy2` only ever read B[1,1],
# B[2,1], B[1,2], B[2,2], so it now takes those four as SCALARS. That deletes the helper, its 112 B per
# 2x2/2x2 block pair, and all four call sites' matrix build — the laziest form of "own the buffer".)

@inline function _syl_safmin(::Type{R}) where {R <: Real}
    sfmin = floatmin(R)
    small = one(R) / floatmax(R)
    small >= sfmin && (sfmin = small * (one(R) + eps(R)))
    return sfmin
end

# complete-pivot bookkeeping (shared with trevc's dlaln2)
const _SYL_IPIVOT = ((1, 2, 3, 4), (2, 1, 4, 3), (3, 4, 1, 2), (4, 3, 2, 1))
const _SYL_ZSWAP = (false, false, true, true)
const _SYL_RSWAP = (false, true, false, true)

# ── DLALN2 specialized for dtrsyl: NA=2, NW=1 (real eigenvalue), CA=1, D1=D2=1, general LTRANS ─────────
# Solves (op(A) − wr·I)·x = b for the 2×2 block A=[a11 a12; a21 a22] (op = transpose iff ltrans), 2-vector
# RHS b=(b1,b2). Complete-pivoting + SMINI guard, Reference-LAPACK dlaln2 verbatim. Returns
# (x1, x2, scale, info); info = 1 when the block was perturbed to keep it nonsingular (dlaln2's INFO).
@inline function _syl_dlaln2(
        ltrans::Bool, smin::R, a11::R, a12::R, a21::R, a22::R,
        b1::R, b2::R, wr::R
    ) where {R <: Real}
    ZERO = zero(R); ONE = one(R)
    smlnum = R(2) * _syl_safmin(R)
    bignum = ONE / smlnum
    smini = max(smin, smlnum)
    scale = ONE
    cr11 = a11 - wr; cr22 = a22 - wr
    if ltrans
        cr12 = a21; cr21 = a12
    else
        cr21 = a21; cr12 = a12
    end
    crv = (cr11, cr21, cr12, cr22)            # column-major: (1,1),(2,1),(1,2),(2,2)
    cmax = ZERO; icmax = 0
    for j in 1:4
        if abs(crv[j]) > cmax
            cmax = abs(crv[j]); icmax = j
        end
    end
    if cmax < smini
        bnorm = max(abs(b1), abs(b2))
        if smini < ONE && bnorm > ONE
            bnorm > bignum * smini && (scale = ONE / bnorm)
        end
        temp = scale / smini
        return temp * b1, temp * b2, scale, 1
    end
    info = 0
    piv = _SYL_IPIVOT[icmax]
    ur11 = crv[icmax]; cr21p = crv[piv[2]]; ur12 = crv[piv[3]]; cr22p = crv[piv[4]]
    ur11r = ONE / ur11
    lr21 = ur11r * cr21p
    ur22 = cr22p - ur12 * lr21
    if abs(ur22) < smini
        ur22 = smini; info = 1
    end
    if _SYL_RSWAP[icmax]
        br1 = b2; br2 = b1
    else
        br1 = b1; br2 = b2
    end
    br2 = br2 - lr21 * br1
    bbnd = max(abs(br1 * (ur22 * ur11r)), abs(br2))
    if bbnd > ONE && abs(ur22) < ONE
        bbnd >= bignum * abs(ur22) && (scale = ONE / bbnd)
    end
    xr2 = (br2 * scale) / ur22
    xr1 = (scale * br1) * ur11r - xr2 * (ur11r * ur12)
    if _SYL_ZSWAP[icmax]
        x1 = xr2; x2 = xr1
    else
        x1 = xr1; x2 = xr2
    end
    xnorm = max(abs(xr1), abs(xr2))
    if xnorm > ONE && cmax > ONE && xnorm > bignum / cmax
        temp = cmax / bignum
        x1 *= temp; x2 *= temp; scale *= temp
    end
    return x1, x2, scale, info
end

# ── DLASY2 (Reference-LAPACK verbatim) — solve the small Sylvester op(TL)·X ± X·op(TR) = scale·B ───────
# n1,n2 ∈ {1,2}. TL (n1×n1), TR (n2×n2) are passed as AbstractMatrix (0-based-safe views); the n1×n2 RHS
# B arrives as the four SCALARS b11,b21,b12,b22 in column-major order (only those entries were ever read,
# and the slots outside the actual n1×n2 shape are ignored — pass zero).
# isgn = ±1 sets the sign; ltranl/ltranr transpose TL/TR. Returns (x11,x21,x12,x22, scale, xnorm, info)
# (X is n1×n2, column-major into the four slots). This is the 2×2 conj-pair block solve — a bug locus.
function _syl_dlasy2(
        ltranl::Bool, ltranr::Bool, isgn::Int, n1::Int, n2::Int,
        TL::AbstractMatrix{R}, TR::AbstractMatrix{R}, b11::R, b21::R, b12::R, b22::R
    ) where {R <: Real}
    ZERO = zero(R); ONE = one(R); TWO = R(2); HALF = R(0.5); EIGHT = R(8)
    eps_p = eps(R)
    smlnum = _syl_safmin(R) / eps_p
    sgn = R(isgn)
    info = 0
    x11 = ZERO; x21 = ZERO; x12 = ZERO; x22 = ZERO; scale = ONE; xnorm = ZERO
    k = n1 + n1 + n2 - 2
    if k == 1
        # 1×1 : (TL + sgn*TR) x = B
        tau1 = TL[1, 1] + sgn * TR[1, 1]
        bet = abs(tau1)
        if bet <= smlnum
            tau1 = smlnum; bet = smlnum; info = 1
        end
        gam = abs(b11)
        smlnum * gam > bet && (scale = ONE / gam)
        x11 = (b11 * scale) / tau1
        xnorm = abs(x11)
        return x11, x21, x12, x22, scale, xnorm, info
    elseif k == 2 || k == 3
        # 2-unknown systems (n1=1,n2=2 ⇒ k=2 ; n1=2,n2=1 ⇒ k=3)
        tmp1 = ZERO; tmp2 = ZERO; tmp3 = ZERO; tmp4 = ZERO
        btmp1 = ZERO; btmp2 = ZERO; smin = ZERO
        if k == 2
            smin = max(
                eps_p * max(
                    abs(TL[1, 1]), abs(TR[1, 1]), abs(TR[1, 2]),
                    abs(TR[2, 1]), abs(TR[2, 2])
                ), smlnum
            )
            tmp1 = TL[1, 1] + sgn * TR[1, 1]
            tmp4 = TL[1, 1] + sgn * TR[2, 2]
            if ltranr
                tmp2 = sgn * TR[2, 1]; tmp3 = sgn * TR[1, 2]
            else
                tmp2 = sgn * TR[1, 2]; tmp3 = sgn * TR[2, 1]
            end
            btmp1 = b11; btmp2 = b12
        else
            smin = max(
                eps_p * max(
                    abs(TR[1, 1]), abs(TL[1, 1]), abs(TL[1, 2]),
                    abs(TL[2, 1]), abs(TL[2, 2])
                ), smlnum
            )
            tmp1 = TL[1, 1] + sgn * TR[1, 1]
            tmp4 = TL[2, 2] + sgn * TR[1, 1]
            if ltranl
                tmp2 = TL[1, 2]; tmp3 = TL[2, 1]
            else
                tmp2 = TL[2, 1]; tmp3 = TL[1, 2]
            end
            btmp1 = b11; btmp2 = b21
        end
        tmp = (tmp1, tmp2, tmp3, tmp4)
        locu12 = (3, 4, 1, 2); locl21 = (2, 1, 4, 3); locu22 = (4, 3, 2, 1)
        xswpiv = (false, false, true, true); bswpiv = (false, true, false, true)
        ipiv = 1; big = abs(tmp[1])
        for j in 2:4
            abs(tmp[j]) > big && (big = abs(tmp[j]); ipiv = j)
        end
        u11 = tmp[ipiv]
        if abs(u11) <= smin
            info = 1; u11 = smin
        end
        u12 = tmp[locu12[ipiv]]
        l21 = tmp[locl21[ipiv]] / u11
        u22 = tmp[locu22[ipiv]] - u12 * l21
        xswap = xswpiv[ipiv]; bswap = bswpiv[ipiv]
        if abs(u22) <= smin
            info = 1; u22 = smin
        end
        if bswap
            temp = btmp2
            btmp2 = btmp1 - l21 * temp
            btmp1 = temp
        else
            btmp2 = btmp2 - l21 * btmp1
        end
        if (TWO * smlnum) * abs(btmp2) > abs(u22) || (TWO * smlnum) * abs(btmp1) > abs(u11)
            scale = HALF / max(abs(btmp1), abs(btmp2))
            btmp1 *= scale; btmp2 *= scale
        end
        xa2 = btmp2 / u22
        xa1 = btmp1 / u11 - (u12 / u11) * xa2
        if xswap
            temp = xa2; xa2 = xa1; xa1 = temp
        end
        x11 = xa1
        if n1 == 1
            x12 = xa2
            xnorm = abs(x11) + abs(x12)
        else
            x21 = xa2
            xnorm = max(abs(x11), abs(x21))
        end
        return x11, x21, x12, x22, scale, xnorm, info
    end
    # k == 4 : full 2×2×2 block, solve the 4×4 Kronecker system with complete pivoting
    smin = max(abs(TR[1, 1]), abs(TR[1, 2]), abs(TR[2, 1]), abs(TR[2, 2]))
    smin = max(smin, abs(TL[1, 1]), abs(TL[1, 2]), abs(TL[2, 1]), abs(TL[2, 2]))
    smin = max(eps_p * smin, smlnum)
    # `t16` IS ZEROED AT THE BORROW and that is LOAD-BEARING: the writes below cover only twelve of the
    # sixteen entries — [1,4], [4,1], [2,3], [3,2] are never written — yet the complete-pivot search scans
    # all sixteen and the elimination reads and updates them. Stale entries pick a wrong pivot, i.e. a
    # wrong ANSWER, not noise. btmp/jpiv/tmpv need none (btmp fully written just below; jpiv[4] never
    # written AND never read; tmpv written back-to-front so each read is of an already-written slot).
    # The scope covers only this k==4 tail — the k∈{1,2} arms above return before ever needing scratch.
    @scope arn begin
        t16 = borrow!(arn, R, 4, 4); fill!(t16, ZERO)
        btmp = borrow!(arn, R, 4)
        jpiv = borrow!(arn, Int, 4)
        tmpv = borrow!(arn, R, 4)
        t16[1, 1] = TL[1, 1] + sgn * TR[1, 1]
        t16[2, 2] = TL[2, 2] + sgn * TR[1, 1]
        t16[3, 3] = TL[1, 1] + sgn * TR[2, 2]
        t16[4, 4] = TL[2, 2] + sgn * TR[2, 2]
        if ltranl
            t16[1, 2] = TL[2, 1]; t16[2, 1] = TL[1, 2]; t16[3, 4] = TL[2, 1]; t16[4, 3] = TL[1, 2]
        else
            t16[1, 2] = TL[1, 2]; t16[2, 1] = TL[2, 1]; t16[3, 4] = TL[1, 2]; t16[4, 3] = TL[2, 1]
        end
        if ltranr
            t16[1, 3] = sgn * TR[1, 2]; t16[2, 4] = sgn * TR[1, 2]
            t16[3, 1] = sgn * TR[2, 1]; t16[4, 2] = sgn * TR[2, 1]
        else
            t16[1, 3] = sgn * TR[2, 1]; t16[2, 4] = sgn * TR[2, 1]
            t16[3, 1] = sgn * TR[1, 2]; t16[4, 2] = sgn * TR[1, 2]
        end
        btmp[1] = b11; btmp[2] = b21; btmp[3] = b12; btmp[4] = b22
        for i in 1:3
            xmax = ZERO; ipsv = i; jpsv = i
            for ip in i:4, jp in i:4
                if abs(t16[ip, jp]) >= xmax
                    xmax = abs(t16[ip, jp]); ipsv = ip; jpsv = jp
                end
            end
            if ipsv != i
                for c in 1:4
                    t16[ipsv, c], t16[i, c] = t16[i, c], t16[ipsv, c]
                end
                btmp[i], btmp[ipsv] = btmp[ipsv], btmp[i]
            end
            if jpsv != i
                for r in 1:4
                    t16[r, jpsv], t16[r, i] = t16[r, i], t16[r, jpsv]
                end
            end
            jpiv[i] = jpsv
            abs(t16[i, i]) < smin && (info = 1; t16[i, i] = smin)
            for j in (i + 1):4
                t16[j, i] = t16[j, i] / t16[i, i]
                btmp[j] = btmp[j] - t16[j, i] * btmp[i]
                for kk in (i + 1):4
                    t16[j, kk] = t16[j, kk] - t16[j, i] * t16[i, kk]
                end
            end
        end
        abs(t16[4, 4]) < smin && (info = 1; t16[4, 4] = smin)
        if (EIGHT * smlnum) * abs(btmp[1]) > abs(t16[1, 1]) ||
                (EIGHT * smlnum) * abs(btmp[2]) > abs(t16[2, 2]) ||
                (EIGHT * smlnum) * abs(btmp[3]) > abs(t16[3, 3]) ||
                (EIGHT * smlnum) * abs(btmp[4]) > abs(t16[4, 4])
            scale = (ONE / EIGHT) / max(abs(btmp[1]), abs(btmp[2]), abs(btmp[3]), abs(btmp[4]))
            for i in 1:4
                btmp[i] *= scale
            end
        end
        for i in 1:4                                   # tmpv (owned, above) is written back-to-front here
            kk = 5 - i
            temp = ONE / t16[kk, kk]
            tmpv[kk] = btmp[kk] * temp
            for j in (kk + 1):4
                tmpv[kk] = tmpv[kk] - (temp * t16[kk, j]) * tmpv[j]
            end
        end
        for i in 1:3
            if jpiv[4 - i] != 4 - i
                tmpv[4 - i], tmpv[jpiv[4 - i]] = tmpv[jpiv[4 - i]], tmpv[4 - i]
            end
        end
        x11 = tmpv[1]; x21 = tmpv[2]; x12 = tmpv[3]; x22 = tmpv[4]
        xnorm = max(abs(tmpv[1]) + abs(tmpv[3]), abs(tmpv[2]) + abs(tmpv[4]))
        return x11, x21, x12, x22, scale, xnorm, info
    end
end

# ── DTRSYL, REAL quasi-triangular A (m×m), B (n×n) ────────────────────────────────────────────────────
function _dtrsyl!(
        trana::AbstractChar, tranb::AbstractChar, isgn::Int,
        A::AbstractMatrix{R}, B::AbstractMatrix{R}, C::AbstractMatrix{R}
    ) where {R <: Real}
    ZERO = zero(R); ONE = one(R)
    m = size(A, 1); n = size(B, 1)
    notrna = trana === 'N'; notrnb = tranb === 'N'
    (m == 0 || n == 0) && return C, ONE, 0
    eps_p = eps(R)
    smlnum = _syl_safmin(R)
    bignum = ONE / smlnum
    smlnum = smlnum * R(m * n) / eps_p
    bignum = ONE / smlnum
    # SMIN = max(smlnum, eps*max|A|, eps*max|B|)
    amax = ZERO; @inbounds for j in 1:m, i in 1:m
        amax = max(amax, abs(A[i, j]))
    end
    bmax = ZERO; @inbounds for j in 1:n, i in 1:n
        bmax = max(bmax, abs(B[i, j]))
    end
    smin = max(smlnum, eps_p * amax, eps_p * bmax)
    # By rows, each of the four kinds gets its own copy of the loop: the tests on `notrna` and `notrnb`
    # would otherwise run once for every small sum.
    if m <= _ROWSUM_MAX
        s, info = notrna ?
            (notrnb ? _dtrsyl_loop!(true, true, true, isgn, A, B, C, smin, bignum) : _dtrsyl_loop!(true, false, true, isgn, A, B, C, smin, bignum)) :
            (notrnb ? _dtrsyl_loop!(false, true, true, isgn, A, B, C, smin, bignum) : _dtrsyl_loop!(false, false, true, isgn, A, B, C, smin, bignum))
    else
        s, info = @noinline _dtrsyl_loop!(notrna, notrnb, false, isgn, A, B, C, smin, bignum)
    end
    return C, s, info
end

@inline function _dtrsyl_loop!(
        notrna::Bool, notrnb::Bool, byrow::Bool, isgn::Int, A, B, C::AbstractMatrix{R}, smin::R, bignum::R
    ) where {R <: Real}
    ZERO = zero(R); ONE = one(R)
    m = size(A, 1); n = size(B, 1)
    sgn = R(isgn); info = 0
    scale = Ref(ONE)   # Ref{R}, concrete: closure-mutated locals must not be plain captured-and-reassigned (Core.Box, trim-unsafe)
    # `byrow` forms each right-hand side as dtrsyl does, with two dots (`rhs`), and is the faster way for
    # few rows (`_ROWSUM_MAX`).
    # Most of those dots walk a row of A, B or C. With more rows every sum is applied along columns:
    #   * the B-side term of a column block uses only finished columns of X, so it is subtracted from the
    #     whole block, one gemv per column, before the block is solved;
    #   * for op(A) = A the A-side term walks a row of A, so after each block is solved the rows still to
    #     be solved are updated, C[1:k1-1, l] -= A[1:k1-1, k1:k2]·X[k1:k2, l];
    #   * for op(A) = Aᵀ it is already a dot of two columns, A[1:k1-1, k] and C[1:k1-1, l] (`rhs`).
    # Every update is linear in C, so rescaling all of C against overflow (`scaleC!`) keeps them
    # consistent. The 1×1 / 2×2 block solves and the order they run in are dtrsyl's.
    # C[k, l] less the sums not yet subtracted from it, for row k of the block k1:k2 and column l of l1:l2.
    @inline function rhs(k, k1, k2, l, l1, l2)
        if byrow
            sa = ZERO; sb = ZERO
            @inbounds for i in (notrna ? ((k2 + 1):m) : (1:(k1 - 1)))
                sa += (notrna ? A[k, i] : A[i, k]) * C[i, l]
            end
            @inbounds for j in (notrnb ? (1:(l1 - 1)) : ((l2 + 1):n))
                sb += C[k, j] * (notrnb ? B[j, l] : B[l, j])
            end
            return @inbounds C[k, l] - (sa + sgn * sb)
        end
        notrna && return @inbounds C[k, l]
        s = ZERO
        @inbounds @simd for i in 1:(k1 - 1)
            s = muladd(A[i, k], C[i, l], s)
        end
        return @inbounds C[k, l] - s
    end
    @inline function scaleC!(sc)
        return if sc != ONE
            @inbounds for jj in 1:n, ii in 1:m
                C[ii, jj] *= sc
            end
            scale[] *= sc
        end
    end
    # small quasi-tri block views
    Ablk(k1, k2) = view(A, k1:k2, k1:k2)
    Bblk(l1, l2) = view(B, l1:l2, l1:l2)

    # Column blocks run left to right for op(B) = B and right to left for Bᵀ; row blocks bottom to top
    # for op(A) = A and top to bottom for Aᵀ. A block is 2 wide where the quasi-triangular factor has a
    # nonzero subdiagonal entry.
    L = notrnb ? 1 : n
    @inbounds while notrnb ? L <= n : L >= 1
        if notrnb
            l1 = L; l2 = (L < n && B[L + 1, L] != ZERO) ? L + 1 : L; L = l2 + 1
        else
            l2 = L; l1 = (L > 1 && B[L, L - 1] != ZERO) ? L - 1 : L; L = l1 - 1
        end
        for l in l1:l2                                          # B-side term, from the finished columns
            byrow && break
            if notrnb
                l1 > 1 && _gemv!(false, false, m, l1 - 1, -sgn, view(C, :, 1:(l1 - 1)), view(B, 1:(l1 - 1), l), 1, ONE, view(C, :, l), 1)
            else
                l2 < n && _gemv!(false, false, m, n - l2, -sgn, view(C, :, (l2 + 1):n), view(B, l, (l2 + 1):n), 1, ONE, view(C, :, l), 1)
            end
        end
        K = notrna ? m : 1
        while notrna ? K >= 1 : K <= m
            if notrna
                k2 = K; k1 = (K > 1 && A[K, K - 1] != ZERO) ? K - 1 : K; K = k1 - 1
            else
                k1 = K; k2 = (K < m && A[K + 1, K] != ZERO) ? K + 1 : K; K = k2 + 1
            end
            if l1 == l2 && k1 == k2
                vec = rhs(k1, k1, k2, l1, l1, l2)
                scaloc = ONE; a11 = A[k1, k1] + sgn * B[l1, l1]; da11 = abs(a11)
                if da11 <= smin
                    a11 = smin; da11 = smin; info = 1
                end
                db = abs(vec)
                da11 < ONE && db > ONE && db > bignum * da11 && (scaloc = ONE / db)
                x = (vec * scaloc) / a11; scaleC!(scaloc); C[k1, l1] = x
            elseif l1 == l2
                v1 = rhs(k1, k1, k2, l1, l1, l2); v2 = rhs(k2, k1, k2, l1, l1, l2)
                x1, x2, scaloc, ie = _syl_dlaln2(!notrna, smin, A[k1, k1], A[k1, k2], A[k2, k1], A[k2, k2], v1, v2, -sgn * B[l1, l1])
                ie != 0 && (info = 1); scaleC!(scaloc); C[k1, l1] = x1; C[k2, l1] = x2
            elseif k1 == k2
                v1 = sgn * rhs(k1, k1, k2, l1, l1, l2); v2 = sgn * rhs(k1, k1, k2, l2, l1, l2)
                x1, x2, scaloc, ie = _syl_dlaln2(notrnb, smin, B[l1, l1], B[l1, l2], B[l2, l1], B[l2, l2], v1, v2, -sgn * A[k1, k1])
                ie != 0 && (info = 1); scaleC!(scaloc); C[k1, l1] = x1; C[k1, l2] = x2
            else
                v11 = rhs(k1, k1, k2, l1, l1, l2); v12 = rhs(k1, k1, k2, l2, l1, l2)
                v21 = rhs(k2, k1, k2, l1, l1, l2); v22 = rhs(k2, k1, k2, l2, l1, l2)
                x11, x21, x12, x22, scaloc, _, ie = _syl_dlasy2(!notrna, !notrnb, isgn, 2, 2, Ablk(k1, k2), Bblk(l1, l2), v11, v21, v12, v22)
                ie != 0 && (info = 1); scaleC!(scaloc)
                C[k1, l1] = x11; C[k1, l2] = x12; C[k2, l1] = x21; C[k2, l2] = x22
            end
            if notrna && !byrow && k1 > 1                       # A-side term, for the rows above
                # Plain loops: a gemv call on one or two columns costs more than the sum at small m.
                for l in l1:l2
                    if k1 == k2
                        t = C[k1, l]
                        @simd for i in 1:(k1 - 1)
                            C[i, l] = muladd(-t, A[i, k1], C[i, l])
                        end
                    else
                        t1 = C[k1, l]; t2 = C[k2, l]
                        @simd for i in 1:(k1 - 1)
                            C[i, l] = muladd(-t2, A[i, k2], muladd(-t1, A[i, k1], C[i, l]))
                        end
                    end
                end
            end
        end
    end
    return scale[], info
end

# ── ZTRSYL, COMPLEX triangular A (m×m), B (n×n) ────────────────────────────────────────────────────────
function _ztrsyl!(
        trana::AbstractChar, tranb::AbstractChar, isgn::Int,
        A::AbstractMatrix{TC}, B::AbstractMatrix{TC}, C::AbstractMatrix{TC}
    ) where {TC <: Complex}
    R = real(TC)
    ONE = one(R)
    m = size(A, 1); n = size(B, 1)
    notrna = trana === 'N'; notrnb = tranb === 'N'
    cabs1(z) = abs(real(z)) + abs(imag(z))
    (m == 0 || n == 0) && return C, ONE, 0
    eps_p = eps(R)
    smlnum = _syl_safmin(R)
    bignum = ONE / smlnum
    smlnum = smlnum * R(m * n) / eps_p
    bignum = ONE / smlnum
    amax = zero(R); @inbounds for j in 1:m, i in 1:m
        amax = max(amax, cabs1(A[i, j]))
    end
    bmax = zero(R); @inbounds for j in 1:n, i in 1:n
        bmax = max(bmax, cabs1(B[i, j]))
    end
    smin = max(smlnum, eps_p * amax, eps_p * bmax)
    if m <= _ROWSUM_MAX            # as in `_dtrsyl!`
        s, info = notrna ?
            (notrnb ? _ztrsyl_loop!(true, true, true, isgn, A, B, C, smin, bignum) : _ztrsyl_loop!(true, false, true, isgn, A, B, C, smin, bignum)) :
            (notrnb ? _ztrsyl_loop!(false, true, true, isgn, A, B, C, smin, bignum) : _ztrsyl_loop!(false, false, true, isgn, A, B, C, smin, bignum))
    else
        s, info = _ztrsyl_cols!(notrna, notrnb, isgn, A, B, C, smin, bignum)
    end
    return C, s, info
end

# ESCAPE AUDIT (@scope arn): `w` goes to `_ztrsyl_loop!`, which writes it and hands it to `_gemv!` as the
# vector x; neither keeps it. What returns is two numbers.
@noinline function _ztrsyl_cols!(notrna::Bool, notrnb::Bool, isgn::Int, A, B, C::AbstractMatrix{TC}, smin, bignum) where {TC}
    @scope arn begin
        w = borrow!(arn, TC, size(B, 1))
        return _ztrsyl_loop!(notrna, notrnb, false, isgn, A, B, C, smin, bignum, w)
    end
end

@inline function _ztrsyl_loop!(
        notrna::Bool, notrnb::Bool, byrow::Bool, isgn::Int, A, B, C::AbstractMatrix{TC}, smin::R, bignum::R, w = nothing
    ) where {R <: Real, TC <: Complex{R}}
    ONE = one(R)
    m = size(A, 1); n = size(B, 1)
    cabs1(z) = abs(real(z)) + abs(imag(z))
    sgn = TC(isgn); info = 0
    scale = Ref(ONE)                   # as in `_dtrsyl_loop!`

    # The sums are applied along columns, as in `_dtrsyl!`: the B-side term of column l before it is
    # solved with gemv, the A-side term for op(A) = A added to
    # the rows above after each solve, and for Aᴴ as a ZDOTC of two columns.
    @inline function rhs(k, l)
        if byrow
            sa = zero(TC); sb = zero(TC)
            @inbounds for i in (notrna ? ((k + 1):m) : (1:(k - 1)))
                sa += (notrna ? A[k, i] : conj(A[i, k])) * C[i, l]
            end
            @inbounds for j in (notrnb ? (1:(l - 1)) : ((l + 1):n))
                sb += notrnb ? C[k, j] * B[j, l] : conj(C[k, j]) * B[l, j]
            end
            return @inbounds C[k, l] - (sa + sgn * (notrnb ? sb : conj(sb)))
        end
        (notrna || k == 1) && return @inbounds C[k, l]
        return @inbounds C[k, l] - _dotc(k - 1, view(A, 1:(k - 1), k), 1, view(C, 1:(k - 1), l), 1)
    end
    @inline function scaleC!(sc)
        return if sc != ONE
            @inbounds for jj in 1:n, ii in 1:m
                C[ii, jj] *= sc
            end
            scale[] *= sc
        end
    end

    @inbounds for l in (notrnb ? (1:n) : (n:-1:1))
        if byrow
            # `rhs` takes both sums
        elseif notrnb                                            # B-side term, from the finished columns
            l > 1 && _gemv!(false, false, m, l - 1, -sgn, view(C, :, 1:(l - 1)), view(B, 1:(l - 1), l), 1, one(TC), view(C, :, l), 1)
        elseif l < n                                             # the same with w = conj(B[l, l+1:n])
            for j in (l + 1):n
                w[j] = conj(B[l, j])
            end
            _gemv!(false, false, m, n - l, -sgn, view(C, :, (l + 1):n), view(w, (l + 1):n), 1, one(TC), view(C, :, l), 1)
        end
        for k in (notrna ? (m:-1:1) : (1:m))
            vec = rhs(k, l)
            a11 = notrna ? (notrnb ? A[k, k] + sgn * B[l, l] : A[k, k] + sgn * conj(B[l, l])) :
                (notrnb ? conj(A[k, k]) + sgn * B[l, l] : conj(A[k, k] + sgn * B[l, l]))
            scaloc = ONE; da11 = cabs1(a11)
            if da11 <= smin
                a11 = TC(smin); da11 = smin; info = 1
            end
            db = cabs1(vec); da11 < ONE && db > ONE && db > bignum * da11 && (scaloc = ONE / db)
            x = (vec * scaloc) / a11; scaleC!(scaloc); C[k, l] = x
            if notrna && !byrow
                @simd for i in 1:(k - 1)
                    C[i, l] = muladd(-x, A[i, k], C[i, l])
                end
            end
        end
    end
    return scale[], info
end

"""
    trsyl!(transa, transb, isgn, A, B, C) -> (C, scale)

Solve the triangular Sylvester equation `op(A)·X + isgn·X·op(B) = scale·C` in place (LAPACK
`dtrsyl`/`ztrsyl`). `A` (m×m) and `B` (n×n) are the (quasi-)upper-triangular Schur factors, `C` (m×n)
holds the right-hand side on entry and the solution `X` on exit. `op(M) = M`, `Mᵀ`, or `Mᴴ` for
`trans = 'N'`, `'T'`, `'C'`; for real matrices `'T'` and `'C'` are the same, and for complex matrices
only `'N'` and `'C'` are accepted (`'T'` throws `ArgumentError`, as in `ztrsyl`). `isgn = ±1`. `scale ∈ (0,1]` is chosen to avoid overflow. Backs
`sylvester`/`lyap`. Generic over `T<:Real` (dlaln2/dlasy2 1×1/2×2 block solves, real Schur form with
conjugate-pair 2×2 blocks) and `T<:Complex` (scalar back-substitution, fully triangular factors).
"""
@gated function trsyl!(
        transa::AbstractChar, transb::AbstractChar, isgn::Integer,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, C::AbstractMatrix{T}
    ) where {T}
    Base.require_one_based_indexing(A, B, C)
    C, scale, _ = _trsyl_info!(transa, transb, isgn, A, B, C)
    return C, scale
end

# trsyl! plus dtrsyl's `info`: 1 when A and B have close or common eigenvalues and a perturbed value was
# used, 0 otherwise. Either way C holds a solution, which is why the public entry returns it without
# throwing; the C-ABI shim reports this `info`.
function _trsyl_info!(
        transa::AbstractChar, transb::AbstractChar, isgn::Integer,
        A::AbstractMatrix{T}, B::AbstractMatrix{T}, C::AbstractMatrix{T}
    ) where {T}
    Base.require_one_based_indexing(A, B, C)
    (transa === 'N' || transa === 'T' || transa === 'C') ||
        throw(ArgumentError("trsyl!: transa must be 'N', 'T' or 'C'"))
    (transb === 'N' || transb === 'T' || transb === 'C') ||
        throw(ArgumentError("trsyl!: transb must be 'N', 'T' or 'C'"))
    (isgn == 1 || isgn == -1) || throw(ArgumentError("trsyl!: isgn must be ±1"))
    # ztrsyl has no plain transpose: op is 'N' or 'C' for complex factors.
    (T <: Complex && (transa === 'T' || transb === 'T')) &&
        throw(ArgumentError("trsyl!: transa and transb must be 'N' or 'C' for complex matrices"))
    m = size(A, 1); n = size(B, 1)
    (size(A, 2) == m && size(B, 2) == n) || throw(DimensionMismatch("trsyl!: A, B must be square"))
    (size(C, 1) == m && size(C, 2) == n) || throw(DimensionMismatch("trsyl!: C must be m×n"))
    return _trsyl_dispatch!(transa, transb, Int(isgn), A, B, C)
end

_trsyl_dispatch!(ta, tb, isgn, A::AbstractMatrix{<:Real}, B, C) = _dtrsyl!(ta, tb, isgn, A, B, C)
_trsyl_dispatch!(ta, tb, isgn, A::AbstractMatrix{<:Complex}, B, C) = _ztrsyl!(ta, tb, isgn, A, B, C)
