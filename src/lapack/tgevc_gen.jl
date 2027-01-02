# LAPACK GENERALIZED eigenvector kernel (companion to qz.jl):
#   tgevc — generalized eigenvectors of a (quasi-)upper-triangular pencil (S,P) by back-substitution.
# CORRECTNESS-FIRST port of Reference-LAPACK dtgevc/ztgevc, SIDE='R' (right eigenvectors — the common
# case, needed by `eigen(A,B)`). Uses qz.jl's _lag2/_ladiv/_zladiv/_qz_safmin and its argument checks.
#
# HOWMNY: 'A' overwrite VR with eigenvectors of the pencil (S,P); 'B' back-transform — VR holds the
# right generalized Schur vectors Z on input and receives the eigenvectors of the original pencil (Z·x).
# Real path uses the general DLALN2 1×1/2×2 solve; complex path is guarded triangular back-substitution.
# Generic over T (s/d/c/z). Left eigenvectors (SIDE='L') are a documented follow-up.

# ── DLALN2 (general: solves (ca·A − w·D)·X = s·B, A na×na, D=diag(d1,d2)), Reference-LAPACK dlaln2.f ────
const _QZLN_IPIVOT = ((1, 2, 3, 4), (2, 1, 4, 3), (3, 4, 1, 2), (4, 3, 2, 1))
const _QZLN_ZSWAP = (false, false, true, true)
const _QZLN_RSWAP = (false, true, false, true)

# Returns (x11, x21, x12, x22, scale, xnorm, info). Only the used entries are meaningful.
function _laln2(
        ltrans::Bool, na::Int, nw::Int, smin::R, ca::R, a11::R, a12::R, a21::R, a22::R,
        d1::R, d2::R, b11::R, b21::R, b12::R, b22::R, wr::R, wi::R
    ) where {R <: Real}
    ONE = one(R); ZERO = zero(R)
    smlnum = R(2) * _qz_safmin(R); bignum = ONE / smlnum; smini = max(smin, smlnum)
    scale = ONE; info = 0
    x11 = ZERO; x21 = ZERO; x12 = ZERO; x22 = ZERO; xnorm = ZERO
    if na == 1
        if nw == 1
            csr = ca * a11 - wr * d1; cnorm = abs(csr)
            if cnorm < smini
                csr = smini; cnorm = smini; info = 1
            end
            bnorm = abs(b11)
            if cnorm < ONE && bnorm > ONE
                bnorm > bignum * cnorm && (scale = ONE / bnorm)
            end
            x11 = (b11 * scale) / csr; xnorm = abs(x11)
        else
            csr = ca * a11 - wr * d1; csi = -wi * d1; cnorm = abs(csr) + abs(csi)
            if cnorm < smini
                csr = smini; csi = ZERO; cnorm = smini; info = 1
            end
            bnorm = abs(b11) + abs(b12)
            if cnorm < ONE && bnorm > ONE
                bnorm > bignum * cnorm && (scale = ONE / bnorm)
            end
            x11, x12 = _ladiv(scale * b11, scale * b12, csr, csi)
            xnorm = abs(x11) + abs(x12)
        end
    else
        cr11 = ca * a11 - wr * d1; cr22 = ca * a22 - wr * d2
        if ltrans
            cr12 = ca * a21; cr21 = ca * a12
        else
            cr21 = ca * a21; cr12 = ca * a12
        end
        crv = (cr11, cr21, cr12, cr22)
        if nw == 1
            cmax = ZERO; icmax = 0
            for j in 1:4
                if abs(crv[j]) > cmax
                    cmax = abs(crv[j]); icmax = j
                end
            end
            if cmax < smini
                bnorm = max(abs(b11), abs(b21))
                if smini < ONE && bnorm > ONE
                    bnorm > bignum * smini && (scale = ONE / bnorm)
                end
                temp = scale / smini
                x11 = temp * b11; x21 = temp * b21; xnorm = temp * bnorm; info = 1
                return x11, x21, x12, x22, scale, xnorm, info
            end
            piv = _QZLN_IPIVOT[icmax]
            ur11 = crv[icmax]; cr21v = crv[piv[2]]; ur12 = crv[piv[3]]; cr22v = crv[piv[4]]
            ur11r = ONE / ur11; lr21 = ur11r * cr21v; ur22 = cr22v - ur12 * lr21
            abs(ur22) < smini && (ur22 = smini; info = 1)
            if _QZLN_RSWAP[icmax]
                br1 = b21; br2 = b11
            else
                br1 = b11; br2 = b21
            end
            br2 = br2 - lr21 * br1
            bbnd = max(abs(br1 * (ur22 * ur11r)), abs(br2))
            if bbnd > ONE && abs(ur22) < ONE
                bbnd >= bignum * abs(ur22) && (scale = ONE / bbnd)
            end
            xr2 = (br2 * scale) / ur22
            xr1 = (scale * br1) * ur11r - xr2 * (ur11r * ur12)
            if _QZLN_ZSWAP[icmax]
                x11 = xr2; x21 = xr1
            else
                x11 = xr1; x21 = xr2
            end
            xnorm = max(abs(xr1), abs(xr2))
            if xnorm > ONE && cmax > ONE
                if xnorm > bignum / cmax
                    temp = cmax / bignum
                    x11 *= temp; x21 *= temp; xnorm *= temp; scale *= temp
                end
            end
        else
            ci11 = -wi * d1; ci22 = -wi * d2
            civ = (ci11, ZERO, ZERO, ci22)
            cmax = ZERO; icmax = 0
            for j in 1:4
                if abs(crv[j]) + abs(civ[j]) > cmax
                    cmax = abs(crv[j]) + abs(civ[j]); icmax = j
                end
            end
            if cmax < smini
                bnorm = max(abs(b11) + abs(b12), abs(b21) + abs(b22))
                if smini < ONE && bnorm > ONE
                    bnorm > bignum * smini && (scale = ONE / bnorm)
                end
                temp = scale / smini
                x11 = temp * b11; x21 = temp * b21; x12 = temp * b12; x22 = temp * b22
                xnorm = temp * bnorm; info = 1
                return x11, x21, x12, x22, scale, xnorm, info
            end
            piv = _QZLN_IPIVOT[icmax]
            ur11 = crv[icmax]; ui11 = civ[icmax]
            cr21v = crv[piv[2]]; ci21v = civ[piv[2]]
            ur12 = crv[piv[3]]; ui12 = civ[piv[3]]
            cr22v = crv[piv[4]]; ci22v = civ[piv[4]]
            local ur11r, ui11r, lr21, li21, ur12s, ui12s, ur22, ui22
            if icmax == 1 || icmax == 4
                if abs(ur11) > abs(ui11)
                    temp = ui11 / ur11; ur11r = ONE / (ur11 * (ONE + temp^2)); ui11r = -temp * ur11r
                else
                    temp = ur11 / ui11; ui11r = -ONE / (ui11 * (ONE + temp^2)); ur11r = -temp * ui11r
                end
                lr21 = cr21v * ur11r; li21 = cr21v * ui11r
                ur12s = ur12 * ur11r; ui12s = ur12 * ui11r
                ur22 = cr22v - ur12 * lr21; ui22 = ci22v - ur12 * li21
            else
                ur11r = ONE / ur11; ui11r = ZERO
                lr21 = cr21v * ur11r; li21 = ci21v * ur11r
                ur12s = ur12 * ur11r; ui12s = ui12 * ur11r
                ur22 = cr22v - ur12 * lr21 + ui12 * li21
                ui22 = -ur12 * li21 - ui12 * lr21
            end
            u22abs = abs(ur22) + abs(ui22)
            if u22abs < smini
                ur22 = smini; ui22 = ZERO; info = 1
            end
            if _QZLN_RSWAP[icmax]
                br2 = b11; br1 = b21; bi2 = b12; bi1 = b22
            else
                br1 = b11; br2 = b21; bi1 = b12; bi2 = b22
            end
            br2 = br2 - lr21 * br1 + li21 * bi1
            bi2 = bi2 - li21 * br1 - lr21 * bi1
            bbnd = max((abs(br1) + abs(bi1)) * (u22abs * (abs(ur11r) + abs(ui11r))), abs(br2) + abs(bi2))
            if bbnd > ONE && u22abs < ONE
                if bbnd >= bignum * u22abs
                    scale = ONE / bbnd
                    br1 *= scale; bi1 *= scale; br2 *= scale; bi2 *= scale
                end
            end
            xr2, xi2 = _ladiv(br2, bi2, ur22, ui22)
            xr1 = ur11r * br1 - ui11r * bi1 - ur12s * xr2 + ui12s * xi2
            xi1 = ui11r * br1 + ur11r * bi1 - ui12s * xr2 - ur12s * xi2
            if _QZLN_ZSWAP[icmax]
                x11 = xr2; x21 = xr1; x12 = xi2; x22 = xi1
            else
                x11 = xr1; x21 = xr2; x12 = xi1; x22 = xi2
            end
            xnorm = max(abs(xr1) + abs(xi1), abs(xr2) + abs(xi2))
            if xnorm > ONE && cmax > ONE
                if xnorm > bignum / cmax
                    temp = cmax / bignum
                    x11 *= temp; x21 *= temp; x12 *= temp; x22 *= temp
                    xnorm *= temp; scale *= temp
                end
            end
        end
    end
    return x11, x21, x12, x22, scale, xnorm, info
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  tgevc (REAL) — right generalized eigenvectors (dtgevc, SIDE='R')
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# y[1:n] := VR[:, 1:nk]·x[1:nk], out of line as trevc.jl's method for a column of VR.
@noinline function _backtransform!(y::AbstractVector, VR::AbstractMatrix{T}, n::Int, nk::Int, x) where {T}
    _gemv!(false, false, n, nk, one(T), view(VR, :, 1:nk), x, 1, zero(T), y, 1)
    return
end

function _tgevc_right!(
        ilback::Bool, S::AbstractMatrix{R}, P::AbstractMatrix{R},
        VR::AbstractMatrix{R}
    ) where {R <: Real}
    n = size(S, 1)
    ONE = one(R); ZERO = zero(R); SAFETY = R(100)
    safmin = _qz_safmin(R); ulp = eps(R)
    small = safmin * n / ulp; big = ONE / small; bignum = ONE / (safmin * n)
    # cols: 1=Snorm(WORK j) 2=Pnorm(WORK N+j) 3=x.re 4=x.im 5=bt.re 6=bt.im. Kept ONE borrow, not six,
    # because the engine indexes it as W[j, 3+jw] with a RUNTIME column offset. Cols 3–4 are zeroed once
    # here, exactly as the accessor did: col 3 is belt-and-braces (the je-loop re-clears it), col 4 is the
    # one that matters — at nw==1 it is never written, yet W[j,4]/W[j+1,4] are still passed to `_laln2`
    # in live argument slots (dead there for na==1, but an undef borrow would feed uninitialised memory
    # into an argument). Cols 1–2 and 5–6 are written before every read. Exact ld (no anti-aliasing ld:
    # the field it replaces was a plain n×6 `_wsgrow`).
    # ESCAPE AUDIT: `W` never leaves this frame. `_laln2`, `_lag2`, `_ladiv` and `_qz_safmin` take and
    # return SCALARS (`W[j,3]`, `W[j+1,4]`, …). `_backtransform!` receives views of two columns, reads one, writes
    # the other and keeps neither. There is no closure or `do` block here, and the result reaches the
    # caller by element-wise stores into `VR`, never by aliasing `W`. The two `return`s inside the scope
    # (`je - 1` and `0`) are `Int`s. So no handle outlives the block.
    @scope arn begin
        W = borrow!(arn, R, n, 6)
        for jw in 3:4, jr in 1:n
            W[jr, jw] = ZERO
        end
        # column 1-norms of strictly-upper (excluding diagonal blocks)
        anorm = abs(S[1, 1]); n > 1 && (anorm += abs(S[2, 1]))
        bnorm = abs(P[1, 1])
        @inbounds for j in 2:n
            temp = ZERO; temp2 = ZERO
            iend = S[j, j - 1] == ZERO ? j - 1 : j - 2
            for i in 1:iend
                temp += abs(S[i, j]); temp2 += abs(P[i, j])
            end
            W[j, 1] = temp; W[j, 2] = temp2
            for i in (iend + 1):min(j + 1, n)
                temp += abs(S[i, j]); temp2 += abs(P[i, j])
            end
            anorm = max(anorm, temp); bnorm = max(bnorm, temp2)
        end
        ascale = ONE / max(anorm, safmin); bscale = ONE / max(bnorm, safmin)
        ieig = n + 1
        ilcplx = false
        je = n
        @inbounds while je >= 1
            if ilcplx
                ilcplx = false; je -= 1; continue
            end
            nw = 1
            if je > 1 && S[je, je - 1] != ZERO
                ilcplx = true; nw = 2
            end
            # singular pencil → unit eigenvector
            if !ilcplx && abs(S[je, je]) <= safmin && abs(P[je, je]) <= safmin
                ieig -= 1
                for jr in 1:n
                    VR[jr, ieig] = ZERO
                end
                VR[ieig, ieig] = ONE
                je -= 1; continue
            end
            # clear work x columns
            for jw in 0:(nw - 1), jr in 1:n
                W[jr, 3 + jw] = ZERO
            end
            local acoef, bcoefr, bcoefi, acoefa, bcoefa
            if !ilcplx
                temp = ONE / max(abs(S[je, je]) * ascale, abs(P[je, je]) * bscale, safmin)
                salfar = (temp * S[je, je]) * ascale
                sbeta = (temp * P[je, je]) * bscale
                acoef = sbeta * ascale
                bcoefr = salfar * bscale
                bcoefi = ZERO
                scale = ONE
                lsa = abs(sbeta) >= safmin && abs(acoef) < small
                lsb = abs(salfar) >= safmin && abs(bcoefr) < small
                lsa && (scale = (small / abs(sbeta)) * min(anorm, big))
                lsb && (scale = max(scale, (small / abs(salfar)) * min(bnorm, big)))
                if lsa || lsb
                    scale = min(scale, ONE / (safmin * max(ONE, abs(acoef), abs(bcoefr))))
                    acoef = lsa ? ascale * (scale * sbeta) : scale * acoef
                    bcoefr = lsb ? bscale * (scale * salfar) : scale * bcoefr
                end
                acoefa = abs(acoef); bcoefa = abs(bcoefr)
                W[je, 3] = ONE; xmax = ONE
                for jr in 1:(je - 1)
                    W[jr, 3] = bcoefr * P[jr, je] - acoef * S[jr, je]
                end
            else
                s1, tmp1, bcoefr, tmp2, bcoefi = _lag2(
                    S[je - 1, je - 1], S[je, je - 1], S[je - 1, je],
                    S[je, je], P[je - 1, je - 1], P[je - 1, je], P[je, je], safmin * SAFETY
                )
                acoef = s1
                bcoefi == ZERO && return je - 1   # info
                acoefa = abs(acoef); bcoefa = abs(bcoefr) + abs(bcoefi)
                scale = ONE
                (acoefa * ulp < safmin && acoefa >= safmin) && (scale = (safmin / ulp) / acoefa)
                (bcoefa * ulp < safmin && bcoefa >= safmin) && (scale = max(scale, (safmin / ulp) / bcoefa))
                safmin * acoefa > ascale && (scale = ascale / (safmin * acoefa))
                safmin * bcoefa > bscale && (scale = min(scale, bscale / (safmin * bcoefa)))
                if scale != ONE
                    acoef = scale * acoef; acoefa = abs(acoef)
                    bcoefr = scale * bcoefr; bcoefi = scale * bcoefi
                    bcoefa = abs(bcoefr) + abs(bcoefi)
                end
                temp = acoef * S[je, je - 1]
                temp2r = acoef * S[je, je] - bcoefr * P[je, je]
                temp2i = -bcoefi * P[je, je]
                if abs(temp) >= abs(temp2r) + abs(temp2i)
                    W[je, 3] = ONE; W[je, 4] = ZERO
                    W[je - 1, 3] = -temp2r / temp; W[je - 1, 4] = -temp2i / temp
                else
                    W[je - 1, 3] = ONE; W[je - 1, 4] = ZERO
                    temp = acoef * S[je - 1, je]
                    W[je, 3] = (bcoefr * P[je - 1, je - 1] - acoef * S[je - 1, je - 1]) / temp
                    W[je, 4] = bcoefi * P[je - 1, je - 1] / temp
                end
                xmax = max(abs(W[je, 3]) + abs(W[je, 4]), abs(W[je - 1, 3]) + abs(W[je - 1, 4]))
                creala = acoef * W[je - 1, 3]; cimaga = acoef * W[je - 1, 4]
                crealb = bcoefr * W[je - 1, 3] - bcoefi * W[je - 1, 4]
                cimagb = bcoefi * W[je - 1, 3] + bcoefr * W[je - 1, 4]
                cre2a = acoef * W[je, 3]; cim2a = acoef * W[je, 4]
                cre2b = bcoefr * W[je, 3] - bcoefi * W[je, 4]
                cim2b = bcoefi * W[je, 3] + bcoefr * W[je, 4]
                for jr in 1:(je - 2)
                    W[jr, 3] = -creala * S[jr, je - 1] + crealb * P[jr, je - 1] - cre2a * S[jr, je] + cre2b * P[jr, je]
                    W[jr, 4] = -cimaga * S[jr, je - 1] + cimagb * P[jr, je - 1] - cim2a * S[jr, je] + cim2b * P[jr, je]
                end
            end
            dmin = max(ulp * acoefa * anorm, ulp * bcoefa * bnorm, safmin)
            # Columnwise triangular solve of (a S - b P) x = 0
            il2by2 = false
            j = je - nw
            while j >= 1
                if !il2by2 && j > 1 && S[j, j - 1] != ZERO
                    il2by2 = true; j -= 1; continue    # handle as 2×2 next (when it is j:j+1)
                end
                na = il2by2 ? 2 : 1
                bd1 = P[j, j]; bd2 = il2by2 ? P[j + 1, j + 1] : ZERO
                x11, x21, x12, x22, scale, xnorm, iinfo = _laln2(
                    false, na, nw, dmin, acoef,
                    S[j, j], S[j, j + 1], S[j + 1, j], S[j + 1, j + 1], bd1, bd2,
                    W[j, 3], W[j + 1, 3], W[j, 4], W[j + 1, 4], bcoefr, bcoefi
                )
                if scale < ONE
                    for jw in 0:(nw - 1), jr in 1:je
                        W[jr, 3 + jw] *= scale
                    end
                end
                xmax = max(scale * xmax, xnorm)
                # store solution
                W[j, 3] = x11; nw == 2 && (W[j, 4] = x12)
                if na == 2
                    W[j + 1, 3] = x21; nw == 2 && (W[j + 1, 4] = x22)
                end
                if j > 1
                    xscale = ONE / max(ONE, xmax)
                    temp = acoefa * W[j, 1] + bcoefa * W[j, 2]
                    il2by2 && (temp = max(temp, acoefa * W[j + 1, 1] + bcoefa * W[j + 1, 2]))
                    temp = max(temp, acoefa, bcoefa)
                    if temp > bignum * xscale
                        for jw in 0:(nw - 1), jr in 1:je
                            W[jr, 3 + jw] *= xscale
                        end
                        xmax *= xscale
                    end
                    for ja in 1:na
                        if ilcplx
                            creala = acoef * W[j + ja - 1, 3]; cimaga = acoef * W[j + ja - 1, 4]
                            crealb = bcoefr * W[j + ja - 1, 3] - bcoefi * W[j + ja - 1, 4]
                            cimagb = bcoefi * W[j + ja - 1, 3] + bcoefr * W[j + ja - 1, 4]
                            for jr in 1:(j - 1)
                                W[jr, 3] += -creala * S[jr, j + ja - 1] + crealb * P[jr, j + ja - 1]
                                W[jr, 4] += -cimaga * S[jr, j + ja - 1] + cimagb * P[jr, j + ja - 1]
                            end
                        else
                            creala = acoef * W[j + ja - 1, 3]; crealb = bcoefr * W[j + ja - 1, 3]
                            for jr in 1:(j - 1)
                                W[jr, 3] += -creala * S[jr, j + ja - 1] + crealb * P[jr, j + ja - 1]
                            end
                        end
                    end
                end
                il2by2 = false
                j -= 1
            end
            # Copy eigenvector to VR (back-transform if ilback)
            ieig -= nw
            if ilback
                # W[:, 5+jw] := VR[:, 1:je]·W[1:je, 3+jw]
                if n > _ROWSUM_MAX
                    for jw in 0:(nw - 1)
                        _backtransform!(view(W, :, 5 + jw), VR, n, je, view(W, :, 3 + jw))
                    end
                else
                    for jw in 0:(nw - 1)
                        for jr in 1:n
                            W[jr, 5 + jw] = W[1, 3 + jw] * VR[jr, 1]
                        end
                        for jc in 2:je, jr in 1:n
                            W[jr, 5 + jw] += W[jc, 3 + jw] * VR[jr, jc]
                        end
                    end
                end
                for jw in 0:(nw - 1), jr in 1:n
                    VR[jr, ieig + jw] = W[jr, 5 + jw]
                end
                iend = n
            else
                for jw in 0:(nw - 1), jr in 1:n
                    VR[jr, ieig + jw] = W[jr, 3 + jw]
                end
                iend = je
            end
            # scale eigenvector
            xmaxv = ZERO
            if ilcplx
                for jj in 1:iend
                    xmaxv = max(xmaxv, abs(VR[jj, ieig]) + abs(VR[jj, ieig + 1]))
                end
            else
                for jj in 1:iend
                    xmaxv = max(xmaxv, abs(VR[jj, ieig]))
                end
            end
            if xmaxv > safmin
                xscale = ONE / xmaxv
                for jw in 0:(nw - 1), jr in 1:iend
                    VR[jr, ieig + jw] *= xscale
                end
            end
            je -= 1
        end
        return 0
    end
end

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  tgevc (COMPLEX) — right generalized eigenvectors (ztgevc, SIDE='R')
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# The diagonal of P is real. For dual numbers it is real in value: where the value is zero, no factor of
# modulus one makes every partial real, and the whole number is used.
@inline _tgevc_pdiag(z::Complex{R}) where {R} = _plainfloat(R) ? real(z) : z
function _tgevc_right!(
        ilback::Bool, S::AbstractMatrix{C}, P::AbstractMatrix{C},
        VR::AbstractMatrix{C}
    ) where {C <: Complex}
    R = real(C); n = size(S, 1)
    # ztgevc reads only the real part of diag(P), so a complex diagonal would give wrong vectors.
    for j in 1:n
        _valzero(imag(P[j, j])) || throw(ArgumentError("tgevc!: the diagonal of a complex P must be real"))
    end
    ONE = one(R); ZERO = zero(R); CZERO = zero(C); CONE = one(C)
    cabs1(z::Real) = abs(z)
    cabs1(z::Complex) = abs(real(z)) + abs(imag(z))
    safmin = _qz_safmin(R); ulp = eps(R)
    small = safmin * n / ulp; big = ONE / small; bignum = ONE / (safmin * n)
    # No fill! on either borrow, exactly as the accessors had none: `work[1:n]` is written for every jr
    # in 1:n at the top of each je-iteration and `work[n+1:2n]` for every jr in 1:n before it is read
    # back; `rwork[j]`/`rwork[n+j]` are written for every j in 2:n before any read, and rwork[1] /
    # rwork[n+1] are never read. Exact lds — the fields they replace were plain 2n `_wsgrow`s.
    # `rwork` is REAL-typed and `work` element-typed; two separate borrows can no more alias than the two
    # owner objects they replace did.
    # ESCAPE AUDIT: neither handle leaves this frame. The callees reached from the loops below are
    # `_zladiv` and `_qz_safmin`, both scalar-in/scalar-out, and `_backtransform!`, which reads the first half of
    # `work`, writes the second and keeps no handle; `cabs1` is a local closure defined ABOVE
    # this scope over no borrow (it takes its argument by value); nothing is stored in a field or global,
    # and the eigenvectors reach the caller by element-wise stores into `VR`. The single `return 0` is an
    # `Int`. So no handle outlives the block.
    @scope arn begin
        work = borrow!(arn, C, 2n)     # WORK(1:n)=x/sums, WORK(n+1:2n)=back-transform
        rwork = borrow!(arn, R, 2n)    # RWORK(j)=Snorm, RWORK(n+j)=Pnorm (REAL-typed ⇒ a distinct owner)
        anorm = cabs1(S[1, 1]); bnorm = cabs1(P[1, 1])
        @inbounds for j in 2:n
            s = ZERO; b = ZERO
            for i in 1:(j - 1)
                s += cabs1(S[i, j]); b += cabs1(P[i, j])
            end
            rwork[j] = s; rwork[n + j] = b
            anorm = max(anorm, s + cabs1(S[j, j])); bnorm = max(bnorm, b + cabs1(P[j, j]))
        end
        ascale = ONE / max(anorm, safmin); bscale = ONE / max(bnorm, safmin)
        ieig = n + 1
        @inbounds for je in n:-1:1
            ieig -= 1
            if cabs1(S[je, je]) <= safmin && cabs1(_tgevc_pdiag(P[je, je])) <= safmin
                for jr in 1:n
                    VR[jr, ieig] = CZERO
                end
                VR[ieig, ieig] = CONE
                continue
            end
            temp = ONE / max(cabs1(S[je, je]) * ascale, cabs1(_tgevc_pdiag(P[je, je])) * bscale, safmin)
            salpha = (temp * S[je, je]) * ascale
            sbeta = (temp * _tgevc_pdiag(P[je, je])) * bscale
            acoeff = sbeta * ascale
            bcoeff = salpha * bscale
            lsa = cabs1(sbeta) >= safmin && cabs1(acoeff) < small
            lsb = cabs1(salpha) >= safmin && cabs1(bcoeff) < small
            scale = ONE
            lsa && (scale = (small / cabs1(sbeta)) * min(anorm, big))
            lsb && (scale = max(scale, (small / cabs1(salpha)) * min(bnorm, big)))
            if lsa || lsb
                scale = min(scale, ONE / (safmin * max(ONE, cabs1(acoeff), cabs1(bcoeff))))
                acoeff = lsa ? ascale * (scale * sbeta) : scale * acoeff
                bcoeff = lsb ? bscale * (scale * salpha) : scale * bcoeff
            end
            acoefa = cabs1(acoeff); bcoefa = cabs1(bcoeff)
            xmax = ONE
            for jr in 1:n
                work[jr] = CZERO
            end
            work[je] = CONE
            dmin = max(ulp * acoefa * anorm, ulp * bcoefa * bnorm, safmin)
            for jr in 1:(je - 1)
                work[jr] = acoeff * S[jr, je] - bcoeff * P[jr, je]
            end
            work[je] = CONE
            for j in (je - 1):-1:1
                d = acoeff * S[j, j] - bcoeff * P[j, j]
                cabs1(d) <= dmin && (d = complex(dmin))
                if cabs1(d) < ONE
                    if cabs1(work[j]) >= bignum * cabs1(d)
                        temp = ONE / cabs1(work[j])
                        for jr in 1:je
                            work[jr] *= temp
                        end
                    end
                end
                work[j] = _zladiv(-work[j], d)
                if j > 1
                    if cabs1(work[j]) > ONE
                        temp = ONE / cabs1(work[j])
                        if acoefa * rwork[j] + bcoefa * rwork[n + j] >= bignum * temp
                            for jr in 1:je
                                work[jr] *= temp
                            end
                        end
                    end
                    ca = acoeff * work[j]; cb = bcoeff * work[j]
                    for jr in 1:(j - 1)
                        work[jr] += ca * S[jr, j] - cb * P[jr, j]
                    end
                end
            end
            if ilback                                # work[n+1:2n] := VR[:, 1:je]·work[1:je]
                if n > _ROWSUM_MAX
                    _backtransform!(view(work, (n + 1):(2n)), VR, n, je, work)
                else
                    for jr in 1:n
                        acc = CZERO
                        for jc in 1:je
                            acc += VR[jr, jc] * work[jc]
                        end
                        work[n + jr] = acc
                    end
                end
                isrc = n; iend = n
            else
                isrc = 0; iend = je
            end
            xmaxv = ZERO
            for jr in 1:iend
                xmaxv = max(xmaxv, cabs1(work[isrc + jr]))
            end
            if xmaxv > safmin
                temp = ONE / xmaxv
                for jr in 1:iend
                    VR[jr, ieig] = temp * work[isrc + jr]
                end
            else
                iend = 0
            end
            for jr in (iend + 1):n
                VR[jr, ieig] = CZERO
            end
        end
        return 0
    end
end

"""
    tgevc!(side, howmny, S, P, VL, VR) -> info

Generalized eigenvectors of a (quasi-)upper-triangular pencil `(S,P)` (LAPACK dtgevc/ztgevc). Only
`side='R'` (right eigenvectors) is implemented — the common case for `eigen(A,B)`. `howmny='A'` writes
the eigenvectors of `(S,P)` into `VR`; `howmny='B'` back-transforms — `VR` must hold the right
generalized Schur vectors `Z` on entry and receives `Z·x` (eigenvectors of the original pencil).
Generic over `T` (s/d/c/z). `VL` is accepted but unused (`side='R'`).

Returns `info`: 0 on success, or for real `S` the index `j` when the 2×2 block `(j, j+1)` of `(S,P)`
has real eigenvalues, that is, the pencil is not in standardized Schur form; `VR` is then incomplete
and the caller must test `info`. Throws `DimensionMismatch` unless `S`, `P` and `VR` are n×n. An empty
pencil returns 0 at once.
"""
function tgevc!(
        side::AbstractChar, howmny::AbstractChar, S::AbstractMatrix{T}, P::AbstractMatrix{T},
        VL::AbstractMatrix{T}, VR::AbstractMatrix{T}
    ) where {T <: Number}
    Base.require_one_based_indexing(S, P, VL, VR)
    side === 'R' || throw(ArgumentError("tgevc!: only side='R' (right eigenvectors) is implemented"))
    (howmny === 'A' || howmny === 'B') || throw(ArgumentError("tgevc!: howmny must be 'A' or 'B'"))
    n = size(S, 1)
    _qz_square(:tgevc!, "S", S, n); _qz_square(:tgevc!, "P", P, n); _qz_square(:tgevc!, "VR", VR, n)
    iszero(n) && return 0
    ilback = howmny === 'B'
    isnothing(_dualV(real(T))) || return _gate(_tgevc_dual!, ilback, S, P, VR)::Int
    return _tgevc_right!(ilback, S, P, VR)
end

# Dual numbers: the back-substitution runs on a copy of the pencil, for two reasons. The drivers bring
# float matrices into the range it is safe in and leave dual ones alone, so the copy is scaled here. And in
# a 2×2 block of a real pencil P is diagonal in value only (`_qz_firstorder!`, qz.jl), while the
# back-substitution reads just its diagonal: a multiple of the block's second row, subtracted from the
# first in both matrices, clears P[j,j+1]. Neither changes the right eigenvectors.
function _tgevc_dual!(ilback::Bool, S::AbstractMatrix{T}, P::AbstractMatrix{T}, VR::AbstractMatrix{T}) where {T}
    n = size(S, 1)
    @scope arn begin
        Sc = borrow!(arn, T, n, n); Pc = borrow!(arn, T, n, n)
        fa = convert(real(T), _qzfo_scale(S)); fb = convert(real(T), _qzfo_scale(P))
        for j in 1:n, i in 1:n
            Sc[i, j] = S[i, j] * fa; Pc[i, j] = P[i, j] * fb
        end
        if T <: Real
            for j in 1:(n - 1)
                (_qzfo_two(Sc, j + 1) && !_valzero(Pc[j + 1, j + 1])) || continue
                f = Pc[j, j + 1] / Pc[j + 1, j + 1]
                for k in j:n
                    Sc[j, k] -= f * Sc[j + 1, k]; Pc[j, k] -= f * Pc[j + 1, k]
                end
                Pc[j, j + 1] = zero(T)
            end
        end
        return _tgevc_right!(ilback, Sc, Pc, VR)
    end
end
