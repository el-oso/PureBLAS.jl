# Bunch-Kaufman factorization of a symmetric-indefinite / Hermitian matrix.
#
#   sytrf!  A = L·D·Lᵀ  (uplo='L')  or  U·D·Uᵀ  (uplo='U')   — symmetric (real OR complex-symmetric)
#   hetrf!  A = L·D·Lᴴ  (uplo='L')  or  U·D·Uᴴ  (uplo='U')   — Hermitian (complex; real ⇒ same as sytrf!)
#
# D is block-diagonal with 1×1 and 2×2 pivots. `ipiv` follows the LAPACK convention:
#   ipiv[k] > 0                         : 1×1 pivot, rows/cols k and ipiv[k] were interchanged.
#   ipiv[k] = ipiv[k-1] < 0 (uplo='L')  : 2×2 pivot in (k,k+1); rows/cols k+1 and -ipiv[k] interchanged.
#   ipiv[k] = ipiv[k+1] < 0 (uplo='U')  : 2×2 pivot in (k-1,k); rows/cols k-1 and -ipiv[k] interchanged.
#
# The pivot decision copies LAPACK's `dsytf2`/`zhetf2`/`zsytf2` EXACTLY: the α=(1+√17)/8 threshold and
# the 1×1-vs-2×2 selection (ABSAKK ≥ α·COLMAX → 1×1; else the ROWMAX branch).
#
# Two kernels, chosen by `_bk_factor!`:
#   • `_sytf2_lower!`/`_sytf2_upper!` — the UNBLOCKED factorization (`dsytf2`/`zhetf2`/`zsytf2`). Generic
#     scalar loops over any T<:Number, so the path is AD-traceable and trim-safe; the rank-1/rank-2
#     trailing updates are explicit triangular loops (the LAPACK `dsyr`/`dsyr2`/`dger` calls).
#   • `_sytrf_blocked_lower!`/`_sytrf_blocked_upper!` — the BLOCKED factorization (`dsytrf` over
#     `dlasyf`/`zlasyf`/`zlahef` panels) for T<:BlasFloat with unit row stride, real and complex,
#     symmetric and Hermitian.
#
# `sytrs!`/`hetrs!` solve A·X=B from the factors (mirrors `dsytrs`/`zhetrs`/`zsytrs`).

# LAPACK CABS1 / IDAMAX-IZAMAX magnitude: |re|+|im| (== abs on reals).
@inline _bk_cabs1(x::Real) = abs(x)
@inline _bk_cabs1(x::Complex) = abs(real(x)) + abs(imag(x))

# CABS1 of the VALUE: equal to `_bk_cabs1` on every plain number, and a plain real number for a
# ForwardDiff Dual (`_l1v`). Every pivot COMPARISON uses it, so that the pivot sequence, `ipiv` and
# `info` are decided by the values alone and do not depend on the partials.
@inline _cabs1v(x::Real) = _l1v(x)
@inline _cabs1v(x::Complex) = _l1v(real(x)) + _l1v(imag(x))

const _BK_ALPHA = (1 + sqrt(17.0)) / 8   # (1+√17)/8 ≈ 0.6403882, the Bunch-Kaufman pivot threshold
# α in the type of the pivot magnitudes (`real(T)` for plain numbers, the value type for a Dual).
@inline _bk_alpha(::Type{T}) where {T} = oftype(_cabs1v(zero(T)), _BK_ALPHA)

# ---------------------------------------------------------------------------------------------------
# Factorization
# ---------------------------------------------------------------------------------------------------

# Index of the max |·| (CABS1) entry among A[rows, col]; returns the row index. rows must be non-empty.
@inline function _bk_colmax(A, rows::UnitRange{Int}, col::Int)
    imax = first(rows); cmax = _cabs1v(A[imax, col])
    @inbounds for i in rows
        v = _cabs1v(A[i, col])
        if v > cmax
            cmax = v; imax = i
        end
    end
    return imax, cmax
end
# Index of the max |·| entry among A[row, cols] (a row scan); returns the col index.
@inline function _bk_rowmax(A, row::Int, cols::UnitRange{Int})
    jmax = first(cols); rmax = _cabs1v(A[row, jmax])
    @inbounds for j in cols
        v = _cabs1v(A[row, j])
        if v > rmax
            rmax = v; jmax = j
        end
    end
    return jmax, rmax
end

# uplo='L': A = L·D·Lᵀ (herm=false) or L·D·Lᴴ (herm=true). Reads/writes only the lower triangle.
function _sytf2_lower!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, herm::Bool) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = _bk_alpha(T)
    info = 0
    k = 1
    @inbounds while k <= n
        kstep = 1
        absakk = herm ? _cabs1v(real(A[k, k])) : _cabs1v(A[k, k])
        if k < n
            imax, colmax = _bk_colmax(A, (k + 1):n, k)
        else
            imax = k; colmax = zero(alpha)
        end
        kp = k
        if max(absakk, colmax) == 0 || isnan(absakk)     # dsytf2: a NaN pivot is singular, step 1×1
            info == 0 && (info = k)
            kp = k
            herm && (A[k, k] = real(A[k, k]))
        else
            if absakk >= alpha * colmax
                kp = k                                   # 1×1, no interchange
            else
                # ROWMAX: largest off-diagonal in row imax (cols k..imax-1 and rows imax+1..n of col imax)
                _, rowmax = _bk_rowmax(A, imax, k:(imax - 1))
                if imax < n
                    _, rm2 = _bk_colmax(A, (imax + 1):n, imax)
                    rowmax = max(rowmax, rm2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k                               # 1×1 pivot
                elseif (herm ? _cabs1v(real(A[imax, imax])) : _cabs1v(A[imax, imax])) >= alpha * rowmax
                    kp = imax                            # 1×1 pivot, interchange k <-> imax
                else
                    kp = imax; kstep = 2                 # 2×2 pivot
                end
            end
            kk = k + kstep - 1
            if kp != kk
                # interchange rows/cols kk and kp in the trailing submatrix A(k:n,k:n)
                if kp < n
                    for i in (kp + 1):n
                        t = A[i, kk]; A[i, kk] = A[i, kp]; A[i, kp] = t
                    end
                end
                # the crossing strip A(kk+1:kp-1, kk) <-> A(kp, kk+1:kp-1) (conj for Hermitian)
                for j in (kk + 1):(kp - 1)
                    if herm
                        t = conj(A[j, kk]); A[j, kk] = conj(A[kp, j]); A[kp, j] = t
                    else
                        t = A[j, kk]; A[j, kk] = A[kp, j]; A[kp, j] = t
                    end
                end
                herm && (A[kp, kk] = conj(A[kp, kk]))
                if herm
                    r1 = real(A[kk, kk]); A[kk, kk] = real(A[kp, kp]); A[kp, kp] = r1
                else
                    t = A[kk, kk]; A[kk, kk] = A[kp, kp]; A[kp, kp] = t
                end
                if kstep == 2
                    t = A[k + 1, k]; A[k + 1, k] = A[kp, k]; A[kp, k] = t
                end
            end
            if herm
                # D is Hermitian, so its diagonal is real BY DEFINITION — any imaginary part is pure
                # roundoff carried in by the trailing updates. This used to be an `elseif` on the
                # no-interchange path only, and the interchange path realifies A[kk,kk]/A[kp,kp],
                # which for a 2×2 pivot is A[k+1,k+1] and NEVER A[k,k] (kk = k+kstep-1). So a 2×2
                # pivot *with* an interchange left A[k,k] complex: measured ~5e-8 relative residue
                # against LAPACK's exact zero. Unconditional covers all four combinations.
                A[k, k] = real(A[k, k])
                kstep == 2 && (A[k + 1, k + 1] = real(A[k + 1, k + 1]))
            end

            if kstep == 1
                if k < n
                    if herm
                        r1 = one(Tr) / real(A[k, k])
                        for j in (k + 1):n               # rank-1 downdate of lower A(k+1:n,k+1:n)
                            wj = r1 * conj(A[j, k])
                            @simd ivdep for i in j:n
                                A[i, j] -= A[i, k] * wj
                            end
                            A[j, k] *= r1                # scale column below diagonal
                        end
                        A[k, k] = real(A[k, k])
                    else
                        d11 = one(T) / A[k, k]
                        for j in (k + 1):n
                            wj = d11 * A[j, k]
                            @simd ivdep for i in j:n
                                A[i, j] -= A[i, k] * wj
                            end
                            A[j, k] *= d11
                        end
                    end
                end
            else                                          # 2×2 pivot, columns k and k+1
                if k < n - 1
                    if herm
                        d = hypot(real(A[k + 1, k]), imag(A[k + 1, k]))
                        d11 = real(A[k + 1, k + 1]) / d
                        d22 = real(A[k, k]) / d
                        tt = one(Tr) / (d11 * d22 - one(Tr))
                        d21 = A[k + 1, k] / d
                        dm = tt / d
                        for j in (k + 2):n
                            wk = dm * (d11 * A[j, k] - d21 * A[j, k + 1])
                            wkp1 = dm * (d22 * A[j, k + 1] - conj(d21) * A[j, k])
                            @simd ivdep for i in j:n
                                A[i, j] -= A[i, k] * conj(wk) + A[i, k + 1] * conj(wkp1)
                            end
                            A[j, k] = wk; A[j, k + 1] = wkp1
                            A[j, j] = real(A[j, j])
                        end
                    else
                        d21 = A[k + 1, k]
                        d11 = A[k + 1, k + 1] / d21
                        d22 = A[k, k] / d21
                        tt = one(T) / (d11 * d22 - one(T))
                        d21 = tt / d21
                        for j in (k + 2):n
                            wk = d21 * (d11 * A[j, k] - A[j, k + 1])
                            wkp1 = d21 * (d22 * A[j, k + 1] - A[j, k])
                            @simd ivdep for i in j:n
                                A[i, j] -= A[i, k] * wk + A[i, k + 1] * wkp1
                            end
                            A[j, k] = wk; A[j, k + 1] = wkp1
                        end
                    end
                end
            end
        end
        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k + 1] = -kp
        end
        k += kstep
    end
    return info
end

# uplo='U': A = U·D·Uᵀ (herm=false) or U·D·Uᴴ (herm=true). Reads/writes only the upper triangle.
function _sytf2_upper!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, herm::Bool) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = _bk_alpha(T)
    info = 0
    k = n
    @inbounds while k >= 1
        kstep = 1
        absakk = herm ? _cabs1v(real(A[k, k])) : _cabs1v(A[k, k])
        if k > 1
            imax, colmax = _bk_colmax(A, 1:(k - 1), k)
        else
            imax = k; colmax = zero(alpha)
        end
        kp = k
        if max(absakk, colmax) == 0 || isnan(absakk)     # dsytf2: a NaN pivot is singular, step 1×1
            info == 0 && (info = k)
            kp = k
            herm && (A[k, k] = real(A[k, k]))
        else
            if absakk >= alpha * colmax
                kp = k
            else
                _, rowmax = _bk_rowmax(A, imax, (imax + 1):k)
                if imax > 1
                    _, rm2 = _bk_colmax(A, 1:(imax - 1), imax)
                    rowmax = max(rowmax, rm2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif (herm ? _cabs1v(real(A[imax, imax])) : _cabs1v(A[imax, imax])) >= alpha * rowmax
                    kp = imax
                else
                    kp = imax; kstep = 2
                end
            end
            kk = k - kstep + 1
            if kp != kk
                if kp > 1
                    for i in 1:(kp - 1)
                        t = A[i, kk]; A[i, kk] = A[i, kp]; A[i, kp] = t
                    end
                end
                for j in (kp + 1):(kk - 1)
                    if herm
                        t = conj(A[j, kk]); A[j, kk] = conj(A[kp, j]); A[kp, j] = t
                    else
                        t = A[j, kk]; A[j, kk] = A[kp, j]; A[kp, j] = t
                    end
                end
                herm && (A[kp, kk] = conj(A[kp, kk]))
                if herm
                    r1 = real(A[kk, kk]); A[kk, kk] = real(A[kp, kp]); A[kp, kp] = r1
                else
                    t = A[kk, kk]; A[kk, kk] = A[kp, kp]; A[kp, kp] = t
                end
                if kstep == 2
                    t = A[k - 1, k]; A[k - 1, k] = A[kp, k]; A[kp, k] = t
                end
            end
            if herm                                       # see _sytf2_lower!: kk = k-kstep+1 here,
                A[k, k] = real(A[k, k])                   # so a 2×2 interchange missed A[k,k] too
                kstep == 2 && (A[k - 1, k - 1] = real(A[k - 1, k - 1]))
            end

            if kstep == 1
                if k > 1
                    if herm
                        r1 = one(Tr) / real(A[k, k])
                        for j in 1:(k - 1)                # rank-1 downdate on ORIGINAL column k
                            wj = r1 * conj(A[j, k])
                            @simd ivdep for i in 1:j
                                A[i, j] -= A[i, k] * wj
                            end
                        end
                        for j in 1:(k - 1)
                            A[j, k] *= r1
                        end   # then scale column (DSCAL after DSYR)
                        A[k, k] = real(A[k, k])
                    else
                        d11 = one(T) / A[k, k]
                        for j in 1:(k - 1)
                            wj = d11 * A[j, k]
                            @simd ivdep for i in 1:j
                                A[i, j] -= A[i, k] * wj
                            end
                        end
                        for j in 1:(k - 1)
                            A[j, k] *= d11
                        end
                    end
                end
            else                                          # 2×2 pivot, columns k and k-1
                if k > 2
                    if herm
                        d = hypot(real(A[k - 1, k]), imag(A[k - 1, k]))
                        d11 = real(A[k, k]) / d
                        d22 = real(A[k - 1, k - 1]) / d
                        tt = one(Tr) / (d11 * d22 - one(Tr))
                        d12 = A[k - 1, k] / d
                        dm = tt / d
                        for j in (k - 2):-1:1
                            wkm1 = dm * (d11 * A[j, k - 1] - conj(d12) * A[j, k])
                            wk = dm * (d22 * A[j, k] - d12 * A[j, k - 1])
                            for i in j:-1:1
                                A[i, j] -= A[i, k] * conj(wk) + A[i, k - 1] * conj(wkm1)
                            end
                            A[j, k] = wk; A[j, k - 1] = wkm1
                            A[j, j] = real(A[j, j])
                        end
                    else
                        d12 = A[k - 1, k]
                        d22 = A[k - 1, k - 1] / d12
                        d11 = A[k, k] / d12
                        tt = one(T) / (d11 * d22 - one(T))
                        d12 = tt / d12
                        for j in (k - 2):-1:1
                            wkm1 = d12 * (d11 * A[j, k - 1] - A[j, k])
                            wk = d12 * (d22 * A[j, k] - A[j, k - 1])
                            for i in j:-1:1
                                A[i, j] -= A[i, k] * wk + A[i, k - 1] * wkm1
                            end
                            A[j, k] = wk; A[j, k - 1] = wkm1
                        end
                    end
                end
            end
        end
        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k - 1] = -kp
        end
        k -= kstep
    end
    return info
end

# ═══ blocked Bunch-Kaufman (dlasyf) ═══════════════════════════════════════════════════════════════
# `_sytf2_*` updates the whole trailing submatrix after EVERY pivot — a rank-1/rank-2 BLAS-2 sweep.
# `dlasyf` updates only the current column, into a panel W that accumulates L21·D, and defers the
# trailing update to one rank-kb BLAS-3 pass. That is the entire difference, and it is why the
# unblocked kernel measures ~0.5 vs OpenBLAS and degrades monotonically with n.
#
# THE PANEL BOUND. `dlasyf` factors kb ≤ nb columns, not exactly nb, and the bound is on W's COLUMN
# budget, not on rows: the pivot search may and routinely does reach outside the panel, because every
# W column is full height and every interchange swaps full rows of A(:,1:kk) and W. One step consumes
# at most two W columns — k, and k+1 in BOTH the 2×2 case and the 1×1-with-interchange case (which
# materialises column imax into W[:,k+1] and then copies it back). Guarding `k ≤ nb-1` bounds the
# highest column touched at exactly nb, so kb ∈ {nb-1, nb}. A 2×2 that would START at k = nb is never
# attempted — the guard fires and the next panel takes it. That is precisely "a 2×2 pivot cannot
# straddle the panel boundary".
#
# TRAILING UPDATE. Reference master uses one DGEMMTR (gemm into a triangle); PureBLAS has no gemmt,
# so this uses the OLDER dlasyf structure, which is equivalent and maps onto kernels that exist: per
# nb-wide block column, `syr2k!` for the jb×jb diagonal triangle and `gemm!` for the rectangle below.
# A22 -= L21·D·L21ᵀ = L21·Wᵀ, and L21·Wᵀ is symmetric, so ½(L21·Wᵀ + W·L21ᵀ) = L21·Wᵀ exactly — that
# is the syr2k. It costs 2× flops, but ONLY on the diagonal blocks (≈ nb/m of the work, ~3% at
# n=4096), versus running that fraction at BLAS-2 speed; the rectangle stays 1×-flop peak gemm.
# Isolated in `_lasyf_diag!` so reverting to LAPACK's per-column gemv loop is one method body.
function _lasyf_lower!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        W::AbstractMatrix{T}, xs::AbstractVector{T}, nb::Int
    ) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = Tr(_BK_ALPHA)
    info = 0
    k = 1
    @inbounds while !(k >= nb && nb < n) && k <= n
        # W[k:n,k] = A[k:n,k] - A[k:n,1:k-1]·W[k,1:k-1]ᵀ. The W row is strided by ldw, and
        # `_l2_simd_ok` needs incx==1, so gather it contiguously first (the pstrf.jl:276-282 idiom).
        for i in k:n
            W[i, k] = A[i, k]
        end
        if k > 1
            for t in 1:(k - 1)
                xs[t] = W[k, t]
            end
            _gemv!(
                false, false, n - k + 1, k - 1, -one(T),
                view(A, k:n, 1:(k - 1)), xs, 1, one(T), view(W, k:n, k), 1
            )
        end

        kstep = 1
        absakk = _bk_cabs1(W[k, k])
        if k < n
            imax, colmax = _bk_colmax(W, (k + 1):n, k)
        else
            imax = k; colmax = zero(alpha)
        end

        if max(absakk, colmax) == zero(Tr) || isnan(absakk)     # dlasyf: a NaN pivot is singular, 1×1
            info == 0 && (info = k)
            kp = k
            # Column k of A still holds its values from before this panel's update; the updated
            # (zero) column is in W. Store it, so D[k,k] is the zero that `info` reports.
            for i in k:n
                A[i, k] = W[i, k]
            end
        else
            if absakk >= alpha * colmax
                kp = k
            else
                # Materialise column imax into W[:,k+1]; the ROWMAX search then runs against a COLUMN
                # of W rather than a row of A — which is why `_bk_rowmax`'s strided row walk vanishes
                # from the blocked path entirely.
                for i in k:(imax - 1)
                    W[i, k + 1] = A[imax, i]              # transposed strip (symmetric)
                end
                for i in imax:n
                    W[i, k + 1] = A[i, imax]
                end
                if k > 1
                    for t in 1:(k - 1)
                        xs[t] = W[imax, t]
                    end
                    _gemv!(
                        false, false, n - k + 1, k - 1, -one(T),
                        view(A, k:n, 1:(k - 1)), xs, 1, one(T), view(W, k:n, k + 1), 1
                    )
                end
                _, rowmax = _bk_colmax(W, k:(imax - 1), k + 1)
                if imax < n
                    _, r2 = _bk_colmax(W, (imax + 1):n, k + 1)
                    rowmax = max(rowmax, r2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif _bk_cabs1(W[imax, k + 1]) >= alpha * rowmax
                    kp = imax
                    for i in k:n                          # updated imax column becomes the pivot col
                        W[i, k] = W[i, k + 1]
                    end
                else
                    kp = imax; kstep = 2
                end
            end

            kk = k + kstep - 1
            if kp != kk
                # A directed COPY, not a swap: kk is LEAVING the trailing set this step, so the only
                # surviving effect is "row/col kp now holds what kk held". This is where _sytf2_lower!
                # and dlasyf structurally diverge.
                A[kp, kp] = A[kk, kk]
                for j in (kk + 1):(kp - 1)
                    A[kp, j] = A[j, kk]                   # crossing strip, transposed
                end
                for i in (kp + 1):n
                    A[i, kp] = A[i, kk]
                end
                if k > 1                                  # swap rows kk/kp over A's first k-1 columns
                    for j in 1:(k - 1)
                        t = A[kk, j]; A[kk, j] = A[kp, j]; A[kp, j] = t
                    end
                end
                for j in 1:kk                             # and over W's first kk columns
                    t = W[kk, j]; W[kk, j] = W[kp, j]; W[kp, j] = t
                end
            end

            if kstep == 1
                for i in k:n
                    A[i, k] = W[i, k]
                end
                if k < n
                    r1 = one(T) / A[k, k]
                    for i in (k + 1):n
                        A[i, k] *= r1
                    end
                end
            else
                if k < n - 1
                    d21 = W[k + 1, k]
                    d11 = W[k + 1, k + 1] / d21
                    d22 = W[k, k] / d21
                    tt = one(T) / (d11 * d22 - one(T))
                    d21 = tt / d21
                    for j in (k + 2):n
                        A[j, k] = d21 * (d11 * W[j, k] - W[j, k + 1])
                        A[j, k + 1] = d21 * (d22 * W[j, k + 1] - W[j, k])
                    end
                end
                A[k, k] = W[k, k]
                A[k + 1, k] = W[k + 1, k]
                A[k + 1, k + 1] = W[k + 1, k + 1]
            end
        end

        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k + 1] = -kp
        end
        k += kstep
    end

    kb = k - 1
    if kb > 0
        # Trailing update over nb-wide block columns (see the header on why not gemmt).
        j = k
        while j <= n
            jb = min(nb, n - j + 1)
            _lasyf_diag!(
                view(A, j:(j + jb - 1), j:(j + jb - 1)),
                view(A, j:(j + jb - 1), 1:kb), view(W, j:(j + jb - 1), 1:kb), false
            )  # up=false
            if j + jb <= n
                # `_gemm_trailing!`, not the kwarg `gemm!`: the latter gates on `C isa StridedMatrix`,
                # which PtrMatrix is NOT, so a Mode-1 / .so caller would silently take the generic
                # kernel (banded_chol.jl:517-521 documents the same trap). It threads when the shape
                # earns it; a bare `_gemm_core!` cannot, because its `nw` says which worker the caller
                # IS rather than asking for any.
                _gemm_trailing!(
                    view(A, (j + jb):n, j:(j + jb - 1)),
                    view(A, (j + jb):n, 1:kb), view(W, j:(j + jb - 1), 1:kb),
                    -one(T), one(T), false, true, false
                )
            end
            j += jb
        end

        # Put L21 in standard form: partially undo the row interchanges in columns 1:k-1, backwards.
        # The panel swapped FULL rows so the trailing BLAS-3 sees a consistent block; `_sytrs_*`
        # expects dsytf2's convention, where column p carries no permutation from steps after p.
        # Skip this and the factor is internally consistent but wrong against LAPACK.
        j = kb
        while j >= 1
            jj = j
            jp = ipiv[j]
            if jp < 0
                jp = -jp; j -= 1
            end
            j -= 1
            if jp != jj && j >= 1
                for c in 1:j
                    t = A[jp, c]; A[jp, c] = A[jj, c]; A[jj, c] = t
                end
            end
            j <= 1 && break
        end
    end
    return kb, info
end

# A22 -= L·Wᵀ on the `uplo` triangle only. L·Wᵀ = L·D·Lᵀ is symmetric, so ½(L·Wᵀ + W·Lᵀ) is exactly
# it — one existing BLAS-3 call in place of LAPACK's jb per-column gemv loop, at 2× flops on the
# diagonal blocks only. Val-dispatched so the symmetric/Hermitian split is a compile-time choice
# (the pstrf.jl:74-79 pattern); `her2k!` additionally zeroes the imaginary diagonal for free, which
# is what zlahef's A(JJ,JJ)=DBLE(...) bracketing exists to do.
@inline function _lasyf_diag!(C, L, Wv, up::Bool)
    T = eltype(C)
    syr2k!(C, L, Wv; uplo = up ? 'U' : 'L', trans = 'N', alpha = -one(T) / 2, beta = one(T))
    return C
end

# ═══ Hermitian blocked panel (zlahef) ═════════════════════════════════════════════════════════════
# A SEPARATE kernel, not a Val{HERM} thread through `_lasyf_*`: zlahef realifies the diagonal at
# points with no symmetric counterpart, conjugates the crossing strip, scales by a REAL reciprocal,
# and its 2×2 inverse is asymmetric in the conjugates.
#
# ONE DELIBERATE DEVIATION from the reference, and it simplifies rather than complicates. zlahef
# stores conj(W) below the diagonal (ZLACGV after every store) purely so its trailing update can be a
# plain 'T' gemm — "note that conjg(W) is actually stored". PureBLAS's `_gemm_core!` takes a `cB` flag
# and `her2k!` wants W UNCONJUGATED, so storing conj(W) would mean conjugating it back. Keeping W as
# the true L21·D moves the conjugation to exactly two places:
#   (1) the panel gemv's x vector, which is a ROW of W from previous columns — conjugated during the
#       gather that `_l2_simd_ok` needs anyway, so it is free;
#   (2) the trailing update, cB = true (Wᴴ) instead of 'T'.
# Everything else — the 2×2 inverse, the 1×1 store, the pivot tests — reads W_true in the reference
# too, because its ZLACGV happens AFTER those reads. So no other site changes.
# Correctness of (2): A22 -= L21·D·L21ᴴ = L21·(L21·D)ᴴ = L21·Wᴴ, using D = Dᴴ.
function _lahef_lower!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        W::AbstractMatrix{T}, xs::AbstractVector{T}, nb::Int
    ) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = Tr(_BK_ALPHA)
    info = 0
    k = 1
    @inbounds while !(k >= nb && nb < n) && k <= n
        W[k, k] = real(A[k, k])                            # D's diagonal is real by definition
        for i in (k + 1):n
            W[i, k] = A[i, k]
        end
        if k > 1
            for t in 1:(k - 1)
                xs[t] = conj(W[k, t])                      # see deviation (1)
            end
            _gemv!(
                false, false, n - k + 1, k - 1, -one(T),
                view(A, k:n, 1:(k - 1)), xs, 1, one(T), view(W, k:n, k), 1
            )
        end
        W[k, k] = real(W[k, k])

        kstep = 1
        absakk = abs(real(W[k, k]))
        if k < n
            imax, colmax = _bk_colmax(W, (k + 1):n, k)
        else
            imax = k; colmax = zero(alpha)
        end

        if max(absakk, colmax) == zero(Tr) || isnan(absakk)     # dlasyf: a NaN pivot is singular, 1×1
            info == 0 && (info = k)
            kp = k
            # Store the updated (zero) column from W, as in the symmetric panel.
            for i in k:n
                A[i, k] = W[i, k]
            end
            A[k, k] = real(W[k, k])
        else
            if absakk >= alpha * colmax
                kp = k
            else
                for i in k:(imax - 1)
                    W[i, k + 1] = conj(A[imax, i])         # transposed strip, CONJUGATED
                end
                W[imax, k + 1] = real(A[imax, imax])
                for i in (imax + 1):n
                    W[i, k + 1] = A[i, imax]
                end
                if k > 1
                    for t in 1:(k - 1)
                        xs[t] = conj(W[imax, t])
                    end
                    _gemv!(
                        false, false, n - k + 1, k - 1, -one(T),
                        view(A, k:n, 1:(k - 1)), xs, 1, one(T), view(W, k:n, k + 1), 1
                    )
                end
                W[imax, k + 1] = real(W[imax, k + 1])
                _, rowmax = _bk_colmax(W, k:(imax - 1), k + 1)
                if imax < n
                    _, r2 = _bk_colmax(W, (imax + 1):n, k + 1)
                    rowmax = max(rowmax, r2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif abs(real(W[imax, k + 1])) >= alpha * rowmax
                    kp = imax
                    for i in k:n
                        W[i, k] = W[i, k + 1]
                    end
                else
                    kp = imax; kstep = 2
                end
            end

            kk = k + kstep - 1
            if kp != kk
                A[kp, kp] = real(A[kk, kk])
                for j in (kk + 1):(kp - 1)
                    A[kp, j] = conj(A[j, kk])              # crossing strip, CONJUGATED
                end
                for i in (kp + 1):n
                    A[i, kp] = A[i, kk]
                end
                if k > 1
                    for j in 1:(k - 1)
                        t = A[kk, j]; A[kk, j] = A[kp, j]; A[kp, j] = t
                    end
                end
                for j in 1:kk
                    t = W[kk, j]; W[kk, j] = W[kp, j]; W[kp, j] = t
                end
            end

            if kstep == 1
                for i in k:n
                    A[i, k] = W[i, k]
                end
                if k < n
                    r1 = one(Tr) / real(A[k, k])           # REAL reciprocal (zdscal)
                    for i in (k + 1):n
                        A[i, k] *= r1
                    end
                end
            else
                if k < n - 1
                    d21 = W[k + 1, k]
                    d11 = W[k + 1, k + 1] / d21
                    d22 = W[k, k] / conj(d21)              # asymmetric in the conjugates
                    tt = one(Tr) / (real(d11 * d22) - one(Tr))
                    d21 = tt / d21
                    cd21 = conj(d21)
                    for j in (k + 2):n
                        A[j, k] = cd21 * (d11 * W[j, k] - W[j, k + 1])
                        A[j, k + 1] = d21 * (d22 * W[j, k + 1] - W[j, k])
                    end
                end
                A[k, k] = W[k, k]
                A[k + 1, k] = W[k + 1, k]
                A[k + 1, k + 1] = W[k + 1, k + 1]
            end
        end

        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k + 1] = -kp
        end
        k += kstep
    end

    kb = k - 1
    if kb > 0
        j = k
        while j <= n
            jb = min(nb, n - j + 1)
            # her2k additionally zeroes the imaginary diagonal for free, which is what zlahef's
            # A(JJ,JJ) = DBLE(...) bracketing exists to do.
            her2k!(
                view(A, j:(j + jb - 1), j:(j + jb - 1)),
                view(A, j:(j + jb - 1), 1:kb), view(W, j:(j + jb - 1), 1:kb);
                uplo = 'L', trans = 'N', alpha = -one(T) / 2, beta = one(Tr)
            )
            if j + jb <= n
                _gemm_trailing!(
                    view(A, (j + jb):n, j:(j + jb - 1)),
                    view(A, (j + jb):n, 1:kb), view(W, j:(j + jb - 1), 1:kb),
                    -one(T), one(T), false, true, true
                )             # cB=true ⇒ Wᴴ
            end
            j += jb
        end

        j = kb
        while j >= 1
            jj = j
            jp = ipiv[j]
            if jp < 0
                jp = -jp; j -= 1
            end
            j -= 1
            if jp != jj && j >= 1
                for c in 1:j
                    t = A[jp, c]; A[jp, c] = A[jj, c]; A[jj, c] = t
                end
            end
            j <= 1 && break
        end
    end
    return kb, info
end

# uplo='U' panel. NOT a mirror of the lower code shape: it works BACKWARDS from column n and indexes
# W by `kw = nb + k - n`, so the panel occupies W[:, kw..nb] and the first column written is W[:,nb].
# The second search column goes LEFTWARD into W[:,kw-1]. Everything else — the α test, the directed
# copy on interchange, the two-W-column budget that bounds kb — is the same argument as the lower
# panel (see its header).
function _lasyf_upper!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        W::AbstractMatrix{T}, xs::AbstractVector{T}, nb::Int
    ) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = Tr(_BK_ALPHA)
    info = 0
    k = n
    @inbounds while true
        kw = nb + k - n
        ((k <= n - nb + 1 && nb < n) || k < 1) && break

        for i in 1:k
            W[i, kw] = A[i, k]
        end
        if k < n
            for t in 1:(n - k)
                xs[t] = W[k, kw + t]
            end
            _gemv!(
                false, false, k, n - k, -one(T),
                view(A, 1:k, (k + 1):n), xs, 1, one(T), view(W, 1:k, kw), 1
            )
        end

        kstep = 1
        absakk = _bk_cabs1(W[k, kw])
        if k > 1
            imax, colmax = _bk_colmax(W, 1:(k - 1), kw)
        else
            imax = k; colmax = zero(alpha)
        end

        if max(absakk, colmax) == zero(Tr) || isnan(absakk)     # dlasyf: a NaN pivot is singular, 1×1
            info == 0 && (info = k)
            kp = k
            # Column k of A still holds its values from before this panel's update; the updated
            # (zero) column is in W. Store it, so D[k,k] is the zero that `info` reports.
            for i in 1:k
                A[i, k] = W[i, kw]
            end
        else
            if absakk >= alpha * colmax
                kp = k
            else
                for i in 1:imax
                    W[i, kw - 1] = A[i, imax]
                end
                for i in (imax + 1):k
                    W[i, kw - 1] = A[imax, i]              # transposed strip (symmetric)
                end
                if k < n
                    for t in 1:(n - k)
                        xs[t] = W[imax, kw + t]
                    end
                    _gemv!(
                        false, false, k, n - k, -one(T),
                        view(A, 1:k, (k + 1):n), xs, 1, one(T), view(W, 1:k, kw - 1), 1
                    )
                end
                _, rowmax = _bk_colmax(W, (imax + 1):k, kw - 1)
                if imax > 1
                    _, r2 = _bk_colmax(W, 1:(imax - 1), kw - 1)
                    rowmax = max(rowmax, r2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif _bk_cabs1(W[imax, kw - 1]) >= alpha * rowmax
                    kp = imax
                    for i in 1:k
                        W[i, kw] = W[i, kw - 1]
                    end
                else
                    kp = imax; kstep = 2
                end
            end

            kk = k - kstep + 1
            kkw = nb + kk - n
            if kp != kk
                A[kp, kp] = A[kk, kk]
                for j in (kp + 1):(kk - 1)
                    A[kp, j] = A[j, kk]                   # crossing strip, transposed
                end
                for i in 1:(kp - 1)
                    A[i, kp] = A[i, kk]
                end
                if k < n
                    for j in (k + 1):n
                        t = A[kk, j]; A[kk, j] = A[kp, j]; A[kp, j] = t
                    end
                end
                for j in kkw:nb
                    t = W[kk, j]; W[kk, j] = W[kp, j]; W[kp, j] = t
                end
            end

            if kstep == 1
                for i in 1:k
                    A[i, k] = W[i, kw]
                end
                r1 = one(T) / A[k, k]
                for i in 1:(k - 1)
                    A[i, k] *= r1
                end
            else
                if k > 2
                    d21 = W[k - 1, kw]
                    d11 = W[k, kw] / d21
                    d22 = W[k - 1, kw - 1] / d21
                    tt = one(T) / (d11 * d22 - one(T))
                    d21 = tt / d21
                    for j in 1:(k - 2)
                        A[j, k - 1] = d21 * (d11 * W[j, kw - 1] - W[j, kw])
                        A[j, k] = d21 * (d22 * W[j, kw] - W[j, kw - 1])
                    end
                end
                A[k - 1, k - 1] = W[k - 1, kw - 1]
                A[k - 1, k] = W[k - 1, kw]
                A[k, k] = W[k, kw]
            end
        end

        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k - 1] = -kp
        end
        k -= kstep
    end

    kb = n - k
    if kb > 0
        kw = nb + k - n
        j = ((k - 1) ÷ nb) * nb + 1                        # block columns BACKWARDS
        while j >= 1
            jb = min(nb, k - j + 1)
            if jb > 0
                _lasyf_diag!(
                    view(A, j:(j + jb - 1), j:(j + jb - 1)),
                    view(A, j:(j + jb - 1), (k + 1):n),
                    view(W, j:(j + jb - 1), (kw + 1):nb), true
                )
                if j > 1
                    _gemm_trailing!(
                        view(A, 1:(j - 1), j:(j + jb - 1)),
                        view(A, 1:(j - 1), (k + 1):n),
                        view(W, j:(j + jb - 1), (kw + 1):nb),
                        -one(T), one(T), false, true, false
                    )
                end
            end
            j -= nb
        end

        # Undo the panel interchanges in columns k+1:n, walking UPWARD (the lower path walks down).
        j = k + 1
        while true
            jj = j
            jp = ipiv[j]
            if jp < 0
                jp = -jp; j += 1
            end
            j += 1
            if jp != jj && j <= n
                for c in j:n
                    t = A[jp, c]; A[jp, c] = A[jj, c]; A[jj, c] = t
                end
            end
            j >= n && break
        end
    end
    return kb, info
end

# Blocked driver (dsytrf, lower). THREE things bite here, all of which produce a factor that looks
# plausible and passes a closed-loop residual test:
#  (1) `kb`, NOT `nb`, advances k — the panel stops short whenever a 2×2 would straddle the boundary.
#  (2) The ipiv LOCAL→GLOBAL remap is SIGN-AWARE: positives get +k-1, negatives -k+1. A naive
#      `+= k-1` corrupts every 2×2 block outside the first panel.
#  (3) info is offset by k-1 (the sub-problem is the TRAILING block here; the upper driver's is the
#      LEADING one and needs neither remap nor offset).
# `_sytf2_lower!` remains the tail (k > n-nb), the whole path for non-BlasFloat T, and the small-n
# path — the last falls out structurally from nb >= n with no extra threshold.
function _sytrf_blocked_lower!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, nb::Int, herm::Bool = false
    ) where {T}
    n = size(A, 1)
    # Arena borrows (arena.jl), not the owned `sylw` field: `W` is the dlasyf panel (n×nb) and `xs` the
    # contiguous gather of a W ROW for the panel gemv. The `ld` IS load-bearing and is reproduced with
    # `_offway_ld`, verbatim the rule the field carried (workspace.jl:479-480): W's columns are the
    # trailing gemm's B operand and the panel gemv's y, both stride-sensitive, so the leading dimension
    # is kept off the L1 quarter-way stride. Both are hoisted above the panel loop below — one borrow of
    # each per factorization, not per panel. No `fill!`: every element read is written by the
    # copy-then-gemv of the same step, exactly as with the field.
    # NOTHING ESCAPES: `W`/`xs` go only to `_lasyf_lower!`/`_lahef_lower!`, which use them as scratch and
    # forward slices onward to `_gemv!`, `_lasyf_diag!`(→`syr2k!`), `her2k!` and `_gemm_core!`. Every one
    # of those writes through its arguments and returns; none stores a handle in a field, a global or a
    # closure, and neither panel returns W or xs (both return `(kb, info)`, plain Ints).
    @scope arn begin
        W = borrow!(arn, T, n, nb, _offway_ld(n, T))
        xs = borrow!(arn, T, nb)
        info = 0
        k = 1
        @inbounds while k <= n
            if k <= n - nb
                kb, iinfo = herm ? _lahef_lower!(view(A, k:n, k:n), view(ipiv, k:n), W, xs, nb) :
                    _lasyf_lower!(view(A, k:n, k:n), view(ipiv, k:n), W, xs, nb)
            else
                iinfo = _sytf2_lower!(view(A, k:n, k:n), view(ipiv, k:n), herm)
                kb = n - k + 1
            end
            info == 0 && iinfo > 0 && (info = iinfo + k - 1)
            for j in k:(k + kb - 1)
                ipiv[j] = ipiv[j] > 0 ? ipiv[j] + k - 1 : ipiv[j] - k + 1
            end
            k += kb
        end
        return info
    end
end

# Hermitian uplo='U' panel (zlahef upper). Same W convention as `_lahef_lower!` (unconjugated; see its
# header). CAREFUL: the 2×2 inverse's conjugates are SWAPPED relative to the lower panel —
# d11 = W[k,kw]/conj(d21) and d22 = W[k-1,kw-1]/d21 here, against d11 = W[k+1,k+1]/d21 and
# d22 = W[k,k]/conj(d21) there; and A[j,k-1] takes d21 while A[j,k] takes conj(d21), also the reverse
# of the lower panel. That is the reference's own asymmetry, not a transcription slip.
function _lahef_upper!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer},
        W::AbstractMatrix{T}, xs::AbstractVector{T}, nb::Int
    ) where {T}
    n = size(A, 1)
    Tr = real(T)
    alpha = Tr(_BK_ALPHA)
    info = 0
    k = n
    @inbounds while true
        kw = nb + k - n
        ((k <= n - nb + 1 && nb < n) || k < 1) && break

        for i in 1:(k - 1)
            W[i, kw] = A[i, k]
        end
        W[k, kw] = real(A[k, k])
        if k < n
            for t in 1:(n - k)
                xs[t] = conj(W[k, kw + t])
            end
            _gemv!(
                false, false, k, n - k, -one(T),
                view(A, 1:k, (k + 1):n), xs, 1, one(T), view(W, 1:k, kw), 1
            )
            W[k, kw] = real(W[k, kw])
        end

        kstep = 1
        absakk = abs(real(W[k, kw]))
        if k > 1
            imax, colmax = _bk_colmax(W, 1:(k - 1), kw)
        else
            imax = k; colmax = zero(alpha)
        end

        if max(absakk, colmax) == zero(Tr) || isnan(absakk)     # dlasyf: a NaN pivot is singular, 1×1
            info == 0 && (info = k)
            kp = k
            # Store the updated (zero) column from W, as in the symmetric panel.
            for i in 1:k
                A[i, k] = W[i, kw]
            end
            A[k, k] = real(W[k, kw])
        else
            if absakk >= alpha * colmax
                kp = k
            else
                for i in 1:(imax - 1)
                    W[i, kw - 1] = A[i, imax]
                end
                W[imax, kw - 1] = real(A[imax, imax])
                for i in (imax + 1):k
                    W[i, kw - 1] = conj(A[imax, i])        # transposed strip, CONJUGATED
                end
                if k < n
                    for t in 1:(n - k)
                        xs[t] = conj(W[imax, kw + t])
                    end
                    _gemv!(
                        false, false, k, n - k, -one(T),
                        view(A, 1:k, (k + 1):n), xs, 1, one(T), view(W, 1:k, kw - 1), 1
                    )
                    W[imax, kw - 1] = real(W[imax, kw - 1])
                end
                _, rowmax = _bk_colmax(W, (imax + 1):k, kw - 1)
                if imax > 1
                    _, r2 = _bk_colmax(W, 1:(imax - 1), kw - 1)
                    rowmax = max(rowmax, r2)
                end
                if absakk >= alpha * colmax * (colmax / rowmax)
                    kp = k
                elseif abs(real(W[imax, kw - 1])) >= alpha * rowmax
                    kp = imax
                    for i in 1:k
                        W[i, kw] = W[i, kw - 1]
                    end
                else
                    kp = imax; kstep = 2
                end
            end

            kk = k - kstep + 1
            kkw = nb + kk - n
            if kp != kk
                A[kp, kp] = real(A[kk, kk])
                for j in (kp + 1):(kk - 1)
                    A[kp, j] = conj(A[j, kk])              # crossing strip, CONJUGATED
                end
                for i in 1:(kp - 1)
                    A[i, kp] = A[i, kk]
                end
                if k < n
                    for j in (k + 1):n
                        t = A[kk, j]; A[kk, j] = A[kp, j]; A[kp, j] = t
                    end
                end
                for j in kkw:nb
                    t = W[kk, j]; W[kk, j] = W[kp, j]; W[kp, j] = t
                end
            end

            if kstep == 1
                for i in 1:k
                    A[i, k] = W[i, kw]
                end
                r1 = one(Tr) / real(A[k, k])               # REAL reciprocal (zdscal)
                for i in 1:(k - 1)
                    A[i, k] *= r1
                end
            else
                if k > 2
                    d21 = W[k - 1, kw]
                    d11 = W[k, kw] / conj(d21)             # SWAPPED vs the lower panel
                    d22 = W[k - 1, kw - 1] / d21
                    tt = one(Tr) / (real(d11 * d22) - one(Tr))
                    d21 = tt / d21
                    cd21 = conj(d21)
                    for j in 1:(k - 2)
                        A[j, k - 1] = d21 * (d11 * W[j, kw - 1] - W[j, kw])
                        A[j, k] = cd21 * (d22 * W[j, kw] - W[j, kw - 1])
                    end
                end
                A[k - 1, k - 1] = W[k - 1, kw - 1]
                A[k - 1, k] = W[k - 1, kw]
                A[k, k] = W[k, kw]
            end
        end

        if kstep == 1
            ipiv[k] = kp
        else
            ipiv[k] = -kp; ipiv[k - 1] = -kp
        end
        k -= kstep
    end

    kb = n - k
    if kb > 0
        kw = nb + k - n
        j = ((k - 1) ÷ nb) * nb + 1
        while j >= 1
            jb = min(nb, k - j + 1)
            if jb > 0
                her2k!(
                    view(A, j:(j + jb - 1), j:(j + jb - 1)),
                    view(A, j:(j + jb - 1), (k + 1):n),
                    view(W, j:(j + jb - 1), (kw + 1):nb);
                    uplo = 'U', trans = 'N', alpha = -one(T) / 2, beta = one(Tr)
                )
                if j > 1
                    _gemm_trailing!(
                        view(A, 1:(j - 1), j:(j + jb - 1)),
                        view(A, 1:(j - 1), (k + 1):n),
                        view(W, j:(j + jb - 1), (kw + 1):nb),
                        -one(T), one(T), false, true, true
                    )          # cB=true ⇒ Wᴴ
                end
            end
            j -= nb
        end

        j = k + 1
        while true
            jj = j
            jp = ipiv[j]
            if jp < 0
                jp = -jp; j += 1
            end
            j += 1
            if jp != jj && j <= n
                for c in j:n
                    t = A[jp, c]; A[jp, c] = A[jj, c]; A[jj, c] = t
                end
            end
            j >= n && break
        end
    end
    return kb, info
end

# Blocked driver (dsytrf, upper). DELIBERATELY asymmetric with the lower driver, and the asymmetry is
# the copy-paste hazard: the upper sub-problem is the LEADING block A[1:k,1:k], so its indices are
# already GLOBAL — there is no ipiv remap and no info offset here. Getting that wrong yields a factor
# that is self-consistent under PureBLAS's own solve but wrong against LAPACK.
function _sytrf_blocked_upper!(
        A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, nb::Int, herm::Bool = false
    ) where {T}
    n = size(A, 1)
    # Same two borrows, same `_offway_ld` reasoning, as `_sytrf_blocked_lower!` — see its comment.
    # NOTHING ESCAPES: `W`/`xs` reach only `_lasyf_upper!`/`_lahef_upper!` and, through them, `_gemv!`,
    # `_lasyf_diag!`(→`syr2k!`), `her2k!` and `_gemm_core!`; all write through and return, none retains a
    # handle, and the panels return `(kb, info)`.
    @scope arn begin
        W = borrow!(arn, T, n, nb, _offway_ld(n, T))
        xs = borrow!(arn, T, nb)
        info = 0
        k = n
        @inbounds while k >= 1
            if k > nb
                kb, iinfo = herm ? _lahef_upper!(view(A, 1:k, 1:k), ipiv, W, xs, nb) :
                    _lasyf_upper!(view(A, 1:k, 1:k), ipiv, W, xs, nb)
            else
                iinfo = _sytf2_upper!(view(A, 1:k, 1:k), ipiv, herm)
                kb = k
            end
            info == 0 && iinfo > 0 && (info = iinfo)      # NO offset (leading sub-problem)
            k -= kb
        end
        return info
    end
end

# PDM tier: DERIVE — and unusually for this file, the formula is over a PROBLEM parameter (n) with NO
# machine-dependent constant in it, which is why it needs no Pin and no OncePerProcess (so it is also
# trim-safe, with nothing to pin in juliac/build.jl).
#
# The shape nb ~ sqrt(n) is EMPIRICAL, established on the fleet rather than derived from a residency
# argument — the same status, and the same precedent, as `_lu_nb` (lu.jl:6-19), whose n-formula and
# clamp bounds are likewise measured-validated literals explicitly documented as NOT derived. A
# residency model is falsified here: panel-fits-L1 gives a bound that DECREASES with n, while the
# measured optimum RISES with n.
#
# Prediction vs per-cell argmax, Zen4 freq-locked, PB/OB (pred = 8*ceil(isqrt(n)/8), clamp [16,96]):
#   sytrf F64   n=128 pred16 1.61 (best 24: 1.65)   n=256 pred16 1.73*   n=512 pred24 1.53*
#               n=1024 pred32 1.28*                 n=2048 pred48 1.11*
#   hetrf C64   n=128 pred16 1.17*   n=256 pred16 1.35*   n=512 pred24 1.22 (best 32: 1.23)
#               n=1024 pred32 1.16*                 n=2048 pred48 1.14 (best 64: 1.16)
# 7 of 10 cells hit the argmax exactly; the worst miss costs 2.4%. It beats a single measured constant
# where the gate is tightest: F64 n=2048 reaches 1.11 against 1.02 for the nb=24 the measure ladder
# selected, and for C64 the formula wins at EVERY size against that ladder's nb=48.
#
# The clamp bounds are measured, not guessed: nb=8 loses at every size on both types (0.70-1.38 — the
# panel gemv stops amortizing), and nb=96 never wins (<= 1.12 everywhere — the trailing gemms rank too
# high for what the panel buys). 8 is a rounding quantum rather than a tuning value; the response is
# flat enough between adjacent multiples (<3%) that it does not matter.
#
# A Preference still overrides, for calibration or to A/B the formula on an unseen box.
#
# THE FLEET SPLIT — this is the D-vs-M decision made by measurement, not by preference. Running the
# same sweep on Zen3 (W=4) CONFIRMED the shape for REAL and FALSIFIED it for COMPLEX:
#
#   sytrf F64, Zen3 PB/OB at the predicted nb:  1.44  1.47  1.37  1.24  1.17   (n=128…2048)
#     gates at every size; argmax differs at n=128 (24: 1.58) and n=2048 (96: 1.19), worst loss 9%.
#   hetrf C64, Zen3 PB/OB at the predicted nb:  1.02  0.97  0.95  0.96  1.03
#     THREE GATE MISSES. Zen3 argmax is 32/48/48/96/96 against Zen4 s 16/16/32/32/64 — roughly a
#     factor of two, i.e. the complex optimum is MICROARCHITECTURE-dependent while the real one is not.
#
# So: real is DERIVE (the formula, fleet-validated on two µarchs), and complex is MEASURE over a
# multiplier of that same shape — which is what the PDM ladder prescribes for a knob whose optimum our
# own model mispredicts on a box we own. The candidate set is derived (small integer multiples of the
# validated real shape), so both the bounds and the selection adapt to unseen hardware. Checked: on
# Zen3 multiplier 2 gives 1.19/1.15/1.09/1.07/1.12 — every cell gates; on Zen4 multiplier 1 gives
# 1.17/1.35/1.22/1.16/1.14. The likely mechanism is that a complex rank-k gemm needs a larger k to
# reach peak on AVX2 than on AVX-512 (cf. `_clu_nb`, lu.jl:24-29, which grows faster than `_lu_nb`
# for exactly that reason) — plausible but NOT verified, so the knob is measured rather than modelled.
# `sytrf_nb` is a Pin-tier USER override (force a flat nb); its default is the derived
# `_sytrf_nb_shape(n)` and no benchmark sits behind it, so the trim build has nothing to compile out.
# The Measure-tier knob in this file is `sytrf_cmult` below, which IS pinned in juliac/build.jl.
# PDM: Derived — panel width from the shape function; only the multiplier below it is measured. | tune: n/a
const _SYTRF_NB_PREF = @load_preference("sytrf_nb", nothing)   # pin-ok: user override, no benchmark behind it
# PDM: Measured — the complex multiplier is the Measure-tier knob here; gate-measured 3, the duel never picked it. | tune: candidate
const _SYTRF_CMULT_PREF = @load_preference("sytrf_cmult", nothing)
@inline _sytrf_nb_shape(n::Int) = 8 * cld(isqrt(n), 8)
@static if isnothing(_SYTRF_NB_PREF)
    @inline _sytrf_nb(::Type{T}, n::Int) where {T <: BlasReal} =
        clamp(_sytrf_nb_shape(n), 16, 96)
    # THE MEASURE-TIER QUANTITY IS THE MULTIPLIER, NOT `nb` — so `sytrf_cmult` is what gets pinned.
    # Pinning `sytrf_nb` instead would take the `else` branch below, whose value is FLAT: it discards
    # `_sytrf_nb_shape(n)` entirely, so the trimmed .so would use one blocking factor at every n while
    # the Julia path scales it with isqrt(n). Pinning the multiplier keeps the derived size shape and
    # only fixes the measured part. Without this the knob had no pinnable name at all: `sytrf_64_` is
    # @ccallable (cabi_lapack.jl), so the .so shipped a first-call benchmark that allocates a 1024×1024
    # matrix, and the comment below claiming "pinned (trim lands here)" was simply false.
    # Enforced by test/pin_lint.jl.
    # DUEL DELETED 2026-08-19 — it could select the arm this file documents as a MISS.
    # Resolved across 6 fresh processes per box: Zen3 2,2,2,2,2,2 but Zen4 1,2,2,2,2,2 (C64)
    # and 2,1,2,2,2,2 (C32). Every flip picked 1 — and the `catch` above returns 2 with the comment
    # "the safer default: 1 MISSES on Zen3". So the tuner's failure mode here was to occasionally
    # ship the value the source itself calls a miss, ~1 process in 6, silently. Same class as the
    # gemvt_perscan flip fixed the same day.
    # 2 is therefore both the documented safe default AND the modal measurement (16 of 18 samples
    # across both boxes). Pin `sytrf_cmult` to retune for a specific machine.
    # ⚠ 3, NOT 2 — GATE-MEASURED 2026-08-20 on all three boxes by forcing each arm through plots.jl:
    #     box          cmult=1   cmult=2   cmult=3
    #     Zen4    1.034     1.011     1.060   (+4.8% over 2)
    #     Zen3         1.087     1.082     1.115   (+3.0% over 2)
    #     Zen5   1.041     1.069     1.067   (-0.2%, a tie inside the noise floor)
    # 3 wins on two boxes and ties on the third; no box meaningfully prefers 2.
    #
    # THE PREVIOUS JUSTIFICATION FOR 2 WAS FALSIFIED. The `catch` above returns 2 with the comment
    # "the safer default: 1 MISSES on Zen3", and that was cited as the reason 2 was both safe and modal.
    # Zen3 IS Zen3 and cmult=1 reads 1.087 PASS there — it does not miss. The comment is stale.
    #
    # AND THE DUEL NEVER PICKED 3. It resolved 2 in 16 of 18 samples across two boxes, and the deleted
    # duel could only ever return its own candidates. Modal agreement across processes measures the
    # TUNER'S CONSISTENCY, not the value's quality — the same failure as brd_nb, which matched the duel
    # 6/6 on three boxes and was still 7% off. Only forcing the alternative through the gate finds these.
    const _SYTRF_CMULT = something(_SYTRF_CMULT_PREF, 3)::Int   # req8-ok: gate-measured, table above
    @inline _sytrf_nb(::Type{ComplexF64}, n::Int) =
        clamp((f = _FKR_sytrf_cmult[]; f >= 0 ? f : _SYTRF_CMULT) * _sytrf_nb_shape(n), 16, 96)
    @inline _sytrf_nb(::Type{ComplexF32}, n::Int) =
        clamp((f = _FKR_sytrf_cmult[]; f >= 0 ? f : _SYTRF_CMULT) * _sytrf_nb_shape(n), 16, 96)
    @inline _sytrf_nb(::Type{T}, n::Int) where {T} = clamp(_sytrf_nb_shape(n), 16, 96)
else
    @inline _sytrf_nb(::Type{T}, n::Int) where {T} = _SYTRF_NB_PREF::Int   # pinned (trim lands here)
end

# Dispatch. Gated on `_strided1`, NOT `A isa StridedMatrix`: cabi_lapack.jl calls sytrf!/hetrf! with
# a PtrMatrix, so a StridedMatrix gate would leave Mode 1 and the .so on the unblocked kernel — the
# port would be invisible exactly where LBT users live.
# Every T<:BlasFloat is blocked in BOTH triangles: real and complex-symmetric through the `_lasyf_*`
# panels, complex Hermitian (`herm`) through the `_lahef_*` panels. `zlahef` is not `dlasyf` plus a
# few conjugations — it stores conj(W) so the trailing update can stay a plain transpose, and it
# realifies the diagonal and conjugates the crossing strip at points that have no symmetric
# counterpart — which is why it is a separate kernel. Any other T, a non-unit row stride, and
# n ≤ nb take the unblocked kernel.
@inline function _bk_factor!(A::AbstractMatrix{T}, ipiv, lower::Bool, herm::Bool) where {T}
    n = size(A, 1)
    if T <: BlasFloat && _strided1(A)
        nb = _sytrf_nb(T, n)
        if nb > 1 && nb < n
            return lower ? _sytrf_blocked_lower!(A, ipiv, nb, herm) :
                _sytrf_blocked_upper!(A, ipiv, nb, herm)
        end
    end
    return lower ? _sytf2_lower!(A, ipiv, herm) : _sytf2_upper!(A, ipiv, herm)
end

"""
    sytrf!(A, ipiv; uplo='L') -> info

Bunch-Kaufman factorization of a symmetric (or complex-symmetric) matrix A = L·D·Lᵀ / U·D·Uᵀ,
in place in the `uplo` triangle. `ipiv` (length n) receives the LAPACK pivot encoding. Returns
`info` (0, or the index of the first zero pivot block). Generic over T<:Number.
"""
function sytrf!(A::AbstractMatrix, ipiv::AbstractVector{<:Integer}; uplo::Char = 'L')
    Base.require_one_based_indexing(A, ipiv)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("sytrf!: A must be square"))
    length(ipiv) == n || throw(DimensionMismatch("sytrf!: length(ipiv) must equal size(A,1)"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("sytrf!: uplo must be 'L' or 'U'"))
    return _bk_factor!(A, ipiv, uplo == 'L', false)
end

"""
    hetrf!(A, ipiv; uplo='L') -> info

Bunch-Kaufman factorization of a Hermitian matrix A = L·D·Lᴴ / U·D·Uᴴ. For real `eltype(A)` this is
identical to `sytrf!` (real symmetric). Otherwise the Hermitian variant (real diagonal, conjugated
off-diagonals) is used, mirroring LAPACK `zhetf2`.
"""
function hetrf!(A::AbstractMatrix, ipiv::AbstractVector{<:Integer}; uplo::Char = 'L')
    Base.require_one_based_indexing(A, ipiv)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("hetrf!: A must be square"))
    length(ipiv) == n || throw(DimensionMismatch("hetrf!: length(ipiv) must equal size(A,1)"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("hetrf!: uplo must be 'L' or 'U'"))
    herm = eltype(A) <: Complex
    return _bk_factor!(A, ipiv, uplo == 'L', herm)
end

# ---------------------------------------------------------------------------------------------------
# Solve  A·X = B  from the factors (dsytrs / zhetrs / zsytrs)
# ---------------------------------------------------------------------------------------------------

@inline _bk_swap_rows!(B, r1::Int, r2::Int) = @inbounds for j in axes(B, 2)
    t = B[r1, j]; B[r1, j] = B[r2, j]; B[r2, j] = t
end

# The first pass of each solver checks the pivots block by block; the second pass meets the same blocks.
function _sytrs_lower!(op::Symbol, A, ipiv, B, herm::Bool)
    n = size(A, 1); nrhs = size(B, 2)
    @inbounds begin
        # First solve L·D·X = B (forward, k = 1..n)
        k = 1
        while k <= n
            if ipiv[k] > 0                               # 1×1
                _bk_chk1(op, ipiv, k, n)
                kp = ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                # `bkj` is HOISTED out of the i-loop deliberately. Written as `B[i,j] -= A[i,k]*B[k,j]`
                # the compiler must re-load B[k,j] on every iteration: it cannot prove the store to
                # B[i,j] does not alias it (i > k always, but that is not visible to alias analysis).
                # That unforwarded store-to-load is a known ~10 cyc/elem hazard in this codebase's
                # generic kernels, and it is on the hot path of every LDLᵀ solve.
                for j in 1:nrhs
                    bkj = B[k, j]
                    for i in (k + 1):n
                        B[i, j] -= A[i, k] * bkj
                    end
                end
                dk = herm ? real(A[k, k]) : A[k, k]
                for j in 1:nrhs
                    B[k, j] /= dk
                end
                k += 1
            else                                         # 2×2, rows (k,k+1)
                _bk_chk2(op, ipiv, k, k + 1, n)
                kp = -ipiv[k]
                kp != k + 1 && _bk_swap_rows!(B, k + 1, kp)
                for j in 1:nrhs                          # same store-to-load hoist as the 1×1 case
                    bkj = B[k, j]; bk1j = B[k + 1, j]
                    for i in (k + 2):n
                        B[i, j] -= A[i, k] * bkj + A[i, k + 1] * bk1j
                    end
                end
                akm1k = A[k + 1, k]
                akm1 = A[k, k] / (herm ? conj(akm1k) : akm1k)
                ak = A[k + 1, k + 1] / akm1k
                denom = akm1 * ak - one(eltype(A))
                for j in 1:nrhs
                    bkm1 = B[k, j] / (herm ? conj(akm1k) : akm1k)
                    bk = B[k + 1, j] / akm1k
                    B[k, j] = (ak * bkm1 - bk) / denom
                    B[k + 1, j] = (akm1 * bk - bkm1) / denom
                end
                k += 2
            end
        end
        # Then solve Lᵀ·X = B (or Lᴴ) (backward, k = n..1)
        k = n
        while k >= 1
            if ipiv[k] > 0                               # 1×1
                # The `herm ? conj(x) : x` ternary is hoisted OUT of the i-loop (hand loop-unswitch).
                # `herm` is a plain Bool argument, not a type parameter, so left inside it is a
                # runtime branch per element that blocks vectorisation of an otherwise clean dot.
                for j in 1:nrhs
                    s = zero(eltype(B))
                    if herm
                        @simd for i in (k + 1):n
                            s += conj(A[i, k]) * B[i, j]
                        end
                    else
                        @simd for i in (k + 1):n
                            s += A[i, k] * B[i, j]
                        end
                    end
                    B[k, j] -= s
                end
                kp = ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                k -= 1
            else                                         # 2×2, rows (k-1,k)
                for j in 1:nrhs
                    s1 = zero(eltype(B)); s2 = zero(eltype(B))
                    if herm
                        @simd for i in (k + 1):n
                            s1 += conj(A[i, k]) * B[i, j]
                            s2 += conj(A[i, k - 1]) * B[i, j]
                        end
                    else
                        @simd for i in (k + 1):n
                            s1 += A[i, k] * B[i, j]
                            s2 += A[i, k - 1] * B[i, j]
                        end
                    end
                    B[k, j] -= s1; B[k - 1, j] -= s2
                end
                kp = -ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                k -= 2
            end
        end
    end
    return B
end

function _sytrs_upper!(op::Symbol, A, ipiv, B, herm::Bool)
    n = size(A, 1); nrhs = size(B, 2)
    @inbounds begin
        # First solve U·D·X = B (backward, k = n..1)
        k = n
        while k >= 1
            if ipiv[k] > 0                               # 1×1
                _bk_chk1(op, ipiv, k, n)
                kp = ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                for j in 1:nrhs                        # bkj hoisted: see the lower path's note
                    bkj = B[k, j]
                    for i in 1:(k - 1)
                        B[i, j] -= A[i, k] * bkj
                    end
                end
                dk = herm ? real(A[k, k]) : A[k, k]
                for j in 1:nrhs
                    B[k, j] /= dk
                end
                k -= 1
            else                                         # 2×2, rows (k-1,k)
                _bk_chk2(op, ipiv, k, k - 1, n)
                kp = -ipiv[k]
                kp != k - 1 && _bk_swap_rows!(B, k - 1, kp)
                for j in 1:nrhs
                    bkj = B[k, j]; bkm1j = B[k - 1, j]
                    for i in 1:(k - 2)
                        B[i, j] -= A[i, k] * bkj + A[i, k - 1] * bkm1j
                    end
                end
                akm1k = A[k - 1, k]
                akm1 = A[k - 1, k - 1] / akm1k
                ak = A[k, k] / (herm ? conj(akm1k) : akm1k)
                denom = akm1 * ak - one(eltype(A))
                for j in 1:nrhs
                    bkm1 = B[k - 1, j] / akm1k
                    bk = B[k, j] / (herm ? conj(akm1k) : akm1k)
                    B[k - 1, j] = (ak * bkm1 - bk) / denom
                    B[k, j] = (akm1 * bk - bkm1) / denom
                end
                k -= 2
            end
        end
        # Then solve Uᵀ·X = B (or Uᴴ) (forward, k = 1..n)
        k = 1
        while k <= n
            if ipiv[k] > 0                               # 1×1
                for j in 1:nrhs
                    s = zero(eltype(B))
                    if herm
                        @simd for i in 1:(k - 1)
                            s += conj(A[i, k]) * B[i, j]
                        end
                    else
                        @simd for i in 1:(k - 1)
                            s += A[i, k] * B[i, j]
                        end
                    end
                    B[k, j] -= s
                end
                kp = ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                k += 1
            else                                         # 2×2, rows (k,k+1)
                for j in 1:nrhs
                    s1 = zero(eltype(B)); s2 = zero(eltype(B))
                    if herm
                        @simd for i in 1:(k - 1)
                            s1 += conj(A[i, k]) * B[i, j]
                            s2 += conj(A[i, k + 1]) * B[i, j]
                        end
                    else
                        @simd for i in 1:(k - 1)
                            s1 += A[i, k] * B[i, j]
                            s2 += A[i, k + 1] * B[i, j]
                        end
                    end
                    B[k, j] -= s1; B[k + 1, j] -= s2
                end
                kp = -ipiv[k]
                kp != k && _bk_swap_rows!(B, k, kp)
                k += 2
            end
        end
    end
    return B
end

"""
    sytrs!(A, ipiv, B; uplo='L') -> B

Solve A·X = B in place (B overwritten by X) using the symmetric Bunch-Kaufman factors from `sytrf!`.
Throws `ArgumentError`, with B partly overwritten, if `ipiv` is not a valid list of pivots.
"""
function sytrs!(A::AbstractMatrix, ipiv::AbstractVector{<:Integer}, B::AbstractVecOrMat; uplo::Char = 'L')
    Base.require_one_based_indexing(A, ipiv, B)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("sytrs!: A must be square"))
    size(B, 1) == n || throw(DimensionMismatch("sytrs!: size(B,1) must equal size(A,1)"))
    length(ipiv) == n || throw(DimensionMismatch("sytrs!: length(ipiv) must equal size(A,1)"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("sytrs!: uplo must be 'L' or 'U'"))
    # B goes to the kernels AS GIVEN — no `reshape(B, n, 1)` for a vector RHS. The kernels touch B only
    # through `size(B,2)` (== 1 for a vector), `axes(B,2)` and `B[i,j]`, all legal on an AbstractVector
    # with a trailing index of 1. The reshape cost 48 B (the Array header) on every vector-RHS call, and
    # on a `view(B,:,1)` RHS it produced a `Base.ReshapedArray`, i.e. the `Base._throw_dmrs` path that
    # fails `juliac --trim=safe` (same hazard as trsen.jl:552).
    uplo == 'L' ? _sytrs_lower!(:sytrs!, A, ipiv, B, false) : _sytrs_upper!(:sytrs!, A, ipiv, B, false)
    return B
end

"""
    hetrs!(A, ipiv, B; uplo='L') -> B

Solve A·X = B in place using the Hermitian Bunch-Kaufman factors from `hetrf!` (real ⇒ same as `sytrs!`).
Throws `ArgumentError`, with B partly overwritten, if `ipiv` is not a valid list of pivots.
"""
function hetrs!(A::AbstractMatrix, ipiv::AbstractVector{<:Integer}, B::AbstractVecOrMat; uplo::Char = 'L')
    Base.require_one_based_indexing(A, ipiv, B)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("hetrs!: A must be square"))
    size(B, 1) == n || throw(DimensionMismatch("hetrs!: size(B,1) must equal size(A,1)"))
    length(ipiv) == n || throw(DimensionMismatch("hetrs!: length(ipiv) must equal size(A,1)"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("hetrs!: uplo must be 'L' or 'U'"))
    herm = eltype(A) <: Complex
    uplo == 'L' ? _sytrs_lower!(:hetrs!, A, ipiv, B, herm) : _sytrs_upper!(:hetrs!, A, ipiv, B, herm)   # see sytrs!
    return B
end
