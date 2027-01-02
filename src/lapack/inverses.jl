# LAPACK EXPLICIT INVERSES — trtri / potri / getri, native (Mode-2) entry points.
#
# Same story as `solves.jl`, one step later. These existed ONLY inside the `@ccallable` shims in
# cabi_lapack.jl, with the same two consequences: no AD-traceable Mode-2 API, and — because
# bench/plots.jl compares `PureBLAS.foo!` against `LinearAlgebra.LAPACK.foo!` — no way to GATE them.
# All three are LBT-forwarded into user code by `cabi_forward.jl`, so they ship; they were simply never
# measured. A user's PureOSQP run found `potri` at 0.67x (322 us vs OpenBLAS 216 us at n=200) that no
# red cell could report, because the op had no cell to be red.
#
# THE SHIMS CALL THESE, so there is exactly one implementation of each.
#
# ── Why these were slow, and it was the ALGORITHM, not the kernels ────────────────────────────────
# Both `trtri` and `potri` used to solve against a DENSE n×n identity:
#     trtri:  one trsm  vs I   ->  n³      (LAPACK's blocked trtri: n³/3)
#     potri:  two trsms vs I   ->  2n³     (LAPACK: trtri + lauum   = 2n³/3)
# i.e. 3x the necessary work. potri losing at only 1.49x the time while doing 3x the flops says the
# underlying kernels were already ~2x more efficient per flop; the algorithm was the whole gap.
#
# `_trtri!` (blas3/level3.jl) is the blocked recursive triangular inverse that trsm already uses
# internally — n³/3, because it never touches the zero triangle. It was one file away the whole time.
# This is the "wire the fastest path" rule: a C-ABI shim must route to the FASTEST correct kernel, and
# these two declined to.

# ── _trtri_ip!: IN-PLACE blocked triangular inverse (dtrtri.f / dtrti2.f) ─────────────────────────
# `_trtri!` in blas3/level3.jl is deliberately OUT-of-place: trsm calls it and needs its input intact.
# For the standalone trtri/potri entries that is the wrong trade, and the gate shows it on both ends —
# full-arms Zen3, PB/OpenBLAS, with the out-of-place version:
#
#   n        8     32     50    100    128    256    512   1000   1024   2048
#   trtri  0.66   1.10   1.35   1.65   1.85   1.90   1.11   0.76   0.81   0.62
#   potri  0.70   0.95   1.08   1.36   1.48   1.61   1.05   0.84   0.89   0.73
#
# One cause, two symptoms: an n×n scratch. At n=8 the allocation IS the runtime. At n≥1000 it doubles
# the working set and writes n² where n²/2 is needed (the scratch is filled including its zero
# triangle), so the memory traffic — not the flops — sets the ceiling. The flop count was already
# LAPACK's by then, which is why the middle of the range is 1.6–1.9x and the ends still lose.
#
# Blocked recursion, LAPACK's own partitioning. Lower L = [L11 0; L21 L22]:
#     L⁻¹ = [L11⁻¹ 0; −L22⁻¹·L21·L11⁻¹, L22⁻¹]
# so invert both diagonal blocks in place, then update L21 with two trmm's against the ALREADY-inverted
# blocks. Upper is the mirror. No scratch at any level.
@inline function _trtri_ip_base!(A::AbstractMatrix{T}, up::Bool, unit::Bool) where {T}
    n = size(A, 1)
    if up
        # Ascending i: writing A[i,j] never clobbers an A[k,j] with k > i that a later row still needs.
        @inbounds for j in 1:n
            ajj = unit ? -one(T) : (A[j, j] = inv(A[j, j]); -A[j, j])
            for i in 1:(j - 1)
                s = zero(T)
                for k in i:(j - 1)
                    s += ((unit && i == k) ? one(T) : A[i, k]) * A[k, j]
                end
                A[i, j] = ajj * s
            end
        end
    else
        # Descending i, for the same reason mirrored.
        @inbounds for j in n:-1:1
            ajj = unit ? -one(T) : (A[j, j] = inv(A[j, j]); -A[j, j])
            for i in n:-1:(j + 1)
                s = zero(T)
                for k in (j + 1):i
                    s += ((unit && i == k) ? one(T) : A[i, k]) * A[k, j]
                end
                A[i, j] = ajj * s
            end
        end
    end
    return A
end

function _trtri_ip!(A::AbstractMatrix{T}, up::Bool, unit::Bool) where {T}
    n = size(A, 1)
    n == 0 && return A
    n <= _trtri_base() && return _trtri_ip_base!(A, up, unit)
    h = n ÷ 2
    A11 = view(A, 1:h, 1:h)
    A22 = view(A, (h + 1):n, (h + 1):n)
    dg = unit ? 'U' : 'N'
    _trtri_ip!(A11, up, unit)
    _trtri_ip!(A22, up, unit)
    if up
        A12 = view(A, 1:h, (h + 1):n)
        trmm!(A12, A11; side = 'L', uplo = 'U', transA = 'N', diag = dg, alpha = -one(T))
        trmm!(A12, A22; side = 'R', uplo = 'U', transA = 'N', diag = dg, alpha = one(T))
    else
        A21 = view(A, (h + 1):n, 1:h)
        trmm!(A21, A22; side = 'L', uplo = 'L', transA = 'N', diag = dg, alpha = -one(T))
        trmm!(A21, A11; side = 'R', uplo = 'L', transA = 'N', diag = dg, alpha = one(T))
    end
    return A
end

# ── trtri: in-place inverse of a triangular A (dtrtri.f) ──────────────────────────────────────────
# Overwrites the `uplo` triangle of A with A⁻¹. `diag='U'` treats the diagonal as unit and leaves it.
# Routes to `_trtri_ip!` — no scratch. See the table above it for why the out-of-place `_trtri!`, which
# trsm needs for its own reasons, is the wrong kernel to reach for here.
@gated function trtri!(A::AbstractMatrix{T}; uplo::AbstractChar = 'L', diag::AbstractChar = 'N') where {T}
    Base.require_one_based_indexing(A)
    uplo = _upper_ascii(Char(uplo)); diag = _upper_ascii(Char(diag))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("trtri!: A must be square"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("trtri!: uplo must be 'L' or 'U'"))
    (diag == 'N' || diag == 'U') || throw(ArgumentError("trtri!: diag must be 'N' or 'U'"))
    info = _trtri_info!(A, uplo == 'U', diag == 'U')
    iszero(info) || throw(SingularException(info))
    return A
end
# Returns dtrtri's `info`: i > 0 for an exact zero A[i,i] on a non-unit diagonal, the first such i, found
# before A is touched. `_getri_info!` and `_potri_info!` reach this first and return the same.
function _trtri_info!(A::AbstractMatrix, up::Bool, unit::Bool)
    n = size(A, 1)
    if !unit
        i = _zero_diag(A, n)
        iszero(i) || return i
    end
    iszero(n) || _trtri_ip!(A, up, unit)
    return 0
end

# ── lauum: in-place triangular product (dlauum.f) ────────────────────────────────────────────────
# Lower: M := Mᴴ·M.  Upper: M := M·Mᴴ.  Only the `uplo` triangle is read and written.
#
# WHY THIS EXISTS RATHER THAN JUST CALLING syrk. The product of a triangular matrix with its own
# adjoint is n³/3, but syrk on the same operand treats it as DENSE and pays n³ — the zero triangle is
# multiplied anyway. Measured: potri built on a dense syrk gates at n=256 (1.33) and then FALLS OVER
# at n=1024 (0.59 vs OpenBLAS), because at large n the flop ratio is the whole story — 4n³/3 against
# LAPACK's 2n³/3 is 2x the work and ≈0.5x the ratio, which is what the number says. Small n hides it
# behind per-call overhead, which is exactly how a shortcut like that survives a spot check.
#
# The recursion, for lower M = [M11 0; M21 M22] and R = MᴴM:
#     R11 = M11ᴴM11 + M21ᴴM21     (recurse, then syrk accumulating with beta=1)
#     R21 = M22ᴴM21               (trmm, side='L')
#     R22 = M22ᴴM22               (recurse)
# The ORDER matters: R11's syrk must read M21 before the trmm overwrites it. Upper is the mirror with
# M = [M11 M12; 0 M22], R = MMᴴ, trmm on the right.
#
# The base is LAPACK's unblocked dlauu2, in place: row (lower) or column (upper) i of the result reads
# only entries with index > i in the other dimension, which are still the factor's, so ascending i
# never reads a value it has already overwritten. It needs no scratch and no call into syrk/herk, whose
# entry cost dominates at leaf size: at n = 8 the in-place leaf takes 90 ns against 340 ns for a copy
# into arena scratch plus a dense syrk (Float64, Zen3), and 350 ns against 620 ns at n = 16. The leaf
# size reuses `_trtri_base()`: the same recursion-base criterion for the same triangular shape.
@inline function _lauum_base!(A::AbstractMatrix{T}, up::Bool) where {T}
    n = size(A, 1)
    @inbounds if up                                     # A := U·Uᴴ, upper triangle
        for i in 1:n
            aii = real(A[i, i])
            if i < n
                s = zero(real(T))
                for k in i:n
                    s += abs2(A[i, k])
                end
                A[i, i] = s
                for j in 1:(i - 1)
                    t = zero(T)
                    for k in (i + 1):n
                        t += A[j, k] * conj(A[i, k])
                    end
                    A[j, i] = aii * A[j, i] + t
                end
            else
                for j in 1:i
                    A[j, i] *= aii
                end
            end
        end
    else                                                # A := Lᴴ·L, lower triangle
        for i in 1:n
            aii = real(A[i, i])
            if i < n
                s = zero(real(T))
                for k in i:n
                    s += abs2(A[k, i])
                end
                A[i, i] = s
                for j in 1:(i - 1)
                    t = zero(T)
                    for k in (i + 1):n
                        t += conj(A[k, i]) * A[k, j]
                    end
                    A[i, j] = aii * A[i, j] + t
                end
            else
                for j in 1:i
                    A[i, j] *= aii
                end
            end
        end
    end
    return A
end

function _lauum!(M::AbstractMatrix{T}, up::Bool) where {T}
    n = size(M, 1)
    n == 0 && return M
    n <= _trtri_base() && return _lauum_base!(M, up)
    ct = T <: Complex ? 'C' : 'T'
    h = n ÷ 2
    M11 = view(M, 1:h, 1:h)
    M22 = view(M, (h + 1):n, (h + 1):n)
    if up
        M12 = view(M, 1:h, (h + 1):n)
        _lauum!(M11, true)                                        # R11 = M11·M11ᴴ
        if T <: Complex
            herk!(M11, M12; uplo = 'U', trans = 'N', alpha = true, beta = true)   # += M12·M12ᴴ
        else
            syrk!(M11, M12; uplo = 'U', trans = 'N', alpha = one(T), beta = one(T))
        end
        trmm!(M12, M22; side = 'R', uplo = 'U', transA = ct, alpha = true)        # R12 = M12·M22ᴴ
        _lauum!(M22, true)
    else
        M21 = view(M, (h + 1):n, 1:h)
        _lauum!(M11, false)                                       # R11 = M11ᴴ·M11
        if T <: Complex
            herk!(M11, M21; uplo = 'L', trans = 'C', alpha = true, beta = true)   # += M21ᴴ·M21
        else
            syrk!(M11, M21; uplo = 'L', trans = 'T', alpha = one(T), beta = one(T))
        end
        trmm!(M21, M22; side = 'L', uplo = 'L', transA = ct, alpha = true)        # R21 = M22ᴴ·M21
        _lauum!(M22, false)
    end
    return M
end

# ── potri: A⁻¹ from the Cholesky factor already in A (dpotri.f) ───────────────────────────────────
# Overwrites the `uplo` triangle of A with A⁻¹ (which is Hermitian, so LAPACK stores one triangle).
#
# M := the factor's inverse (`_trtri!`). Then A = L·Lᴴ ⇒ A⁻¹ = L⁻ᴴ·L⁻¹ = Mᴴ·M, a rank-k update — so
# syrk (real) / herk (complex), both of which gate. Upper stores A = Uᴴ·U ⇒ A⁻¹ = U⁻¹·U⁻ᴴ = M·Mᴴ,
# hence trans='N' there.
#
# A dense syrk here was tried first and MEASURED INADEQUATE: it gates at n=256 (1.33) and collapses at
# n=1024 (0.59), because treating the triangular M as dense costs n³ instead of n³/3 and at large n the
# flop ratio is the whole story. `_lauum!` above does the triangular product properly, which brings the
# total to trtri + lauum = 2n³/3 — LAPACK's own count.
@gated function potri!(A::AbstractMatrix{T}; uplo::AbstractChar = 'L') where {T}
    Base.require_one_based_indexing(A)
    uplo = _upper_ascii(Char(uplo))
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("potri!: A must be square"))
    (uplo == 'L' || uplo == 'U') || throw(ArgumentError("potri!: uplo must be 'L' or 'U'"))
    info = _potri_info!(A, uplo == 'U')
    iszero(info) || throw(SingularException(info))
    return A
end
function _potri_info!(A::AbstractMatrix, up::Bool)
    info = _trtri_info!(A, up, false)      # A := M, the factor's inverse (in place, n³/3)
    iszero(info) || return info
    iszero(size(A, 1)) || _lauum!(A, up)   # A := MᴴM (lower) / MMᴴ (upper), n³/3
    return 0
end

# ── getri: A⁻¹ from the LU factors in A (dgetri.f) ────────────────────────────────────────────────
# The third shim with the same defect as its two siblings: it built a dense n×n identity, applied the
# row pivots to it, and ran two trsm solves — 2n³, against LAPACK's 4n³/3 — plus the same n×n scratch
# that set the ceiling for trtri/potri at both ends of the size range.
#
# LAPACK's algorithm, and the one used here:
#   1. inv(U) in place                                     n³/3   (`trtri!`, now scratch-free)
#   2. solve inv(A)·L = inv(U), block column at a time      n³
#   3. undo the COLUMN pivots (inverse order)
# Step 2 walks block columns right-to-left: stash the strict-lower part of the block (that is L), zero
# it in A, subtract the already-computed columns to the right via one gemm, then a right-side unit-lower
# trsm against the block's own diagonal. The workspace is n×nb, not n×n — nb from `_lu_nb`, the same
# validated LU panel width — and it is an ARENA BORROW,
# so getri! allocates nothing. Safe against a reused buffer: each block column writes rows j:n of its
# jb columns (the jb×jb diagonal zeroing plus the strict-lower stash) and reads only rows j:n; rows
# 1:j−1 are never read, so no stale value from a previous call can be consumed.
# getri's block width. It USED to borrow `_lu_nb`, which is tuned for GETRF — a panel factor plus a
# square-ish trailing gemm. getri's inner shapes are different: a rank-nb update into a TALL-SKINNY
# n×nb C, plus a side-R trsm. Measured, the borrowed constant is wrong at every size above 448.
#
# FLEET TABLE (`bench/probes/getri_nb_sweep.jl`, gate-exact regime, one size per PROCESS, every
# candidate width verified against `LAPACK.getri!`), best nb and its gain over the `_lu_nb` default:
#   n            128    256      384     448     512      768     1000            2048
#   Zen4   32     32+8.3%  32+7.1% 32+6.0% 192+2.8% 192+1.1% 192+2.6%       192+2.6%
#   Zen3         —     80+1.9%   —       —       —        —       192+1.0%        —
#   Zen5   —     32+9.5%   —       —      192+2.8%  —       192+1.7%       192+3.3%
#
# n >= 512 wants 192 on EVERY box and size measured, and `_lu_nb` can never reach it (it caps at
# 128). The crossover is sharp: at n=448 nb=32 beats 192 by 7.3%, at n=512 nb=192 beats 32 by 9.0%.
#
# 192 is a VALIDATED LITERAL, not a derivation — it is not `_KC` (256 here), nor any other detected
# const traced so far, and it is µarch-INVARIANT across Zen3/Zen4/Zen5, which is what makes shipping
# it as a literal defensible rather than a per-box fit. req8-ok: fleet table above.
#
# ⚠ THE SMALL-n HALF IS DELIBERATELY LEFT ALONE. Below the crossover the boxes DISAGREE — Zen4
# and Zen5 want 32 (+8.3%, +9.5% at n=256) while Zen3 wants 80 (+1.9%) — so there is no
# fleet-invariant value, and the only red cell down there (Zen3 @256, 0.940) is not closed by
# Zen3's own optimum anyway (0.940 -> ~0.958). Changing it would be a per-µarch fit for cells that
# already pass on two boxes. Left as `_lu_nb` until there is a reason and a rule.
@inline _getri_nb(n::Int) = n >= 512 ? 192 : _lu_nb(n)
# ── getri for a matrix whose columns fit two vectors ─────────────────────────────────────────────
# Same three steps as the blocked form below, on whole columns held in at most two SIMD vectors
# (rows 1:W and W+1:n), with no workspace: the L multipliers of column j are read from A before the
# column is overwritten.
#   1. inv(U): X[:,j] = −(Σ_{k<j} U[k,j]·X[1:k,k]) / U[j,j], ascending j
#   2. X·L = inv(U): X[:,j] −= Σ_{i>j} L[i,j]·X[:,i], descending j
#   3. undo the column pivots
# In both sweeps the column finished one step earlier is taken from registers and added last, so the
# dependency between consecutive columns is one multiply-add and not a store followed by a load.
# PDM: Derived — two vectors of `_vwidth(T)` rows per column: an accumulator pair plus the previous
# column pair stay in registers on every ISA. | tune: n/a
@inline _getri_small_max(::Type{T}) where {T} = _vwidth(T) >= 2 ? 2 * _vwidth(T) : 0
@inline _gs_ld(::Type{V}, q::Ptr, full::Bool, m) where {V} = full ? vload(V, q) : vload(V, q, m)
@inline _gs_st!(v, q::Ptr, full::Bool, m) = full ? vstore(v, q) : vstore(v, q, m)
function _getri_small!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, n::Int, ::Val{W}) where {T <: BlasReal, W}
    V = Vec{W, T}
    i0 = _zero_diag(A, n)
    iszero(i0) || return i0
    iota = Vec{W, Int}(ntuple(identity, Val(W)))
    two = n > W                                   # rows W+1:n exist
    f0 = n >= W; f1 = n == 2W                     # the vector covers W rows of A, so it needs no mask
    m0 = iota <= n; m1 = iota <= (n - W)
    z = zero(V); hi = W * sizeof(T)
    GC.@preserve A begin
        p = pointer(A); cs = stride(A, 2) * sizeof(T)
        # 1. inv(U). `v0`/`v1` hold the previous column of inv(U), zero below its diagonal.
        v0 = z; v1 = z
        for j in 1:n
            pj = p + (j - 1) * cs
            r = inv(unsafe_load(pj, j))
            a0 = z; a1 = z
            for k in 1:(j - 2)
                u = V(unsafe_load(pj, k)); pk = p + (k - 1) * cs
                a0 = muladd(u, vifelse(iota <= k, _gs_ld(V, pk, f0, m0), z), a0)
                k > W && (a1 = muladd(u, vifelse(iota <= (k - W), _gs_ld(V, pk + hi, f1, m1), z), a1))
            end
            if j > 1
                u = V(unsafe_load(pj, j - 1))
                a0 = muladd(u, v0, a0); a1 = muladd(u, v1, a1)
            end
            nr = V(-r); vr = V(r)
            v0 = vifelse(iota < j, a0 * nr, vifelse(iota == j, vr, z))
            v1 = vifelse(iota < (j - W), a1 * nr, vifelse(iota == (j - W), vr, z))
            # rows below the diagonal keep L
            _gs_st!(vifelse(iota <= j, v0, _gs_ld(V, pj, f0, m0)), pj, f0, m0)
            two && j > W && _gs_st!(vifelse(iota <= (j - W), v1, _gs_ld(V, pj + hi, f1, m1)), pj + hi, f1, m1)
        end
        # 2. X·L = inv(U). Column n is already final; `v0`/`v1` hold the column finished last.
        pn = p + (n - 1) * cs
        v0 = _gs_ld(V, pn, f0, m0); v1 = two ? _gs_ld(V, pn + hi, f1, m1) : z
        for j in (n - 1):-1:1
            pj = p + (j - 1) * cs
            a0 = vifelse(iota <= j, _gs_ld(V, pj, f0, m0), z)
            a1 = two ? vifelse(iota <= (j - W), _gs_ld(V, pj + hi, f1, m1), z) : z
            for i in n:-1:(j + 2)
                l = V(-unsafe_load(pj, i)); pi = p + (i - 1) * cs
                a0 = muladd(l, _gs_ld(V, pi, f0, m0), a0)
                two && (a1 = muladd(l, _gs_ld(V, pi + hi, f1, m1), a1))
            end
            l = V(-unsafe_load(pj, j + 1))
            a0 = muladd(l, v0, a0); a1 = muladd(l, v1, a1)
            _gs_st!(a0, pj, f0, m0)
            two && _gs_st!(a1, pj + hi, f1, m1)
            v0 = a0; v1 = a1
        end
        # 3. column pivots, in reverse
        for j in (n - 1):-1:1
            jp = Int(ipiv[j])
            jp == j && continue
            pj = p + (j - 1) * cs; pp = p + (jp - 1) * cs
            x = _gs_ld(V, pj, f0, m0); y = _gs_ld(V, pp, f0, m0)
            _gs_st!(y, pj, f0, m0); _gs_st!(x, pp, f0, m0)
            if two
                x = _gs_ld(V, pj + hi, f1, m1); y = _gs_ld(V, pp + hi, f1, m1)
                _gs_st!(y, pj + hi, f1, m1); _gs_st!(x, pp + hi, f1, m1)
            end
        end
    end
    return 0
end
# PUBLIC ENTRY: positional only. The block width hook lives on the internal `_getri!` below, NOT as a
# keyword on this method — at n=8 the whole call is ~400 ns, so a keyword-sorting frame on the public
# path is a measurable fraction of it, and `getri@8` is already the routine's worst cell (0.68-0.81
# across the fleet). A probe knob must not cost the shipped path anything.
@gated function getri!(A::AbstractMatrix, ipiv::AbstractVector{<:Integer})
    Base.require_one_based_indexing(A, ipiv)
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("getri!: A must be square"))
    length(ipiv) >= n || throw(DimensionMismatch("getri!: ipiv shorter than n"))
    _check_ipiv(:getri!, ipiv, n, n)
    info = _getri_info!(A, ipiv, 0)
    iszero(info) || throw(SingularException(info))
    return A
end

# Returns dgetri's `info`: i > 0 if U[i,i] is exactly zero, the first such i, with A untouched.
function _getri_info!(A::AbstractMatrix{T}, ipiv::AbstractVector{<:Integer}, nb::Int) where {T}
    n = size(A, 1)
    iszero(n) && return 0
    # `nb == 0` is every caller but a probe: an explicit width keeps the blocked form reachable.
    if nb == 0 && T <: BlasReal && n <= _getri_small_max(T) && _strided1(A)
        # A column of at most one vector goes as two halves on wide units: whole half vectors where the
        # full one would be masked, and a masked store read back by the next column cannot be forwarded.
        W = _vwidth(T)
        return W >= 8 && n <= W ? _getri_small!(A, ipiv, n, Val(W ÷ 2)) : _getri_small!(A, ipiv, n, Val(W))
    end
    info = _trtri_info!(A, true, false)                     # 1. inv(U), in place
    iszero(info) || return info
    # `nb` is a parameter ONLY so a probe can A/B the block width against the real routine in one
    # process; `nb = 0` means "use the default" and is what every caller passes. The default is
    # `_lu_nb`, which is tuned for GETRF's shapes (a panel factor plus a square-ish trailing gemm),
    # not getri's (a rank-nb update into a TALL-SKINNY n×nb C, plus a side-R trsm). A borrowed
    # constant is a hypothesis, and this makes it measurable instead of assumed.
    nb = nb > 0 ? min(nb, n) : max(1, min(_getri_nb(n), n))
    # One arena borrow, EXACTLY n×nb (`ld == n`), held across every block column — hoisted above the
    # `while`, which is where it already was: the shape is loop-invariant, so nothing needed moving and
    # `@scope`'s loop rule has nothing to reject. It does NOT escape: `W` is only ever sliced into
    # `gemm!`/`trsm!` arguments, and `getri!` returns `A`.
    #
    # ⛔ SMALL-n UNBLOCKED PATH: MEASURED AND REJECTED (2026-09-10). `getri@8` is this routine's worst
    # cell everywhere (0.694 Zen3, 0.806 Zen4; AOCL ~1.47x ahead), and at n <= nb there is only
    # ONE block column, so the W scratch, the arena and the side-R trsm are all fixed cost around a
    # single tiny solve. LAPACK's unblocked dgetri inner loop — a length-n work VECTOR and one gemv
    # per column, no scratch matrix, no trsm, no arena — looked like the obvious answer. It is not:
    #
    #   in-process ABBA, Chairmarks median, blocked / unblocked
    #     n=8  366 vs 401 ns (0.913)   n=16  1242 vs 1392 (0.892)
    #     n=32 4960 vs 5250  (0.945)   n=48 11602 vs 12348 (0.940)
    #
    # The blocked path wins at EVERY size the crossover would have covered, so there is no crossover.
    # The premise was also wrong: at n <= nb the blocked path never calls `gemm!` at all (the
    # `j + jb <= n` guard below is false), so it is trtri + ONE trsm, and the unblocked form replaces
    # that one trsm with n-1 `gemv!` entries at ~60 ns each. It cannot win.
    #
    # The rejected version also allocated: a bare `Vector{T}(undef, n)` is 128-480 B, which would have
    # reddened the `:noalloc` check on `getri!` in src/verify.jl's `@verify_strict` block (operands at
    # n=32, where `_lu_nb(32)=48`, i.e. exactly in the rejected path's range). The arena `borrow!` it
    # was avoiding costs the same 40 ns, so the allocation bought nothing either.
    #
    # Real strided matrices with n <= `_getri_small_max` do not reach this body: `_getri_small!` inverts
    # them in registers, with no scratch matrix, no arena scope and no `trsm!` entry.
    @scope arn begin
        W = borrow!(arn, T, n, nb)
        j = ((n - 1) ÷ nb) * nb + 1                             # start of the LAST block column
        while j >= 1
            jb = min(nb, n - j + 1)
            # Stash L's strict-lower block and zero it in A. The jb×jb diagonal region is zeroed first: the
            # unit-diagonal and strict-upper entries are never read by a correct trsm, but leaving them as
            # uninitialised memory is a trap for any kernel that touches a full tile.
            @inbounds for c in 1:jb, i in j:(j + jb - 1)
                W[i, c] = zero(T)
            end
            @inbounds for jj in j:(j + jb - 1)
                c = jj - j + 1
                for i in (jj + 1):n
                    W[i, c] = A[i, jj]
                    A[i, jj] = zero(T)
                end
            end
            if j + jb <= n
                gemm!(
                    view(A, 1:n, j:(j + jb - 1)), view(A, 1:n, (j + jb):n), view(W, (j + jb):n, 1:jb);
                    alpha = -one(T), beta = one(T)
                )
            end
            Aj = view(A, 1:n, j:(j + jb - 1)); Wj = view(W, j:(j + jb - 1), 1:jb)
            _trsm_fresh!(Aj, Wj; side = 'R', uplo = 'L', transA = 'N', diag = 'U')
            j -= nb
        end
        @inbounds for jj in (n - 1):-1:1                        # 3. undo the column pivots
            jp = Int(ipiv[jj])
            if jp != jj
                for i in 1:n
                    A[i, jj], A[i, jp] = A[i, jp], A[i, jj]
                end
            end
        end
        return 0
    end
end
