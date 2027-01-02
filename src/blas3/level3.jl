# BLAS-3 beyond gemm: trmm/trsm (triangular ·/solve), and later syrk/herk/syr2k/her2k/symm/hemm.
# Strategy — recursive 2×2 blocking that reuses the gate-passing `gemm!` for the off-diagonal update
# and bottoms out (block ≤ _TRMM_BASE) in the L2 kernels (trmv/trsv per B-column for side L;
# column-axpy/solve for side R). This is the L3 analogue of the trsv/trmv "diagonal block + gemv"
# decomposition: gemm carries the flops, the small triangular base carries the structure. α is applied
# as a final scale (kept out of the recursion). Generic `T<:Number` path via the L2 generic kernels.

const _TRMM_BASE = _L3_NB     # ≤ this → _trmm_small! directly (MUST be ≤ _L3_NB M scratch; coupled)
# Side-L real recursion base. The recursion reaches `gemm!` for the off-diagonal and `_trmm_small!`
# for the diagonal blocks, so this is the size below which the private triangular kernel beats a
# split-plus-gemm. It is NOT the scratch coupling above: that only bounds it from above.
# Measured on an M6, side-L square, GFLOP/s by base — the optimum is a plateau at 32-48 and the
# shipped `_L3_NB` is far off it, because at k=256 a 128 base runs HALF the work on the private kernel:
#
#     k        b=8    b=16   b=32   b=48   b=64   b=128
#     100      38.0   39.0   39.0   39.2   38.9   30.6
#     128      72.4   75.2   78.8   77.8   65.1   41.4
#     256     100.2  113.6  121.9  122.0  105.5   72.9
#     512     134.7  160.8  179.0  179.3  168.1  125.6
#     1024    186.1  217.8  250.0  249.8  239.9  192.1
#
# 32 is the same recursion-overhead floor `_POTRF_BASE` and `_CHOL_SB` already carry, and the plateau
# is flat to 1% across 32-48, so the value is not fitted to a cell. ⚠ Apple has no frequency lock, so
# these are directional. REAL SIDE-L ONLY: side R takes a flat panel loop and a packed route rather
# than this recursion, and complex, generic and the trsm bases keep `_TRMM_BASE` — none of them is
# measured here.
# ⛔ SME ONLY, AND MEASURED SO — OFF SME THIS COSTS 35.5% AT A RAGGED k. On Zen3 (locked 3701 MHz,
# 10 rounds of 60 samples, fresh operands per sample, the probe reporting the base it compiled with),
# side-L real square Float64 through the public entry:
#
#     k        base 128    base 32     verdict
#     64        7.808 us    7.671 us   base 32 1.8% faster, distributions do not overlap
#     100       2.596 us    3.519 us   base 32 35.5% SLOWER, distributions do not overlap
#     128      52.82 us    51.62 us    base 32 2.3% faster, no overlap
#     256     377.5 us    375.1 us     wash, overlapping
#
# The win above depends on the off-diagonal gemms being dramatically faster than `_trmm_small!`, which
# is an SME property: 166-417 GFLOP/s against 40-46. Without a matrix unit they are not faster, and at
# k=100 the recursion reaches them RAGGED (100 -> 50+50 -> 25+25), where they are worse. So the
# justification is not merely unproven off Apple, it is false there, and specifically at sizes that are
# not powers of two — 64, 128 and 256 all read favourably on that box and only n=100 exposes it.
# Hence `_L3_NB` off SME, which keeps every non-SME box bit-for-bit on the path it has today.
# THE PREFERENCE IS SME-ONLY, because the sentence above it is unconditional. Reading it before the
# `_SME_F64` test made the pin reach further than its own justification: a `trmm_base_r` set on an x86
# box took `min(pin, _L3_NB)` and changed x86 trmmR routing, contradicting "keeps every non-SME box
# bit-for-bit on the path it has today" directly above. Off SME this is `_L3_NB` whatever is pinned.
#
# That also makes `_TRMM_BASE_R == _TRMM_BASE` off SME an INVARIANT rather than a coincidence of two
# defaults, which is what a reader needs to know before trusting a mirror test: the band in which the
# side-R mirror can disagree with its callee is `_TRMM_BASE_R < k <= _TRMM_BASE`, so off SME that band
# is provably empty and such a test passes vacuously there. It cannot be made to fail by pinning.
# ⚠ A PIN SET OFF SME IS DISCARDED, AND `test/prefsync_lint.jl` IS WHAT REPORTS IT. Silently dropping
# a preference is the kind of silent-continue this project rules out, but the report does not belong
# here: a load-time `@warn` is a side effect in a module that must stay trim-safe, and `test/yield_lint.jl`
# flags logging on principle because it can yield. The lint already reads both `LocalPreferences.toml`
# files for exactly this class of mistake, so the SME-only knobs are listed there instead.
# PDM: Literal — recursion-overhead floor, flat 32-48, the same floor `_POTRF_BASE` carries; SME-only, the x86 side measured and regressing. | tune: candidate
const _TRMM_BASE_R = _SME_F64 ? min(@load_preference("trmm_base_r", 32)::Int, _L3_NB) : _L3_NB
# PDM: Literal — trmm side-R panel width. | tune: flat over 64..1024
const _TRMM_RPANEL = @load_preference("trmm_rpanel", 512)::Int
@inline _trmm_rpanel() = (f = _FKR_trmm_rpanel[]; f >= 0 ? f : _TRMM_RPANEL)
# side-R packed kc: the triangular B-micropanel (nr=_NR wide, kc deep) is ½·L1 resident — the SAME
# residency criterion as gemm's _KC (identical nr), so derive it from _KC rather than a hand-fit literal
# (was 384 = ¾·L1, a req#8 violation). Preferences "trmm_rkc" pins it if trmm-R measures a different opt.
# PDM: Literal — own k-block, borrows gemm's _KC; a triangular operand packs differently. | tune: candidate
const _TRMM_RKC = @load_preference("trmm_rkc", _KC)::Int
@inline _fh_trmm_rkc() = (f = _FKR_trmm_rkc[]; f >= 0 ? f : _TRMM_RKC)
# Side-R packed cut: k above this takes the one-pass packed driver, below it the flat panel loop over
# `gemm!`. The cut is gemm's own unpacked/blocked crossover: up to it the loop's products run unpacked
# on the operands in place, which a driver that packs cannot beat; above it gemm packs as well, and
# packing once for the whole product is cheaper than packing per panel. Zen4, one thread, packed time
# against the loop: k = 128 1.05, 256 1.03, 448 1.00, 512 0.94, 1024 0.95, 2048 0.94.
# With a matrix coprocessor the loop's products reach it and the packed driver does not (see
# `_trmmr_sme_owns`), so the cut stays high there. Preferences "trmm_rpack" pins it.
# PDM: Derived — gemm's unpacked/blocked crossover `_GEMM_UNPACK_MAX`. | tune: n/a, follows gemm
const _TRMM_RPACK = @load_preference("trmm_rpack", _SME_F64 ? _at_trmm_rpack(_HW) : _GEMM_UNPACK_MAX)::Int
@inline _fh_trmm_rpack() = (f = _FKR_trmm_rpack[]; f >= 0 ? f : _TRMM_RPACK)

# Side-R above `_TRMM_RPACK` has two routes, and only one of them can reach the matrix coprocessor:
# `_trmm_packedR!` drives `_microkernel!`, which is NEON, while the flat panel loop issues
# `_gemm_core!` calls that `_sme_eligible` can route to the SME kernel. So the packed route is
# declined exactly where those panel gemms are eligible. Measured on an M6, Float64, side R, serial,
# packed against flat, in GFLOP/s:
#
#     m,k        2048,2048  4096,4096  2100,2100 L,T  4096,2048  512,2048 L,N
#     packed          62.9       63.9           63.4       63.1      62.0
#     flat           236.9      284.1          247.0      233.9     253.4
#
# The packed column is the NEON FP64 roofline on this machine, which is what a path that never
# reaches the coprocessor must read.
#
# THIS DOES NOT GIVE UP THE REPRODUCIBILITY THE PACKED ROUTE CARRIES. `trmm!`'s threaded side-R
# split is admitted only above `_TRMM_RPACK`, where the packed kernel owns the call and a row band
# therefore takes the serial call's route; the same predicate gates that split, so a BANDED flat
# loop — whose `_gemm_core!` switch reads the band's own row count and would return a band-dependent
# result — is never reachable. An SME-owned call declines the pool for its own reasons besides (see
# `_sme_owns`).
#
# Off SME `_SME_F64` is false, so this is identically false and no other box's route moves.
# ASK `_sme_eligible` ITSELF rather than restate part of it. The flat loop's panel gemm is
# `_gemm_core!(Bpan, view(B, :, …), Ablk, …)`, so its three operands are B, B and A, and its m and n
# are B's row count and the panel width. Every condition that gemm will apply has to be applied here
# too, because what this predicate buys is given up unconditionally: a `true` costs the packed route
# AND the thread pool, so a `true` that gemm then declines leaves the flat loop running serially on
# the SIMD unit above `_TRMM_RPACK`, which is the one place the packed route exists to own.
# `_SME_F64` alone misses two reachable states. `_SME_ENTRY[]` is `C_NULL` on a machine that
# advertises the feature and fails `_sme_selftest` (see `_sme_init!`), where `_SME_F64` stays true
# because it is a compile-time constant. And `_strided1(A)` is false for a triangular operand with a
# non-unit row stride, which `_trmm_packedR!` handles because only B reaches a kernel by pointer —
# measured on an M6 at m=512, k=2048 through `view(X, 1:2:2k, 1:k)`: 35.2 ms with the packed route
# against 36.9 ms without it, both at the SIMD rate.
# PDM: Derived — the panel gemm's own eligibility, asked of `_sme_eligible` with that gemm's operands
# and shape, rather than a size threshold: the flat loop pays exactly when its gemms reach the kernel. | tune: n/a, follows _sme_eligible
@inline _trmmr_sme_owns(::Type{T}, k::Int, m::Int, A, B) where {T} =
    _sme_eligible(T, m, min(_trmm_rpanel(), k), k, false, false, false, false, B, B, A)

# trmm side-L real: k above this uses the one-pass packed driver; at or below it, a base kernel. The cut is
# the largest triangle a base kernel takes without a recursion, so on a machine without a matrix
# coprocessor the halving recursion serves no strided Float64 call: the packed driver is at least as fast
# at every size above the base. Zen4, one thread, packed time against the recursion: k = 128 0.95,
# 256 0.97, 448 1.00, 512 0.95, 1024 0.97, 2048 0.97, 4096 0.94.
# With a matrix coprocessor the recursion's products reach it, and the cut stays at 5/2 of gemm's
# unpacked/blocked crossover (Float32 uses it there).
# PDM: Derived — the base bound `_TRMM_BASE_R` (L2 residency of the triangle). | tune: n/a, follows the base
const _TRMM_PACK_MIN = @load_preference("trmm_pack_min", _SME_F64 ? (5 * _GEMM_UNPACK_MAX) ÷ 2 : _TRMM_BASE_R)::Int
@inline _trsplit(k::Int) = (k ÷ 2)                 # 2×2 split point

# The rank-k split, for `_syrk_rec!` and `_syr2k_acc!` ONLY. It rounds the halving DOWN to a whole
# SME tile, because an off-diagonal block that is not tile-exact is judged by `_sme_tile_ok`'s ragged
# arm, whose floor is `_SME_MIN` rather than `_SME_MIN_EXACT` — so a block can be large enough to
# want the coprocessor and still be sent to NEON purely for being an odd width. Measured on an M6:
# n=144 halves to 72, which is not a multiple of 16 and sits under the 96 ragged floor, and the
# recursion then LOST to the packed path by 1.43x at that one size while winning 1.2-2.9x at every
# neighbouring size. Rounding gives 64+80, both tile-exact, and the anomaly goes.
#
# The two halves become unequal by less than one tile, which the recursion already tolerates — it
# splits `n - h` independently and never assumes balance.
#
# DELIBERATELY NOT `_trsplit` ITSELF: that one is shared with `_trmm_left!`, `_trmm_right_recur!`,
# `_trsm_left!` and `_trsm_right!`, whose blocks feed different kernels with different granularity,
# and whose behaviour on the AMD fleet is not what this measurement covers.
# The non-SME arm DELEGATES to `_trsplit` rather than repeating `k ÷ 2`. The two are the same
# expression today, so this is inert — but it is what keeps them the same tomorrow: if `_trsplit`
# ever aligns, syrk and syr2k inherit it instead of becoming the only rank-k routines left on the
# bare halving. Measured on Zen, rounding h to a whole `_MR·W` and holding k fixed: 0.9714 mean over
# 72 ragged points, best 0.893 at k=120, against a control of 20 already-aligned points at 1.0005.
@inline function _rksplit(k::Int)
    h = k ÷ 2
    (_SME_F64 && h >= 2 * _SME_MR) || return _trsplit(k)
    hg = (h ÷ _SME_MR) * _SME_MR
    hg >= _SME_MR || return h
    # ROUNDING `h` ONTO A TILE DOES NOT ALIGN `k - h`, and when `k` itself is not a tile multiple
    # the remainder is the ragged one. `_sme_tile_ok` then judges the off-diagonal block by
    # `_SME_MIN` rather than `_SME_MIN_EXACT`, and a remainder under that floor takes the whole
    # block off the coprocessor. Measured on an M6: k=132 splits 64+68, 68 < 96, and syrk drops to
    # 42.7 GFLOP/s where k=128 (64+64, exact) reaches 97.7 and k=144 (64+80, exact) 100.2.
    #
    # When that happens, align the REMAINDER instead: the larger side carries the flops, so it is
    # the side worth making tile-exact. k=132 becomes 36+96 — `min = 36` still clears the `2*MR`
    # floor and `max = 96` clears the ragged one, so the off-diagonal is eligible again.
    #
    # The guard is `min >= 2*_SME_MR`, and it is what stops this going too far: k=132 as 4+128
    # would make the remainder a perfect 128 and fail anyway, because 4 is below the tile floor.
    # Where no admissible alignment exists the balanced split stands.
    _sme_tile_ok(hg, k - hg) && return hg
    # The largest tile multiple that still leaves the small side above `2*_SME_MR`: making the
    # remainder as large as the floor allows is what gets it over `_SME_MIN`. k=132 gives 36+96.
    g = (((k - 2 * _SME_MR) ÷ _SME_MR) * _SME_MR)
    hr = k - g
    return (hr >= 2 * _SME_MR && _sme_tile_ok(hr, g)) ? hr : hg
end

# Largest diagonal block of a real triangular solve that runs as one product on the matrix
# coprocessor (`_tri_sme_leaf`): the block is inverted in scratch and multiplied by `_gemm_core!`.
const _TRI_SME_LEAF = min(4 * _SME_MR, _L3_NB)
# The inverse and the entry to the coprocessor are a fixed cost per block, so a block takes this
# route from a least amount of work k²·other. The right side starts later: its other route is the
# fused leaf (`_trsm_rl_fused_drv!`), which is faster than the left side's.
# Measured on an Apple part with SME, one thread, square solves, time of the other route over time
# of this one. Without the rule: left 50 0.82, right 50 0.58, 256 0.93. With it:
#   left   64 1.03, 100 1.17, 128 1.45, 256 1.70, 512 1.67, 1000 1.48, 1024 1.51, 2048 1.27
#   right  256 1.00, 512 1.05, 1000 1.64, 1024 1.13, 2048 1.13
# The right side's factor keeps square solves below order 2048 on the fused leaf: with four
# workers this route is 0.92 (order 512) and 0.97 (order 1024) of it at every worker count,
# against 1.05 and 1.13 on one thread.
@inline _tri_sme_work(k::Int, other::Int, left::Bool) =
    k * k * other >= (left ? 1 : 64) * (_TRI_SME_LEAF^3 ÷ 2)   # req8-ok: measured crossover, table above
# Whether the k×k diagonal block of a real triangular solve takes that route. `other` is the
# undivided extent of B across the triangle (columns for side L, rows for side R), so a band of a
# threaded call decides as the whole call does. Always false without the coprocessor.
@inline _tri_sme_leaf(k::Int, other::Int, A, B, left::Bool) =
    _SME_F64 && k <= _TRI_SME_LEAF && eltype(A) === Float64 && _tri_sme_work(k, other, left) && (
    left ? _sme_eligible(Float64, k, other, k, false, false, false, false, B, A, B) :
        _sme_eligible(Float64, other, k, k, false, false, false, false, B, B, A)
)
# The matrix-unit route of a real triangular solve with a k×k triangle, from the undivided extent
# `other`: 2 is one pass (`_sme_trsm!`), 1 is one inverse and one product (`_tri_sme_leaf`), 0 is
# neither. Every place that solves such a block, whole or in bands, asks here, so a band and the
# whole call cannot choose differently.
@inline _tri_sme_route(left::Bool, k::Int, other::Int, A, B) =
    _sme_trsm_owns(left, k, other, A, B) ? 2 : _tri_sme_leaf(k, other, A, B, left) ? 1 : 0
# Worker count of a threaded solve whose blocks take that route. Measured on an Apple part with
# SME, time in microseconds at 1 | 2 | 3 | 4 workers: left 1024 3070 | 2959 | 2904 | 3016,
# left 2048 24173 | 23609 | 25998 | 28275, right 2048 25044 | 22535 | 23084 | 24373.
@inline _tri_sme_nw(nw::Int, k::Int, other::Int, A, B, left::Bool) =
    (nw > 2 && k >= 32 * _TRI_SME_LEAF && _tri_sme_split(k, other, A, B, left)) ? 2 : nw   # req8-ok: measured, table above
# Whether halving a k×k block ends in blocks `_tri_sme_leaf` accepts.
@inline function _tri_sme_split(k::Int, other::Int, A, B, left::Bool)
    (_SME_F64 && k > _TRI_SME_LEAF) || return false
    kl = k
    while kl > _TRI_SME_LEAF
        kl = _trsplit(kl)
    end
    return _tri_sme_leaf(kl, other, A, B, left)
end
@inline _opchar(tr::Bool, cj::Bool) = tr ? (cj ? 'C' : 'T') : 'N'

# off-diagonal update C += op(A)·B — straight to the dispatch core (skip gemm!'s kwarg/check layer;
# the recursion guarantees the shapes).
# `nroute` is the UNDIVIDED column count, or -1 when the caller is not a column band. A band must
# route as its parent did: `_gemm_core!` keys its kernel choice on `(m, n, k)`, so a band passing its
# own narrower `n` could take a different arm than the unsplit call and the two would not agree bit
# for bit (req #11). The token's `n` slot is what carries the parent's width past that decision.
@inline _gemm_acc!(C, A, B, tr::Bool, cj::Bool, nroute::Int = -1) =
    _gemm_core!(
    C, A, B, one(eltype(C)), one(eltype(C)), tr, false, cj, false,
    nroute < 0 ? _RT_NONE : (-1, nroute, -1)
)

# ── trmm side='L':  B := op(A)·B,  A k×k triangular (k=size(B,1)), unscaled ──────────────────────
# NOTE: trmm! routes large real side-L to the single-pass `_trmm_packed!` (the proven-fastest path); a
# cache-oblivious recursion here was measured SLOWER at every size, so this recursion is only the
# fallback for complex / side-R / small. (See memory anchor-fastest-path.)
# Dense small-k trmm base (side L): pivot-outer over contiguous columns of A and B — no per-column
# view/call. N-cases in axpy form (B[i,c]'s contribution scattered to its column band BEFORE it is
# overwritten: upper ascending / lower descending pivots); T-cases in dot form (B[i,c] rebuilt from the
# still-original band: upper descending / lower ascending). Both hit the gated SIMD L1 kernels. Real only.
function _trmm_dense_L!(up::Bool, tr::Bool, unit::Bool, A, B)
    k = size(A, 1); n = size(B, 2); T = eltype(B); sz = sizeof(T)
    lda = stride(A, 2); ldb = stride(B, 2)
    GC.@preserve A B begin
        pA = pointer(A); pB = pointer(B)
        @inbounds if !tr
            for i in (up ? (1:k) : (k:-1:1))
                len = up ? (i - 1) : (k - i); rs = up ? 1 : (i + 1)
                aptr = pA + ((i - 1) * lda + (rs - 1)) * sz
                d = unit ? one(T) : A[i, i]
                for c in 1:n
                    t = B[i, c]
                    len > 0 && _axpy_simd!(len, t, aptr, pB + ((c - 1) * ldb + (rs - 1)) * sz)
                    B[i, c] = d * t
                end
            end
        else
            for i in (up ? (k:-1:1) : (1:k))
                len = up ? (i - 1) : (k - i); rs = up ? 1 : (i + 1)
                aptr = pA + ((i - 1) * lda + (rs - 1)) * sz
                d = unit ? one(T) : A[i, i]
                for c in 1:n
                    s = len > 0 ? _dot_simd(len, aptr, pB + ((c - 1) * ldb + (rs - 1)) * sz, T) : zero(T)
                    B[i, c] = muladd(d, B[i, c], s)
                end
            end
        end
    end
    return B
end
# Materialized-triangle base: copy op(A)'s stored triangle into a dense scratch (other half zero, unit
# diag → 1) and run ONE gemm — 2× the triangle's flops but at gemm throughput, with no per-column calls.
# OB's trmm base is throughput-bound (a multiply, unlike trsm's sequential solve), so this is the base
# that keeps up; the recursion's true gemm off-diagonals bound the waste to ~base/k. Real non-conj.
#
# At small orders the not-transposed copy is one loop per column over all k rows, which selects
# between the element of A and zero: the three loops of the general form each pay a vector
# prologue for a few elements. It reads the other triangle of A, inside the k×k block, and never
# uses what it reads. Measured on an Apple part, two processes, ns per copy, three loops | select:
#   Float64  k=4 9.4|6.6  8 29.0|9.2  16 52.2|25.6  24 78.3|54.5  32 108.7|95.5  48 181|208  64 281|382
#   Float32  k=4 9.5|6.0  8 21.0|12.0  16 55.3|22.4  24 80.1|50.7  32 112|85  48 169|190  64 234|338
# (the lower triangle reads the same within 10 %). Vectors wider than two Float64 lanes are not
# measured and keep the general form.
const _MAT_TRI_SELECT = _vwidth(Float64) == 2   # req8-ok: measured at two lanes only, table above
const _MAT_TRI_SELECT_MAX = 32   # req8-ok: measured crossover, table above
# A function of its own, not inlined: the general form below is inlined into its callers and
# must stay the size it is for them.
@noinline function _mat_tri_select!(M, A, k::Int, up::Bool, unit::Bool)
    T = eltype(M)
    @inbounds for j in 1:k
        lo = up ? 1 : j; hi = up ? j : k
        @simd ivdep for i in 1:k
            M[i, j] = ifelse((i >= lo) & (i <= hi), A[i, j], zero(T))
        end
        unit && (M[j, j] = one(T))
    end
    return M
end
function _mat_tri!(M, A, k::Int, up::Bool, tr::Bool, unit::Bool)
    (!tr && _MAT_TRI_SELECT && k <= _MAT_TRI_SELECT_MAX) && return _mat_tri_select!(M, A, k, up, unit)
    T = eltype(M)
    @inbounds if !tr
        for j in 1:k                             # N: per column, copy the stored segment + zero the rest
            lo = up ? 1 : j; hi = up ? j : k     # (contiguous — the compiler vectorizes both loops)
            @simd for i in 1:(lo - 1)
                M[i, j] = zero(T)
            end
            # `ivdep`: every caller passes arena memory as `M`, so it cannot overlap `A`. A pointer-backed
            # `A` carries no such information, and the copy would sit behind a run-time overlap check.
            @simd ivdep for i in lo:hi
                M[i, j] = A[i, j]
            end
            @simd for i in (hi + 1):k
                M[i, j] = zero(T)
            end
            unit && (M[j, j] = one(T))
        end
    else                                         # T: transpose-on-store (strided source, scalar)
        for j in 1:k
            lo = up ? j : 1; hi = up ? k : j     # M column j = op(A) col j = A row j, stored part
            @simd for i in 1:(lo - 1)
                M[i, j] = zero(T)
            end
            for i in lo:hi
                M[i, j] = A[j, i]
            end
            @simd for i in (hi + 1):k
                M[i, j] = zero(T)
            end
            unit && (M[j, j] = one(T))
        end
    end
    return M
end
# ≤ this → scratch-free dense substitution (per-row SIMD axpy/dot, no materialize/scratch setup).
# Above it → materialize+microkernel (_trmm_small!). MEASURED crossover is k=4 on WIDE SIMD: at k=8 the
# direct path's per-row axpys are length ~k/2=4, only a quarter of an AVX-512 register, so it loses hard
# (Zen4 n=8 dropped 1.20→0.57 when widened to 8) while _trmm_small!'s 8×8 tile is one efficient op.
# Widening only plausibly helps narrow SIMD (Zen3 W=4: len-4 axpy = a full register) — under A/B; keep 4
# as the wide-SIMD-safe default. Preference lets a box override without a code push.
# PDM: Literal — wide-SIMD-safe default for the direct path; per-box override without a code push. | tune: candidate
const _TRMM_DDIRECT = @load_preference("trmm_ddirect", 4)
@inline _fh_trmm_ddirect() = (f = _FKR_trmm_ddirect[]; f >= 0 ? f : _TRMM_DDIRECT)
# Small-k trmm at HALF flops and gemm throughput: materialize op(A) into a dense scratch (zeros in the
# unstored half make every read safe), copy B to scratch (in-place source), then run the UNPACKED gemm
# micro-kernels with a per-tile K-TRIM — each C-tile contracts only the p-range where M's triangle is
# nonzero, so the only waste is the mr×mr (or nr×nr) diagonal straddle. No packing, no per-column calls.
# Requires k ≤ _L3_NB (the M scratch); real non-conj.
function _trmm_small!(side_left::Bool, up::Bool, tr::Bool, unit::Bool, A, B)
    T = eltype(B); k = size(A, 1)
    if _trmm_tiny_ok(T, k) && eltype(A) === T && _strided1(A) && _strided1(B)
        return _trmm_tiny!(side_left, up, tr, unit, A, B)
    end
    upM = (up != tr)                                     # op(A)'s triangle after the on-store transpose
    mr = _MR * _vwidth(T); nr = _NR
    # ESCAPE AUDIT (@scope arn): neither handle leaves this block. `M` is filled by `_mat_tri!` (which
    # only indexes it); after that `M` and `Ec` are read and written through the raw pointers handed to
    # `_trmm_small_tiles!`. The only callees those reach are the `_microkernel_unpacked!` / `_mrows!` /
    # `_edge!` family — the microkernels take raw `Ptr`s plus dims, compute, store, and return; none of
    # them assigns a pointer to a field, a global or a closure, and none outlives its own call. `B` is
    # the caller's array and is what is returned; nothing borrowed is stored into it except elementwise
    # values.
    # `Ec` was `_trsm_tmp`, which handed back the whole GROWN field, so its `lde` depended on what an
    # EARLIER call had asked for (the hazard arena.jl records behind the 1.16→0.57 `_gemm_3m_scratch`
    # regression). The exact borrows below make `lde` a property of THIS call: _L3_NB side-L, mr side-R.
    # `@scope`, NOT `@leafscope`. This leaf's only scope is its own — none of its five callers
    # (`trmm!` 1310/1312, `_trmm_left!` 753, `_trmm_right!` 938, `_trmm_right_recur!` 986) opens one —
    # and arena.jl's rule for that case is explicit: a `@leafscope` with no `@scope` above it leaks
    # `depth` on a throw, since it has no handler and `_arena_exit!` never runs. A stuck `depth` means
    # `_arena_exit!`'s coalesce (gated on `depth == 0`) never runs again on that thread, so a slab chain
    # left by a growing call would persist for the life of the process — a leak, not a wrong answer,
    # since the threading admission no longer reads `depth` (the driver pins itself instead, gemm.jl).
    # The handler surrounds only the borrows, `_mat_tri!` and one call: the tile loops are a function of
    # their own, so the microkernels inlined there are compiled without an exception frame around them.
    @scope arn begin          # inlines the trmm microkernel — see `_trsm_fused_L!`
        M = borrow!(arn, T, _L3_NB, _L3_NB)                  # `diag`'s FIXED shape: ldM = _L3_NB, no view
        _mat_tri!(M, A, k, up, tr, unit)
        # Scratch of the edge tiles: _L3_NB×nr on the left side, mr×nr on the right.
        Ec = side_left ? borrow!(arn, T, _L3_NB, nr) : borrow!(arn, T, mr, nr)
        GC.@preserve M B Ec _trmm_small_tiles!(
            side_left, upM, k, side_left ? size(B, 2) : size(B, 1), pointer(M), pointer(B), stride(B, 2), pointer(Ec)
        )
    end                                                  # @scope arn
    return B
end
# The tile loops of `_trmm_small!`: B := M·B (left, B is k×nm) or B := B·M (right, B is nm×k), in place,
# with M the materialized triangle at `Mp` (leading dimension _L3_NB) and `Ep` the edge-tile scratch.
# Everything arrives as a raw pointer or an integer, so one compiled instance per element type
# serves every array type of the caller, and no exception frame surrounds the microkernels.
# Left: upM → top-down row-tiles (each reads rows ≥ its start, still untouched; registers hold the
# tile between read and store); lower → bottom-up. Right: upM → column-tiles right-to-left (each reads
# cols ≤ its end, i.e. untouched to its left); lower → left-to-right.
@noinline function _trmm_small_tiles!(
        side_left::Bool, upM::Bool, k::Int, nm::Int, Mp::Ptr{T}, Bp::Ptr{T}, ldb::Int, Ep::Ptr{T}
    ) where {T}
    W = _vwidth(T); mr = _MR * W; nr = _NR; sz = sizeof(T); ldM = _L3_NB
    if side_left
        n = nm; lde = _L3_NB
        nt = cld(k, mr)
        for t in (upM ? (0:(nt - 1)) : ((nt - 1):-1:0))
            ir = t * mr; mre = min(mr, k - ir)
            plo = upM ? ir : 0
            phi = upM ? k : min(k, ir + mre)
            Ap = Mp + plo * ldM * sz; kc = phi - plo
            jr = 0
            while jr < n
                nre = min(nr, n - jr)
                # The B-operand aliases the store target. Full-strip kernels hold the whole tile in
                # registers (safe). The EDGE kernel is W-row-block serial: for upper M the zero triangle
                # exactly masks the stale rows; for lower M it does NOT — copy the strip's source
                # columns to scratch first.
                if mre == mr && nre == nr
                    _microkernel_unpacked!(
                        Bp, ldb, Ap, ldM, ir, Bp + plo * sz, ldb, jr, kc,
                        one(T), zero(T), Val(_MR), Val(_NR), Val(false), Val(true)
                    )
                elseif nre == nr && rem(mre, W) == 0 && div(mre, W) <= 2
                    # W-aligned partial rows → UNMASKED clipped kernel, the ladder gemm already
                    # ships (gemm.jl:1167-1196: "a smaller Val(vr) reads exactly the mre live rows
                    # — no mask, no wasted vector"). The old binary `cld(mre,W)==1 ? Val(1) :
                    # Val(_MR)` only had an exact answer for one row-vector: on AVX2 (_MR=3, W=4) a
                    # k=8 trmm has mre=8 ⇒ masked Val(3), i.e. 12 rows computed for 8 live ones —
                    # 50% wasted FMAs, and at n=8 that is 100% of the operation (Zen3 trmm n=8 was
                    # 0.88 vs OB while Zen4, where _MR=2/W=8 lands on the exact Val(1), got 1.32).
                    # mre ≤ mr = _MR·W and mre == mr is handled above, so vr < _MR here ⇒ vr ∈ {1,2}
                    # for every current µarch; a wider _MR falls through to the masked path unharmed.
                    # Aliasing-safe by this function's own rule (:140-143): full-strip kernels hold
                    # the tile in registers between read and store; only `_edge!` is row-serial.
                    if div(mre, W) == 1
                        _microkernel_unpacked!(
                            Bp, ldb, Ap, ldM, ir, Bp + plo * sz, ldb, jr, kc,
                            one(T), zero(T), Val(1), Val(_NR), Val(false), Val(true)
                        )
                    else
                        _microkernel_unpacked!(
                            Bp, ldb, Ap, ldM, ir, Bp + plo * sz, ldb, jr, kc,
                            one(T), zero(T), Val(2), Val(_NR), Val(false), Val(true)
                        )
                    end
                elseif nre == nr
                    _microkernel_unpacked_mrows!(
                        Bp, ldb, Ap, ldM, ir, Bp + plo * sz, ldb, jr, kc,
                        one(T), zero(T), mre, cld(mre, W) == 1 ? Val(1) : Val(_MR),
                        Val(_NR), Val(false), Val(true), Val(_vwidth(T))
                    )
                elseif upM
                    _microkernel_unpacked_edge!(
                        Bp, ldb, Ap, ldM, ir, Bp + plo * sz, ldb, jr, kc,
                        one(T), zero(T), mre, nre, false, true
                    )
                else
                    @inbounds for j in 0:(nre - 1), p in 0:(kc - 1)
                        unsafe_store!(Ep, unsafe_load(Bp, plo + p + (jr + j) * ldb + 1), p + j * lde + 1)
                    end
                    _microkernel_unpacked_edge!(
                        Bp, ldb, Ap, ldM, ir, Ep - jr * lde * sz, lde, jr, kc,
                        one(T), zero(T), mre, nre, false, true
                    )
                end
                jr += nr
            end
        end
    else
        m = nm; lde = mr
        nt = cld(k, nr)
        # Row-blocks OUTER: the in-place hazard is row-local (each tile reads/writes only its own
        # rows), so row-blocks are independent — hoisting them keeps the 16×k A-slab L1-resident
        # across its column tiles instead of re-streaming all m×k per tile (the wide-m killer).
        ir = 0
        while ir < m
            mre = min(mr, m - ir)
            for t in (upM ? ((nt - 1):-1:0) : (0:(nt - 1)))
                jr = t * nr; nre = min(nr, k - jr)
                plo = upM ? 0 : jr
                phi = upM ? min(k, jr + nre) : k
                Bsp = Mp + plo * sz; kc = phi - plo
                if mre == mr && nre == nr
                    _microkernel_unpacked!(
                        Bp, ldb, Bp + plo * ldb * sz, ldb, ir, Bsp, ldM, jr, kc,
                        one(T), zero(T), Val(_MR), Val(_NR), Val(false), Val(true)
                    )
                elseif nre == nr && rem(mre, W) == 0 && div(mre, W) <= 2
                    # W-aligned partial rows → unmasked clipped kernel (same ladder and same reasoning
                    # as the side-L site above; vr ∈ {1,2} since mre < mr here).
                    if div(mre, W) == 1
                        _microkernel_unpacked!(
                            Bp, ldb, Bp + plo * ldb * sz, ldb, ir, Bsp, ldM, jr, kc,
                            one(T), zero(T), Val(1), Val(_NR), Val(false), Val(true)
                        )
                    else
                        _microkernel_unpacked!(
                            Bp, ldb, Bp + plo * ldb * sz, ldb, ir, Bsp, ldM, jr, kc,
                            one(T), zero(T), Val(2), Val(_NR), Val(false), Val(true)
                        )
                    end
                elseif nre == nr
                    _microkernel_unpacked_mrows!(
                        Bp, ldb, Bp + plo * ldb * sz, ldb, ir, Bsp, ldM, jr, kc,
                        one(T), zero(T), mre, cld(mre, W) == 1 ? Val(1) : Val(_MR),
                        Val(_NR), Val(false), Val(true), Val(_vwidth(T))
                    )
                else
                    # Edge kernel is COLUMN-serial and the A-operand is B itself: column j+1's
                    # contraction re-reads columns already stored (they're inside [plo,phi) on both
                    # uplos). Compute the strip into a dest scratch, copy back after.
                    _microkernel_unpacked_edge!(
                        Ep - (ir + jr * lde) * sz, lde,
                        Bp + plo * ldb * sz, ldb, ir, Bsp, ldM, jr, kc,
                        one(T), zero(T), mre, nre, false, true
                    )
                    @inbounds for j in 0:(nre - 1), r in 0:(mre - 1)
                        unsafe_store!(
                            Bp, unsafe_load(Ep, r + j * lde + 1),
                            ir + r + (jr + j) * ldb + 1
                        )
                    end
                end
            end
            ir += mr
        end
    end
    return nothing
end
# ESCAPE AUDIT (@scope arn), shared by the two bases below: no handle leaves either block. `Mv` and
# `Btv` are passed only to `_mat_tri!` (indexes it), the broadcast conj, and `gemm!` — whose fast path
# gates on `_strided1(C)` (gemm.jl:2949), a method `PtrMatrix` satisfies, so the borrowed product stays
# on the complex SIMD path rather than dropping to `_gemm_generic!`. None of those retains a reference
# past its own call; the product is copied element-by-element into the caller's `B` before the block
# ends. `Mv` and `Btv` are SEPARATE borrows, so the materialized op cannot alias the product — the
# `diag`/`trsm_tmp` field split these two used to rely on is reproduced by construction.
# The copy-back is written out rather than left to `copyto!`: a `PtrMatrix` is `IndexCartesian`, so the
# generic `copyto!` takes its dual-index arm, and this file's own explicit column loops (e.g. the
# `_trmm_small!` edge arm) are the pattern that is known to vectorize here. Both bases are the
# NON-strided-B fallback, so `B[i, j]` is generic indexing either way.
# Complex trmm side-L base: materialize op(A)'s k×k triangle ONCE into scratch, then B := M·B via the
# gating SIMD complex gemm — reads A once, vs trmv-per-column re-reading A's triangle n times (O(k²n)).
# The complex analog of the real `_trmm_small!` (materialize + microkernel). k ≤ _TRMM_BASE = _L3_NB.
function _trmm_cmplx_base_L!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    T = eltype(B); n = size(B, 2)
    @scope arn begin
        M = borrow!(arn, T, _L3_NB, _L3_NB)         # `diag`'s FIXED _L3_NB×_L3_NB shape
        Mv = view(M, 1:k, 1:k)
        _mat_tri!(Mv, A, k, up, tr, unit)           # M = op(A) triangle (generic over T; no conj)
        cj && @inbounds(Mv .= conj.(Mv))            # 'C' variant: conjugate the materialized op
        Btv = borrow!(arn, T, k, n)                 # EXACT k×n — ld no longer depends on call history
        gemm!(Btv, Mv, B)                           # Btv = M·B  (complex SIMD gemm)
        @inbounds for j in 1:n                      # B := M·B
            @simd ivdep for i in 1:k                # `Btv` is arena memory: it cannot overlap `B`
                B[i, j] = Btv[i, j]
            end
        end
    end
    return B
end

# Complex trmm side-R base: B := B·op(A). Materialize op(A) once, then one SIMD complex gemm (B·M).
function _trmm_cmplx_base_R!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    T = eltype(B); m = size(B, 1)
    @scope arn begin
        M = borrow!(arn, T, _L3_NB, _L3_NB)
        Mv = view(M, 1:k, 1:k)
        _mat_tri!(Mv, A, k, up, tr, unit)
        cj && @inbounds(Mv .= conj.(Mv))
        Btv = borrow!(arn, T, m, k)                 # EXACT m×k
        gemm!(Btv, B, Mv)                           # Btv = B·M
        @inbounds for j in 1:k
            @simd ivdep for i in 1:m                # `Btv` is arena memory: it cannot overlap `B`
                B[i, j] = Btv[i, j]
            end
        end
    end
    return B
end

# Complex small-k trmm side-L at HALF the flops of the materialize+dense-gemm base: materialize op(A)
# into the _L3_NB×_L3_NB diag scratch, then per-row-tile K-TRIMmed _uker_cmplx! calls (contract only op(A)'s
# nonzero p-range per tile — the 2× dense waste is the whole gap; ztrmm n=128 was 0.515 ≈ dense/2).
# IN PLACE: B is operand AND target; each _uker_cmplx! call is atomic (all A/B loads precede all stores),
# and the K-TRIM's p-range is exactly the not-yet-overwritten rows (upM top-down / else bottom-up) → no
# scratch copy needed. B0=overwrite (masked), A1=α==1 (trmm! folds α outside). Requires _CMR ≤ 2 (one
# call per row-tile). Fable-designed 2026-07-05.
function _trmm_cmplx_small_L!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    Tc = eltype(B); T = real(Tc); n = size(B, 2)
    upM = (up != tr)
    W = _vwidth(T); mr = _CMR * W; nr = _CNR_SMALL; sz = sizeof(T)
    ldM = _L3_NB; ldb = stride(B, 2)
    # ESCAPE AUDIT (@scope arn): `M` does not leave this block. It is filled by `_mat_tri!` and the
    # conj broadcast (both index it), then read only as `Mp = Ptr{T}(pointer(M))` inside this
    # function's own tile loops and handed to `_uker_cmplx!` as a raw `Ptr` + `ldM`; that kernel
    # loads, computes and stores into B, and keeps no pointer. `B` is the caller's and is the result.
    # The FIXED _L3_NB×_L3_NB shape is borrowed verbatim because `ldM = _L3_NB` is what the kernel is
    # given — sizing this borrow from `k` would silently change the A-operand's stride.
    @scope arn begin
        M = borrow!(arn, Tc, _L3_NB, _L3_NB)
        Mv = view(M, 1:k, 1:k)
        _mat_tri!(Mv, A, k, up, tr, unit)                       # M = op(A) triangle (other half zeroed)
        cj && @inbounds(Mv .= conj.(Mv))                        # 'C' variant
        GC.@preserve M B begin
            Mp = Ptr{T}(pointer(M)); Bp = Ptr{T}(pointer(B))
            onr = one(T); zr = zero(T)
            nt = cld(k, mr)
            for t in (upM ? (0:(nt - 1)) : ((nt - 1):-1:0))
                ir = t * mr; mre = min(mr, k - ir)
                plo = upM ? ir : 0                              # K-TRIM: op(A)'s nonzero p-range only
                phi = upM ? k : min(k, ir + mre)
                kc = phi - plo
                Ap = Mp + 2 * plo * ldM * sz                   # M cols [plo,phi); kernel adds ir row offset
                Bs = Bp + 2 * plo * sz                         # B-operand rows [plo,phi); kernel adds jr
                full = cld(mre, W) >= _CMR
                jr = 0
                while jr < n
                    nre = min(nr, n - jr)
                    # The FULL switch gates MASKED vs unmasked A-loads inside the k-loop and masked vs
                    # unmasked stores in the epilogue. `_uker_sweep!` (gemm.jl) dispatches Val(true) whenever
                    # `mre == mr`; this driver used to hardwire Val(false) on BOTH branches, so every tile ran
                    # masked even when full — and at the failing gate sizes mr divides k, so EVERY tile is
                    # full and every mask is pure waste. `full` above is a different predicate: it only picks
                    # the tile HEIGHT (Val(_CMR) vs Val(1)), never the masking.
                    # Costly precisely where it hurt: on AVX2 a masked op is `vmaskmovpd` (expensive on AMD),
                    # on AVX-512 it is k-register predication (~free) — which matches the measured split,
                    # ztrmm/ztrmmR n=32 being 0.821/0.781 on Zen3 against 0.994/1.087 on Zen4.
                    # Settled by an in-process ABBA A/B (both arms one process, bit-identical output),
                    # 6 rounds: Zen3 +16.7%/+13.1% at n=8/32 with the packed-path rows an exact 1.000
                    # control; Zen4 +0.4%/+3.6%/+3.8%/+2.7% at n=8/32/48/128 (no control row there —
                    # `_CTRMM_PACK` is `_vwidth==4`, so AVX-512 routes EVERY size through this driver).
                    if mre == mr                                     # full-height tile → unmasked
                        _uker_cmplx!(
                            Bp, ldb, Ap, ldM, ir, Bs, ldb, jr, kc, onr, zr, mre, nre,
                            Val((_CMR, _CNR_SMALL, false, 1, 1, true)), 0, true, true, true, false, false
                        )
                    elseif full
                        _uker_cmplx!(
                            Bp, ldb, Ap, ldM, ir, Bs, ldb, jr, kc, onr, zr, mre, nre,
                            Val((_CMR, _CNR_SMALL, false, 1, 1, false)), 0, true, true, true, false, false
                        )
                    else
                        _uker_cmplx!(
                            Bp, ldb, Ap, ldM, ir, Bs, ldb, jr, kc, onr, zr, mre, nre,
                            Val((1, _CNR_SMALL, false, 1, 1, false)), 0, true, true, true, false, false
                        )
                    end
                    jr += nr
                end
            end
        end
    end                                                     # @scope arn
    return B
end

# Complex small-k trmm side-R: B(m×k) := B·op(A), half flops via K-TRIM. Row-blocks OUTER (the in-place
# hazard is row-local), column-tiles INNER in dependency order (upM right-to-left / else left-to-right).
# A-operand is B itself (cols [plo,phi)), B-operand is M (rows [plo,phi)); atomic kernel + K-TRIM → the
# read columns are exactly the not-yet-overwritten ones, so no scratch (see _trmm_cmplx_small_L!).
function _trmm_cmplx_small_R!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    Tc = eltype(B); T = real(Tc); m = size(B, 1)
    upM = (up != tr)
    W = _vwidth(T); mr = _CMR * W; nr = _CNR_SMALL; sz = sizeof(T)
    ldM = _L3_NB; ldb = stride(B, 2)
    # ESCAPE AUDIT (@scope arn): as `_trmm_cmplx_small_L!` above — `M` reaches only `_mat_tri!`, the
    # conj broadcast and `_uker_cmplx!` (raw `Ptr` + `ldM`), none of which retains it. FIXED
    # _L3_NB×_L3_NB shape, because `ldM = _L3_NB` is the stride the kernel is handed.
    @scope arn begin
        M = borrow!(arn, Tc, _L3_NB, _L3_NB)
        Mv = view(M, 1:k, 1:k)
        _mat_tri!(Mv, A, k, up, tr, unit)
        cj && @inbounds(Mv .= conj.(Mv))
        GC.@preserve M B begin
            Mp = Ptr{T}(pointer(M)); Bp = Ptr{T}(pointer(B))
            onr = one(T); zr = zero(T); nt = cld(k, nr)
            ir = 0
            while ir < m
                mre = min(mr, m - ir); full = cld(mre, W) >= _CMR
                for t in (upM ? ((nt - 1):-1:0) : (0:(nt - 1)))
                    jr = t * nr; nre = min(nr, k - jr)
                    plo = upM ? 0 : jr; phi = upM ? min(k, jr + nre) : k; kc = phi - plo
                    Aop = Bp + 2 * plo * ldb * sz          # B-operand (A-slot): B cols [plo,phi)
                    Bop = Mp + 2 * plo * sz                # M (B-slot): rows [plo,phi)
                    # See the matching note in `_trmm_cmplx_small_L!`: the FULL switch (unmasked
                    # A-loads + unmasked stores), `_uker_sweep!` sets it whenever `mre == mr`, and this
                    # driver used to hardwire it false so every tile ran masked even when full.
                    if mre == mr                                     # full-height tile → unmasked
                        _uker_cmplx!(
                            Bp, ldb, Aop, ldb, ir, Bop, ldM, jr, kc, onr, zr, mre, nre,
                            Val((_CMR, _CNR_SMALL, false, 1, 1, true)), 0, true, true, true, false, false
                        )
                    elseif full
                        _uker_cmplx!(
                            Bp, ldb, Aop, ldb, ir, Bop, ldM, jr, kc, onr, zr, mre, nre,
                            Val((_CMR, _CNR_SMALL, false, 1, 1, false)), 0, true, true, true, false, false
                        )
                    else
                        _uker_cmplx!(
                            Bp, ldb, Aop, ldb, ir, Bop, ldM, jr, kc, onr, zr, mre, nre,
                            Val((1, _CNR_SMALL, false, 1, 1, false)), 0, true, true, true, false, false
                        )
                    end
                end
                ir += mr
            end
        end
    end                                                     # @scope arn
    return B
end

# The packed K-TRIM complex trmm base (near-peak PACKED microkernel) vs the weak unpacked _uker_cmplx!.
# Measured (Zen3): the packed complex kernel hits 0.94–0.95×OB at these short-k base shapes, the
# unpacked only 0.68–0.73, and ztrmm is pinned at the unpacked ceiling (0.77 ≈ 0.73). AVX-512 already
# gates via the unpacked path (32 zmm give ample ILP) — restrict packed to AVX2 (W=4) so that gate is
# untouched. Preferences knob "ctrmm_pack". Fable-designed, decomposition-confirmed 2026-07-05.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4`
const _CTRMM_PACK = @load_preference("ctrmm_pack", _vwidth(Float64) == 4)::Bool
# Below this k the packed base's pack overhead loses to the unpacked K-TRIM (measured Zen3: k=8 0.46 vs
# unpacked ~1.0, k=32 0.75 vs 0.85; crossover ≈48, k=64 packed 0.91 wins). Recursion bases (k>128 split)
# land ≥64 → packed; only tiny single-base trmm stays unpacked. Preferences knob "ctrmm_pack_min".
# pack-vs-unpacked crossover: below this k the unpacked small kernel's lower setup beats the packed path's
# O(k²) M-materialize. Empirically side-DEPENDENT (packed_R amortizes ~4·_CNR, packed_L not until ~8·_CNR
# — the B-vs-M packing asymmetry) and small-n stays sub-gate either way, so a single derived crossover
# doesn't pay; kept at the measured conservative value. Preferences-pinnable. (req#8: acknowledged debt —
# the pack-amortization threshold resists a clean cache/ISA formula; revisit with an OB-style fused pack.)
# PDM: Literal — complex trmm pack threshold. | tune: candidate
const _CTRMM_PACK_MIN = @load_preference("ctrmm_pack_min", 48)::Int
@inline _fh_ctrmm_pack_min() = (f = _FKR_ctrmm_pack_min[]; f >= 0 ? f : _CTRMM_PACK_MIN)

# Exact-width remainder column-tile for the packed complex trmm bases. The last column-tile of a
# non-multiple-of-nr panel is partial (width nre∈1:_CNR-1); running it through the nr-wide masked kernel
# computes (nr-nre) PAD columns — and for upper-N that tile sits at MAX K-trim depth (kc=k), so the pad
# is charged at full depth (measured Zen3 ztrmmR spike). Dispatch the runtime nre to a compile-time
# Val{NR}=nre masked kernel so the pad columns are NEVER computed. REQUIRES the slot packed at row-stride
# nre (see packed_R pack loop). B0=A1=true (overwrite; α folded outside). AVX2-only (packed path gated by
# _CTRMM_PACK=W==4); the 5-way branch is compile cost there, never instantiated on AVX-512.
@inline function _trmm_rem_cmplx!(
        C::Ptr{T}, ldc::Int, AR::Ptr{T}, AI::Ptr{T}, BR::Ptr{T}, BI::Ptr{T},
        kc::Int, alr::T, ali::T, mre::Int, nre::Int, ::Val{MR}, ::Val{SA}, ::Val{SB}
    ) where {T, MR, SA, SB}
    return if nre == 1
        _microkernel_cmplx_masked!(
            C, ldc, AR, AI, BR, BI, kc, alr, ali, mre, nre,
            Val(MR), Val(1), Val(SA), Val(SB), Val(true), Val(true)
        )
    elseif nre == 2
        _microkernel_cmplx_masked!(
            C, ldc, AR, AI, BR, BI, kc, alr, ali, mre, nre,
            Val(MR), Val(2), Val(SA), Val(SB), Val(true), Val(true)
        )
    elseif nre == 3
        _microkernel_cmplx_masked!(
            C, ldc, AR, AI, BR, BI, kc, alr, ali, mre, nre,
            Val(MR), Val(3), Val(SA), Val(SB), Val(true), Val(true)
        )
    elseif nre == 4
        _microkernel_cmplx_masked!(
            C, ldc, AR, AI, BR, BI, kc, alr, ali, mre, nre,
            Val(MR), Val(4), Val(SA), Val(SB), Val(true), Val(true)
        )
    else                                                     # nre == 5
        _microkernel_cmplx_masked!(
            C, ldc, AR, AI, BR, BI, kc, alr, ali, mre, nre,
            Val(MR), Val(5), Val(SA), Val(SB), Val(true), Val(true)
        )
    end
end

# Packed K-TRIM complex trmm side-L: B := op(A)·B. Materialize op(A)→M (off-triangle zeroed), then PACK B
# ONCE per nc-panel (its data is copied out → the in-place aliasing constraint vanishes, so tiles store
# B0-overwrite in ANY order — no atomic/dependency-order dance) and per output row-tile pack M's K-TRIMmed
# trapezoid M[ir:ir+mre, plo:phi] as the A-operand via _pack_A_cmplx!'s SIMD deinterleave, running the
# near-peak PACKED complex microkernel. (A fused straight-from-A pack was tried 2026-07-09 and REGRESSED
# side-L — it loses _pack_A_cmplx!'s vectorized deinterleave for scalar select-heavy stores; the one-time
# materialize is cheaper than that per-row-tile loss here. Side-R, whose prepack was already scalar, DID
# win from fusing — see _trmm_cmplx_packed_R!.) The diagonal block's below-diagonal zeros are real zeros
# in M (no mask); edge tiles use the masked kernel. α folded outside → A1=true. See kb pureblas-zen3-gate-strategy.
function _trmm_cmplx_packed_L!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    Tc = eltype(B); T = real(Tc); n = size(B, 2)
    upM = (up != tr)
    W = _vwidth(T); mr = _CMR * W; nr = _CNR; sz = sizeof(T)
    nc = _gemm_nc(n, nr)
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, mr * k, cld(nc, nr) * nr * k)
    ldb = stride(B, 2); alr = one(T); ali = zero(T)         # α==1 (folded outside)
    # ESCAPE AUDIT (@scope arn): `M`/`Mv` do not leave this block. They reach `_mat_tri!`, the conj
    # broadcast, and `_pack_A_cmplx!`, which copies M's trapezoid OUT into the gemm A-panel and keeps
    # nothing. `_pack_A_cmplx!` gates its vectorized deinterleave on `_strided1(A)` (gemm.jl:1513),
    # which a `PtrMatrix` view satisfies — the SIMD pack is preserved, not dropped to the scalar arm.
    # The gemm pack buffers (`_gemm_scratch_cmplx`) stay GKH-owned fields, deliberately.
    # FIXED _L3_NB×_L3_NB shape (the `diag` role), not sized from k.
    @scope arn begin
        M = borrow!(arn, Tc, _L3_NB, _L3_NB)
        Mv = view(M, 1:k, 1:k)
        _mat_tri!(Mv, A, k, up, tr, unit)                       # M = op(A) triangle (other half zeroed)
        cj && @inbounds(Mv .= conj.(Mv))                        # 'C' variant
        GC.@preserve M B ApR ApI BpR BpI begin
            Bp0 = Ptr{T}(pointer(B)); ARp = pointer(ApR); AIp = pointer(ApI)
            BRp = pointer(BpR); BIp = pointer(BpI)
            jc = 0
            while jc < n
                nce = min(nc, n - jc)
                _pack_B_cmplx!(BpR, BpI, B, 0, jc, k, nce, false, nr)   # B[:, jc-panel], all k rows
                rem = nce - (nce ÷ nr) * nr                    # partial column-tile width (0 if divisible)
                if rem != 0                                    # repack the last slot at row-stride rem (pad-free,
                    jip = nce ÷ nr; basep = jip * nr * k       # so the NR=rem kernel computes no pad columns)
                    @inbounds for p in 0:(k - 1), c in 0:(rem - 1)
                        v = B[p + 1, jc + jip * nr + c + 1]
                        BpR[basep + p * rem + c + 1] = real(v); BpI[basep + p * rem + c + 1] = imag(v)
                    end
                end
                ir = 0
                while ir < k
                    mre = min(mr, k - ir)
                    plo = upM ? ir : 0                          # K-TRIM: op(A)'s nonzero p-range
                    phi = upM ? k : min(k, ir + mre); kc = phi - plo
                    _pack_A_cmplx!(ApR, ApI, Mv, ir, plo, mre, kc, false, mr)   # SIMD deinterleave from dense M
                    jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ji = div(jr, nr)
                        boff = (ji * nr * k + plo * nr) * sz
                        Cblk = Bp0 + (2 * ir + 2 * (jc + jr) * ldb) * sz
                        AR = Ptr{T}(ARp); AI = Ptr{T}(AIp)
                        BR = Ptr{T}(BRp + boff); BI = Ptr{T}(BIp + boff)
                        if nre == nr
                            if mre == mr
                                _microkernel_cmplx!(
                                    Cblk, ldb, AR, AI, BR, BI, kc, alr, ali,
                                    Val(_CMR), Val(_CNR), Val(1), Val(1), Val(true), Val(true)
                                )
                            else
                                _microkernel_cmplx_masked!(
                                    Cblk, ldb, AR, AI, BR, BI, kc, alr, ali,
                                    mre, nre, Val(_CMR), Val(_CNR), Val(1), Val(1), Val(true), Val(true)
                                )
                            end
                        else                                     # partial column-tile: stride-rem slot ⇒ plo*rem
                            boffr = (ji * nr * k + plo * rem) * sz
                            _trmm_rem_cmplx!(
                                Cblk, ldb, AR, AI, Ptr{T}(BRp + boffr), Ptr{T}(BIp + boffr),
                                kc, alr, ali, mre, nre, Val(_CMR), Val(1), Val(1)
                            )
                        end
                        jr += nr
                    end
                    ir += mr
                end
                jc += nc
            end
        end
    end                                                     # @scope arn
    return B
end

# Packed K-TRIM complex trmm side-R: B := B·op(A). Transposed mirror of _trmm_cmplx_packed_L!: the BIG
# operand is B itself (the gemm A-slot, m×k), packed per mc row-panel (its data is copied out → the
# in-place aliasing dissolves; each output row depends only on its own B row, so B0-overwrite is safe
# in any order). op(A) is the small B-slot operand, FUSED-packed ONCE up front straight from A (uplo/trans/
# conj/unit + off-triangle zeros inline — no dense _mat_tri! materialize, no conj pass, no po2 _L3_NB
# diag stride): tile ji at fixed stride ji·nr·k storing only its [plo,phi) rows from slot-row 0 → TOUCHED
# footprint ~k²/2, packed once (no per-ic-panel repack — that regressed the recursion-fed large-k). boff
# needs no plo term (row 0 IS op(A)-row plo); the A-pack keeps the +plo·mr offset (it packs all k B-cols).
# Off-triangle zeros are real zeros in the packed panel (contribute 0, no mask); row/col edges use the
# masked kernel. α folded outside (A1=true); cj baked into the pack ⇒ SA=SB=1. Fable-designed 2026-07-05/09.
function _trmm_cmplx_packed_R!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    Tc = eltype(B); T = real(Tc); m = size(B, 1)
    upM = (up != tr)
    W = _vwidth(T); mr = _CMR * W; nr = _CNR; sz = sizeof(T)
    # B row-panel is materialized with ALL k cols at once (not a kc-blocked loop), so mc is the
    # CANONICAL 30%·L2 A-block (`_at_gemm_mc`), NOT the per-kc `_at_mc_kc` — keying it on the full k
    # makes mc a moving target that over-blocks small-L2 boxes at small n (Zen3 ztrmmR regression). req#8.
    mc = min(max(mr, (_at_gemm_mc(_HW) ÷ mr) * mr), cld(m, mr) * mr)
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, mc * k, cld(k, nr) * nr * k)
    ldb = stride(B, 2); alr = one(T); ali = zero(T)         # α==1 (folded outside)
    GC.@preserve B ApR ApI BpR BpI begin
        Bp0 = Ptr{T}(pointer(B)); ARp = pointer(ApR); AIp = pointer(ApI)
        BRp = pointer(BpR); BIp = pointer(BpI)
        # FUSED triangle pack: op(A)'s K-trimmed column-tiles read STRAIGHT from A — uplo/trans/conj/unit
        # and the off-triangle zeros applied inline. No _mat_tri! dense materialize, no conj pass, no po2
        # _L3_NB diag stride. Tile ji → base ji·nr·k, rows [plo,phi), row-stride nre (=nr on full tiles; the
        # Route-A remainder slot keeps its pad-free nre). All A reads in-bounds ∀c (gj=jr+c<k, gp<phi≤k) →
        # unconditional load, triangle/diag by select; @simd ivdep on the contiguous BpR/BpI store.
        @inbounds for ji in 0:(cld(k, nr) - 1)
            jr = ji * nr; nre = min(nr, k - jr)
            plo = upM ? 0 : jr; phi = upM ? min(k, jr + nre) : k; kc = phi - plo
            base = ji * nr * k
            for p in 0:(kc - 1)
                gp = plo + p; off = base + p * nre
                @simd ivdep for c in 0:(nre - 1)
                    gj = jr + c
                    a = tr ? A[gj + 1, gp + 1] : A[gp + 1, gj + 1]   # op(A)[gp,gj]
                    intri = upM ? (gp <= gj) : (gp >= gj)
                    dg = unit & (gp == gj)
                    BpR[off + c + 1] = intri ? (dg ? one(T) : real(a)) : zero(T)
                    BpI[off + c + 1] = (intri & !dg) ? (cj ? -imag(a) : imag(a)) : zero(T)
                end
            end
        end
        ic = 0
        while ic < m
            mce = min(mc, m - ic)
            _pack_A_cmplx!(ApR, ApI, B, ic, 0, mce, k, false, mr)   # B row-panel, all k cols, pre-store
            jr = 0
            while jr < k
                nre = min(nr, k - jr); ji = div(jr, nr)
                plo = upM ? 0 : jr                          # K-TRIM: M's nonzero p-range (== small_R)
                phi = upM ? min(k, jr + nre) : k; kc = phi - plo
                ir = 0
                while ir < mce
                    mre = min(mr, mce - ir)
                    aoff = (div(ir, mr) * mr * k + plo * mr) * sz
                    Cblk = Bp0 + (2 * (ic + ir) + 2 * jr * ldb) * sz
                    AR = Ptr{T}(ARp + aoff); AI = Ptr{T}(AIp + aoff)
                    BR = Ptr{T}(BRp + ji * nr * k * sz); BI = Ptr{T}(BIp + ji * nr * k * sz)  # slot ji, row 0 = M-row plo
                    if nre == nr
                        if mre == mr
                            _microkernel_cmplx!(
                                Cblk, ldb, AR, AI, BR, BI, kc, alr, ali,
                                Val(_CMR), Val(_CNR), Val(1), Val(1), Val(true), Val(true)
                            )
                        else
                            _microkernel_cmplx_masked!(
                                Cblk, ldb, AR, AI, BR, BI, kc, alr, ali,
                                mre, nre, Val(_CMR), Val(_CNR), Val(1), Val(1), Val(true), Val(true)
                            )
                        end
                    else                                     # partial column-tile (last, nre∈1:_CNR-1): NR=nre
                        _trmm_rem_cmplx!(
                            Cblk, ldb, AR, AI, BR, BI, kc, alr, ali, mre, nre,
                            Val(_CMR), Val(1), Val(1)
                        )       # kernel → no pad cols computed (upper-N deep-rem)
                    end
                    ir += mr
                end
                jr += nr
            end
            ic += mc
        end
    end
    return B
end

# Does `_trmm_left!` own this side-L call? Asked by BOTH sites that could serve it — the column-split
# arm in `trmm!` and the `_trmm_split_L!` arm beside it — so neither spells the conditions itself.
# That is the whole point: the two sites are reached at different worker counts (the split arm runs
# when the pool declines the claim), and a condition written twice is how the same call comes to run
# `_trmm_left!` on six workers and the packed Strassen driver on one. Those two return different
# bits, so disagreement here is a req#11 break, not a performance wobble. Same role `_strassen_owns`
# plays for the column-split sites above `_gemm_core!`.
#
# `Float64` and `_strided1` are the column route's own requirements, not extra caution: the chunk
# body reconstructs its band as a `PtrMatrix`, which needs a unit-stride first dimension, and the
# F32 widening is a separate change with its own bit-identity run.
#
# No lower bound on `k`: columns of B are independent whether a recursion or a base kernel runs on
# them, and whether a join is worth paying is `_trsm_workers`'s question at the call site.
@inline _trmm_left_owns(A, B, transA::Char, sl::Bool, k::Int) =
    sl && eltype(B) === Float64 && transA != 'C' &&
    _strided1(A) && _strided1(B) && size(B, 1) == k

# Which of the two side-L routes a call `_trmm_left_owns` accepts takes: the one-pass packed driver
# above `_TRMM_PACK_MIN`, the halving recursion at or below it. Keyed on `k` alone, which a column
# split leaves whole, so a band and the unsplit call take the same route.
# Never with a matrix coprocessor: the packed driver runs the SIMD micro-kernel, while the
# recursion's off-diagonal products can reach the SME kernel (see the side-R table at
# `_trmmr_sme_owns`: 63 GFLOP/s packed against 234-284 through gemm on an M6).
@inline _trmm_lpacked(k::Int) = !_SME_F64 && k > _TRMM_PACK_MIN + (@inbounds _EXPINT[2])
@inline _trmml_mrv(::Type{T}) where {T} = _unified_ok(T) ? Val(1) : Val(_MR)

# B := α·op(A)·B for a side-L call `_trmm_left_owns` accepts, on the whole of B or on one column
# band of it. The serial entry, a pool worker and a caller that lost the pool claim all come through
# here, which is what makes the result the same bits at every thread count: the packed driver's
# blocking is a function of `k` and its tiles start on the same columns in a band as in the whole,
# and the recursion routes its products from `nroute`. `nroute` is B's undivided column count (-1
# when B is the whole problem) and `wi` the worker index (0 when serial).
function _trmm_left_band!(up::Bool, tr::Bool, unit::Bool, α::T, A, B, nroute::Int, wi::Int) where {T}
    k = size(A, 1)
    if _trmm_lpacked(k)
        _trmm_packed!(up, tr, unit, α, A, B, _trmml_mrv(T), wi)
    else
        _trmm_left!(up, tr, false, unit, A, B, nroute)
        isone(α) || _scal_all!(B, α)
    end
    return B
end
# Grow every worker's pack slot before a side-L job is published; a chunk body must not allocate.
@inline function _trmml_prefit!(::Type{T}, m::Int, n::Int, nw::Int) where {T <: BlasReal}
    _trmm_lpacked(m) || return nothing
    len = _trmml_len(T, m, n, (_unified_ok(T) ? 1 : _MR) * _vwidth(T))
    for wi in 1:nw
        _trmmr_pack(T, wi, len)
    end
    return nothing
end
_trmml_prefit!(::Type{T}, ::Int, ::Int, ::Int) where {T} = nothing

# `nroute` is the UNDIVIDED column count of B, or -1 for an unsplit call. Every predicate in this
# function and in its bases keys on `k`, the triangular dimension, which a COLUMN split leaves whole
# — so the token is needed for one thing only: the off-diagonal `_gemm_acc!`, whose kernel choice
# reads `n`. Carrying it makes a band's arithmetic identical to the unsplit call's at every worker
# count (req #11); the recursion passes it down unchanged, because the parent's width is the right
# answer at every level.
function _trmm_left!(up::Bool, tr::Bool, cj::Bool, unit::Bool, A, B, nroute::Int = -1)
    nrt = nroute < 0 ? size(B, 2) : nroute
    k = size(A, 1)
    if !cj && _sme_trmm_owns(k, nrt, A, B)
        return _sme_trmm!(true, up, tr, unit, A, B)
    elseif eltype(B) <: BlasReal && !cj && k <= _TRMM_BASE_R
        return k <= _fh_trmm_ddirect() ? _trmm_dense_L!(up, tr, unit, A, B) :
            _trmm_small!(true, up, tr, unit, A, B)
    elseif eltype(B) <: BlasComplex && k <= _TRMM_BASE     # complex: K-TRIM small kernel (half flops);
        return !_strided1(B) ? _trmm_cmplx_base_L!(up, tr, cj, unit, k, A, B) :            # strided B → base
            (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_L!(up, tr, cj, unit, k, A, B) :
            _trmm_cmplx_small_L!(up, tr, cj, unit, k, A, B)     # AVX-512 / tiny-k → unpacked
    elseif k <= _TRMM_BASE && !(eltype(B) <: BlasReal && !cj)   # AD/generic: trmv per B column.
        # THE GUARD EXCLUDES EXACTLY WHAT THE FIRST BRANCH TAKES, no more. A real operand with `cj`
        # false has its own smaller bound now and must fall through to the split above
        # `_TRMM_BASE_R` — left here it runs the scalar per-column loop, 25 GFLOP/s against 78 at
        # k=128. ⛔ But a REAL operand with `cj` TRUE — `transA='C'`, legal on a real matrix and the
        # same as `'T'` — is not taken by that branch at any k, so it must still land here. Excluding
        # all of BlasReal instead sends it to the split, where `_trsplit(1) = 0` gives halves 0 and 1
        # and the k=1 recursion never terminates: a StackOverflowError, not a slow path.
        @inbounds for c in axes(B, 2)
            _trmv!(up, tr, cj, unit, k, A, view(B, :, c), 1)
        end
        return B
    end
    h = _trsplit(k)
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):k, (h + 1):k)
    B1 = view(B, 1:h, :); B2 = view(B, (h + 1):k, :)
    # up≠tr → the off-diagonal feeds B1 (process B1's diagonal first, then gemm B1+=off·B2, then B2).
    # up==tr → it feeds B2. The off-diagonal A-block is A12 (above diag) or A21 (below), and gemm's
    # transA carries op. Verified against all four (uplo×trans) cases.
    if up != tr
        off = tr ? view(A, (h + 1):k, 1:h) : view(A, 1:h, (h + 1):k)
        _trmm_left!(up, tr, cj, unit, A11, B1, nroute)
        _gemm_acc!(B1, off, B2, tr, cj, nrt)
        _trmm_left!(up, tr, cj, unit, A22, B2, nroute)
    else
        off = tr ? view(A, 1:h, (h + 1):k) : view(A, (h + 1):k, 1:h)
        _trmm_left!(up, tr, cj, unit, A22, B2, nroute)
        _gemm_acc!(B2, off, B1, tr, cj, nrt)
        _trmm_left!(up, tr, cj, unit, A11, B1, nroute)
    end
    return B
end

# ── trmm side='R':  B := B·op(A),  A k×k triangular (k=size(B,2)), unscaled ───────────────────────
# Base: column-axpy on B's columns. For upper-N, B[:,j] := A[j,j]·B[:,j] + Σ_{i<j} A[i,j]·B[:,i]
# (j descending so B[:,i], i<j, are still original). The four combos mirror trmv's column structure.
function _trmm_right_base!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    m = size(B, 1)
    # out[:,j] = Σ_i (op A)[i,j]·B[:,i].  (op A)[i,j] = A[i,j] (N) or A[j,i] (T/C). up≠tr ⇒ feeds are
    # the lower-index columns (j descending keeps them original); up==tr ⇒ higher-index (j ascending).
    coef(i, j) = tr ? (cj ? conj(A[j, i]) : A[j, i]) : A[i, j]
    @inbounds if up != tr
        for j in k:-1:1
            unit || _scal_col!(B, j, coef(j, j), m)
            for i in 1:(j - 1)
                _axpy_col!(B, j, coef(i, j), i, m)
            end
        end
    else
        for j in 1:k
            unit || _scal_col!(B, j, coef(j, j), m)
            for i in (j + 1):k
                _axpy_col!(B, j, coef(i, j), i, m)
            end
        end
    end
    return B
end
# B[:,j] *= s   and   B[:,j] += a·B[:,i]  on contiguous columns (SIMD where eligible).
@inline function _scal_col!(B, j, s, m)
    return if _strided1(B) && eltype(B) <: BlasReal
        GC.@preserve B (_scal_simd_ptr!(pointer(B) + (j - 1) * stride(B, 2) * sizeof(eltype(B)), m, s))
    else
        @inbounds for r in 1:m
            B[r, j] *= s
        end
    end
end
@inline function _axpy_col!(B, j, a, i, m)
    return if _strided1(B) && eltype(B) <: BlasReal
        T = eltype(B); sz = sizeof(T); ldb = stride(B, 2)
        GC.@preserve B _axpy_simd!(m, T(a), pointer(B) + (i - 1) * ldb * sz, pointer(B) + (j - 1) * ldb * sz)
    else
        @inbounds for r in 1:m
            B[r, j] += a * B[r, i]
        end
    end
end
@inline function _scal_simd_ptr!(p::Ptr{T}, n::Int, s::T) where {T <: BlasReal}
    return _scal!(n, s, p, 1)   # _scal! accepts a pointer (level1)
end

# One-pass packed trmm, side 'R': B := B·op(A) as one blocked product with the gemm micro-kernel. op(A) is
# packed per k-block into `nr`-column panels with zeros outside the triangle, and each column tile
# contracts only the rows it needs. Real element types.
# Elements of pack scratch this driver needs: one k-block of op(A) in `_NR`-column panels, then one
# row block of B. A function of `k` alone — `kc` is capped by `k`, the panel count divides `k`, and
# the row block is bounded by its cache share whatever the row count — so a row band needs exactly
# what the whole problem does, which is what lets the pool size every worker's slot from the unsplit
# dimensions.
@inline _trmmr_kc(k::Int) = (kc = min(_fh_trmm_rkc(), k); kc < k ? max(_NR, (kc ÷ _NR) * _NR) : kc)
@inline _trmmr_tri(k::Int) = cld(k, _NR) * _NR * _trmmr_kc(k)
@inline function _trmmr_blk(::Type{T}, k::Int) where {T}
    kc = _trmmr_kc(k); mr = _MR * _vwidth(T)
    return _trmmr_tri(k) + _at_mc_kc(_HW, T, kc, mr, typemax(Int)) * kc
end

# `wi` is this call's worker index, or 0 for a serial call. A worker takes its own pre-sized slot; a
# serial call keeps the per-task buffer. See `_trmmr_pack`.
#
# B is both the left operand and the result, and no copy of it is kept: each k-block of B's columns
# is packed one row block at a time, immediately before the tiles that overwrite it. That is safe
# because the k-blocks are taken in the order in which a column's own block is its first contribution
# — descending for an upper op(A), where column j reads columns p <= j, ascending for a lower one —
# so a block of columns is still the input when it is packed and is only accumulated into afterwards.
# `kc` is a whole number of `_NR`-column tiles whenever there is more than one block, so no tile
# spans two blocks and none overwrites a column a later block still has to read.
function _trmm_packedR!(
        up::Bool, tr::Bool, unit::Bool, A, B, ::Type{T}, wi::Int = 0
    ) where {T <: BlasReal}
    m, k = size(B); W = _vwidth(T); mr = _MR * W; nr = _NR
    upM = (up != tr)
    kc = _trmmr_kc(k); mc = _at_mc_kc(_HW, T, kc, mr, cld(m, mr) * mr)
    tri = _trmmr_tri(k); blk = _trmmr_blk(T, k)
    Bp = if wi > 0
        _trmmr_pack(T, wi, blk)
    else
        _, b = _gemm_scratch(T, 0, blk); b
    end
    Apv = view(Bp, (tri + 1):blk)
    npc = cld(k, kc)
    ldb = stride(B, 2); sz = sizeof(T)
    GC.@preserve B Bp begin
        pB = pointer(B)
        Bpp = pointer(Bp); App = Bpp + tri * sz
        for t in 0:(npc - 1)
            pb = upM ? npc - 1 - t : t
            pc = pb * kc
            kce = min(kc, k - pc)
            _pack_B_triR!(Bp, A, pc, kce, k, upM, tr, unit, nr)
            # Column tiles this block reaches: an upper op(A) feeds columns from the block onward, a
            # lower one columns up to the block's end.
            jlo = upM ? pc : 0
            jhi = upM ? k : pc + kce
            ic = 0
            while ic < m
                mce = min(mc, m - ic)
                _pack_A!(Apv, B, ic, pc, mce, kce, false, one(T), mr)
                jr = jlo
                while jr < jhi
                    nre = min(nr, k - jr)
                    plo = upM ? 0 : max(0, jr - pc)                  # per-tile K-trim
                    phi = upM ? min(kce, jr + nre - pc) : kce
                    cnt = phi - plo
                    ow = pb == div(jr, kc)                           # the tile's own block comes first → β=0
                    ir = 0
                    while ir < mce
                        mre = min(mr, mce - ir)
                        Apanel = App + (div(ir, mr) * mr * kce + plo * mr) * sz
                        Bpanel = Bpp + (div(jr, nr) * nr * kce + plo * nr) * sz
                        Cblk = pB + ((ic + ir) + jr * ldb) * sz
                        if mre == mr && nre == nr
                            ow ? _microkernel!(Ptr{T}(Cblk), ldb, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, Val(_MR), Val(_NR), Val(true)) :
                                _microkernel!(Ptr{T}(Cblk), ldb, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, Val(_MR), Val(_NR), Val(false))
                        else
                            ow ? _microkernel_masked!(Ptr{T}(Cblk), ldb, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, mre, nre, Val(_MR), Val(_NR), Val(true)) :
                                _microkernel_masked!(Ptr{T}(Cblk), ldb, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, mre, nre, Val(_MR), Val(_NR), Val(false))
                        end
                        ir += mr
                    end
                    jr += nr
                end
                ic += mc
            end
        end
    end
    return B
end
# Pack rows [pc, pc+kce) of the triangular op(A) into `nr`-column panels for `_trmm_packedR!`: the
# columns that block reaches, as a dense pack, then the panels that cross the diagonal get zeros
# where the dense pack copied the other triangle and ones on a unit diagonal. Only the `nr` rows of
# such a panel that lie inside its own tile need that: the driver's per-tile k-range stops at the
# tile, so the rows of the other triangle beyond it are never read. `pc` is a multiple of `nr`.
function _pack_B_triR!(
        Bp::Vector{T}, A, pc::Int, kce::Int, k::Int, upM::Bool, tr::Bool,
        unit::Bool, nr::Int
    ) where {T}
    jlo = upM ? pc : 0
    jhi = upM ? k : pc + kce
    _pack_B!(Bp, A, pc, jlo, kce, jhi - jlo, tr, nr, (jlo ÷ nr) * nr * kce)
    @inbounds for j0 in pc:nr:(pc + kce - 1)
        base = (j0 ÷ nr) * nr * kce
        for r in 0:(min(nr, pc + kce - j0) - 1)
            gp = j0 + r; row = base + (gp - pc) * nr
            for c in 0:(nr - 1)
                gj = j0 + c
                gj < k || break
                if upM ? (gp > gj) : (gp < gj)
                    Bp[row + c + 1] = zero(T)
                elseif unit && gp == gj
                    Bp[row + c + 1] = one(T)
                end
            end
        end
    end
    return
end
# `wi` is the caller's worker index, or 0 when serial. It reaches only `_trmm_packedR!`, which is the
# one route below here that a threaded side-R call may take — see the entry in `trmm!`, which arms the
# row split exactly where this branch owns the call.
# `mroute`: B's UNDIVIDED row count, or -1 when this call's own rows are the whole problem. Only the
# side-R pool passes it — every path below that reaches `_gemm_core!` writes a column block of B, whose
# ROW extent is the band's under a split, and `_gemm_core!` picks its kernel from that extent.
function _trmm_right!(up::Bool, tr::Bool, cj::Bool, unit::Bool, A, B, wi::Int = 0, mroute::Int = -1)
    k = size(A, 1)
    mrt = mroute < 0 ? size(B, 1) : mroute
    if !cj && _sme_trmm_owns(k, mrt, A, B)
        return _sme_trmm!(false, up, tr, unit, A, B)
    elseif eltype(B) <: BlasReal && !cj && k <= _TRMM_BASE_R
        return k <= _fh_trmm_ddirect() ? _trmm_right_base!(up, tr, cj, unit, k, A, B) :
            _trmm_small!(false, up, tr, unit, A, B)
    elseif _strided1(B) && eltype(B) === Float64 && !cj && k > _fh_trmm_rpack() &&
            !_trmmr_sme_owns(Float64, k, mrt, A, B)
        return _trmm_packedR!(up, tr, unit, A, B, Float64, wi)
    elseif eltype(B) <: BlasReal && !cj
        # FLAT panel loop: each _TRMM_RPANEL-column panel of B gets ONE fat off-diagonal gemm on a
        # STORED rectangular A-view (transB carries op; no materialize) + a diagonal solved by the
        # halving recursion (→ _trmm_small! bases). Big panels keep the gemms fat (skinny n=128 gemms
        # measured 0.85 at 2048); the flat level touches B only twice. Diagonal FIRST (consumes the
        # panel's ORIGINAL values), then += off-diagonal (reads other, still-original panels).
        # upM → right-to-left; lower → left-to-right.
        upM = (up != tr); P = _trmm_rpanel()
        np = cld(k, P)
        for t in (upM ? ((np - 1):-1:0) : (0:(np - 1)))
            jc = t * P; pc = min(P, k - jc)
            Bpan = view(B, :, (jc + 1):(jc + pc))
            Adia = view(A, (jc + 1):(jc + pc), (jc + 1):(jc + pc))
            _trmm_right_recur!(up, tr, cj, unit, Adia, Bpan, mroute)
            if upM && jc > 0                     # off-diag: Bpan += B[:,1:jc]·op(A)[1:jc, jc+1:jc+pc]
                Ablk = tr ? view(A, (jc + 1):(jc + pc), 1:jc) : view(A, 1:jc, (jc + 1):(jc + pc))
                _gemm_core!(
                    Bpan, view(B, :, 1:jc), Ablk, one(eltype(B)), one(eltype(B)),
                    false, tr, false, false, (mroute, -1, -1)
                )
            elseif !upM && jc + pc < k           # off-diag: Bpan += B[:,jc+pc+1:k]·op(A)[jc+pc+1:k, …]
                Ablk = tr ? view(A, (jc + 1):(jc + pc), (jc + pc + 1):k) :
                    view(A, (jc + pc + 1):k, (jc + 1):(jc + pc))
                _gemm_core!(
                    Bpan, view(B, :, (jc + pc + 1):k), Ablk, one(eltype(B)), one(eltype(B)),
                    false, tr, false, false, (mroute, -1, -1)
                )
            end
        end
        return B
    elseif eltype(B) <: BlasComplex && k <= _TRMM_BASE     # complex: K-TRIM kernels (mirror side-L).
        return !_strided1(B) ? _trmm_cmplx_base_R!(up, tr, cj, unit, k, A, B) :            # strided B → base
            (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_R!(up, tr, cj, unit, k, A, B) :
            _trmm_cmplx_small_R!(up, tr, cj, unit, k, A, B)    # AVX-512 / tiny-k → unpacked
    elseif k <= _TRMM_BASE                                # AD/generic: scalar column-axpy base
        return _trmm_right_base!(up, tr, cj, unit, k, A, B)
    end
    return _trmm_right_recur!(up, tr, cj, unit, A, B, mroute)
end
# Halving recursion (diagonal blocks of the flat loop + the complex/AD path).
function _trmm_right_recur!(up::Bool, tr::Bool, cj::Bool, unit::Bool, A, B, mroute::Int = -1)
    k = size(A, 1)
    # ONE BASE PER ELEMENT TYPE. The real base is `_TRMM_BASE_R`, which is two SME tiles where the
    # coprocessor exists and `_L3_NB` where it does not; complex and the generic fallback keep
    # `_TRMM_BASE`. The last branch must exclude real-non-conjugate explicitly: it is the catch-all
    # for the types the first two do not claim, and letting it take real as well would make a
    # `transA = 'C'` real call — `cj` true, so the first branch declines it — reach no branch at all
    # between `_TRMM_BASE_R` and `_TRMM_BASE` and recurse on an unchanged `k`.
    if eltype(B) <: BlasReal && !cj && k <= _TRMM_BASE_R
        return k <= _fh_trmm_ddirect() ? _trmm_right_base!(up, tr, cj, unit, k, A, B) :
            _trmm_small!(false, up, tr, unit, A, B)
    elseif eltype(B) <: BlasComplex && k <= _TRMM_BASE
        # (the old "side-R packed regresses" note was a routing-bug artifact: the 0.24 was the scalar
        # column-axpy base @_trmm_right!, not a packed kernel — packed_R didn't exist yet.)
        return !_strided1(B) ? _trmm_cmplx_base_R!(up, tr, cj, unit, k, A, B) :
            (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_R!(up, tr, cj, unit, k, A, B) :
            _trmm_cmplx_small_R!(up, tr, cj, unit, k, A, B)
    elseif k <= _TRMM_BASE && !(eltype(B) <: BlasReal && !cj)
        return _trmm_right_base!(up, tr, cj, unit, k, A, B)
    end
    h = _trsplit(k)
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):k, (h + 1):k)
    B1 = view(B, :, 1:h); B2 = view(B, :, (h + 1):k)
    # Mirror of left, with B column-blocks and transB carrying op(A). up≠tr → the off-diagonal feeds B2
    # (process B2's diagonal first, gemm B2+=B1·off, then B1); up==tr → feeds B1.
    # `mroute` RIDES EVERY LEVEL, because the off-diagonal product at each one writes a column block of
    # B whose row extent is the band's, not the problem's. The recursion halves `k` only, so the row
    # count is invariant down the tree and one value is correct at every depth.
    if up != tr
        off = tr ? view(A, (h + 1):k, 1:h) : view(A, 1:h, (h + 1):k)
        _trmm_right_recur!(up, tr, cj, unit, A22, B2, mroute)
        _gemm_accR!(B2, B1, off, tr, cj, mroute)
        _trmm_right_recur!(up, tr, cj, unit, A11, B1, mroute)
    else
        off = tr ? view(A, 1:h, (h + 1):k) : view(A, (h + 1):k, 1:h)
        _trmm_right_recur!(up, tr, cj, unit, A11, B1, mroute)
        _gemm_accR!(B1, B2, off, tr, cj, mroute)
        _trmm_right_recur!(up, tr, cj, unit, A22, B2, mroute)
    end
    return B
end
# C += B·op(A): straight to the dispatch core (transB carries op; shapes guaranteed by the recursion).
#
# `mroute` IS THE UNDIVIDED ROW COUNT OF B, in the token's m slot. `C` here is a column block of B, so
# its ROW extent is whatever the caller holds — a whole problem serially, one band under the side-R
# split. `_gemm_core!` keys its kernel choice on that extent, so without the token a band and the
# unsplit call take different arithmetic and the result depends on the worker count (req#11). `-1`
# means "my rows ARE the whole problem", which is what every serial caller passes.
@inline _gemm_accR!(C, Bmat, A, tr::Bool, cj::Bool, mroute::Int = -1) =
    _gemm_core!(C, Bmat, A, one(eltype(C)), one(eltype(C)), false, tr, false, cj, (mroute, -1, -1))

# x := op(A)·x / op(A)⁻¹·x entry: B := α·op(A)·B (side L) or α·B·op(A) (side R), A triangular.
function _trmm!(side_left::Bool, up::Bool, tr::Bool, cj::Bool, unit::Bool, α::Number, A, B)
    # α==0 ⇒ B := 0 with A not referenced (reference ?trmm). α is applied AFTER the product below, so
    # without this an Inf/NaN anywhere in A or in the unset B becomes NaN·0 = NaN rather than 0.
    # Not applied to AD types — see the matching note in `_gemm_core!` on `iszero(::Dual)`.
    if eltype(B) <: Union{BlasReal, BlasComplex} && _exactzero(α)
        fill!(B, zero(eltype(B)))
        return B
    end
    if side_left
        _trmm_left!(up, tr, cj, unit, A, B)
    else
        _trmm_right!(up, tr, cj, unit, A, B)
    end
    _exactone(α) || _scal_all!(B, α)
    return B
end
@inline function _scal_all!(B, α)
    return if _strided1(B)
        αT = convert(eltype(B), α); m = size(B, 1); n = size(B, 2); ld = stride(B, 2)
        GC.@preserve B begin
            p = pointer(B)
            if ld == m
                _scal!(m * n, αT, p, 1)                        # fully contiguous — one shot
            else                                               # padded ld: scale each column (skip the gap)
                sz = sizeof(eltype(B))
                for j in 0:(n - 1)
                    _scal!(m, αT, p + j * ld * sz, 1)
                end
            end
        end
    else
        B .*= α
    end
end

# Pack a triangular op(A) panel: zero the non-stored half, write the diagonal (unit ⇒ 1). packed_upper
# = the packed op(A) is upper-triangular (zero where gi>gp). Used only for diagonal-straddling A-panels
# (off-diagonal panels are fully stored → plain _pack_A!, fully-zero panels are skipped by the driver).
function _pack_A_tri!(
        Ap::Vector{T}, A, ic::Int, pc::Int, mce::Int, kce::Int, tA::Bool, unit::Bool,
        packed_upper::Bool, alpha::T, mr::Int
    ) where {T}
    if !tA && _strided1(A) && T <: BlasReal
        return _pack_A_tri_simd!(Ap, A, ic, pc, mce, kce, unit, packed_upper, alpha, mr)
    end
    np = cld(mce, mr)
    @inbounds for pi in 0:(np - 1)
        base = pi * mr * kce
        # Same k-range prune (and same inverted _EXP13 disable) as the SIMD path — keep the two in step.
        mre = min(mr, mce - pi * mr); r0g = ic + pi * mr; prune = !(@inbounds _EXPFLAG[_EXP13])
        plo = (prune && packed_upper) ? max(0, r0g - pc) : 0
        phi = (prune && !packed_upper) ? (min(kce, r0g + mre - pc) - 1) : (kce - 1)
        for p in plo:phi
            for r in 0:(mr - 1)
                lr = pi * mr + r
                Ap[base + p * mr + r + 1] = if lr < mce
                    gi = ic + lr; gp = pc + p
                    if gi == gp
                        unit ? alpha : alpha * (tA ? A[gp + 1, gi + 1] : A[gi + 1, gp + 1])
                    elseif (packed_upper ? (gi > gp) : (gi < gp))
                        zero(T)
                    else
                        alpha * (tA ? A[gp + 1, gi + 1] : A[gi + 1, gp + 1])
                    end
                else
                    zero(T)
                end
            end
        end
    end
    return
end

# SIMD triangular A-pack (tA='N', dense unit-stride): per (mr-sub-panel, k-column) the stored rows are
# a prefix/suffix vs the diagonal threshold → vector load+scale + masked select (vifelse) to zero the
# rest; diagonal unit-fix is one scalar store. Lifts the straddling-panel packing to ~SIMD speed.
@inline function _pack_A_tri_simd!(
        Ap::Vector{T}, A, ic::Int, pc::Int, mce::Int, kce::Int, unit::Bool,
        packed_upper::Bool, alpha::T, mr::Int
    ) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); lda = stride(A, 2); MR = mr ÷ W
    np = cld(mce, mr); lanes = Vec(ntuple(i -> i - 1, Val(W)))
    GC.@preserve A Ap begin
        Aptr = pointer(A); App = pointer(Ap); av = V(alpha); zv = zero(V)
        @inbounds for pi in 0:(np - 1)
            base = pi * mr * kce; r0g = ic + pi * mr; full = pi * mr + mr <= mce
            # PRUNE THE UNREFERENCED k-RANGE — BLIS's `bli_trmm_prune_unref_mparts_k`. The consume loop
            # already confines this panel to [plo, cnt): lower reads p < cnt, upper reads p >= plo.
            # Everything outside that gets packed (as zeros) and then NEVER read — for a straddling
            # block that is about HALF the panel, i.e. pure write traffic. Compute-side trimming was
            # measured free (2026-08-17); the packing is the part that was still paying.
            # DANGER: these bounds must stay identical to the consume side's plo/cnt in _trmm_packed!.
            # Widen them there without widening here and the kernel reads STALE SCRATCH, not zeros —
            # Ap is reused across calls, so the old code's zero-fill was load-bearing.
            # `_EXPFLAG[_EXP13]` is INVERTED: the prune SHIPS ON and the flag restores the old
            # full-kce zero-fill, so both arms are reachable in ONE process (cross-run is not
            # adjudicable, and a fleet A/B on this must be same-process).
            mre = min(mr, mce - pi * mr); prune = !(@inbounds _EXPFLAG[_EXP13])
            plo = (prune && packed_upper) ? max(0, r0g - pc) : 0
            phi = (prune && !packed_upper) ? (min(kce, r0g + mre - pc) - 1) : (kce - 1)
            for p in plo:phi
                gp = pc + p; rthr = gp - r0g; dst = App + (base + p * mr) * sz
                src = Aptr + (r0g + gp * lda) * sz
                # A unit diagonal stores `alpha` itself in the diagonal lane (row `rthr`) in place of `alpha * A`.
                if full
                    for vi in 0:(MR - 1)
                        rows = lanes + vi * W
                        m = packed_upper ? (rows <= rthr) : (rows >= rthr)
                        v = vifelse(m, av * vload(V, src + vi * W * sz), zv)
                        unit && (v = vifelse(rows == rthr, av, v))
                        vstore(v, dst + vi * W * sz)
                    end
                else                                  # ragged panel: rows past `mre` are padding and are never loaded
                    for vi in 0:(MR - 1)
                        rows = lanes + vi * W
                        live = rows < mre
                        m = (packed_upper ? (rows <= rthr) : (rows >= rthr)) & live
                        v = vifelse(m, av * vload(V, src + vi * W * sz, live), zv)
                        unit && (v = vifelse((rows == rthr) & live, av, v))
                        vstore(v, dst + vi * W * sz)
                    end
                end
            end
        end
    end
    return
end

# The k-block of the side-L packed driver: gemm's, cut to a whole number of row tiles when the
# triangle spans more than one block (see `_trmm_packed!`). `_EXPINT[5]` (0 = off) overrides it for
# measurements.
@inline function _trmml_kc(::Type{T}, m::Int, mr::Int) where {T}
    kc = min(_KC, m)
    ov = @inbounds _EXPINT[5]
    ov > 0 && (kc = min(max(ov, _vwidth(T)), m))
    return kc < m ? max(mr, (kc ÷ mr) * mr) : kc
end
# Elements of pack scratch `_trmm_packed!` needs for an m×m triangle and any column band of an
# n-column B: one row block of op(A), then one k-block of the widest column block a band can form.
@inline function _trmml_len(::Type{T}, m::Int, n::Int, mr::Int) where {T}
    kc = _trmml_kc(T, m, mr)
    ncmax = min(max(_NR, (_NC ÷ _NR) * _NR), cld(n, _NR) * _NR)
    return (_at_mc_kc(_HW, T, kc, mr, cld(m, mr) * mr) + ncmax) * kc
end
# Single-pass packed trmm, side 'L': B := α·op(A)·B, A triangular m×m. = gemm(op(A_triangle), B) with
# A's non-stored half packed as zero (correct flops with the gemm microkernel). Per A-panel: skip
# fully-zero, plain _pack_A! fully-stored, _pack_A_tri! diagonal-straddling. Real only; α into the pack.
#
# B is both the right operand and the result, and no copy of it is kept: each k-block of B's rows is
# packed immediately before the tiles that overwrite it. That is safe because the k-blocks are taken
# in the order in which a row's own block is its first contribution — ascending for an upper op(A),
# where row i reads rows p >= i, descending for a lower one — so a block of rows is still the input
# when it is packed and is only accumulated into afterwards. `kc` is a whole number of row tiles
# whenever there is more than one block, so no tile spans two blocks and none overwrites a row a
# later block still has to read.
# `wi` is this call's worker index, or 0 for a serial call. A worker takes its own slot, which the driver
# sized with `_trmml_len` before publishing the job; a serial call takes the per-task buffer.
function _trmm_packed!(
        up::Bool, tr::Bool, unit::Bool, α::T, A, B, ::Val{MRV} = Val(_MR), wi::Int = 0
    ) where {T <: BlasReal, MRV}
    m = size(B, 1); n = size(B, 2); W = _vwidth(T); mr = MRV * W; nr = _NR
    packed_upper = (up != tr)
    kc = _trmml_kc(T, m, mr)
    mc = _at_mc_kc(_HW, T, kc, mr, cld(m, mr) * mr)
    nc = _gemm_nc(n, nr)
    nblk = cld(m, kc)
    lenA = mc * kc; len = lenA + cld(nc, nr) * nr * kc
    Ap = if wi > 0
        _trmmr_pack(T, wi, len)
    else
        a, _ = _gemm_scratch(T, len, 0); a
    end
    ldc = stride(B, 2); sz = sizeof(T)
    GC.@preserve B Ap begin
        Cp0 = pointer(B); App = pointer(Ap); Bfp = App + lenA * sz
        jc = 0
        while jc < n
            nce = min(nc, n - jc)
            for t in 0:(nblk - 1)
                pb = packed_upper ? t : nblk - 1 - t
                pc = pb * kc
                kce = min(kc, m - pc)
                _pack_B!(Ap, B, pc, jc, kce, nce, false, nr, lenA)
                ic = 0
                while ic < m
                    mce = min(mc, m - ic); a_hi = ic + mce - 1; p_hi = pc + kce - 1
                    zpanel = packed_upper ? (ic > p_hi) : (a_hi < pc)
                    if !zpanel
                        stored = packed_upper ? (a_hi < pc) : (ic > p_hi)
                        stored ? _pack_A!(Ap, A, ic, pc, mce, kce, tr, α, mr) :
                            _pack_A_tri!(Ap, A, ic, pc, mce, kce, tr, unit, packed_upper, α, mr)
                        jr = 0
                        while jr < nce
                            nre = min(nr, nce - jr); ir = 0
                            while ir < mce
                                mre = min(mr, mce - ir); r0 = ic + ir
                                plo = stored ? 0 : (packed_upper ? max(0, r0 - pc) : 0)
                                cnt = stored ? kce : (packed_upper ? kce - plo : min(kce, r0 + mre - pc))
                                if cnt > 0
                                    ow = pb == div(r0, kc)           # the tile's own block comes first → β=0
                                    Apanel = App + (div(ir, mr) * mr * kce + plo * mr) * sz
                                    Bpanel = Bfp + (div(jr, nr) * nr * kce + plo * nr) * sz
                                    Cblk = Ptr{T}(Cp0 + ((ic + ir) + (jc + jr) * ldc) * sz)
                                    if mre == mr && nre == nr
                                        ow ? _microkernel!(Cblk, ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, Val(MRV), Val(_NR), Val(true)) :
                                            _microkernel!(Cblk, ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, Val(MRV), Val(_NR), Val(false))
                                    else
                                        ow ? _microkernel_masked!(Cblk, ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, mre, nre, Val(MRV), Val(_NR), Val(true)) :
                                            _microkernel_masked!(Cblk, ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel), cnt, mre, nre, Val(MRV), Val(_NR), Val(false))
                                    end
                                end
                                ir += mr
                            end
                            jr += nr
                        end
                    end
                    ic += mc
                end
            end
            jc += nc
        end
    end
    return B
end

# Strassen split driver for large side-L real trmm. Blocks the triangular dim k and routes the OFF-DIAGONAL
# update through gemm! — which fires Strassen (≥ _STRASSEN_MIN) for the flop cut that lets PB beat AOCL and
# that the single-pass _trmm_packed! cannot use. Diagonal halves recurse, bottoming out in _trmm_packed!
# below 2·_STRASSEN_MIN (where the off-diagonal gemm's min-dim falls under the Strassen threshold, so the
# split stops paying off). In-place safe: the half whose update READS the other half runs LAST — top-first
# for upper-N / lower-T, bottom-first for lower-N / upper-T. UNSCALED (trmm! applies α once at the top).
# req#8: keyed on _STRASSEN_MIN (no literal). Measured Zen4 vs AOCL: n=2048 0.925→0.963, n=4096 0.929→1.001
# (the strassen-3m-gemm lesson — a flop reduction on the gating base kernel).
function _trmm_split_L!(up::Bool, tr::Bool, unit::Bool, A, B, mrv::Val)
    k = size(B, 1); T = eltype(B)
    k < 2 * _fh_strassen_min() && return _trmm_packed!(up, tr, unit, one(T), A, B, mrv)
    h = k ÷ 2
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):k, (h + 1):k)
    off = up ? view(A, 1:h, (h + 1):k) : view(A, (h + 1):k, 1:h)     # upper→A12, lower→A21
    Bt = view(B, 1:h, :); Bb = view(B, (h + 1):k, :)
    o = one(T)
    # THE ONE CALLER THAT ASKS FOR STRASSEN, and it goes through `_gemm_core!` rather than `gemm!` to
    # do it — `gemm!`'s default is off, because a Strassen route is not thread-count reproducible and
    # the public entry has to be (see the note on `_gemm_core!`'s `strassen`).
    #
    # It is kept because it is measured, not inherited. Zen4, recursion forced off with the split left
    # armed: n=4096 is 10.7% slower and n=2048 2.2%, which takes trmm@4096 from 1.052 to 0.950 — a
    # passing cell to a failing one. The gate's own gemm cells are flat under the same switch, because
    # they allocate cold operands per sample; trmm's B is warm from the solve that just wrote it.
    #
    # THE UPDATE THREADS ONLY WHERE THE RECURSION OWNS IT. `_gemm_core!`'s `nw` declares "I am worker
    # `wi` of `nw`" — it does NOT request workers. The classical route passes the pair straight to
    # `_gemm_blocked!`, so a lone caller announcing companions that never arrive waits at their barrier
    # forever; only the Strassen route spawns the workers it is told about. The count is therefore
    # passed exactly when `_strassen_owns` answers yes, which requires `!tA` — so an update with a
    # transposed A runs serially and says so by carrying 1.
    #
    # Reproducibility is not at risk on the route that does thread: a Strassen leaf is a classical
    # product whose arithmetic is fixed by `(m, n, k)` alone, so the recursion returns the same bits at
    # every worker count. The worker count comes from the update's OWN shape, because the shape halves
    # at each level and a count fit to the root would over-subscribe the leaves. The diagonal halves
    # stay serial: they bottom out in `_trmm_packed!`, which has no split of its own.
    n = size(B, 2)
    if (up && !tr) || (!up && tr)              # top block carries the off-diagonal update → after Bt's solve
        _trmm_split_L!(up, tr, unit, A11, Bt, mrv)
        nwo = _strassen_owns(T, h, n, k - h, tr, false, off, Bb, _STR_LVL1) ? _gemm_workers(h, n, k - h) : 1
        _gemm_core!(Bt, off, Bb, o, o, tr, false, false, false, _RT_NONE, _STR_LVL1, nwo)
        _trmm_split_L!(up, tr, unit, A22, Bb, mrv)
    else                                        # bottom block carries the update
        _trmm_split_L!(up, tr, unit, A22, Bb, mrv)
        nwo = _strassen_owns(T, k - h, n, h, tr, false, off, Bt, _STR_LVL1) ? _gemm_workers(k - h, n, h) : 1
        _gemm_core!(Bb, off, Bt, o, o, tr, false, false, false, _RT_NONE, _STR_LVL1, nwo)
        _trmm_split_L!(up, tr, unit, A11, Bt, mrv)
    end
    return B
end

# ── Option characters of the level-3 entries ────────────────────────────────────────────────────
# Each returns the upper-case BLAS letter, accepting either case as reference BLAS does (`LSAME`),
# and throws `ArgumentError` for any other character.
@noinline _throw_l3_uplo(op::Symbol, c::Char) =
    throw(ArgumentError(lazy"$op: uplo must be 'U' or 'L', got $(repr(c))"))
@noinline _throw_l3_diag(op::Symbol, c::Char) =
    throw(ArgumentError(lazy"$op: diag must be 'N' or 'U', got $(repr(c))"))
@noinline _throw_l3_trans_nc(op::Symbol, c::Char) =
    throw(ArgumentError(lazy"$op: trans must be 'N' or 'C' for a complex matrix, got $(repr(c))"))
@noinline _throw_l3_eltype(op::Symbol, TA, TB) = throw(
    ArgumentError(
        lazy"$op: an operand of eltype $TA cannot be represented in the output eltype $TB; convert the operands explicitly"
    )
)
# One fold and one branch per letter. `_l3_fold` sets the ASCII case bit, which maps exactly the two
# cases of a letter to its lower-case code; `_l3_letter` clears it again.
@inline _l3_fold(c::Char) = reinterpret(UInt32, c) | 0x20000000
@inline _l3_letter(u::UInt32) = reinterpret(Char, u & ~0x20000000)
@inline function _l3_side(op::Symbol, c::Char)
    u = _l3_fold(c)
    (u == _l3_fold('L')) | (u == _l3_fold('R')) || _throw_side_lr(op, c)
    return _l3_letter(u)
end
@inline function _l3_uplo(op::Symbol, c::Char)
    u = _l3_fold(c)
    (u == _l3_fold('U')) | (u == _l3_fold('L')) || _throw_l3_uplo(op, c)
    return _l3_letter(u)
end
@inline function _l3_diag(op::Symbol, c::Char)
    u = _l3_fold(c)
    (u == _l3_fold('N')) | (u == _l3_fold('U')) || _throw_l3_diag(op, c)
    return _l3_letter(u)
end
@inline function _l3_trans(op::Symbol, c::Char)
    u = _l3_fold(c)
    (u == _l3_fold('N')) | (u == _l3_fold('T')) | (u == _l3_fold('C')) || _throw_trans_ntc(op, c)
    return _l3_letter(u)
end

# ── Staging through arena scratch ───────────────────────────────────────────────────────────────
# The BLAS-float kernels take raw pointers typed by the output's element type and step rows by one
# element. An operand that is not unit-row-stride, or has another element type, is copied into a
# borrowed `PtrMatrix` of the output's element type; a staged output is copied back afterwards,
# writing only the elements the routine may write.
function _stage_full!(dst, src)
    for j in axes(src, 2), i in axes(src, 1)
        dst[i, j] = src[i, j]
    end
    return dst
end
# The `up` triangle of the n×n `src`, diagonal included.
function _stage_tri!(dst, src, up::Bool, n::Int)
    for j in 1:n, i in (up ? (1:j) : (j:n))
        dst[i, j] = src[i, j]
    end
    return dst
end

# `f` is `trmm!` or `trsm!`; `B` has a BLAS-float element type. The staged operands are
# `PtrMatrix{eltype(B)}`, so the inner call takes the ordinary routing.
@noinline function _tr_staged!(f::F, B, A, side::Char, uplo::Char, transA::Char, diag::Char, alpha, k::Int) where {F}
    T = eltype(B)
    sA = !(_strided1(A) && eltype(A) === T)
    sB = !_strided1(B)
    m, n = size(B)
    rA = _root(A); rB = _root(B)
    @scope arn begin
        As = borrow!(arn, T, sA ? k : 0, sA ? k : 0)
        Bs = borrow!(arn, T, sB ? m : 0, sB ? n : 0)
        GC.@preserve rA rB begin
            Au = sA ? As : _pm(A)
            Bu = sB ? Bs : _pm(B)
            if sA                                   # only the `uplo` triangle of A is referenced
                fill!(As, zero(T))
                _stage_tri!(As, A, uplo == 'U', k)
            end
            sB && _stage_full!(Bs, B)
            f(Bu, Au; side, uplo, transA, diag, alpha)
            sB && _stage_full!(B, Bs)
        end
    end
    return B
end

# `f` is `syrk!` or `herk!`; `C` has a BLAS-float element type. Only the `uplo` triangle of `C` is
# copied in and out, so nothing outside it is written.
@noinline function _rk_staged!(f::F, C, A, uplo::Char, trans::Char, alpha, beta) where {F}
    T = eltype(C); n = size(C, 1); up = uplo == 'U'
    sC = !_strided1(C)
    sA = !(_strided1(A) && eltype(A) === T)
    ma, na = size(A)
    rC = _root(C); rA = _root(A)
    @scope arn begin
        Cs = borrow!(arn, T, sC ? n : 0, sC ? n : 0)
        As = borrow!(arn, T, sA ? ma : 0, sA ? na : 0)
        GC.@preserve rC rA begin
            Cu = sC ? Cs : _pm(C)
            Au = sA ? As : _pm(A)
            if sC
                fill!(Cs, zero(T))
                _stage_tri!(Cs, C, up, n)
            end
            sA && _stage_full!(As, A)
            f(Cu, Au; uplo, trans, alpha, beta)
            sC && _stage_tri!(C, Cs, up, n)
        end
    end
    return C
end

# The two-operand form, for `syr2k!` and `her2k!`.
@noinline function _r2k_staged!(f::F, C, A, B, uplo::Char, trans::Char, alpha, beta) where {F}
    T = eltype(C); n = size(C, 1); up = uplo == 'U'
    sC = !_strided1(C)
    sA = !(_strided1(A) && eltype(A) === T)
    sB = !(_strided1(B) && eltype(B) === T)
    ma, na = size(A)
    rC = _root(C); rA = _root(A); rB = _root(B)
    @scope arn begin
        Cs = borrow!(arn, T, sC ? n : 0, sC ? n : 0)
        As = borrow!(arn, T, sA ? ma : 0, sA ? na : 0)
        Bs = borrow!(arn, T, sB ? ma : 0, sB ? na : 0)
        GC.@preserve rC rA rB begin
            Cu = sC ? Cs : _pm(C)
            Au = sA ? As : _pm(A)
            Bu = sB ? Bs : _pm(B)
            if sC
                fill!(Cs, zero(T))
                _stage_tri!(Cs, C, up, n)
            end
            sA && _stage_full!(As, A)
            sB && _stage_full!(Bs, B)
            f(Cu, Au, Bu; uplo, trans, alpha, beta)
            sC && _stage_tri!(C, Cs, up, n)
        end
    end
    return C
end

# The Hermitian rank-k entries with nothing to add: C := β·C on the stored triangle with a real
# diagonal, and C untouched when β is exactly 1 (reference ?herk, ?her2k).
@noinline function _herk_scale_only!(C, up::Bool, β)
    _exactone(β) && return C
    _syrk_scaleC!(C, up, β)
    if eltype(C) <: Complex
        for i in axes(C, 1)
            C[i, i] = real(C[i, i])
        end
    end
    return C
end

# C := β·C over the whole matrix; β exactly 0 overwrites, so C is not read.
function _l3_scale_full!(C, β)
    _exactone(β) && return C
    T = eltype(C); z = _exactzero(β)
    for j in axes(C, 2), i in axes(C, 1)
        C[i, j] = z ? zero(T) : β * C[i, j]
    end
    return C
end

# Public: B := α·op(A)·B (side 'L') or α·B·op(A) (side 'R'); A k×k triangular (uplo/transA/diag).
@gated ptr function trmm!(
        B::AbstractMatrix, A::AbstractMatrix; side::Char = 'L', uplo::Char = 'U',
        transA::Char = 'N', diag::Char = 'N', alpha::Number = true
    )
    Base.require_one_based_indexing(B, A)
    side = _l3_side(:trmm!, side); uplo = _l3_uplo(:trmm!, uplo)
    transA = _l3_trans(:trmm!, transA); diag = _l3_diag(:trmm!, diag)
    sl = side == 'L'
    k = sl ? size(B, 1) : size(B, 2)
    (size(A, 1) == size(A, 2) == k) || _throw_square(:trmm!, k)
    isempty(B) && return B
    # α==0 ⇒ B := 0, A not referenced (reference ?trmm). Placed HERE, above the dispatch, because all
    # four branches below apply α only after forming the product — the tiny real/complex bypasses and
    # the split-L path each route around `_trmm!` and would need the same guard individually.
    if _exactzero(alpha)
        fill!(B, zero(eltype(B)))
        return B
    end
    if _l3p_ok(B, A)                                                   # dual planes (docs/src/dual_l3.md §2.3); 'C' == 'T'
        rA = _root(A); rB = _root(B)
        GC.@preserve rA rB _trmm_dual!(sl, uplo == 'U', transA != 'N', diag == 'U', convert(eltype(B), alpha), _pm(A), _pm(B))
        return B
    end
    # The BLAS-float paths below read A and B through raw pointers at eltype(B), so both operands must
    # be unit-row-stride with that element type. Anything else (a lazy `B'`, a row-stepped view such
    # as `view(X, 1:2:2n, 1:n)`, an A of another element type) is copied into arena scratch first:
    # O(k² + k·n) against the product's O(k²·n).
    if eltype(B) <: BlasFloat && !(_strided1(B) && _strided1(A) && eltype(A) === eltype(B))
        promote_type(eltype(A), eltype(B)) === eltype(B) || _throw_l3_eltype(:trmm!, eltype(A), eltype(B))
        return _tr_staged!(trmm!, B, A, side, uplo, transA, diag, alpha, k)
    end
    # THREADED SIDE-R: split B's rows. Placed below the staging branches above, because each of those
    # either returns or rewrites the operands, and a split above them would hand workers a B the serial
    # path would not have multiplied.
    #
    # THERE IS NO SIZE FLOOR HERE, AND THE ADMISSION TEST IS THE ONLY GATE. Every path a band can take
    # now carries B's undivided row count: `_trmm_right!` passes `p.m` into the flat panel loop's two
    # off-diagonal `_gemm_core!` calls and down the halving recursion through `_gemm_accR!`, so a band
    # and the unsplit call key their kernel choice on the same extent. `_trmm_packedR!` needed no token
    # because it drives `_microkernel!` directly with a `kc` fixed by `k`.
    #
    # `_trsm_workers_r` decides alone: the amortisation floor and the `_MR·W` row granularity are the
    # same as the solve's, and its `k²·m` overstates trmm's flops by 2x, which only makes it more
    # conservative about admitting a call. A derived flop floor is the right gate for "is this worth a
    # join"; a size literal was standing in for a reproducibility argument, not a work estimate.
    #
    # `Float64` STAYS, and it is now the only restriction left that is wider than it needs to be: F32
    # takes the same flat loop and the same token, so it is admissible on the same argument. Widening
    # it is a separate change with its own bit-identity run, not a free rider on this one.
    # ── SIDE L: a COLUMN split of B ────────────────────────────────────────────────────────────────
    # Columns of B are independent under `B := op(A)·B`, so the bands share nothing. `_trmm_left_owns`
    # draws the boundary, and it has no upper bound: a Float64 strided side-L call takes this route at
    # every `k` above `_TRMM_BASE_R`, where the base kernels run without a recursion and there is
    # nothing to amortise a join with.
    #
    # TWO ROUTES SERVE AN OWNED CALL, AND BOTH COLUMN-SPLIT: the one-pass packed driver above
    # `_TRMM_PACK_MIN` and the `_trmm_left!` recursion at or below it (`_trmm_left_band!`). The
    # Strassen driver `_trmm_split_L!` serves neither. Its quadrant boundary moves with `n`, so a
    # band would compute `C[i,j]` by a different formula than the unsplit call; it can only thread
    # from the inside, through its off-diagonal updates, and the Winograd combine passes between
    # them are at the streaming roof (measured 65 GB/s against an `axpy` roof of 57), which holds
    # it near 2.8x of six workers where a column split reaches 5.2-5.5x.
    #
    # THE FLOOR DOES NOT TRANSFER FROM trsm, THOUGH THE FLOP COUNT DOES. Both are `k²·n` on the same
    # operand shape, which is why this site used `_trsm_workers`, but a solve and a product amortise the
    # pool differently: trsm's columns carry a sequential substitution, trmm's are a product. Forcing the
    # pool at six workers, bit-identical to the serial result, gain by flop count (Zen4/Zen3/Zen5):
    #
    #       32768   0.79 / 0.95 / 0.93      <- loses
    #       64000   1.11 / 1.32 / 1.31
    #      125000   1.58 / 1.64 / 1.86
    #      262144   1.87 / 2.22 / 2.06
    #
    # trsm at the same 125000 flops LOSES, at 0.89x on Zen4 — so one floor cannot serve both, and
    # The whole floor (about 220000 flops on Zen4) refused a size at which trmm returns 1.6-1.9x on every box. Halving it
    # admits 125000 and still refuses 64000, whose 1.11x on the weakest box is not worth six workers.
    # That is the same standard the shared floor is set to: the worst admitted cell returns about 1.8x.
    # A call the one-pass route on the matrix coprocessor takes (`_sme_trmm_owns`) is not split:
    # the bands would share the one coprocessor. Measured on an Apple part with SME, time with four
    # workers over time on the calling thread: 256 0.91, 512 0.98, 1000 1.12, 1024 1.06, 2048 1.13.
    if !iszero(alpha) && _trmm_left_owns(A, B, transA, sl, k) && !_sme_trmm_owns(k, size(B, 2), A, B)
        nwl = _trmm_workers_l(k, size(B, 2))
        if nwl > 1
            rA = _root(A); rB = _root(B)
            GC.@preserve rA rB _gemm_threaded!(
                _pm(B), _pm(A), _pm(B), convert(eltype(B), alpha), zero(eltype(B)),
                transA != 'N', false, false, false, nwl,
                _MT_KIND_TRMM, uplo == 'U', false, diag == 'U'
            )
            return B
        end
    end
    if !sl && eltype(B) === Float64 && transA != 'C' && !iszero(alpha) &&
            _strided1(A) && _strided1(B) && size(B, 2) == k &&
            !_trmmr_sme_owns(Float64, k, size(B, 1), A, B)
        nwr = _trmm_workers_r(k, size(B, 1), eltype(B))
        if nwr > 1
            rA = _root(A); rB = _root(B)
            GC.@preserve rA rB _gemm_threaded!(
                _pm(B), _pm(A), _pm(B), convert(eltype(B), alpha), zero(eltype(B)),
                transA != 'N', false, false, false, nwr,
                _MT_KIND_TRMMR, uplo == 'U', false, diag == 'U'
            )
            return B
        end
    end
    if _trmm_left_owns(A, B, transA, sl, k) && _trmm_lpacked(k)
        return _trmm_left_band!(uplo == 'U', transA != 'N', diag == 'U', convert(eltype(B), alpha), A, B, -1, 0)
    end
    # TINY real trmm: go straight to the base kernel, skipping the `_trmm!`→`_trmm_left!/_trmm_right!`
    # wrapper chain (ROADMAP: adds ~16% on a ~50 ns 8×8 op — trmm@8 0.84 via chain vs 0.999 direct). The
    # dispatch below MIRRORS the k≤_TRMM_BASE branches of `_trmm_left!`/`_trmm_right!` exactly.
    if eltype(B) <: BlasReal && transA != 'C' && k <= _TRMM_BASE_R &&
            !_sme_trmm_owns(k, sl ? size(B, 2) : size(B, 1), A, B)
        up_ = uplo == 'U'; tr_ = transA != 'N'; unit_ = diag == 'U'
        if sl
            k <= _fh_trmm_ddirect() ? _trmm_dense_L!(up_, tr_, unit_, A, B) : _trmm_small!(true, up_, tr_, unit_, A, B)
        else
            k <= _fh_trmm_ddirect() ? _trmm_right_base!(up_, tr_, false, unit_, k, A, B) : _trmm_small!(false, up_, tr_, unit_, A, B)
        end
        isone(alpha) || _scal_all!(B, convert(eltype(B), alpha))
    elseif eltype(B) <: BlasComplex && k <= _TRMM_BASE   # tiny complex: same skip (mirrors _trmm_left!/_right! complex base)
        up_ = uplo == 'U'; tr_ = transA != 'N'; cj_ = transA == 'C'; unit_ = diag == 'U'
        if sl
            !_strided1(B) ? _trmm_cmplx_base_L!(up_, tr_, cj_, unit_, k, A, B) :
                (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_L!(up_, tr_, cj_, unit_, k, A, B) :
                _trmm_cmplx_small_L!(up_, tr_, cj_, unit_, k, A, B)
        else
            !_strided1(B) ? _trmm_cmplx_base_R!(up_, tr_, cj_, unit_, k, A, B) :
                (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_R!(up_, tr_, cj_, unit_, k, A, B) :
                _trmm_cmplx_small_R!(up_, tr_, cj_, unit_, k, A, B)
        end
        isone(alpha) || _scal_all!(B, convert(eltype(B), alpha))
        # Large side-L real that `_trmm_left!` does NOT own — Float32, or an operand whose first
        # dimension is not unit-stride — takes the K-range-trimmed single-pass packed driver (the
        # straddling tile contracts only its nonzero p-band, not the full kc zero-band; that band was
        # the ~kc/k waste capping a naive packed trmm). Side R, complex and AD go to
        # recursion-over-gemm! below.
        # An owned Float64 call takes the same cut in `_trmm_left_band!` above, so this branch serves
        # Float32.
    elseif sl && eltype(B) <: BlasReal && transA != 'C' && k > _TRMM_PACK_MIN + _EXPINT[2] &&
            !_trmm_left_owns(A, B, transA, sl, k) && !_EXPFLAG[_EXP9]
        # 8×8 tile (Val(1), unified W==_NR): finer K-trim staircase + smaller within-tile zero triangle;
        # the proven-fastest, most consistent path across sizes. (A 16×8 bulk helped N-cases at large k
        # but regressed k=768 and the public po2 A-pad path — non-robust, not worth the split.)
        mrv = _unified_ok(eltype(B)) ? Val(1) : Val(_MR)
        # NOTE: no A-pad here (unlike trsm). trmm's po2-ld conflict is mild (~2%); the O(k²) A-copy to
        # pad it costs about the same, so padding is net-negative for trmm — measured. (trsm's conflict
        # was catastrophic 0.78→1.12, there the copy pays.)
        # Split driver: recurses to the packed base, but routes the off-diagonal update through gemm! so
        # Strassen fires at k ≥ 2·_STRASSEN_MIN (closes large-n vs AOCL). UNSCALED → scale B by α once here.
        _trmm_split_L!(uplo == 'U', transA != 'N', diag == 'U', A, B, mrv)
        isone(alpha) || _scal_all!(B, convert(eltype(B), alpha))
    else
        _trmm!(sl, uplo == 'U', transA != 'N', transA == 'C', diag == 'U', alpha, A, B)
    end
    return B
end

# ──────────────────────────────────────────────────────────────────────────────────────────────
# trsm: B := α·op(A)⁻¹·B (side 'L') / α·B·op(A)⁻¹ (side 'R'), A triangular. Same recursive blocking
# as trmm, but: (1) solve the independent block FIRST, (2) the off-diagonal update SUBTRACTS the
# already-solved block (gemm α=-1,β=1), (3) the base is a triangular solve (trsv per column / column
# substitution). α is applied to B up front (B := α·op(A)⁻¹·B = op(A)⁻¹·(αB)).
# ⚠ THE TWO SIDES CARRY OPPOSITE DIMENSIONS IN THE SAME PARAMETER, which is why the token has named
# slots. `_trsm_left!` is handed `p.n` (:5069) and `_trsm_right!` is handed `p.m` (:5017), and each
# forwards it here unchanged — so side L's route is a COLUMN count and side R's is a ROW count. They
# must land in different slots or a row-split band routes on its own rows while the unsplit solve
# routes on the whole, which is the req#11 break the side-R shapes in test/gemm_tests.jl record.
@inline _gemm_sub!(C, A, B, tr::Bool, cj::Bool, nroute::Int = -1) =                  # C -= op(A)·B
    _gemm_core!(C, A, B, -one(eltype(C)), one(eltype(C)), tr, false, cj, false, (-1, nroute, -1))
@inline _gemm_subR!(C, Bmat, A, tr::Bool, cj::Bool, nroute::Int = -1) =              # C -= B·op(A)
    _gemm_core!(C, Bmat, A, -one(eltype(C)), one(eltype(C)), false, tr, false, cj, (nroute, -1, -1))

# trsm base via small triangular INVERSE + gemm (BLIS-style): a block ≤ _TRSM_BASE is solved by
# inverting its NB×NB triangle once (O(NB³/6), tiny) then applying op(inv) as a gemm — so the diagonal
# solve runs at gemm speed instead of scalar back-substitution. The recursion's off-diagonal updates
# are already gemm!. Real only (stability fine for the well-conditioned diagonal blocks trsm assumes);
# complex/conj keep the scalar trsv base.
# HARD INVARIANT — `_TRSM_BASE ≤ _L3_NB`, ENFORCED, not merely documented. Both `_trsm_base_invL!` and
# `_trsm_base_invR!` build the inverse in `view(borrow!(arn, T, _L3_NB, _L3_NB), 1:nb, 1:nb)` — the
# `diag` role's FIXED _L3_NB×_L3_NB shape (capped at 128), borrowed rather than sized from the call
# precisely so this invariant still binds — so a base above it indexes past the buffer.
# The sibling `_TRMM_BASE = _L3_NB` (level3.jl:8) already carries this coupling in its comment.
# While this was a bare const the invariant could not be violated. Making it a `@load_preference` (this
# campaign) put it in the USER's hands, and a pin is exactly the tier an agent cannot test — so the
# clamp is the only thing standing between a pinned `trsm_base = 256` and a BoundsError thrown from
# inside a kernel, where the message names neither the preference nor the limit. Found by forcing 4096
# and reading the stacktrace, on all three boxes.
# The clamp is applied in BOTH places on purpose: on the const so a pinned/trim build folds to a safe
# literal, and inside the hook so a forced value (a sweep, a probe) cannot escape it either.
# PDM: Literal — trsm recursion base, on trtrs's real path (trtrs wraps trsm side-L). | tune: flat over 16/32/48/64
const _TRSM_BASE = min(@load_preference("trsm_base", 32)::Int, _L3_NB)
@inline _trsm_base() = (f = _FKR_trsm_base[]; f >= 0 ? min(f, _L3_NB) : _TRSM_BASE)
# Small real triangular inverse: V (same uplo as A) = inv(A). Cast as a trsm: V solves A·V = I, so
# V := A⁻¹·I via the vectorized dense-L base (contiguous A-column axpys) instead of a scalar
# strided-row dot — the scalar version was ~20× less efficient/flop and 44% of the invL base.
# I is the identity (also zeroes the non-stored half; forward/back-substitution keeps it zero).
# Always plain inv (tr=false): the invL/invR base applies any transpose at its gemm stage.
# Blocked triangular inverse V = A⁻¹ (V same uplo as A). Split A into 2×2 blocks and combine via the
# (now clipped, fast) gemm instead of the O(nb³) scalar forward-substitution over the identity — which the
# ceiling test showed to be ~20% of the invL leaf at n≈96. Lower (up=false): V21 = -V22·A21·V11; upper:
# V12 = -V11·A12·V22; the opposite off-block is zeroed so V stays triangular (the invL base reads V dense).
# Base blocks (≤ _TRTRI_BASE) use the identity-RHS dense solve. Diagonal blocks recurse with the same
# uplo/unit; the off-diagonal block carries its actual (non-unit) values.
# PDM: Literal — triangular-inverse recursion base. | tune: flat over 8/16/32/64
const _TRTRI_BASE = @load_preference("trtri_base", 16)::Int
@inline _trtri_base() = (f = _FKR_trtri_base[]; f >= 0 ? f : _TRTRI_BASE)
# NON-RECURSIVE ENTRY. `_trtri_rec!` below is self-recursive, and a `@scope` opened inside a recursion
# holds every level's borrows at once (arena.jl measured 16 levels × 128 KiB growing the arena
# 98 KB → 3.05 MB, permanently). So the scope is opened HERE, once, and the handle is threaded down.
# ONE buffer serves every level. At level `nb` the off-block temp is h×m or m×h with h = nb÷2 and
# m = cld(nb, 2), so cld(nb,2) × cld(nb,2) covers it; a deeper level runs at nb' ≤ cld(nb,2) and needs
# cld(nb',2) ≤ cld(nb,2) — strictly smaller. Lifetimes never overlap either: a level touches `tmp`
# only AFTER both of its recursive calls have returned, so the deeper uses are finished.
# ESCAPE AUDIT (@scope arn): `tmp` does not leave the block. It is passed DOWN into `_trtri_rec!`
# (legal — handles travel, tokens do not), which uses it only as a `view(tmp, …)` gemm destination and
# then as a gemm source; `_gemm_core_out!` routes on `_strided1(C)`, true for `PtrMatrix`, so the
# borrowed C keeps the SIMD path. Neither the gemm nor `fill!` retains a reference. `V` is the caller's.
function _trtri!(V, A, nb::Int, up::Bool, unit::Bool)
    @scope arn begin
        _trtri_rec!(V, A, nb, up, unit, borrow!(arn, eltype(V), cld(nb, 2), cld(nb, 2)))
    end
    return V
end
function _trtri_rec!(V, A, nb::Int, up::Bool, unit::Bool, tmp)
    T = eltype(V)
    if nb <= _trtri_base()
        fill!(V, zero(T))
        @inbounds for i in 1:nb
            V[i, i] = one(T)
        end
        _trsm_dense_L!(up, false, unit, A, V)
        return V
    end
    h = nb ÷ 2; m = nb - h
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):nb, (h + 1):nb)
    V11 = view(V, 1:h, 1:h); V22 = view(V, (h + 1):nb, (h + 1):nb)
    # The recursive calls finish BEFORE this level touches `tmp`, so one shared buffer is safe (see the
    # sizing argument on `_trtri!`). Each level slices the sub-block it needs out of it.
    _trtri_rec!(V11, A11, h, up, unit, tmp)
    _trtri_rec!(V22, A22, m, up, unit, tmp)
    # THE OFF-BLOCK PRODUCTS GO STRAIGHT TO `_gemm_core_out!`, NOT THROUGH `gemm!`.
    #
    # A trsmR pool chunk reaches this function — `_trsmr_run_chunk` → `_trsm_right!` →
    # `_trsm_cmplx_small_R!` → `_trtri!` — so the public entry here would close a call cycle
    # `gemm!` → pool → chunk → `_trtri_rec!` → `gemm!`. Inference walks that cycle, hits its
    # recursion limit and widens the inner call to `Any`; `juliac --trim` then rejects the
    # unresolved invoke. `_gemm_core_out!` never requests workers, so the cycle terminates.
    #
    # Same arithmetic, so the result is bit-identical (req#11). The one route `gemm!` can take that
    # this call cannot is Strassen, and it is unreachable here: `_strassen_owns` needs
    # `min(m, n, k) >= 256`, hence an entry `nb >= 512`, while every caller sizes its inverse buffer
    # at `_L3_NB` or at a `k` bounded by the trsm cuts — 128 at the widest. Strassen is also
    # restricted to `T <: BlasReal`, and the complex callers are the ones that run inside a chunk.
    # The outlined form is the right one for two products in one frame, per `_gemm_core_out!`.
    if up
        A12 = view(A, 1:h, (h + 1):nb); V12 = view(V, 1:h, (h + 1):nb)
        t = view(tmp, 1:h, 1:m)
        _gemm_core_out!(t, A12, V22, one(T), zero(T), false, false, false, false)   # t = A12·V22
        _gemm_core_out!(V12, V11, t, -one(T), zero(T), false, false, false, false)  # V12 = -V11·t
        fill!(view(V, (h + 1):nb, 1:h), zero(T))                  # strict-lower stays 0
    else
        A21 = view(A, (h + 1):nb, 1:h); V21 = view(V, (h + 1):nb, 1:h)
        t = view(tmp, 1:m, 1:h)
        _gemm_core_out!(t, A21, V11, one(T), zero(T), false, false, false, false)   # t = A21·V11
        _gemm_core_out!(V21, V22, t, -one(T), zero(T), false, false, false, false)  # V21 = -V22·t
        fill!(view(V, 1:h, (h + 1):nb), zero(T))                  # strict-upper stays 0
    end
    return V
end
# The invL/invR copyback temp is an ARENA BORROW (arena.jl), not a workspace field, and that is a fix as
# well as a refactor: `_trsm_tmp` handed back the whole GROWN field, so `stride(tmp, 2)` depended on the
# largest earlier call rather than on this one. The ascending gate sweep hides that; a caller going
# large-then-small got a different library (arena.jl records the measured 1.16 → 0.57 `_gemm_3m_scratch`
# case). An EXACT borrow cannot have that bug — the ld is now nb (side L) / m (side R), every call.
#
# ESCAPE AUDIT (@scope arn), both bases: no handle leaves the block. `iv` goes to `_trtri!` — which opens
# its own NESTED scope for its off-block temp, so that temp is bump-allocated AFTER `iv` and cannot
# overlap it — and then to `gemm!`/`_gemm_unpacked!` as the A operand. `tmp` is those calls' C operand
# and is then read back element-by-element into the caller's `B`. `gemm!` gates on `_strided1(C)`
# (gemm.jl:2949) and `_gemm_unpacked!` consumes only `pointer`/`stride(·,2)`/`parent`, all of which a
# `PtrMatrix` answers correctly (`_strided1(::PtrMatrix)` is `true`), so the SIMD path is preserved.
# None of those callees stores an operand; `B` is the caller's array and is what is returned.
# The copy-back is spelled as an explicit loop rather than `copyto!` because `PtrMatrix` is
# `IndexCartesian`; this is the same column-loop shape the rest of this file uses for a scratch → B pass.
# side L base: B := op(A)⁻¹·B = op(inv(A))·B (gemm with transA=op into temp, copy back).
# `nroute` reaches here for the same reason it reaches `_gemm_unpacked!`: this leaf's product is the
# band's, and the kernel that product takes is chosen from `max(m, n, k)`. At a leaf `nb` is at most
# `_trsm_base` (32 by default), so a 64-wide band lands on `_gemm_split_max()` and takes the split
# kernel while the unsplit solve does not.
function _trsm_base_invL!(up::Bool, tr::Bool, unit::Bool, A, B, nroute::Int = -1)
    nb = size(A, 1); n = size(B, 2); T = eltype(B)
    nrt = nroute < 0 ? n : nroute
    @scope arn begin
        ivM = borrow!(arn, T, _L3_NB, _L3_NB)   # `diag`'s FIXED shape — ld stays _L3_NB, as before
        iv = view(ivM, 1:nb, 1:nb); _trtri!(iv, A, nb, up, unit)
        tmp = borrow!(arn, T, nb, n)            # EXACT nb×n
        # tmp := op(iv)·B. The leaf shape is skewed (nb ≤ _TRSM_BASE tiny, n wide) — the UNPACKED path (no
        # B-pack, no scaleC zero-pass, Val{B0}=overwrite) beats the packed gemm here (measured 0.72× its time
        # at nb=32,n=256; the k=nb pack traffic ≈ the compute). tr='T' needs iv transposed → keep packed gemm.
        if tr || _tri_sme_leaf(nb, nrt, A, B, true)
            # `_gemm_core!`, not `gemm!`: the public entry routes from its own operands and has no
            # place to take the route token, which a column band must carry.
            _gemm_core!(tmp, iv, B, one(T), zero(T), tr, false, false, false, (-1, nrt, -1))
        else
            _gemm_unpacked!(
                Val(false), Val(true), nb, n, nb, one(T), iv, B, zero(T), tmp,
                (-1, nrt, -1)
            )                       # side L: `nrt` IS a column count
        end
        @inbounds for j in 1:n, i in 1:nb
            B[i, j] = tmp[i, j]
        end
    end
    return B
end
# side R base: B := B·op(A)⁻¹ = B·op(inv(A)). tmp := B·op(iv) via the unpacked path (transB=op is a free
# Val{TB}; skewed shape m wide, n=k=nb tiny → same unpacked win as invL).
# `nroute` is the WHOLE problem's row count. `_gemm_unpacked!` keys its kernel on `max(m, n, k)`
# and takes the larger of the local `m` and this, so a row band routes as the unsplit solve does.
function _trsm_base_invR!(up::Bool, tr::Bool, unit::Bool, A, B, nroute::Int = -1)
    nb = size(A, 1); m = size(B, 1); T = eltype(B)
    @scope arn begin
        ivM = borrow!(arn, T, _L3_NB, _L3_NB)   # `diag`'s FIXED shape
        iv = view(ivM, 1:nb, 1:nb); _trtri!(iv, A, nb, up, unit)
        tmp = borrow!(arn, T, m, nb)            # EXACT m×nb
        # branch on tr so Val{TB} is a literal (Val(tr) with runtime tr is a runtime dispatch — StrictMode
        # @typestable catches it; the dynamic call also boxes the Val, so this branch is faster too).
        if _tri_sme_leaf(nb, nroute < 0 ? m : nroute, A, B, false)
            _gemm_core!(tmp, B, iv, one(T), zero(T), false, tr, false, false, (nroute, -1, -1))
        elseif tr
            # `nroute` IS A ROW COUNT HERE, so it belongs in the m slot and nowhere else. The kernel
            # switch applies two tests to the row extent — `max(m, n, k) <= _gemm_split_max()` and
            # `m >= _SMR·W` — and only the m slot feeds the undivided count to BOTH.
            _gemm_unpacked!(
                Val(true), Val(true), m, nb, nb, one(T), B, iv, zero(T), tmp,
                (nroute, -1, -1)
            )
        else
            _gemm_unpacked!(
                Val(false), Val(true), m, nb, nb, one(T), B, iv, zero(T), tmp,
                (nroute, -1, -1)
            )
        end
        @inbounds for j in 1:nb, i in 1:m
            B[i, j] = tmp[i, j]
        end
    end
    return B
end

# Direct triangular solve base (side L): rank-1 substitution, the eliminate-rows axpy dispatched to the gated
# 4-way-unrolled `_axpy_simd!` (no-trans; trans strided → scalar). n³/2 flops (half of invert+gemm), no gemm
# dispatch. Real non-conj; forward when up==tr. Used as the base ONLY when B is narrow — the per-column axpy
# count grows with n, so for wide B the invL/gemm base wins (routed by _TRSM_NCUT below).
# PDM: Literal — B-width cut for side-L: at or below it the narrow recursion wins. | tune: flat over 32/64/128
const _TRSM_NCUT = @load_preference("trsm_ncut", 64)::Int  # side-L: B width cut (invL wins from 96 down since the gemm clip; 64 keeps dense only for n≤64)
@inline _trsm_ncut() = (f = _FKR_trsm_ncut[]; f >= 0 ? f : _TRSM_NCUT)
# PDM: Literal — B-width cut for side-R. | tune: flat over 64/128/256
const _TRSM_NCUT_R = @load_preference("trsm_ncut_r", 128)::Int  # side-R: B height cut (R's narrow path is stronger than L's — measured, 128 rides it at 1.7×)
@inline _trsm_ncut_r() = (f = _FKR_trsm_ncut_r[]; f >= 0 ? f : _TRSM_NCUT_R)
# Narrow-B dense-base cutoff. Re-swept at LOCKED CPU freq (2026-07-02): 32 beats 16 (n=32 cold
# 0.565→0.75, worst-size = the gate metric); the old "16, raising hurts n=128" was a boost-noise artifact
# (benchmark with CPU boost OFF). ponytail: could be a Preferences knob if the fleet diverges.
# PDM: Literal — diagonal-block base. | tune: flat over 16/32/48/64
const _TRSM_DBASE = @load_preference("trsm_dbase", 32)::Int
@inline _trsm_dbase() = (f = _FKR_trsm_dbase[]; f >= 0 ? f : _TRSM_DBASE)
# Narrow-B cutoff: side-L trsm sweeps trsv per column when nrhs ≤ this. Set to 0 to disable.
#
# The crossover is CONSTANT in k, not proportional to it. Blocked costs `setup + nrhs·b`, the sweep
# costs `nrhs·v`, so the sweep wins while `nrhs < setup/(v − b)`; setup and the per-column terms all
# scale as k², so the ratio — and therefore the crossover — is k-INVARIANT. Measured that way on
# Zen4 (µs, per-column sweep vs blocked, after the A-pad removal above):
#     k     nrhs=1        nrhs=4          nrhs=8         nrhs=16
#     512   22 vs 94      93 vs 372       186 vs 91      370 vs 315
#     1024  82 vs 429     337 vs 998      657 vs 378     1320 vs 1002
#     2048  452 vs 2475   1817 vs 3955    3611 vs 2297   7141 vs 4105
# The sweep wins at 1 and 4 and loses at 8 and 16, at EVERY k — one crossover, no k dependence.
# An earlier version of this knob used k ÷ (4·_TRSM_DBASE), reasoning that the setup amortises over
# more columns as k grows. That was the wrong SHAPE: it admitted nrhs ≤ 8 at k=1024 and ≤ 16 at
# k=2048, i.e. exactly where the sweep loses, and it was the cause of the getrs/potrs nrhs=8 misses.
# req#8 tier: validated literal. The k-invariance IS derived (above); the value 4 is the measured
# crossover and is not predictable from a detected const — it is a ratio of two kernels' constants.
# ⚠ Zen4-measured; needs fleet confirmation (the Zen3 crossover looked the same, 2–4, but was taken
# before the A-pad removal).
# PDM: Literal — B-width below which the narrow path wins; measured, not derived. | tune: candidate
const _TRSM_NARROW_MAX = @load_preference("trsm_narrow_max", 4)::Int
@inline _fh_trsm_narrow_max() = (f = _FKR_trsm_narrow_max[]; f >= 0 ? f : _TRSM_NARROW_MAX)
# Column-blocked rank-1 update for the dense trsm base (non-transpose): B[brow0.., c] -= B[irow0, c]·acol
# over all n columns. Holds the A-column vector across a block of 4 B-columns (reuse) and does the short
# rlen-remainder mask ONCE per row-block instead of once per column — the per-column `_axpy_simd!` (though
# inlined) repeated both. `a` points at A[rs,i]; brow0/irow0 are 0-based B rows.
@inline function _trsm_col_r1!(
        ::Type{T}, rlen::Int, a::Ptr{T}, pB::Ptr{T}, irow0::Int, brow0::Int,
        n::Int, ldb::Int
    ) where {T <: BlasReal}
    W = _vwidth(T); V = Vec{W, T}; sz = sizeof(T); lanes = Vec{W, Int}(ntuple(q -> q - 1, Val(W)))
    rfull = (rlen ÷ W) * W; msk = (lanes + rfull) < rlen
    @inbounds begin
        c = 0
        while c + 4 <= n
            s0 = V(-unsafe_load(pB, irow0 + c * ldb + 1)); s1 = V(-unsafe_load(pB, irow0 + (c + 1) * ldb + 1))
            s2 = V(-unsafe_load(pB, irow0 + (c + 2) * ldb + 1)); s3 = V(-unsafe_load(pB, irow0 + (c + 3) * ldb + 1))
            b0 = pB + (brow0 + c * ldb) * sz; b1 = pB + (brow0 + (c + 1) * ldb) * sz
            b2 = pB + (brow0 + (c + 2) * ldb) * sz; b3 = pB + (brow0 + (c + 3) * ldb) * sz
            r = 0
            while r < rfull
                av = vload(V, a + r * sz)
                q = b0 + r * sz; vstore(muladd(av, s0, vload(V, q)), q)
                q = b1 + r * sz; vstore(muladd(av, s1, vload(V, q)), q)
                q = b2 + r * sz; vstore(muladd(av, s2, vload(V, q)), q)
                q = b3 + r * sz; vstore(muladd(av, s3, vload(V, q)), q); r += W
            end
            if rfull < rlen
                av = vload(V, a + rfull * sz, msk)
                q = b0 + rfull * sz; vstore(muladd(av, s0, vload(V, q, msk)), q, msk)
                q = b1 + rfull * sz; vstore(muladd(av, s1, vload(V, q, msk)), q, msk)
                q = b2 + rfull * sz; vstore(muladd(av, s2, vload(V, q, msk)), q, msk)
                q = b3 + rfull * sz; vstore(muladd(av, s3, vload(V, q, msk)), q, msk)
            end
            c += 4
        end
        while c < n
            s0 = V(-unsafe_load(pB, irow0 + c * ldb + 1)); b0 = pB + (brow0 + c * ldb) * sz
            r = 0
            while r < rfull
                q = b0 + r * sz; vstore(muladd(vload(V, a + r * sz), s0, vload(V, q)), q); r += W
            end
            if rfull < rlen
                q = b0 + rfull * sz; vstore(muladd(vload(V, a + rfull * sz, msk), s0, vload(V, q, msk)), q, msk)
            end
            c += 1
        end
    end
    return
end
# Row-block load/store: a full block of W rows is an unmasked access; the ragged last block of `k mod W`
# rows is loaded through a mask and stored as binary pieces (a masked store does not forward to a later
# load), so no lane outside the matrix is read or written.
@inline _trsm_ld(::Val{true}, p::Ptr{Float64}, nr) = vload(_CVF, p)
@inline _trsm_ld(::Val{false}, p::Ptr{Float64}, nr) = vload(_CVF, p, Vec(ntuple(l -> l, Val(_CHOLW))) <= nr)
@inline _trsm_st(::Val{true}, v, p::Ptr{Float64}, nr) = vstore(v, p)
@inline _trsm_st(::Val{false}, v, p::Ptr{Float64}, nr) = _vstore_r(v, p, nr)

# Reciprocal diagonal of the `nr` active rows of the block at row `rb` (lanes past `nr` hold 1.0 and are
# never read from the matrix).
@inline _trsm_recips(::Val{true}, pL::Ptr{Float64}, ld0::Int, rb::Int, nr::Int) =
    _CVF(ntuple(q -> inv(unsafe_load(pL, _clidx(rb + q - 1, rb + q - 1, ld0))), Val(_CHOLW)))
@inline _trsm_recips(::Val{false}, pL::Ptr{Float64}, ld0::Int, rb::Int, nr::Int) =
    _CVF(ntuple(q -> q <= nr ? inv(unsafe_load(pL, _clidx(rb + q - 1, rb + q - 1, ld0))) : 1.0, Val(_CHOLW)))

# In-block triangular solve of the W-row block at row `rb`, for all `n` columns of B, in registers.
# Groups of W columns are loaded (one vector per column, rows contiguous), transposed so that one vector
# holds a single row across the group's columns, substituted row by row, and transposed back. Each lane is
# then one column running the scalar recurrence — s = b[ii]; s = fma(-L[ii,jj], x[jj], s) over `jj` in
# substitution order; s *= recip — so the result is bit-identical to solving the columns one at a time.
# `nr` is the number of active rows (`W` unless the block is the ragged last one); rows past it are never
# read from L or written to B. The last group may hold fewer than W columns, whose absent lanes are zero
# and are not stored.
@generated function _trsm_diag_block!(
        ::Val{UP}, ::Val{UNIT}, ::Val{FULL}, pL::Ptr{Float64}, ld0::Int, pB::Ptr{Float64}, ldb::Int,
        rb::Int, n::Int, nr::Int, rv
    ) where {UP, UNIT, FULL}
    W = _vwidth(Float64)   # not `_CHOLW`: that const is defined after this file, and a generator body is evaluated in the world of its definition
    V = Vec{W, Float64}
    xs = [Symbol(:x, i) for i in 0:(W - 1)]
    loads = [
        :($(Symbol(:col, q)) = $(q - 1) < cn ? _trsm_ld(Val($FULL), _cvptr(pB, rb, c + $(q - 1), ldb), nr) : zero($V))
            for q in 1:W
    ]
    solve = Any[]
    for ii in (UP ? ((W - 1):-1:0) : (0:(W - 1)))
        row = Any[:(s = rows[$(ii + 1)])]
        for jj in (UP ? ((ii + 1):(W - 1)) : (0:(ii - 1)))
            upd = :(s = muladd($V(-unsafe_load(pL, _clidx(rb + $ii, rb + $jj, ld0))), $(xs[jj + 1]), s))
            push!(
                row, (FULL || !UP) ? upd : :(
                        if $jj < nr
                            $upd
                    end
                    )
            )
        end
        UNIT || push!(row, :(s = s * $V(rv[$(ii + 1)])))
        push!(row, :($(xs[ii + 1]) = s))
        push!(
            solve, FULL ? Expr(:block, row...) :
                Expr(:if, :($ii < nr), Expr(:block, row...), :($(xs[ii + 1]) = zero($V)))
        )
    end
    stores = [
        :($(q - 1) < cn && _trsm_st(Val($FULL), back[$q], _cvptr(pB, rb, c + $(q - 1), ldb), nr))
            for q in 1:W
    ]
    return quote
        $(Expr(:meta, :inline))
        c = 1
        while c <= n
            cn = min($W, n - c + 1)
            $(loads...)
            rows = _transpose_regs($(Expr(:tuple, [Symbol(:col, q) for q in 1:W]...)))
            $(solve...)
            back = _transpose_regs($(Expr(:tuple, xs...)))
            $(stores...)
            c += $W
        end
        return nothing
    end
end

# Load/store with an optional mask: `nothing` is an unmasked access of the vector type's own width.
@inline _ldm(::Type{Vh}, p::Ptr{Float64}, ::Nothing) where {Vh} = vload(Vh, p)
@inline _ldm(::Type{Vh}, p::Ptr{Float64}, msk) where {Vh} = vload(Vh, p, msk)
@inline _stm(v, p::Ptr{Float64}, ::Nothing) = vstore(v, p)
@inline _stm(v, p::Ptr{Float64}, msk) = vstore(v, p, msk)

# In-register solve of one W-row block (`nr` active rows) of the register-tiled trsm-L base below: downdate
# against the already-solved rows, then the W×W diagonal block.
@inline function _trsm_L_block!(
        ::Val{UP}, ::Val{UNIT}, ::Val{FULL}, pL::Ptr{Float64}, ld0::Int, pB::Ptr{Float64}, ldb::Int, k::Int, n::Int,
        rb::Int, nr::Int
    ) where {UP, UNIT, FULL}
    W = _CHOLW; up = UP; unit = UNIT
    F = Val(FULL)
    solved = up ? ((rb + W):k) : (1:(rb - 1))            # already-solved rows: below (upper) / above (lower)
    # With nothing solved yet the downdate would read and rewrite the same values; skipping it keeps
    # empty trip-counting loops out of the compiled body.
    if !isempty(solved)
        c = 1
        @inbounds while c + 3 <= n
            a0 = _trsm_ld(F, _cvptr(pB, rb, c, ldb), nr);     a1 = _trsm_ld(F, _cvptr(pB, rb, c + 1, ldb), nr)
            a2 = _trsm_ld(F, _cvptr(pB, rb, c + 2, ldb), nr); a3 = _trsm_ld(F, _cvptr(pB, rb, c + 3, ldb), nr)
            for j in solved
                Lv = _trsm_ld(F, _cvptr(pL, rb, j, ld0), nr)
                a0 = muladd(_CVF(-unsafe_load(pB, _clidx(j, c, ldb))), Lv, a0)
                a1 = muladd(_CVF(-unsafe_load(pB, _clidx(j, c + 1, ldb))), Lv, a1)
                a2 = muladd(_CVF(-unsafe_load(pB, _clidx(j, c + 2, ldb))), Lv, a2)
                a3 = muladd(_CVF(-unsafe_load(pB, _clidx(j, c + 3, ldb))), Lv, a3)
            end
            _trsm_st(F, a0, _cvptr(pB, rb, c, ldb), nr);     _trsm_st(F, a1, _cvptr(pB, rb, c + 1, ldb), nr)
            _trsm_st(F, a2, _cvptr(pB, rb, c + 2, ldb), nr); _trsm_st(F, a3, _cvptr(pB, rb, c + 3, ldb), nr)
            c += 4
        end
        @inbounds while c <= n
            a = _trsm_ld(F, _cvptr(pB, rb, c, ldb), nr)
            for j in solved
                a = muladd(_CVF(-unsafe_load(pB, _clidx(j, c, ldb))), _trsm_ld(F, _cvptr(pL, rb, j, ld0), nr), a)
            end
            _trsm_st(F, a, _cvptr(pB, rb, c, ldb), nr); c += 1
        end
    end
    # W diagonal reciprocals ONCE per block (not per column — the redundant per-cc inv() was a division
    # chain that sank non-unit on wide vectors).
    rv = unit ? _CVF(1.0) : _trsm_recips(F, pL, ld0, rb, nr)
    return _trsm_diag_block!(Val(UP), Val(UNIT), F, pL, ld0, pB, ldb, rb, n, nr, rv)
end

# Register-tiled trsm-L base for the no-trans f64 case (op(A)=A), GENERAL up/unit: solve A·X=B, A k×k lower
# (fwd) or upper (bwd), unit or non-unit diagonal. W-row blocks — downdate each block against the ALREADY-
# SOLVED rows (vectorized; the 4-B-column unroll reuses the A row-block vector), then solve the W×W diagonal
# block in registers (`_trsm_diag_block!`). The `k mod W` rows left over form one more block whose loads and
# stores are masked. Touches each B element ~once vs the dense base's ~k passes (store-bound BLAS-2).
# Bit-identical to the row-by-row substitution.
# Measured Zen3: lower-unit (getrf) +119–151%; upper-non-unit (trsm gate) +44–47%. pL/pB = &·[1,1], ld col.
@inline function _trsm_tile_L_f64!(up::Bool, unit::Bool, pL::Ptr{Float64}, ld0::Int, pB::Ptr{Float64}, ldb::Int, k::Int, n::Int)
    # One body per (up, unit), so every block call is compiled with both constant.
    return up ?
        (
            unit ? _trsm_tile_L_body!(Val(true), Val(true), pL, ld0, pB, ldb, k, n) :
            _trsm_tile_L_body!(Val(true), Val(false), pL, ld0, pB, ldb, k, n)
        ) :
        (
            unit ? _trsm_tile_L_body!(Val(false), Val(true), pL, ld0, pB, ldb, k, n) :
            _trsm_tile_L_body!(Val(false), Val(false), pL, ld0, pB, ldb, k, n)
        )
end
@inline function _trsm_tile_L_body!(::Val{UP}, ::Val{UNIT}, pL::Ptr{Float64}, ld0::Int, pB::Ptr{Float64}, ldb::Int, k::Int, n::Int) where {UP, UNIT}
    W = _CHOLW; nb = k ÷ W; nt = k - nb * W
    # ORDER: solve in the substitution direction. Upper=backward ⇒ the ragged block (bottom) FIRST, then
    # blocks bottom-up (they downdate against it as "solved"). Lower=forward ⇒ blocks top-down, then the
    # ragged block.
    if UP
        nt > 0 && _trsm_L_block!(Val(UP), Val(UNIT), Val(false), pL, ld0, pB, ldb, k, n, nb * W + 1, nt)
        for bi in nb:-1:1
            _trsm_L_block!(Val(UP), Val(UNIT), Val(true), pL, ld0, pB, ldb, k, n, (bi - 1) * W + 1, W)
        end
    else
        for bi in 1:nb
            _trsm_L_block!(Val(UP), Val(UNIT), Val(true), pL, ld0, pB, ldb, k, n, (bi - 1) * W + 1, W)
        end
        nt > 0 && _trsm_L_block!(Val(UP), Val(UNIT), Val(false), pL, ld0, pB, ldb, k, n, nb * W + 1, nt)
    end
    return nothing
end

function _trsm_dense_L!(up::Bool, tr::Bool, unit::Bool, A, B)
    k = size(A, 1); n = size(B, 2); T = eltype(B); sz = sizeof(T)
    lda = stride(A, 2); ldb = stride(B, 2); fwd = (up == tr)
    # Tile crossover (DERIVED, req#8): tile trades dense's ~k store-passes (∝ k²·n/W) for a per-block scalar
    # W×W triangular diagonal solve (∝ k·W·n, depth-W latency chain). Net win ⇒ k·W < k²/W ⇒ k > W². Fleet-
    # validated: Zen3(W=4,W²=16) wins from k=32, Zen4(W=8,W²=64) from k=96. (Side-R tiles unconditionally
    # — it vectorizes its in-block solve over m, no W² term.) `_CHOLW*_CHOLW` const-folds at compile time.
    # `_strided1`, not the inline `isa StridedMatrix && stride(·,1)==1`: `trsm!`'s public entry already
    # gates B on `_strided1`, so a `PtrMatrix` reaches here, and `PtrMatrix` is not in the closed
    # `StridedMatrix` union. gbtrf.jl:413 and cabi_lapack2.jl:30 both call with two `PtrMatrix` operands.
    # kb `strided-gates-drop-pointer-operands-to-scalar`.
    # ⚠ SEPARATE ISSUE recorded there, NOT fixed by this line: every caller caps k at 32 (`_trsm_dbase()`
    # = 32, `_trtri_base()` = 16), so `k > _CHOLW²` = `k > 64` makes this branch DEAD on AVX-512 for every
    # argument type. Only W=4 parts reach it. Fixing the predicate buys nothing on Zen4/Zen5 by itself.
    if !tr && T === Float64 && _strided1(A) && _strided1(B) &&
            k > _CHOLW * _CHOLW                                             # no-trans strided f64 → tile
        GC.@preserve A B _trsm_tile_L_f64!(up, unit, pointer(A), lda, pointer(B), ldb, k, n)
        return B
    end
    GC.@preserve A B begin
        pA = pointer(A); pB = pointer(B)
        @inbounds for i in (fwd ? (1:k) : (k:-1:1))
            if !unit
                d = inv(A[i, i]); for c in 1:n
                    B[i, c] *= d
                end
            end
            rlen = fwd ? (k - i) : (i - 1); rlen == 0 && continue
            rs = fwd ? (i + 1) : 1
            if tr
                rows = fwd ? ((i + 1):k) : (1:(i - 1))
                for c in 1:n
                    bic = B[i, c]; @simd for r in rows
                        B[r, c] -= A[i, r] * bic
                    end
                end
            elseif T <: BlasReal
                aptr = pA + ((i - 1) * lda + (rs - 1)) * sz
                _trsm_col_r1!(T, rlen, Ptr{T}(aptr), pB, i - 1, rs - 1, n, ldb)
            else                                             # complex/generic column rank-1 (trtri base ≤16)
                rows = fwd ? ((i + 1):k) : (1:(i - 1))
                for c in 1:n
                    bic = B[i, c]; @simd for r in rows
                        B[r, c] -= A[r, i] * bic
                    end
                end
            end
        end
    end
    return B
end
# Complex trsm side-L base: invert op(A)'s k×k triangle ONCE (generic _trtri! → M⁻¹, reads A once) then
# B := op(M⁻¹)·B via the gating SIMD complex gemm — vs trsv-per-column re-reading A n times. (op(A)⁻¹ =
# op(A⁻¹): the gemm carries the trans/conj on the inverse.) The complex analog of the real invL leaf.
# ESCAPE AUDIT (@scope arn), both complex bases below: nothing escapes. `Vv` reaches `_trtri!` (which
# opens its OWN nested scope, so its off-block temp is bump-allocated after `Vv` and cannot overlap it)
# and then `_gemm_core!` as an operand; `Btv` is `_gemm_core!`'s C and is read back into the caller's `B`
# before the block ends. `_gemm_core!` gates on `_strided1(C)` (gemm.jl:2791/2860), which `PtrMatrix`
# satisfies, and otherwise consumes only `pointer`/`stride(·,2)`; it retains no operand. These are the
# NON-strided-B fallback bases, so `B[i, j]` is generic indexing either way — the explicit loop replaces
# `copyto!` because `PtrMatrix` is `IndexCartesian`. `Vv` and `Btv` are separate borrows, so the inverse
# cannot alias the product (the `diag`/`trsm_tmp` field split, reproduced by construction).
function _trsm_cmplx_base_L!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    T = eltype(B); n = size(B, 2)
    @scope arn begin
        V = borrow!(arn, T, _L3_NB, _L3_NB)                          # `diag`'s FIXED shape
        Vv = view(V, 1:k, 1:k)
        _trtri!(Vv, A, k, up, unit)                                  # Vv = A⁻¹ (as-stored, non-conj)
        Btv = borrow!(arn, T, k, n)                                  # EXACT k×n
        _gemm_core!(Btv, Vv, B, one(T), zero(T), tr, false, cj, false)   # Btv = op(A⁻¹)·B
        @inbounds for j in 1:n
            @simd ivdep for i in 1:k                # `Btv` is arena memory: it cannot overlap `B`
                B[i, j] = Btv[i, j]
            end
        end
    end
    return B
end

# Complex trsm side-R base: B := B·op(A)⁻¹ = B·op(A⁻¹). Invert once (_trtri!), then one SIMD complex gemm.
function _trsm_cmplx_base_R!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    T = eltype(B); m = size(B, 1)
    @scope arn begin
        V = borrow!(arn, T, _L3_NB, _L3_NB)                          # `diag`'s FIXED shape
        Vv = view(V, 1:k, 1:k)
        _trtri!(Vv, A, k, up, unit)
        Btv = borrow!(arn, T, m, k)                                  # EXACT m×k
        _gemm_core!(Btv, B, Vv, one(T), zero(T), false, tr, false, cj)   # Btv = B·op(A⁻¹)
        @inbounds for j in 1:k
            @simd ivdep for i in 1:m                # `Btv` is arena memory: it cannot overlap `B`
                B[i, j] = Btv[i, j]
            end
        end
    end
    return B
end

# DIRECT j-outer trsm-L (op=A, no-trans): process each A COLUMN j once (read A once, not per-RHS like
# per-column trsv), scaling B's row j by the precomputed diagonal reciprocal, then a CONTIGUOUS column
# axpy B[·,c] -= x·A[·,j] across every RHS c. Diagonal reciprocals precomputed off the loop (as in trsv).
# This is OB's structure — no trtri, no extra flops. Replaces trtri+trmm for small/mid-n where the
# trtri overhead sank ztrsm-L (n=8–128 was 0.55–0.80). k ≤ _TRMM_BASE (128); reuses _TRSV_RCP.
# One RHS panel (pw columns), j-outer solve, panel kept L1-resident. @inline so A's column pointer and the
# reciprocal table stay register/L1-resident across the panel — fuses the per-column work (the key to
# mid-n: the UNBLOCKED solve streamed the whole B out of L1 k times, ~O(k²·nrhs) L2 traffic; blocking the
# RHS into L1-fitting panels keeps each panel hot so only A is re-read).
# FUSED 4-RHS inner update for `_dLN_panel!`: B[1:len, c0..c0+3] -= x_c · A[1:len, j], for FOUR RHS
# columns in ONE pass. `_dLN_panel!` used to call `_axpy_cmplx_simd!` once per (j, RHS column) — k·pw
# invocations, 1024 of them at k=32/nrhs=32, each ~16 complex elements, which is far too short to
# amortise the per-call entry cost. It also re-streamed A[1:len,j] once per RHS column although that
# column is loop-invariant in c.
#
# Here A's chunk is loaded ONCE and its swap computed ONCE, then reused for all four columns: 4× less A
# traffic, one shuffle instead of four, and zero calls in the loop. Same transformation as
# `_trsv_fused8!`/`_trmv_fused8!`, transposed — there F A-columns were fused against one x; here one
# A-column is fused against F B-columns.
#
# @generated for the swap mask and the per-lane sign tuple. MUST emit Expr(:meta, :inline) explicitly:
# on Julia 1.12 `@inline` does NOT propagate into a @generated body, and without it the Vec arguments
# pass BY POINTER and the caller's accumulators get stack-demoted (the zgemvC 0.58→1.20 lesson).
@generated function _dLN_fuse4!(
        len::Int, a0r::T, a0i::T, a1r::T, a1i::T, a2r::T, a2i::T, a3r::T, a3i::T,
        pa::Ptr{T}, pb0::Ptr{T}, pb1::Ptr{T}, pb2::Ptr{T}, pb3::Ptr{T}
    ) where {T <: BlasReal}
    W = _vwidth(T); V2 = Vec{2W, T}; sz = sizeof(T)
    swp = Expr(:tuple, (isodd(l) ? l - 1 : l + 1 for l in 0:(2W - 1))...)
    sgn(ai) = :($V2($(Expr(:tuple, (iseven(l) ? :(-$ai) : ai for l in 0:(2W - 1))...))))
    return quote
        $(Expr(:meta, :inline))
        r0 = $V2(a0r); s0 = $(sgn(:a0i)); r1 = $V2(a1r); s1 = $(sgn(:a1i))
        r2 = $V2(a2r); s2 = $(sgn(:a2i)); r3 = $V2(a3r); s3 = $(sgn(:a3i))
        i = 0
        @inbounds while i + $W <= len
            o = i * 2 * $sz
            av = vload($V2, pa + o); aw = shufflevector(av, Val($swp))   # A chunk + its swap: ONCE for all 4
            vstore(muladd(aw, s0, muladd(av, r0, vload($V2, pb0 + o))), pb0 + o)
            vstore(muladd(aw, s1, muladd(av, r1, vload($V2, pb1 + o))), pb1 + o)
            vstore(muladd(aw, s2, muladd(av, r2, vload($V2, pb2 + o))), pb2 + o)
            vstore(muladd(aw, s3, muladd(av, r3, vload($V2, pb3 + o))), pb3 + o)
            i += $W
        end
        @inbounds while i < len                                          # scalar tail
            j2 = 2 * (i + 1); ar = unsafe_load(pa, j2 - 1); ai = unsafe_load(pa, j2)
            unsafe_store!(pb0, unsafe_load(pb0, j2 - 1) + a0r * ar - a0i * ai, j2 - 1)
            unsafe_store!(pb0, unsafe_load(pb0, j2) + a0r * ai + a0i * ar, j2)
            unsafe_store!(pb1, unsafe_load(pb1, j2 - 1) + a1r * ar - a1i * ai, j2 - 1)
            unsafe_store!(pb1, unsafe_load(pb1, j2) + a1r * ai + a1i * ar, j2)
            unsafe_store!(pb2, unsafe_load(pb2, j2 - 1) + a2r * ar - a2i * ai, j2 - 1)
            unsafe_store!(pb2, unsafe_load(pb2, j2) + a2r * ai + a2i * ar, j2)
            unsafe_store!(pb3, unsafe_load(pb3, j2 - 1) + a3r * ar - a3i * ai, j2 - 1)
            unsafe_store!(pb3, unsafe_load(pb3, j2) + a3r * ai + a3i * ar, j2)
            i += 1
        end
        return nothing
    end
end

@inline function _dLN_panel!(
        up::Bool, unit::Bool, k::Int, rcp, Ap::Ptr{Tc}, Bp::Ptr{Tc},
        pw::Int, lda::Int, ldb::Int, csz::Int
    ) where {Tc}
    T = real(Tc)
    @inbounds for j in (up ? (k:-1:1) : (1:k))
        aj = Ap + (j - 1) * lda * csz                            # &A[1,j] (Julia Ptr+int = BYTES)
        len = up ? j - 1 : k - j                                 # rows updated by this j
        off = up ? 0 : j                                         # row offset of that run
        c = 0
        while c + 4 <= pw                                        # FUSED: 4 RHS columns share one A pass
            b0 = Bp + c * ldb * csz; b1 = b0 + ldb * csz
            b2 = b1 + ldb * csz;     b3 = b2 + ldb * csz
            x0 = unit ? unsafe_load(b0, j) : unsafe_load(b0, j) * rcp[j]
            x1 = unit ? unsafe_load(b1, j) : unsafe_load(b1, j) * rcp[j]
            x2 = unit ? unsafe_load(b2, j) : unsafe_load(b2, j) * rcp[j]
            x3 = unit ? unsafe_load(b3, j) : unsafe_load(b3, j) * rcp[j]
            if !unit
                unsafe_store!(b0, x0, j); unsafe_store!(b1, x1, j)
                unsafe_store!(b2, x2, j); unsafe_store!(b3, x3, j)
            end
            if len > 0
                ao = Ptr{T}(aj + off * csz); do_ = off * csz
                _dLN_fuse4!(
                    len, -real(x0), -imag(x0), -real(x1), -imag(x1),
                    -real(x2), -imag(x2), -real(x3), -imag(x3), ao,
                    Ptr{T}(b0 + do_), Ptr{T}(b1 + do_), Ptr{T}(b2 + do_), Ptr{T}(b3 + do_)
                )
            end
            c += 4
        end
        while c < pw                                             # ragged tail: the original per-column path
            bc = Bp + c * ldb * csz                              # &B[1, panel-col c]
            xj = unit ? unsafe_load(bc, j) : unsafe_load(bc, j) * rcp[j]
            unit || unsafe_store!(bc, xj, j)
            len > 0 && _axpy_cmplx_simd!(len, -real(xj), -imag(xj), aj + off * csz, bc + off * csz)
            c += 1
        end
    end
    return
end
function _trsm_cmplx_dLN!(up::Bool, unit::Bool, k::Int, A, B)
    Tc = eltype(B); T = real(Tc); nrhs = size(B, 2); csz = sizeof(Tc)
    lda = stride(A, 2); ldb = stride(B, 2); rcp = _trsv_rcpbuf(T)
    nc = clamp((_L1_BYTES ÷ 2) ÷ (k * csz), 1, nrhs)             # RHS panel fitting ~½ L1 (A col shares it)
    GC.@preserve A B begin
        Ap = Ptr{Tc}(pointer(A)); Bp = Ptr{Tc}(pointer(B))
        # `k <= length(rcp)` is guaranteed by `_fh_ctrsm_direct_max()`, which clamps to the buffer's
        # capacity — see its definition. Guarding HERE instead would be wrong: `_dLN_panel!` below reads
        # `rcp[j]` unconditionally, so skipping the fill would hand it stale reciprocals rather than
        # fall back, and the BLAS-2 kernels only get away with a `userc` flag because they thread it
        # into every consumer (`userc ? t * rcp[j] : t / …`, level2.jl:2779-2803).
        if !unit && !_crecip_fill!(rcp, k, j -> unsafe_load(Ap, (j - 1) * lda + j))
            # A reciprocal over- or underflowed: solve per column with `trsv!`, which divides instead.
            for c in 1:nrhs
                trsv!(A, view(B, :, c); uplo = up ? 'U' : 'L', trans = 'N', diag = 'N')
            end
            return B
        end
        pc = 0
        while pc < nrhs
            pw = min(nc, nrhs - pc)
            _dLN_panel!(up, unit, k, rcp, Ap, Bp + pc * ldb * csz, pw, lda, ldb, csz)
            pc += nc
        end
    end
    return B
end

# ===== Complex gemmtrsm leaf (side-L, upper, no-trans) — SIMD lanes are RHS COLUMNS =====
#
# WHY THIS EXISTS. `_trsm_cmplx_dLN!` above re-reads and re-writes all of B once per A-column: k passes
# with ~2 muladds per load+store, i.e. a BLAS-2 traffic pattern wearing a BLAS-3 name. The roofline
# decomposition that found it (Zen4, freq-locked, 2026-08-02) is the clean statement of the gap: PB's
# OWN zgemm matched the best reference at every size (0.97–1.02), while PB's ztrsm reached only 0.41 /
# 0.53 / 0.63 of that same zgemm at k=32/64/128 where AOCL reached 0.54 / 0.73 / 0.83 of its own. The
# arithmetic was never the problem; converting gemm rate into trsm rate was.
#
# TWO SHAPES WERE MEASURED AND REJECTED FIRST — both die on the register/lane budget, and both are
# worth recording so they are not re-attempted:
#   * F A-columns × C B-columns fused (the `_trsv_fused8!` trick crossed with `_dLN_fuse4!`). The F·C
#     scalar pairs are LOOP-INVARIANT, so LLVM hoists 2·F·C broadcast vectors: 44 zmm needed at F=C=4
#     against 32 available. Measured 6× SLOWER. `_dLN_fuse4!` (F=1, C=4) already sits at 28 zmm — that
#     loop shape has no headroom left, which is why entry-overhead work on it kept returning ~nothing.
#   * A W-row × C-column register tile with lanes = ROWS. Correct, but when lanes are rows the W×W
#     diagonal triangle cannot vectorize at all; at k=32 that is 22% of the flops at scalar rate, and
#     the whole leaf measured 8 GF against dLN's 17.
# With lanes = COLUMNS the triangle vectorizes too — all NR columns are substituted simultaneously and
# only the row dependency runs serially through registers. That is the same reason the real
# `_trsm_fused_L!` packs, and it is what makes the transpose pack unavoidable rather than incidental.
#
# Measured Zen4 vs AOCL (GFlop/s, k = nrhs): k=16 16.4/13.3, k=32 29.0/22.5, k=48 33.5/27.3,
# k=64 36.4/29.8, k=96 39.0/33.8, k=128 40.4/35.5 — i.e. 1.14–1.29×, where dLN was 0.64–0.74×.
# The vectorized transpose pack is NOT a refinement: with the scalar pack the same geometry measured
# 20.8/22.6 at k=32 (0.92, still under gate). Pack cost was 25–45% of a k=32 stripe.
const _ZGT_W = _vwidth(Float64)                  # lanes = RHS columns, so the stripe width is one vector
const _ZGT_NR = _ZGT_W
# MR (rows per slab) — Derive. The register bound is 2·MR accumulators + 2 packed-row vectors ≤ nreg,
# i.e. MR ≤ 14 on AVX-512 / 6 on AVX2, and is NOT binding: total accumulate flops are MR-INDEPENDENT
# (2·KC² either way), so MR only trades triangle flops (∝ MR) against packed-row loads (∝ 1/MR). The
# derivation that fixes it is structural rather than arithmetic — MR = W makes a slab exactly one W×W
# transpose block, so slabs and pack blocks share ONE ragged region instead of each growing their own.
# Confirmed on Zen4: MR ∈ {8,10,12} at NRV=1 measured 40.4 / 34.7 / 34.6 at k=128, W=8 winning.
# PDM: Derived — formula over detected consts: `_ZGT_W`
const _ZGT_MR = @load_preference("ztrsm_gt_mr", _ZGT_W)::Int
# The leaf needs an in-register W×W transpose (`_tr8x8` / `_tr4x4`); other widths keep the dLN base.
const _ZGT_ON = (_ZGT_W == 8 || _ZGT_W == 4)
# k ceiling — Derive from L2 RESIDENCY OF A'S TRIANGULAR PANEL. A is re-read once per NR-wide column
# stripe (n/NR times), so the binding constraint is that the KC×KC panel stay in L2:
#   KC²·sizeof(ComplexF64) ≤ L2  ⇒  KC ≤ √(L2 ÷ 16).
# Zen4 (1 MB L2) ⇒ 256; Zen3 (512 KB L2) ⇒ 181. FLEET-VALIDATED, both boxes, and the second box is what
# corrected it: the first derivation bounded the PACKED STRIPE by L1 (KC ≤ L1 ÷ (2·NR·8)), which gives
# the same 256 on Zen4 but 512 on AVX2 because NR=W=4 halves the stripe — and at that base Zen3
# measured leaf/AOCL 1.005 at k=192 but 0.820 at k=256 and 0.818 at 512, regressing ztrsm@256 from
# 0.851 to 0.787. The L1-stripe bound is not binding (KC=256/NR=8 fills L1 exactly on Zen4 and gates
# fine); A's panel is, and NR=4 doubles the number of A re-reads on AVX2. `min` with the stripe bound
# keeps a hypothetical huge-L2 box from blowing L1. The real path learned the same lesson the same way
# (_TRSM_FUSED_BASE keeps a literal 128 on non-AVX-512 because a bigger base REGRESSES n=256).
# PDM: Derived — formula over detected consts: L2 residency of A's KC×KC panel, `isqrt(_L2_BYTES ÷ sizeof(ComplexF64))`, min'd with the L1 stripe bound
const _ZGT_BASE = @load_preference(
    "ztrsm_gt_base",
    min(
        isqrt(_L2_BYTES ÷ sizeof(ComplexF64)),
        _L1_BYTES ÷ (2 * _ZGT_NR * sizeof(Float64))
    )
)::Int
# Deinterleave/interleave lane masks for the complex plane split (const-folded).
const _ZGT_DERE = Val(ntuple(l -> 2 * (l - 1), Val(_ZGT_W)))
const _ZGT_DEIM = Val(ntuple(l -> 2 * (l - 1) + 1, Val(_ZGT_W)))
const _ZGT_ILV = Val(ntuple(l -> isodd(l) ? (l - 1) >> 1 : _ZGT_W + ((l - 1) >> 1), Val(2 * _ZGT_W)))

@inline _zgt_tr(x::NTuple{8, Vec{8, Float64}}) = _tr8x8(x...)
@inline _zgt_tr(x::NTuple{4, Vec{4, Float64}}) = _tr4x4(x...)

# W rows × W columns of B → the row-major re/im planes: one contiguous Vec{2W} load per column (B is
# column-major, so this is unit-stride and po2-immune), deinterleave, then the existing W×W transpose.
@inline function _zgt_pack!(pr::Ptr{Float64}, pim::Ptr{Float64}, pB0::Ptr{Float64}, cs::Int, i0::Int)
    sz = sizeof(Float64); o = i0 * 2 * sz
    c = ntuple(v -> vload(Vec{2 * _ZGT_W, Float64}, pB0 + (v - 1) * cs + o), Val(_ZGT_W))
    yr = _zgt_tr(ntuple(v -> shufflevector(c[v], _ZGT_DERE), Val(_ZGT_W)))
    yi = _zgt_tr(ntuple(v -> shufflevector(c[v], _ZGT_DEIM), Val(_ZGT_W)))
    @inbounds for r in 1:_ZGT_W
        vstore(yr[r], pr + (i0 + r - 1) * _ZGT_NR * sz)
        vstore(yi[r], pim + (i0 + r - 1) * _ZGT_NR * sz)
    end
    return
end
@inline function _zgt_unpack!(pr::Ptr{Float64}, pim::Ptr{Float64}, pB0::Ptr{Float64}, cs::Int, i0::Int)
    sz = sizeof(Float64); o = i0 * 2 * sz
    xr = _zgt_tr(ntuple(r -> vload(Vec{_ZGT_W, Float64}, pr + (i0 + r - 1) * _ZGT_NR * sz), Val(_ZGT_W)))
    xi = _zgt_tr(ntuple(r -> vload(Vec{_ZGT_W, Float64}, pim + (i0 + r - 1) * _ZGT_NR * sz), Val(_ZGT_W)))
    @inbounds for v in 1:_ZGT_W
        vstore(shufflevector(xr[v], xi[v], _ZGT_ILV), pB0 + (v - 1) * cs + o)
    end
    return
end

# One slab: rows r0..r0+MR-1 of the packed stripe. Accumulate the trailing update against EVERY already-
# solved row t (one pass, accumulators never leaving registers — this is what replaces dLN's k passes
# over B), then substitute the MR×MR diagonal triangle in register. `rc` holds the split reciprocals.
# @generated for the unrolled row set; MUST emit Expr(:meta,:inline) — on Julia 1.12 `@inline` does not
# propagate into a @generated body and the Vec accumulators would be stack-demoted (the zgemvC lesson).
# SIGN PLACEMENT — this kernel does NOT have `_zrt_tile!`'s defect, and the measurement that proved it
# is worth keeping so the "audit every signed broadcast" idea is not re-run here. `_zrt_tile!` wrote
# `V2(-cr)` where the negated splat was used ONCE, so LLVM emitted vmovsd + vxorpd + vbroadcastsd per
# coefficient (3 instructions, 2.95 per useful FMA) and folding the sign onto the vector operand was
# worth up to 13.9%. Here `V(-ur)` is used TWICE per row-step, which is enough for LLVM to canonicalise
# it into `vfnmadd231pd` by itself: the loop already compiles to 120 vfnmadd + 40 vfmadd + 80
# vbroadcastsd, **zero vmovsd and zero vxorpd**, at 1.94 instructions per useful FMA — i.e. already at
# the level `_zrt_tile!` only reached after its rewrite. The hand-folded variant (negate the two panel
# vectors once per t, the two accumulators once per j) was written, proved correct over 75 (s, nrhs)
# cells, and compiles to a BYTE-IDENTICAL histogram; its A/B was correspondingly null at all six sizes.
# THE RULE, stated properly: a negated broadcast costs extra only when it is used ONCE. Reverted.
# LOW mirrors the substitution direction: rows solved top-down, the accumulate reads the already-solved rows
# ABOVE the slab (t < r0, i.e. A[r0+i, t] is strictly lower), and the triangle visits j = 0 → MR-1 updating
# rows i > j. Every address expression is shared with the upper arm; only ranges and order flip.
@generated function _zgt_slab!(
        ::Val{MR}, ::Val{LOW}, pr::Ptr{Float64}, pim::Ptr{Float64}, pA::Ptr{Float64}, lda::Int,
        rc::Ptr{Float64}, r0::Int, kc::Int
    ) where {MR, LOW}
    sz = sizeof(Float64); NR = _ZGT_NR; V = Vec{_ZGT_W, Float64}
    ar(i) = Symbol(:ar, i); ai(i) = Symbol(:ai, i)
    ld = [
        quote
            $(ar(i)) = vload($V, pr + ($i + r0) * $NR * $sz)
            $(ai(i)) = vload($V, pim + ($i + r0) * $NR * $sz)
        end for i in 0:(MR - 1)
    ]
    # row i -= U[r0+i, t] · P[t, :]  (complex, split planes)
    acc = [
        quote
            ur = unsafe_load(pAt, 2 * (r0 + $i) + 1); ui = unsafe_load(pAt, 2 * (r0 + $i) + 2)
            $(ar(i)) = muladd($V(ui), pm, muladd($V(-ur), pv, $(ar(i))))
            $(ai(i)) = muladd($V(-ui), pv, muladd($V(-ur), pm, $(ai(i))))
        end for i in 0:(MR - 1)
    ]
    tri = map(LOW ? (0:(MR - 1)) : ((MR - 1):-1:0)) do j
        upd = [
            quote
                ur = unsafe_load(pAj, 2 * (r0 + $i) + 1); ui = unsafe_load(pAj, 2 * (r0 + $i) + 2)
                $(ar(i)) = muladd($V(ui), $(ai(j)), muladd($V(-ur), $(ar(j)), $(ar(i))))
                $(ai(i)) = muladd($V(-ui), $(ar(j)), muladd($V(-ur), $(ai(j)), $(ai(i))))
            end for i in (LOW ? ((j + 1):(MR - 1)) : (0:(j - 1)))
        ]
        return quote
            rr = unsafe_load(rc, 2 * (r0 + $j) + 1); ri = unsafe_load(rc, 2 * (r0 + $j) + 2)
            nr = $(ar(j)) * $V(rr) - $(ai(j)) * $V(ri)
            ni = $(ar(j)) * $V(ri) + $(ai(j)) * $V(rr)
            $(ar(j)) = nr; $(ai(j)) = ni
            pAj = pA + (r0 + $j) * lda * 2 * $sz
            $(upd...)
        end
    end
    st = [
        quote
            vstore($(ar(i)), pr + ($i + r0) * $NR * $sz)
            vstore($(ai(i)), pim + ($i + r0) * $NR * $sz)
        end for i in 0:(MR - 1)
    ]
    tloop = LOW ? :(0:(r0 - 1)) : :((r0 + $MR):(kc - 1))    # the already-solved rows
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(ld...)
            for t in $tloop
                pv = vload($V, pr + t * $NR * $sz); pm = vload($V, pim + t * $NR * $sz)
                pAt = pA + t * lda * 2 * $sz
                $(acc...)
            end
            $(tri...)
            $(st...)
        end
        return nothing
    end
end

# Driver: one NR-wide column stripe at a time; pack → slabs bottom-up → unpack.
function _trsm_cgt_L!(::Val{LOW}, unit::Bool, k::Int, A, B) where {LOW}
    nrhs = size(B, 2); csz = sizeof(ComplexF64); sz = sizeof(Float64)
    NR = _ZGT_NR; MR = _ZGT_MR
    lda = stride(A, 2); ldb = stride(B, 2)
    # ESCAPE AUDIT (@scope arn): `buf` never leaves this block, and never leaves this FUNCTION — the only
    # thing derived from it is the raw `pr`/`pim`/`rc` pointer triple, handed to `_zgt_pack!`,
    # `_zgt_slab!` and `_zgt_unpack!`, all of which load/store through it and return. No callee stores a
    # pointer, and nothing borrowed is written into `B` except the solved values. Borrowed ONCE at the
    # routine's entry, above the `while jc < nrhs` stripe loop — the length is loop-invariant.
    @leafscope arn begin      # inlines a SIMD kernel — see `_trsm_fused_L!`
        buf = borrow!(arn, Float64, 2 * k * NR + 2 * k)
        GC.@preserve A B buf begin
            pA = Ptr{Float64}(pointer(A)); pB = Ptr{Float64}(pointer(B))
            pr = pointer(buf); pim = pr + k * NR * sz; rc = pim + k * NR * sz
            @inbounds for j in 0:(k - 1)
                z = unit ? one(ComplexF64) : _crecip(unsafe_load(Ptr{ComplexF64}(pA), j * lda + j + 1))
                unsafe_store!(rc, real(z), 2j + 1); unsafe_store!(rc, imag(z), 2j + 2)
            end
            # Ragged rows sit at the END the substitution finishes on — the TOP for upper (slabs walk up from
            # row k-MR), the BOTTOM for lower (slabs walk down from row 0) — so k mod W is left over at one
            # end either way. Anchoring the transpose blocks to the opposite end keeps ONE ragged region.
            rlo = k % _ZGT_W
            jc = 0
            while jc < nrhs
                wid = min(NR, nrhs - jc)
                pB0 = pB + jc * ldb * csz
                nv = wid == NR ? k - rlo : 0                 # rows packed by W×W blocks (ragged stripe → none)
                b0 = LOW ? 0 : k - nv                        # first block row
                s0 = LOW ? nv : 0; s1 = LOW ? k - 1 : k - nv - 1   # scalar-packed rows
                @inbounds for i0 in b0:_ZGT_W:(b0 + nv - 1)
                    _zgt_pack!(pr, pim, pB0, ldb * csz, i0)
                end
                @inbounds for v in 0:(wid - 1)               # scalar pack for the ragged rows / ragged stripe
                    sc = pB0 + v * ldb * csz
                    for i in s0:s1
                        unsafe_store!(pr + (i * NR + v) * sz, unsafe_load(sc, 2i + 1))
                        unsafe_store!(pim + (i * NR + v) * sz, unsafe_load(sc, 2i + 2))
                    end
                end
                @inbounds for v in wid:(NR - 1), i in 0:(k - 1)   # zero-pad the unused lanes of a short stripe
                    unsafe_store!(pr + (i * NR + v) * sz, 0.0)
                    unsafe_store!(pim + (i * NR + v) * sz, 0.0)
                end
                if LOW
                    r0 = 0
                    while r0 + MR <= k
                        _zgt_slab!(Val(_ZGT_MR), Val(true), pr, pim, pA, lda, rc, r0, k)
                        r0 += MR
                    end
                    @inbounds for r in r0:(k - 1)            # ragged bottom rows, one at a time
                        _zgt_slab!(Val(1), Val(true), pr, pim, pA, lda, rc, r, k)
                    end
                else
                    r0 = k - MR
                    while r0 >= 0
                        _zgt_slab!(Val(_ZGT_MR), Val(false), pr, pim, pA, lda, rc, r0, k)
                        r0 -= MR
                    end
                    @inbounds for r in (r0 + MR - 1):-1:0    # ragged top rows, one at a time (Val(1) is literal)
                        _zgt_slab!(Val(1), Val(false), pr, pim, pA, lda, rc, r, k)
                    end
                end
                @inbounds for i0 in b0:_ZGT_W:(b0 + nv - 1)
                    _zgt_unpack!(pr, pim, pB0, ldb * csz, i0)
                end
                @inbounds for v in 0:(wid - 1)
                    dc = pB0 + v * ldb * csz
                    for i in s0:s1
                        unsafe_store!(dc, unsafe_load(pr + (i * NR + v) * sz), 2i + 1)
                        unsafe_store!(dc, unsafe_load(pim + (i * NR + v) * sz), 2i + 2)
                    end
                end
                jc += NR
            end
        end
    end                                          # @scope arn
    return B
end
# ── LOWER no-trans: the same leaf, native (`Val(true)`) ────────────────────────────────────────────────
# zgetrf's blocked panel update is side-L LOWER UNIT (`U12 = L11⁻¹ A12`), and before 16639486 it fell to
# `_trsm_cmplx_dLN!` at 2.55–3.10× AOCL's time (k=32, m=4..68). 16639486 routed it here by index reversal
# (copy L reversed into a k×k scratch, reverse B's rows, upper leaf, reverse back); the native mirror
# replaced that. Paired A/B, Zen4, on the pre-deletion tree that held both arms (the probe
# `bench/probes/zgetrf_trsm_lower_native.jl` needs the wrapper back to re-run): native/wrapper 0.784 /
# 0.779 / 0.779 at 32×18/36/68, zgetrf 0.961 @128, 0.968 @256. Safety is tested, not argued: the lower
# arm on an A whose strictly-upper part (and unit diagonal) is NaN returns a finite, correct result.

# Eligibility: ComplexF64 only (the plane split rides the f64 W×W transpose), unit-stride A and B,
# upper + no-trans (the substitution direction the slab hardcodes), and k within the L1 stripe bound.
# BOTH eltypes are checked. Gating on `eltype(B)` alone is a memory-safety hole, not a typo: the leaf
# does `Ptr{Float64}(pointer(A))` and strides A by 16 bytes/element, so a Float64 (or ComplexF32) A with
# a ComplexF64 B reads ~2× past A's allocation and returns NaN. Reachable only from the native Mode-2
# API — LBT callers always match eltypes — which is exactly why no test caught it (found by adversarial
# review, 2026-08-02, with a verified reproducer). The sibling direct paths had the same hole; see the
# matching guards on _trsm_cmplx_dLN!/_dRN!/_dRC!.
@inline _cgt_ok(A, B) = _ZGT_ON && eltype(B) === ComplexF64 && eltype(A) === ComplexF64 &&
    _strided1(A) && _strided1(B) && stride(A, 2) >= size(A, 1)

# B := A⁻ᵀ·B or A⁻ᴴ·B (`cj`), ComplexF64, side 'L'. op(A)'s triangle is copied into an arena block, where
# it is a triangle of the other kind, and the register-tiled leaf of the plain solve runs on the copy.
function _trsm_cgt_T!(up::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    @scope arn begin
        M = borrow!(arn, eltype(B), k, k)
        _mat_tri!(M, A, k, up, true, unit)
        cj && conj!(M)
        up ? _trsm_cgt_L!(Val(true), unit, k, M, B) : _trsm_cgt_L!(Val(false), unit, k, M, B)
    end
    return B
end

# n above which trsm-L inverts (trtri) + K-TRIM trmm-on-inverse. At/below it (N case), the direct j-outer
# solve above; the trtri overhead + extra flops sank small/mid-n. Per-box knob.
# 64 IS NOT THE ztrsmR@100 GAP — measured, so don't spend the knob on it. Zen3 2026-08-28, PB/AOCL,
# 8 rounds, ABBA: forcing 256 (which routes n=100 to the direct base instead of trtri+trmm) gave 0.907
# against 0.913 for the shipped 64 — no gain, marginally worse. ztrsmR@100 misses on AOCL (vs_OB is
# 1.16), so the deficit is inside the path, not in the choice of path.
# NOTE the grade of that evidence: Zen3's llama-server went active mid-sweep and the contention guard
# refused two of the six runs. The four that completed passed both entry and exit checks, so the A/B is
# sound as SCREENING, but a near-parity re-test wants a quiet box.
# PDM: Literal — trtri overhead plus extra flops sink small/mid n, so the direct path stops here. | tune: candidate
const _CTRSM_DIRECT_MAX = @load_preference("ctrsm_direct_max", 64)::Int
# CLAMPED TO THE RECIPROCAL BUFFER'S CAPACITY, and that clamp is load-bearing, not defensive.
# `_trsm_cmplx_dLN!` fills `_trsv_rcpbuf(T)` — a FIXED 512-element global (level2.jl:3788) — with
# `rcp[j]` for `j in 1:k` under `@inbounds`, and every caller of that routine gates only on
# `k <= _fh_ctrsm_direct_max()`. That value comes from the `ctrsm_direct_max` preference (default 64,
# declared above) OR a `PUREBLAS_FORCE_ctrsm_direct_max` env override, and NEITHER is range-checked
# (`_force_knob` is a bare `tryparse(Int, …)`). knobs.md marks the knob `tune: candidate`, i.e. the
# expected workflow — so pinning it above 512 would write past the end of a module global with bounds
# checking compiled away. Safe at the shipped default (64); this makes it safe at any pin.
# Same class as the `_EXPINT[7]` overflow that test/expint_lint.jl was written for, except this WRITES.
# Clamping here rather than at the fill site is deliberate: `_dLN_panel!` reads `rcp[j]`
# unconditionally, so a skipped fill would feed it stale reciprocals. Over the cap the direct path is
# simply not taken and the trtri path handles it, which is correct at any k.
@inline _fh_ctrsm_direct_max() =
    min(
    let f = _FKR_ctrsm_direct_max[]
        f >= 0 ? f : _CTRSM_DIRECT_MAX
    end, length(_TRSV_RCP64())
)
# Complex trsm-L recursion base for NARROW B (nrhs ≤ _CTRSM_NCUT): blocks > this SPLIT (row-halve + gemm
# off-diagonal update, OB's structure); ≤ this bottom out in a small j-outer base. Monolithic j-outer caps
# ~0.85 at n=128; recursing into small bases + gemm subtracts recovers the blocking (rec=64 → 0.91).
# Wide B keeps the trtri-on-inverse base (_TRMM_BASE) — its invert is amortized by the big gemm. Per-box knob.
# PDM: Literal — recursion cut for complex trsm side-L; per-box. | tune: candidate
# `min(…, _L3_NB)`: same clamp and same reason as `_SYRK_DBASE` below — this knob bounds `k` at the
# complex trmm/trsm bases, which slice `view(M, 1:k, 1:k)` out of the FIXED `_L3_NB × _L3_NB` `diag`
# borrow. `_L3_NB` is a preference too and can be as low as 16, so the two can cross without the clamp.
const _CTRSM_REC_L = min(@load_preference("ctrsm_rec_l", 64)::Int, _L3_NB)
@inline _fh_ctrsm_rec_l() = (f = _FKR_ctrsm_rec_l[]; f >= 0 ? min(f, _L3_NB) : _CTRSM_REC_L)
# PDM: Literal — B-width cut: at or below it, the j-outer narrow recursion wins. | tune: candidate
const _CTRSM_NCUT = @load_preference("ctrsm_ncut", 128)::Int   # B-width cut: ≤ → narrow (j-outer recursion)
@inline _fh_ctrsm_ncut() = (f = _FKR_ctrsm_ncut[]; f >= 0 ? f : _CTRSM_NCUT)
# Complex trsm K-TRIM: op(A)⁻¹ = op(A⁻¹), A⁻¹ triangular → reuse the trmm K-TRIM kernel on the inverse at
# half the flops (large-n / trans). Small-n N → direct j-outer solve (no trtri; OB's approach).
function _trsm_cmplx_small_L!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    if up && !tr && k <= _ZGT_BASE && _cgt_ok(A, B)                  # register-tiled gemmtrsm leaf
        return _trsm_cgt_L!(Val(false), unit, k, A, B)
    end
    if !tr && k <= _fh_ctrsm_direct_max() && _strided1(B) && eltype(A) === eltype(B)   # direct back-substitution
        return _trsm_cmplx_dLN!(up, unit, k, A, B)                                # (no trtri)
    end
    # ESCAPE AUDIT (@scope arn): `Vv` does not leave the block. It is `_trtri!`'s output (that call opens
    # its own nested scope for its off-block temp, bump-allocated after `Vv`, so no overlap) and then the
    # A operand of `_trmm_cmplx_packed_L!` / `_trmm_cmplx_small_L!`, which read it — through
    # `_pack_A_cmplx!` (gated on `_strided1`, true for `PtrMatrix`) and `_mat_tri!` respectively — and
    # write only into `B`. Those two borrow their own `M` inside a NESTED scope, i.e. arena bytes taken
    # AFTER `Vv`, so the inverse cannot be overwritten by the triangle they materialize; that is the
    # `trsm_tmp`-vs-`diag` field separation reproduced by construction rather than by field naming.
    T = eltype(B)
    @scope arn begin
        Vv = borrow!(arn, T, k, k)                                   # EXACT k×k
        _trtri!(Vv, A, k, up, unit)                                  # Vv = A⁻¹ (as-stored, non-conj)
        (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_L!(up, tr, cj, false, k, Vv, B) :
            _trmm_cmplx_small_L!(up, tr, cj, false, k, Vv, B)
    end
    return B
end
# Direct complex side-R column-substitution base (no trtri): X·op(A)=B in place, !tr (⟹ !cj), unit or
# non-unit, A k×k upper/lower. Ascending columns when up (up≠tr, tr=false). The side-R mirror of
# _trsm_cmplx_dLN! and the complex sibling of _trsm_dense_R! (same loop, complex SIMD kernels). Beats OB
# for k≤64 (trtri-free) where the invert+trmm base's trtri is 40–66% exposed overhead (measured, Zen3).
function _trsm_cmplx_dRN!(up::Bool, unit::Bool, k::Int, A, B)
    m = size(B, 1); T = eltype(B); csz = sizeof(T); ldb = stride(B, 2); lda = stride(A, 2)
    GC.@preserve A B begin
        pB = pointer(B); pA = Ptr{T}(pointer(A))
        @inbounds for j in (up ? (1:k) : (k:-1:1))
            pj = pB + (j - 1) * ldb * csz
            for i in (up ? (1:(j - 1)) : ((j + 1):k))
                c = unsafe_load(pA, (j - 1) * lda + i)                                     # A[i,j]
                (real(c) == 0 && imag(c) == 0) ||
                    _axpy_cmplx_simd!(m, -real(c), -imag(c), pB + (i - 1) * ldb * csz, pj)  # X[:,j] -= A[i,j]·X[:,i]
            end
            unit || (r = _crecip(unsafe_load(pA, (j - 1) * lda + j)); _scal_cmplx_simd!(m, real(r), imag(r), pj))
        end
    end
    return B
end
# Direct complex side-R column-substitution base for transA='C' (no trtri): X·Aᴴ = B in place. Conjugate-
# transpose sibling of _trsm_cmplx_dRN!: coef(i,j)=conj(A[j,i]) (row j of A, conjugated), diagonal
# 1/conj(A[j,j]); order is up≠tr with tr=true ⇒ up ? descending : ascending (mirror of _trsm_right_base!).
# Fixes the ztrsmR-C collapse (0.53–0.88 at all n) that the trtri+K-TRIM base caused — the exact path
# zpotrf lower recurses through (side='R', transA='C'), so it was dragging zpotrf n≥128.
function _trsm_cmplx_dRC!(up::Bool, unit::Bool, k::Int, A, B)
    m = size(B, 1); T = eltype(B); csz = sizeof(T); ldb = stride(B, 2); lda = stride(A, 2)
    GC.@preserve A B begin
        pB = pointer(B); pA = Ptr{T}(pointer(A))
        @inbounds for j in (up ? (k:-1:1) : (1:k))
            pj = pB + (j - 1) * ldb * csz
            for i in (up ? ((j + 1):k) : (1:(j - 1)))
                c = conj(unsafe_load(pA, (i - 1) * lda + j))                                # conj(A[j,i])
                (real(c) == 0 && imag(c) == 0) ||
                    _axpy_cmplx_simd!(m, -real(c), -imag(c), pB + (i - 1) * ldb * csz, pj)   # X[:,j] -= conj(A[j,i])·X[:,i]
            end
            unit || (r = _crecip(conj(unsafe_load(pA, (j - 1) * lda + j))); _scal_cmplx_simd!(m, real(r), imag(r), pj))
        end
    end
    return B
end
# ===== Complex trsm side-R register tile (X·U = B, upper, no-trans) — lanes are ROWS OF B =====
#
# The side-R twin of the `_trsm_cgt_L!` problem, with a strictly easier answer. `_trsm_cmplx_dRN!` issues
# one full-length `_axpy_cmplx_simd!` per (i,j) pair, so B's columns are re-read k times with no row
# blocking — BLAS-2 traffic again.
#
# Side-R's independent problems are the ROWS of B, and rows are CONTIGUOUS within a column, so putting
# them in SIMD lanes needs NO transpose pack (the side-L leaf pays for one only because its independent
# axis is the columns). A W-row × NC-column tile of B sits in registers; the already-solved columns of
# that same tile are the operands of the in-register triangle, so the diagonal block costs zero memory
# traffic. Registers: 2·NC accumulators + 2 (xv, xw), all Vec{2W}.
#
# Measured Zen4 vs AOCL (GFlop/s, m=k, freq-locked): k=16 19.9/14.5, k=32 28.1/24.0, k=48 31.4/29.0,
# k=64 31.8/31.9, k=96 32.4/35.4 — beats dRN (16.4 / 21.6 / 25.4 / 29.0 / 30.0) at every size and AOCL
# through k=48. It is deliberately a BASE, not the whole solve: run monolithically it plateaus at ~32 GF
# for every k (measured flat 32.1–32.3 from n=256 to n=1024 against AOCL's 42) because the i-loop
# re-reads solved columns at ldb stride and the panel leaves cache. The existing `_trsm_right!`
# recursion + `_gemm_subR!` already solves that; this only replaces the leaf it bottoms out in.
#
# NC — Derive. Per row-block the trailing muladds are NC-INDEPENDENT (≈k²), while the panel re-reads fall
# as k²/(2·NC) loads and the in-register triangle grows as k·(NC-1) fmas. Balancing the two marginal
# costs gives NC ≈ √(KC·F/2L) ≈ √(KC/2) for a machine issuing ~2 fma and ~2–3 loads per cycle — which
# predicts 4 at k=32 and ~8 at k=128, matching where each measured best. Evaluated at the base size and
# bounded by the register file (2·NC + 2 vectors must fit).
# NC must also DIVIDE the base, or every base invocation leaves a ragged column tail that costs an extra
# `_gemm_core!` plus a `dRN` call. Rounding √(KC/2) down to a power of two does both jobs at once, since
# the recursion halves and the base is a power of two: √(64/2)=5.66 → 4, which divides 32/64/128 exactly.
# Measured: the un-rounded 5 left a 4-column tail per call and regressed ztrsmR@512 0.979→0.965 (spread
# 0.001, so 14× the noise) while helping the sizes whose base call happened to divide evenly.
# (the register count is spelled out rather than reusing `_GT_NREG`, which this file defines further down)
# PDM: Derived — formula over detected consts: `prevpow(2, √(KC/2))` from the load-vs-fma balance at the base size, clamped by the register file `(nreg - 4) ÷ 2`
const _ZRT_NC = @load_preference(
    "ztrsm_zrt_nc",
    clamp(prevpow(2, max(2, isqrt(_fh_ctrsm_rec_l() ÷ 2))), 2, ((_SIMD_BYTES >= 64 ? 32 : 16) - 4) ÷ 2)
)::Int
const _ZRT_SWP = Val(ntuple(l -> (l - 1) ⊻ 1, Val(2 * _ZGT_W)))
const _ZRT_NEG = Vec{2 * _ZGT_W, Float64}(ntuple(l -> isodd(l) ? -1.0 : 1.0, Val(2 * _ZGT_W)))
# Per-REAL-lane complex row index (1,1,2,2,…,W,W) — the `clane` idiom. A CONST because building it
# inside the @generated body would put a closure in the generator, which Julia rejects as impure.
const _ZRT_CLANE = Vec(ntuple(l -> (l + 1) >> 1, Val(2 * _ZGT_W)))
@inline _zrt_nswap(v) = shufflevector(v, _ZRT_SWP) * _ZRT_NEG      # [-im, re, -im, re, …]

# Rows r0..r0+W-1 of the NC-column block at jb: fold in every solved column i<jb (one B load shared by
# all NC columns), then substitute the NC×NC triangle entirely in register.
# SIGN PLACEMENT (`FOLD`) — where the update's minus sign lives, and it is worth 2/3 of the loop body.
# The subtraction needs one negation per (i, t) coefficient pair OR one per i-step, and those are not
# the same instruction count. Writing it on the scalar coefficient (`V2(-cr)`, FOLD=false) makes LLVM
# emit vmovsd + vxorpd + vbroadcastsd per coefficient — 96 instructions per unrolled-by-4 iteration
# against 64 useful vfmadd231pd — because an `fneg` between the load and the splat blocks BOTH the
# vfnmadd opcode and AVX-512's embedded broadcast `(mem){1to8}`. Negating the B vector once instead
# (FOLD=true) leaves the coefficients as bare loads that can fold straight into the FMA. It is exact,
# not an approximation: `_zrt_nswap(-v) == -_zrt_nswap(v)` since nswap is a shuffle times a constant,
# so xw needs no separate treatment, and the triangle gets the same rewrite via one `nv = -acc(t)`.
# MSK=true is the ragged-ROW variant. Those rows used to fall into `_trsm_cmplx_dRN!` — the per-column
# BLAS-2 path this very leaf exists to replace — and that, not the column tail, is what cost ztrsmR its
# n=50/100 cells. Measured Zen4, m=k, PB-only GFlop/s: k=52 and k=100 have NO column tail at all and
# still read 24.4 and 33.7 against 35.7 (k=48) and 39.8 (k=104), i.e. -30% and -15% from the row tail
# alone. Lanes here are ROWS of B, so the tail is the SAME kernel under a mask rather than a different
# algorithm. Inactive lanes are never accessed, so a masked load cannot run past the end of a column
# (the property `directb-masked-oob-guardpage` requires of any direct-read microkernel).
# `nact` = active COMPLEX rows; the mask is per REAL lane, hence the (l+1)>>1 `clane` form from
# simd_kernels.jl (1,1,2,2,…,W,W).
@generated function _zrt_tile!(
        ::Val{NC}, ::Val{FOLD}, ::Val{MSK}, pB::Ptr{Float64}, ldb::Int, pA::Ptr{Float64}, lda::Int,
        rc::Ptr{Float64}, r0::Int, jb::Int, nact::Int
    ) where {NC, FOLD, MSK}
    sz = sizeof(Float64); V2 = Vec{2 * _ZGT_W, Float64}
    a(t) = Symbol(:acc, t)
    mskdef = MSK ? :(msk = _ZRT_CLANE <= nact) : nothing
    ld = [
        MSK ? :($(a(t)) = vload($V2, pB + ((jb + $t) * ldb + r0) * 2 * $sz, msk)) :
            :($(a(t)) = vload($V2, pB + ((jb + $t) * ldb + r0) * 2 * $sz)) for t in 0:(NC - 1)
    ]
    upd = [
        quote
            cr = unsafe_load(pAi, 2 * (jb + $t) * lda + 1); ci = unsafe_load(pAi, 2 * (jb + $t) * lda + 2)
            $(a(t)) = $(
                FOLD ? :(muladd($V2(cr), xv, muladd($V2(ci), xw, $(a(t))))) :
                    :(muladd($V2(-cr), xv, muladd($V2(-ci), xw, $(a(t)))))
            )
        end for t in 0:(NC - 1)
    ]
    tri = map(0:(NC - 1)) do t
        src = FOLD ? :nv : a(t)                                  # the operand the feed multiplies by
        feed = [
            quote
                cr = unsafe_load(pAt, 2 * (jb + $u) * lda + 1); ci = unsafe_load(pAt, 2 * (jb + $u) * lda + 2)
                $(a(u)) = $(
                    FOLD ? :(muladd($V2(cr), $src, muladd($V2(ci), sw, $(a(u))))) :
                        :(muladd($V2(-cr), $src, muladd($V2(-ci), sw, $(a(u)))))
                )
            end for u in (t + 1):(NC - 1)
        ]
        return quote
            rr = unsafe_load(rc, 2 * (jb + $t) + 1); ri = unsafe_load(rc, 2 * (jb + $t) + 2)
            $(a(t)) = $V2(rr) * $(a(t)) + $V2(ri) * _zrt_nswap($(a(t)))
            $(FOLD ? :(nv = -$(a(t))) : nothing)
            sw = _zrt_nswap($src)
            pAt = pA + (jb + $t) * 2 * $sz                       # &A[jb+t+1, 1]; walk columns by lda
            $(feed...)
        end
    end
    st = [
        MSK ? :(vstore($(a(t)), pB + ((jb + $t) * ldb + r0) * 2 * $sz, msk)) :
            :(vstore($(a(t)), pB + ((jb + $t) * ldb + r0) * 2 * $sz)) for t in 0:(NC - 1)
    ]
    # NOTE: built here as plain conditionals, NOT via a helper function. Calling a module-level
    # function from inside a @generated body trips "The function body AST ... is not pure".
    xvld = MSK ? :(vload($V2, pB + (i * ldb + r0) * 2 * $sz, msk)) :
        :(vload($V2, pB + (i * ldb + r0) * 2 * $sz))
    xvex = FOLD ? :(-$xvld) : xvld
    return quote
        $(Expr(:meta, :inline))
        @inbounds begin
            $(mskdef)
            $(ld...)
            for i in 0:(jb - 1)
                xv = $(xvex)
                xw = _zrt_nswap(xv)
                pAi = pA + i * 2 * $sz                           # &A[i+1, 1]
                $(upd...)
            end
            $(tri...)
            $(st...)
        end
        return nothing
    end
end

# One column group: every full row block, then the ragged rows under a mask. Split out so the NC ladder
# below can reuse it at NC, 2 and 1 without three copies of the row loop.
@inline function _zrt_colgroup!(
        ::Val{NCv}, ::Val{FOLD}, pB::Ptr{Float64}, ldb::Int, pA::Ptr{Float64}, lda::Int,
        prc::Ptr{Float64}, jb::Int, m::Int, mb::Int, W::Int
    ) where {NCv, FOLD}
    for r0 in 0:W:(mb - 1)
        _zrt_tile!(Val(NCv), Val(FOLD), Val(false), pB, ldb, pA, lda, prc, r0, jb, W)
    end
    mb < m && _zrt_tile!(Val(NCv), Val(FOLD), Val(true), pB, ldb, pA, lda, prc, mb, jb, m - mb)
    return nothing
end

# The COLUMN ladder: NC-wide groups while they fit, then 2, then 1 — no `gemm_core!` + `dRN` tail.
# A tile at column offset `jb` already subtracts EVERY previously solved column (its `for i in 0:(jb-1)`
# loop), so a narrower tile at the tail does the trailing gemm's work AND the solve, in this kernel
# rather than in two BLAS-2-ish calls. That is why the ladder REPLACES the old tail instead of
# optimising it.
# MEASURED Zen4 (m=k, PB-only GFlop/s), and it is a SMALLER win than the row tail was:
#   n=50  29.58 -> 31.23  (+5.6%)     n=100  36.81 -> 38.13  (+3.6%)
#   n=52  33.08 -> 33.08  (unchanged — it has no column tail, so this is the control)
#   clean sizes unchanged: 48 35.58, 56 36.16, 96 40.56, 104 39.91, 128 41.85, 256 46.55
# n=50 is still ~12% under its clean neighbour (31.23 vs 35.58 at n=48), so the column tail was NOT
# the whole of the residual and something else remains at that size. Full progression there:
# 23.11 (original) -> 29.58 (masked row tail) -> 31.23 (this ladder), i.e. +35% total.
@inline function _zrt_sweep!(::Val{FOLD}, pB, ldb, pA, lda, prc, k, m, mb, W, NC) where {FOLD}
    jb = 0
    while jb + NC <= k
        _zrt_colgroup!(Val(NC), Val(FOLD), pB, ldb, pA, lda, prc, jb, m, mb, W); jb += NC
    end
    while jb + 2 <= k
        _zrt_colgroup!(Val(2), Val(FOLD), pB, ldb, pA, lda, prc, jb, m, mb, W); jb += 2
    end
    while jb < k
        _zrt_colgroup!(Val(1), Val(FOLD), pB, ldb, pA, lda, prc, jb, m, mb, W); jb += 1
    end
    return nothing
end

function _trsm_zrt_R!(unit::Bool, k::Int, A, B)
    m = size(B, 1); W = _ZGT_W
    lda = stride(A, 2); ldb = stride(B, 2)
    mb = (m ÷ W) * W                         # rows covered by full vector blocks
    # ESCAPE AUDIT (@scope arn): `rc` holds only the k reciprocal diagonal entries. It is read as the raw
    # `prc` pointer by `_zrt_sweep!` → `_zrt_colgroup!` → `_zrt_tile!`, which load from it and store into
    # B; none of them keeps the pointer, and nothing borrowed reaches `B` except solved values. One
    # borrow at the routine's entry, above every loop.
    @scope arn begin
        rc = borrow!(arn, Float64, 2 * k)
        GC.@preserve A B rc begin
            pA = Ptr{Float64}(pointer(A)); pB = Ptr{Float64}(pointer(B)); prc = pointer(rc)
            @inbounds for j in 0:(k - 1)
                z = unit ? one(ComplexF64) : _crecip(unsafe_load(Ptr{ComplexF64}(pA), j * lda + j + 1))
                unsafe_store!(prc, real(z), 2j + 1); unsafe_store!(prc, imag(z), 2j + 2)
            end
            # `Val(!_EXPFLAG[_EXP14])` — the fold SHIPS ON; the flag is INVERTED so the old scalar-negate
            # arm stays A/B-able in-process on a fleet box (see the _EXP14 registry note).
            # The ragged ROW block (m % W rows) rides the SAME tile under a mask — see `_zrt_tile!`.
            if _EXPFLAG[_EXP14]
                _zrt_sweep!(Val(false), pB, ldb, pA, lda, prc, k, m, mb, W, _ZRT_NC)
            else
                _zrt_sweep!(Val(true), pB, ldb, pA, lda, prc, k, m, mb, W, _ZRT_NC)
            end
        end
    end                                      # @scope arn
    return B
end

function _trsm_cmplx_small_R!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    if up && !tr && _cgt_ok(A, B) && size(B, 1) >= _ZGT_W          # register tile (lanes = rows of B)
        return _trsm_zrt_R!(unit, k, A, B)
    end
    # `eltype(A) === eltype(B)` guards the same memory-safety hole documented on `_cgt_ok`: these bases
    # do `Ptr{eltype(B)}(pointer(A))`, so a mismatched A is read at the wrong element width and runs off
    # its allocation. Mismatched eltypes fall through to the generic path, which handles them correctly.
    if !tr && k <= _fh_ctrsm_direct_max() && _strided1(B) && eltype(A) === eltype(B)   # transA='N' direct
        return _trsm_cmplx_dRN!(up, unit, k, A, B)                               # column-substitution
    elseif tr && cj && k <= _fh_ctrsm_direct_max() && _strided1(B) && eltype(A) === eltype(B)  # transA='C'
        return _trsm_cmplx_dRC!(up, unit, k, A, B)                                        # direct, no trtri
    end
    # ESCAPE AUDIT (@scope arn): mirror of `_trsm_cmplx_small_L!` above. `Vv` is `_trtri!`'s output and
    # then the coefficient operand of `_trmm_cmplx_packed_R!` / `_trmm_cmplx_small_R!`, both of which only
    # read it (the packed side-R variant packs op(A) straight from it, `_strided1`-gated, and `PtrMatrix`
    # answers true) and write into `B`. `_trmm_cmplx_small_R!`'s own `M` is a NESTED borrow taken after
    # `Vv`, so it cannot overlap the inverse it is reading.
    T = eltype(B)
    @scope arn begin
        Vv = borrow!(arn, T, k, k)                                   # EXACT k×k
        _trtri!(Vv, A, k, up, unit)
        (_CTRMM_PACK && k >= _fh_ctrmm_pack_min()) ? _trmm_cmplx_packed_R!(up, tr, cj, false, k, Vv, B) :
            _trmm_cmplx_small_R!(up, tr, cj, false, k, Vv, B)
    end
    return B
end

# ===== Fused gemmtrsm (side-L, upper, no-trans) — BLIS/AOCL-style diagonal-block leaf =====
# Replaces the invL 2×-flop leaf for the trsm gate shape (solve U·X=B, U upper k×k, B k×n wide).
# Design (Fable + BLIS bli_dgemmtrsm_u): RHS columns → SIMD lanes; per MR-row slab, accumulate the
# trailing gemm (rows below, already solved) over ALL rows below, then an in-register MR×MR back-
# substitution with pre-inverted diagonal. Beats invL (1× flop vs 2×) and the old serial epilogue
# (MR-granular chain of NR-wide vector steps + full-k amortization hides the substitution latency).
# The KC×NR column-stripe of B is packed ROW-MAJOR into P (row i at Pp+i·NR, NR contiguous = NRV
# vectors); U is read column-major directly (scalar broadcasts; KC×KC block is L2-resident).
#
# Tile geometry DERIVED from the register file (req#8): NRV column-vectors/row + MR rows so that
# MR·NRV accumulators + NRV RHS-slice + 2 broadcast/slack ≤ nreg. nreg=32(AVX-512)→8×24 f64 /8×48 f32;
# nreg=16(AVX2)→6×8. Reproduces BLIS zen4 8×24 / haswell 6×8. Preferences-overridable (fleet calib).
const _GT_NREG = _SIMD_BYTES >= 64 ? 32 : 16
# PDM: Derived — formula over detected consts: `_GT_NREG >= 32 ? 3 : 2`
const _GT_NRV = @load_preference("gemmtrsm_nrv", _GT_NREG >= 32 ? 3 : 2)::Int
# PDM: Derived — formula over detected consts: `min(8, (_GT_NREG - _GT_NRV - 2) ÷ _GT_NRV`
const _GT_MR = @load_preference("gemmtrsm_mr", min(8, (_GT_NREG - _GT_NRV - 2) ÷ _GT_NRV))::Int
const _GT_W = _vwidth(Float64)                  # fused leaf is f64-only; SIMD lanes over RHS columns
const _GT_NR = _GT_NRV * _GT_W                   # columns per stripe (SIMD-lane block width)
# The vectorized 8×8-transpose pack (contiguous B reads, po2-immune, ~5% stripe vs the scalar 15%) is
# AVX-512-f64-specific (needs W==8 lanes). On W≠8 the leaf uses the scalar pack + the orientation predicate.
const _GT_TRANSPOSE = (_GT_W == 8)
# Fused-leaf k-cutoff. The recursion feeds the largest ½-split ≤ base; a bigger leaf runs MORE of its internal
# off-diagonal at the ~35-GF leaf rate instead of the recursion's ~43-GF peak, so keep it modest. AVX-512:
# DERIVE from the P-stripe FULL-L1 residency — the KC×NR row-major P stripe is the ONLY hot streamed operand
# (the compact U is L2-resident, recips tiny), so size KC so the stripe fills L1: KC·NR·sizeof ≤ L1 ⇒ 170 on
# Zen4 (L1=32K), 256 on Zen5 (L1=48K). FLEET-VALIDATED boost-locked 2026-07-16: the old ½-L1 (⇒85) was a
# warm-micro MIS-TUNE — full-L1 nets +1.5–5.8pt on Zen4 (n=32 0.918→0.976, n≥512 +1.5–3.6pt), Zen5 INSENSITIVE
# (safe). Non-AVX-512: keep the 128 literal — Zen3/AVX2 optimum (measured; a bigger base REGRESSES it, n=256
# 0.996→0.85). req#8 Preferences-override "trsm_fused_base" still applies for calibration.
# WHERE A MATRIX COPROCESSOR EXISTS THE CEILING IS THE SPLIT'S OWN ELIGIBILITY, NOT A CACHE FIT. The
# recursion's alternative to fusing a block is to halve it and hand the off-diagonal to `_gemm_sub!`,
# whose `k ÷ 2` square operand must clear `_sme_tile_ok`'s `min >= 2 * _SME_MR` floor. So a block
# under `4 * _SME_MR` cannot produce an eligible gemm by splitting and is worth fusing, and one at or
# above it is worth splitting. Measured on an M6, Float64, side L, upper, no-trans, through `trsm!`,
# against the shipped 128 (us/call):
#
#     n          50     100     128     256     512    1024
#     base 128  5.46   27.85   54.07   244.0  1135.6   6143
#     base 112  5.41   28.80   41.84   192.0   903.9   4939
#     base  96  5.40   24.50   41.68   192.5   903.9   4983
#     base  64  5.41   24.52   41.80   191.6   906.9   4914
#
# 64 and 96 are one measurement apart and both beat 112 and 128; 64 is the one the floor derives. The
# n=50 column is flat because 50 is under the floor either way and stays fused.
# PDM: Derived — formula over detected consts on AVX-512: full-L1 residency of the KC×NR P-stripe, `_L1_BYTES ÷ (_GT_NR * sizeof)`; on SME the smallest block whose halving yields an `_sme_tile_ok`-eligible off-diagonal gemm, `4 * _SME_MR`; the remaining arm uses 128
const _TRSM_FUSED_BASE = @load_preference(
    "trsm_fused_base",
    _GT_TRANSPOSE ? max(_GT_MR, _L1_BYTES ÷ (_GT_NR * sizeof(Float64))) :
        _SME_F64 ? 4 * _SME_MR : 128
)::Int
# Lower crossover for the fused leaf: below this k the pack-U + ftrsm-buffer setup isn't amortized, so the
# scalar dense base wins on the sub-µs tiny solve. DERIVE, keyed on the SIMD width because the setup is
# _GT_W-lane transposes. Now validated on BOTH µarchs, so the req#8b debt note is discharged:
#   Zen4 (2·_GT_W = 16): fused beats dense from k=16 (k=24 15.9 vs 9.3 GF); below it dense wins
#                        (k=8 2.2 vs 1.7 GF) — the crossover sits AT the formula.
#   Zen3 (2·_GT_W =  8): direct-leaf paired A/B 2026-08-10, routing bypassed, correctness 2e-16..2e-15 —
#                        fused/dense = 0.4932 (k=8), 0.5596 (12), 0.4747 (16), 0.8726 (24), 0.8335 (32).
#                        Fused wins at EVERY k down to the formula's value, so the crossover is at or
#                        below 8 and the formula is safe (conservative if anything) on AVX2.
# Two boxes, opposite W, crossover tracking 2·_GT_W both times ⇒ physically predictable ⇒ stays DERIVE.
# No Measure tier: that is for optima that INVERT across µarchs, and this one does not.
const _TRSM_FUSED_MIN = 2 * _GT_W
# Same-process A/B switch: false ⇒ wide-B upper falls back to the invL leaf (old behaviour). Default on;
# the Ref load is negligible vs the O(n²) solve. ponytail: exists for controlled A/B; harmless in prod.
const _TRSM_FUSED_ON = Ref(true)
# When true, the AVX-512 transpose pack falls back to the alias-free column-outer scalar pack on a 4K-aliased
# ldb (see the useT note). ponytail: A/B toggle now; promote to always-on (derive from the aliasing predicate,
# no Ref) once measured to gate. Default matches shipped behaviour until validated.
# Lever 1 (default ON): the AVX-512 fused-leaf + fullpack sweeps use the fused first/last-touch-transpose
# slabs (`_gemmtrsm_u_slab_upk_fusedT!` / `_gemmtrsm_u_slab_fusedT!`) for full stripes — read own rows
# straight from B (in-register 8×8 transpose), gemm-reuse from row-major P, store to P + transposed to B —
# eliminating the standalone _fused_packP_tr!/_fused_unpackP_tr! passes (the 9.4%-of-stripe pack round-trip
# at k=128). Bit-identical to the pack path; measured strict no-regression win fleet-dev (Zen5): n=512
# 0.930→0.960, 1024 0.970→0.989, 513 0.998→1.058 vs AOCL. AVX-512-f64 (W==MR==8) only; no-op elsewhere.
# ponytail: kept as a Ref for controlled A/B (mirrors _TRSM_FUSED_ON); the read is trivial vs the O(n²) solve.
const _TRSM_FUSEDT_ON = Ref(true)

# One MR-row slab, one NR-column stripe: acc = B[slab] − U12·X21 (gemm, kk over solved rows below),
# then in-register MR×MR back-substitution (bottom-up, critical-path-first), stored back into P.
# Pp: &P at (row 0, this stripe's column) — P is the WHOLE KC×ncol row-major stripe buffer, row stride
# ldp (elements). Up: &U[0,0], ldu. rp: &recip[0]. s: slab top row. Slabs OUTER / stripes INNER in the
# driver ⇒ for a fixed slab the U reads hit the same addresses across stripes → U read L2→L1 ONCE, reused.
@inline @generated function _gemmtrsm_u_slab!(
        Pp::Ptr{T}, ldp::Int, Up::Ptr{T}, ldu::Int, rp::Ptr{T},
        s::Int, KC::Int, ::Val{MR}, ::Val{NRV}
    ) where {T, MR, NRV}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    for r in 0:(MR - 1), v in 0:(NRV - 1)
        push!(body.args, :($(Symbol(:c, r, :_, v)) = zero($V)))
    end
    inner = quote end                                     # gemm: acc[r][v] += U[s+r,kk]·P[kk][v]
    for v in 0:(NRV - 1)
        push!(inner.args, :($(Symbol(:x, v)) = vload($V, Pp + (kk * ldp + $(v * W)) * $sz)))
    end
    for r in 0:(MR - 1)
        push!(inner.args, :(u = $V(unsafe_load(Up + ((s + $r) + kk * ldu) * $sz))))
        for v in 0:(NRV - 1)
            cs = Symbol(:c, r, :_, v)
            push!(inner.args, :($cs = muladd(u, $(Symbol(:x, v)), $cs)))
        end
    end
    push!(
        body.args, :(
            for kk in UnitRange(s + $MR, KC - 1)
                $inner
            end
        )
    )
    for r in 0:(MR - 1), v in 0:(NRV - 1)                          # subtract: acc = B[s+r] − acc
        cs = Symbol(:c, r, :_, v)
        push!(body.args, :($cs = vload($V, Pp + ((s + $r) * ldp + $(v * W)) * $sz) - $cs))
    end
    for i in (MR - 1):-1:0                                     # back-substitution, critical-path-first
        push!(body.args, :(d = $V(unsafe_load(rp + (s + $i) * $sz))))
        for v in 0:(NRV - 1)
            push!(body.args, :($(Symbol(:c, i, :_, v)) = $(Symbol(:c, i, :_, v)) * d))
        end
        for j in (i - 1):-1:0
            push!(body.args, :(u = $V(unsafe_load(Up + ((s + $j) + (s + $i) * ldu) * $sz))))
            for v in 0:(NRV - 1)
                cj = Symbol(:c, j, :_, v); ci = Symbol(:c, i, :_, v)
                push!(body.args, :($cj = muladd(-u, $ci, $cj)))
            end
        end
    end
    for r in 0:(MR - 1), v in 0:(NRV - 1)
        push!(body.args, :(vstore($(Symbol(:c, r, :_, v)), Pp + ((s + $r) * ldp + $(v * W)) * $sz)))
    end
    push!(body.args, :(return nothing))
    return body
end

# Compact-U fused first/last-touch-transpose slab (Lever 1 for the SHIPPED recursion leaf). Same as
# `_gemmtrsm_u_slab!` (reads U from the compact odd-ldu panel, col-major) but reads its own MR rows
# STRAIGHT from B (in-register 8×8 transpose) for the subtract and writes solved rows to P (reuse) AND
# transposed to B (final) — no standalone pack/unpack. REQUIRES W==MR==8 (AVX-512 f64), FULL stripe.
# Body builder for the unpacked fusedT slab, shared by the runtime method below and the tiny-k `Val{NG}`
# method further down. `s`/`KC` name runtime arguments (`Symbol`) or are literals; `ldp` likewise; `ng`, if
# given, is the LITERAL gemm trip count and replaces the `s+MR : KC-1` bound with a `0:ng-1` counted loop.
# WHY the literal-`ng` form exists: `@inline` does NOT propagate into a @generated body on Julia 1.12 (kb:
# generated-inline-meta-hazard), so the runtime method survives as an `invoke` and its caller's `s`/`KC` can
# never const-propagate in. That is harmless at large KC and first-order at tiny KC, where the four slabs
# run only 0/8/16/24 gemm trips each: measured, the leaf sits 7-10x off its own FMA roofline at K=32 and
# the miss is FLAT in n, the signature of per-iteration scaffolding rather than a fixed per-call cost
# (bench/probes/trsm_leaf_shape.jl). Only the TRIP COUNT is lifted to compile time — the `s` offsets stay
# runtime address math, which is cheap and, unlike inlining the whole sweep into one function, keeps the
# 24 live accumulators inside ONE slab's register-allocation scope.
function _slab_upk_fusedT_body(
        ::Type{T}, MR::Int, NRV::Int, s, KC, ldp, ng::Union{Nothing, Int} = nothing,
        incaddr::Bool = false
    ) where {T}
    return _slab_upk_fusedT_body_1(T, MR, NRV, s, KC, ldp, ng, 0, incaddr)
end

# The core emitter. `vbase` shifts this sweep's v-columns to lane group `vbase` of the NRV·W-wide stripe:
# P and B offsets keep the FULL stripe geometry (`ldp`, and the `jc + v*W` column), so per-v and fused
# emit identical memory traffic and only the register working set differs. NOT a keyword — keywords do
# not participate in dispatch, so a `; vbase` overload would silently REPLACE the method above rather
# than sit beside it.
# Emits BOTH orders behind a runtime branch on _EXPFLAG[_EXP6]. It must be runtime: this generator
# runs at GENERATION time, so a generator-level test would bake the choice in at first specialisation
# and the A/B toggle would silently do nothing (the same trap the _EXP2 prefetch generator hit).
function _slab_upk_fusedT_body_1(
        ::Type{T}, MR::Int, NRV::Int, s, KC, ldp, ng::Union{Nothing, Int}, vbase::Int,
        incaddr::Bool = false
    ) where {T}
    # _EXP6 (subtract hoist) is NOT wired: emitting both orders behind a runtime branch doubles every
    # slab specialisation and the build did not finish in 72 minutes. If it is ever revisited, select the
    # order at GENERATION time and pay a session restart per arm instead — the runtime-toggle trick that
    # works for cheap flags does not scale to a structurally different body.
    #
    # GEMM ITERATION ROTATION — TRIED AND FALSIFIED (2026-08-11), and this one closes a whole class.
    # Slabs run bottom-up, so slab `s` sums over kk ∈ [s+MR, KC) and the FIRST MR of those are exactly the
    # rows the immediately preceding slab just wrote. FP accumulation is not reassociable, so on paper
    # every accumulator chain threads those dependent head iterations before reaching the independent
    # majority — a cross-slab dataflow fence, once per slab, 16 times per stripe at KC=128, and static
    # accounting priced the serial spine at ~4% of a stripe. Rotating the loop to emit [s+2MR, KC) first
    # and the dependent [s+MR, s+2MR) LAST should let the independent iterations issue while the previous
    # chain drains, at identical instruction count and zero extra L1 footprint.
    # Built behind a generation-time `gemmtrsm_rot` Preference (a restart per arm, per the note above).
    # NULL: n=128 18.52 vs 18.55 GF, n=256 19.48 vs 19.43, n=512 19.84 vs 19.58, n=1024 20.29 vs 20.21 —
    # all inside the ±1-2% run spread, against a ≥+2% bar at the binding cell.
    # The arm was LIVE, not dead: 1162 → 1686 instructions, 8 → 16 branches, FMA 300 → 516 (the dependent
    # tail peels and unrolls). So out-of-order execution ALREADY hides the fence, and the ~4% serial-spine
    # estimate that motivated this does not survive contact — do not re-derive a lever from it.
    # CONSEQUENCE: schedule-level ILP on this kernel is exhausted. Pairing (a second stripe) fails on L1
    # capacity, rotation (self-supplied slack) is a null, and the chain itself is order-forced. What
    # remains for n=128/256 is a formulation with a different B access, i.e. the row-lane family.
    return _slab_body_ord(T, MR, NRV, s, KC, ldp, ng, vbase, false, Symbol(""), incaddr)
end

function _slab_body_ord(
        ::Type{T}, MR::Int, NRV::Int, s, KC, ldp, ng::Union{Nothing, Int}, vbase::Int, hoist::Bool,
        pfx::Symbol = Symbol(""), incaddr::Bool = false
    ) where {T}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    # _EXP6 — SUBTRACT HOIST (miss-placement lever). Shipped order is: zero the accumulators, run the
    # gemm, THEN load B and transpose it, then back-substitute. That puts B's cold miss burst
    # immediately in front of the dependent back-substitution chain, where nothing can hide it — and
    # the bottom slab, which runs FIRST, has ng==0, so it is pure exposed latency.
    # Hoisted order issues the B loads + transpose BEFORE the gemm and seeds the accumulators with
    # -B instead of zero, flipping the gemm to c -= u*x. Identical instruction count and identical
    # register pressure (the `bc`/`br` values die into the accumulators before the gemm begins), so the
    # WARM arm must be a statistical null — that null is the built-in control for this lever.
    # Counters justify the target: at the gate working set we already fetch the compulsory ~222
    # lines/call from L3+DRAM and overlap ~91% of that latency; only a handful of EXPOSED misses remain.
    # `pfx` namespaces every local, so TWO independent slabs can be emitted into ONE body and the
    # scheduler can overlap their back-substitution chains. That is the ILP lever: measured, PB runs at
    # IPC 1.16 against AOCL's 2.20 and pays 114 ns more exposed first-touch latency, while its kernel is
    # 6.8% FASTER once pages are resident. More chains in flight is the only thing that addresses that.
    cc_(r, v) = Symbol(pfx, :c, r, :_, v)
    u_ = Symbol(pfx, :u); d_ = Symbol(pfx, :d)
    # INCREMENTAL B ADDRESSING (`incaddr`). The shipped form recomputes `(jc + c)*ldb` for each of the
    # NRV*W column constants c, on BOTH the load and the store side — with `jc` and `ldb` runtime, that is
    # a genuine integer multiply per access. Measured in the emitted code (P6, 2026-08-10): 27 `imul` and
    # 192 scalar address instructions per slab, 22.1% of the out-of-loop instruction count, which itself
    # is the 18.6% fixed cost the leaf's `1/GF = α + β/KC` fit prices. Neither the transpose (~3.2% of
    # total) nor the back-substitution (~2.8%) dominates that cost — this addressing does.
    # The columns touched are CONSECUTIVE (vbase*W .. vbase*W + NRV*W - 1), so one base pointer plus a
    # running `+= ldb*sz` replaces every one of those multiplies. Bit-identical: addressing only, the
    # arithmetic and its order are untouched.
    pbl_ = Symbol(pfx, :pbl); pbs_ = Symbol(pfx, :pbs); ldbs_ = Symbol(pfx, :ldbs)
    if incaddr
        push!(body.args, :($ldbs_ = ldb * $sz))
        push!(body.args, :($pbl_ = pB + (($s) + (jc + $(vbase * W)) * ldb) * $sz))
        push!(body.args, :($pbs_ = $pbl_))
    end
    bload_(v, l) = incaddr ? :($pbl_) :
        :(pB + (($s) + (jc + $((vbase + v) * W + l)) * ldb) * $sz)
    bstore_(v, l) = incaddr ? :($pbs_) :
        :(pB + (($s) + (jc + $((vbase + v) * W + l)) * ldb) * $sz)
    subtract = quote end
    for v in 0:(NRV - 1)
        for l in 0:(W - 1)
            push!(subtract.args, :($(Symbol(pfx, :bc, l)) = vload($V, $(bload_(v, l)))))
            incaddr && push!(subtract.args, :($pbl_ = $pbl_ + $ldbs_))
        end
        brs = Expr(:tuple, (Symbol(pfx, :br, l) for l in 0:(W - 1))...)
        push!(subtract.args, Expr(:(=), brs, :(_tr8x8($((Symbol(pfx, :bc, l) for l in 0:(W - 1))...)))))
        for r in 0:(MR - 1)
            cs = cc_(r, v)
            # hoisted: seed with B (gemm will subtract into it); shipped: acc holds Σ, so B - Σ.
            push!(subtract.args, :($cs = $(hoist ? Symbol(pfx, :br, r) : :($(Symbol(pfx, :br, r)) - $cs))))
        end
    end
    if hoist
        append!(body.args, subtract.args)                 # B first: its misses overlap the gemm below
    else
        for r in 0:(MR - 1), v in 0:(NRV - 1)
            push!(body.args, :($(cc_(r, v)) = zero($V)))
        end
    end
    inner = quote end                                     # gemm: acc[r][v] ±= U[s+r,kk]·P[kk][v]
    for v in 0:(NRV - 1)
        push!(inner.args, :($(Symbol(pfx, :x, v)) = vload($V, Pp + (kk * $ldp + $((vbase + v) * W)) * $sz)))
    end
    for r in 0:(MR - 1)
        push!(inner.args, :($u_ = $V(unsafe_load(Up + (($s + $r) + kk * ldu) * $sz))))
        for v in 0:(NRV - 1)
            cs = cc_(r, v)
            # hoisted accumulators already hold B, so the gemm SUBTRACTS; otherwise it sums and the
            # subtract step below computes B - Σ.
            push!(
                inner.args, hoist ? :($cs = muladd(-$u_, $(Symbol(pfx, :x, v)), $cs)) :
                    :($cs = muladd($u_, $(Symbol(pfx, :x, v)), $cs))
            )
        end
    end
    if isnothing(ng)
        push!(
            body.args, :(
                for kk in UnitRange($s + $MR, $KC - 1)
                    $inner
                end
            )
        )
    elseif ng > 0                                          # literal trip count; ng==0 emits no loop at all
        push!(
            body.args, :(
                for kkoff in 0:$(ng - 1)
                    kk = $s + $MR + kkoff
                    $inner
                end
            )
        )
    end
    # Shipped order: B is read AFTER the gemm, so its miss burst lands directly in front of the
    # dependent back-substitution. Hoisted order emitted this block before the gemm instead (_EXP6).
    hoist || append!(body.args, subtract.args)
    # NOT incrementalised, deliberately — MEASURED WORSE. The same trick that wins on B (below/above) was
    # applied to U here: `(s+i)*ldu` is a runtime multiply per i and the j-addresses are consecutive, so a
    # column pointer walked by ldu*sz removes them. It REGRESSED: leaf KC=128 gain fell 3.0% -> 1.5%, and
    # gate n=512 went 0.6% NEGATIVE. Cause: the pointer update is a serial dependency inserted into the
    # BACK-SUBSTITUTION, which is already the critical path — the addressing multiplies it removes were
    # off the critical path, being computed in parallel with the chain. On B the same edit is a clear win
    # because those addresses feed independent loads/stores. Do not retry without changing the chain.
    for i in (MR - 1):-1:0                                     # back-substitution, critical-path-first
        push!(body.args, :($d_ = $V(unsafe_load(rp + ($s + $i) * $sz))))
        for v in 0:(NRV - 1)
            push!(body.args, :($(cc_(i, v)) = $(cc_(i, v)) * $d_))
        end
        for j in (i - 1):-1:0
            push!(body.args, :($u_ = $V(unsafe_load(Up + (($s + $j) + ($s + $i) * ldu) * $sz))))
            for v in 0:(NRV - 1)
                cj = cc_(j, v); ci = cc_(i, v)
                push!(body.args, :($cj = muladd(-$u_, $ci, $cj)))
            end
        end
    end
    for v in 0:(NRV - 1)                                       # store: → P row-major (reuse) AND transposed → B
        for r in 0:(MR - 1)
            push!(
                body.args,
                :(vstore($(cc_(r, v)), Pp + (($s + $r) * $ldp + $((vbase + v) * W)) * $sz))
            )
        end
        ccs = Expr(:tuple, (Symbol(pfx, :cc, l) for l in 0:(W - 1))...)
        push!(body.args, Expr(:(=), ccs, :(_tr8x8($((cc_(r, v) for r in 0:(MR - 1))...)))))
        for l in 0:(W - 1)
            push!(body.args, :(vstore($(Symbol(pfx, :cc, l)), $(bstore_(v, l)))))
            incaddr && push!(body.args, :($pbs_ = $pbs_ + $ldbs_))
        end
    end
    return body
end

# PAIRED GENERAL SLAB (_EXP8) — the n=32 ILP win, generalised to any KC.
# Emits slab si of TWO independent column-stripes into ONE body (locals namespaced by prefix `a`/`b`),
# so the scheduler overlaps their back-substitution chains. Generated on (MR, NRV) ONLY — `s` and `KC`
# stay runtime — so code size is bounded and this works at every KC, unlike the Val{K}-unrolled tiny
# variant whose 16 slabs at KC=128 would explode.
# WHY IT SHOULD PAY MORE AT MID-n THAN AT n=32: the serial chain is (KC/MR) slabs x MR rows, so KC=128
# gives 128 dependent steps against n=32's 32 — four times the latency to hide, with still only one
# chain in flight today. Zen4 misses exactly there (128 0.911, 256 0.936, 512 0.961, 1024 0.984).
# Both stripes share one P of row stride 2*NRV*W: stripe A at column base 0, stripe B at NRV.
# The two stripes are ADJACENT (the stripe loop emits consecutive stripes), so one `jc` plus a column
# base of 0 and NRV addresses both — for B *and* for P. Passing two independent jc values would need
# vbase to shift P only, which it does not: vbase shifts both.
@inline @generated function _gemmtrsm_u_slab_pair!(
        Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int,
        Up::Ptr{T}, ldu::Int, rp::Ptr{T}, s::Int, KC::Int, ::Val{MR}, ::Val{NRV}
    ) where {T, MR, NRV}
    W = _vwidth(T)
    (W == 8 && MR == 8) ||
        return :(throw(AssertionError("paired fusedT slab requires W==MR==8 (AVX-512 f64)")))
    ldp = 2 * NRV * W                                    # shared P: stripe A [0,NRV*W), stripe B [NRV*W,ldp)
    body = quote end
    append!(body.args, _slab_body_ord(T, MR, NRV, :s, :KC, ldp, nothing, 0, false, :a).args)
    append!(body.args, _slab_body_ord(T, MR, NRV, :s, :KC, ldp, nothing, NRV, false, :b).args)
    push!(body.args, :(return nothing))
    return body
end

@inline @generated function _gemmtrsm_u_slab_upk_fusedT!(
        Pp::Ptr{T}, ldp::Int, pB::Ptr{T}, ldb::Int,
        jc::Int, Up::Ptr{T}, ldu::Int, rp::Ptr{T}, s::Int, KC::Int, ::Val{MR}, ::Val{NRV}, ::Val{ADDR}
    ) where {T, MR, NRV, ADDR}
    W = _vwidth(T)
    # AVX-512-f64 (W==MR==8) only. Generate a throw-body (never an assert) for other widths so GENERATION
    # always succeeds: the driver's fusedT branch is runtime-dead off AVX-512 (gated by _GT_TRANSPOSE), but
    # StrictMode's full-inference dogfood still expands this @generated call on AVX2 — a generation-time
    # @assert there crashes CI (the W=4 runner). The throw-expr compiles cleanly and is never executed.
    (W == 8 && MR == 8) || return :(throw(AssertionError("fusedT slab requires W==MR==8 (AVX-512 f64)")))
    # `ADDR` selects the B-addressing form at GENERATION time via a TYPE PARAMETER, so each specialisation
    # emits exactly one variant. It must not be an `_EXPFLAG` read inside this generator — that would bake
    # the choice in at first specialisation and leave a silently dead A/B arm (the _EXP2 prefetch trap).
    body = _slab_upk_fusedT_body(T, MR, NRV, :s, :KC, :ldp, nothing, ADDR)
    push!(body.args, :(return nothing))
    return body
end


# Ragged bottom slab (rem<MR rows, [base,KC) → no rows below, pure solve), one NR stripe. Rare (KC not a
# multiple of MR = non-power-of-2 leaves). NRV column-vectors, runtime row count. P row stride ldp.
@inline function _gemmtrsm_u_tail!(
        Pp::Ptr{T}, ldp::Int, Up::Ptr{T}, ldu::Int, rp::Ptr{T}, base::Int,
        KC::Int, ::Val{NRV}
    ) where {T, NRV}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    @inbounds for i in (KC - 1):-1:base
        d = V(unsafe_load(rp + i * sz))
        for v in 0:(NRV - 1)
            q = Pp + (i * ldp + v * W) * sz
            ci = vload(V, q) * d; vstore(ci, q)
            for j in (i - 1):-1:base
                u = V(unsafe_load(Up + (j + i * ldu) * sz))
                qj = Pp + (j * ldp + v * W) * sz
                vstore(muladd(-u, ci, vload(V, qj)), qj)
            end
        end
    end
    return nothing
end

# RAGGED COLUMN TAIL AT HALF WIDTH. The fused leaf stripes B NR=24 columns at a time; n ≢ 0 mod W leaves a
# 1..W-1-column tail that the pack path used to pad to one full W-lane vector per row (NRV=1). At wid ≤ W÷2 that
# is ≥ half dead lanes, and NRV=1 has no second chain to overlap them with. The measured tooth: ns/(k²·nrhs) at
# k=48, nrhs 48 → 50 +19%, → 49 +21% (rows: +5%). These run the same slab and tail at L = W÷2 lanes — copies of
# `_gemmtrsm_u_slab!`/`_gemmtrsm_u_tail!` with the lane width a parameter and NRV = 1; P row stride is L.
# Paired A/B vs the padded tail, narrow/padded (bench/probes/trsm_tail_levers.jl):
#   Zen4  0.939 @49, 0.940 @50, 0.939 @52, 0.968 @97, 0.967 @100, 0.972 @124; n=48/96 and wid>4 (55,102) null
#   Zen5  0.931 @49, 0.931 @50, 0.947 @52, 0.970 @97, 0.970 @100, 0.973 @124; same nulls
# FALSIFIED alongside it: folding the tail into the last full stripe as one NR+W = 32-column stripe (Val(4) slab)
# — Zen4 1.023–1.045 slower at every eligible n, Zen5 0.984–1.005. And routing the tail out to trsv!/trsm!: wins
# only for a 1-column tail, 1.056 @50 / 1.114 @100 slower (trsm_tail_route.jl).
@inline @generated function _gemmtrsm_u_slab_l!(
        Pp::Ptr{T}, ldp::Int, Up::Ptr{T}, ldu::Int, rp::Ptr{T},
        s::Int, KC::Int, ::Val{MR}, ::Val{L}
    ) where {T, MR, L}
    sz = sizeof(T); V = Vec{L, T}
    body = quote end
    for r in 0:(MR - 1)
        push!(body.args, :($(Symbol(:c, r)) = zero($V)))
    end
    inner = quote end
    push!(inner.args, :(x = vload($V, Pp + (kk * ldp) * $sz)))
    for r in 0:(MR - 1)
        cs = Symbol(:c, r)
        push!(inner.args, :($cs = muladd($V(unsafe_load(Up + ((s + $r) + kk * ldu) * $sz)), x, $cs)))
    end
    push!(
        body.args, :(
            for kk in UnitRange(s + $MR, KC - 1)
                $inner
            end
        )
    )
    for r in 0:(MR - 1)
        cs = Symbol(:c, r)
        push!(body.args, :($cs = vload($V, Pp + ((s + $r) * ldp) * $sz) - $cs))
    end
    for i in (MR - 1):-1:0
        ci = Symbol(:c, i)
        push!(body.args, :($ci = $ci * $V(unsafe_load(rp + (s + $i) * $sz))))
        for j in (i - 1):-1:0
            cj = Symbol(:c, j)
            push!(body.args, :($cj = muladd(-$V(unsafe_load(Up + ((s + $j) + (s + $i) * ldu) * $sz)), $ci, $cj)))
        end
    end
    for r in 0:(MR - 1)
        push!(body.args, :(vstore($(Symbol(:c, r)), Pp + ((s + $r) * ldp) * $sz)))
    end
    push!(body.args, :(return nothing))
    return body
end
@inline function _gemmtrsm_u_tail_l!(
        Pp::Ptr{T}, ldp::Int, Up::Ptr{T}, ldu::Int, rp::Ptr{T}, base::Int,
        KC::Int, ::Val{L}
    ) where {T, L}
    sz = sizeof(T); V = Vec{L, T}
    @inbounds for i in (KC - 1):-1:base
        q = Pp + (i * ldp) * sz
        ci = vload(V, q) * V(unsafe_load(rp + i * sz)); vstore(ci, q)
        for j in (i - 1):-1:base
            qj = Pp + (j * ldp) * sz
            vstore(muladd(-V(unsafe_load(Up + (j + i * ldu) * sz)), ci, vload(V, qj)), qj)
        end
    end
    return nothing
end

# Driver: solve U·X = B in place, U upper KC×KC (view of A), B KC×n wide. up=true, no-trans, non-conj.
# Column stripes OUTER (NR at a time) / slabs INNER: each stripe's P (KC×NR ≈ L1) is packed, fully solved
# (all slabs), unpacked — P stays L1-hot for the whole stripe solve. U (KC×KC in L2) is re-read per stripe
# (cheap; L2-resident). Whole-B packing (P=KC×n) was measured WORSE (P spills L1) — keep P per-stripe.
# Float64 only: for Float32 the invL leaf (2×-flop at ~2×-higher f32 gemm peak) already beats the fused
# leaf even at n=128 (measured −18% if fused) — f32 stays on invL. The kernel itself is T-generic.
@inline _trsm_fusable(A, B) = eltype(B) === Float64 && _strided1(A) && _strided1(B)
# Transpose-packing B (col-major, stride ldb) → P (row-major, stride NR) has one unavoidable strided side.
# Row-outer keeps P writes contiguous but reads B at stride ldb·sz: for a leading dim whose byte stride
# shares a big power-of-2 factor with the L1 way size, the NR reads collapse onto few sets (n=256→2 sets,
# n=512→1) and overflow associativity → conflict-miss cliff. sets = way/gcd(way, ldb·sz); row-outer is
# safe while sets·assoc ≥ NR, else flip to column-outer (contiguous B reads, strided writes into the tiny
# L1-resident P). Derived from _L1_WAY_BYTES/_L1D_ASSOC (req#8), not a po2 test — n=128 (4 sets) stays
# row-outer (measured faster), only the truly-aliased strides pay the transpose the other way.
@inline function _fused_pack_rowouter(ldb::Int, NR::Int, sz::Int)
    stride_b = ldb * sz
    sets = _L1_WAY_BYTES ÷ gcd(_L1_WAY_BYTES, stride_b)
    return sets * _L1D_ASSOC >= NR
end

# In-register 8×8 Float64 transpose (AVX-512): 24 shuffles, unpacklo/hi → 128b → 256b lane stages. Used to
# pack/unpack the B↔P transpose contiguously (reads B DOWN columns = unit stride = po2-immune) AND fast
# (the scalar transpose pack is ~15% of stripe cycles / 33 GF; this drops it to ~5% / 38 GF — Fable-measured
# decomposition, the residual to the 43-GF dgemm peak). Only the W==8 f64 path; AVX2/edges keep the scalar
# column-outer/row-outer pack (already po2-immune via contiguous reads there).
@inline function _tr8x8(r0::V, r1::V, r2::V, r3::V, r4::V, r5::V, r6::V, r7::V) where {V}
    t0 = shufflevector(r0, r1, Val((0, 8, 2, 10, 4, 12, 6, 14))); t1 = shufflevector(r0, r1, Val((1, 9, 3, 11, 5, 13, 7, 15)))
    t2 = shufflevector(r2, r3, Val((0, 8, 2, 10, 4, 12, 6, 14))); t3 = shufflevector(r2, r3, Val((1, 9, 3, 11, 5, 13, 7, 15)))
    t4 = shufflevector(r4, r5, Val((0, 8, 2, 10, 4, 12, 6, 14))); t5 = shufflevector(r4, r5, Val((1, 9, 3, 11, 5, 13, 7, 15)))
    t6 = shufflevector(r6, r7, Val((0, 8, 2, 10, 4, 12, 6, 14))); t7 = shufflevector(r6, r7, Val((1, 9, 3, 11, 5, 13, 7, 15)))
    u0 = shufflevector(t0, t2, Val((0, 1, 8, 9, 4, 5, 12, 13))); u1 = shufflevector(t1, t3, Val((0, 1, 8, 9, 4, 5, 12, 13)))
    u2 = shufflevector(t0, t2, Val((2, 3, 10, 11, 6, 7, 14, 15))); u3 = shufflevector(t1, t3, Val((2, 3, 10, 11, 6, 7, 14, 15)))
    u4 = shufflevector(t4, t6, Val((0, 1, 8, 9, 4, 5, 12, 13))); u5 = shufflevector(t5, t7, Val((0, 1, 8, 9, 4, 5, 12, 13)))
    u6 = shufflevector(t4, t6, Val((2, 3, 10, 11, 6, 7, 14, 15))); u7 = shufflevector(t5, t7, Val((2, 3, 10, 11, 6, 7, 14, 15)))
    return (
        shufflevector(u0, u4, Val((0, 1, 2, 3, 8, 9, 10, 11))), shufflevector(u1, u5, Val((0, 1, 2, 3, 8, 9, 10, 11))),
        shufflevector(u2, u6, Val((0, 1, 2, 3, 8, 9, 10, 11))), shufflevector(u3, u7, Val((0, 1, 2, 3, 8, 9, 10, 11))),
        shufflevector(u0, u4, Val((4, 5, 6, 7, 12, 13, 14, 15))), shufflevector(u1, u5, Val((4, 5, 6, 7, 12, 13, 14, 15))),
        shufflevector(u2, u6, Val((4, 5, 6, 7, 12, 13, 14, 15))), shufflevector(u3, u7, Val((4, 5, 6, 7, 12, 13, 14, 15))),
    )
end
# 4×4 register transpose (AVX2, Vec{4,Float64}) — the W==4 mirror of _tr8x8 (8 shufflevectors). Turns 4
# B-columns (loaded as 4 Vec{4} rows) into 4 transposed rows for the row-major P pack (Fable lever 2).
@inline function _tr4x4(r0::V, r1::V, r2::V, r3::V) where {V}
    t0 = shufflevector(r0, r1, Val((0, 4, 2, 6))); t1 = shufflevector(r0, r1, Val((1, 5, 3, 7)))
    t2 = shufflevector(r2, r3, Val((0, 4, 2, 6))); t3 = shufflevector(r2, r3, Val((1, 5, 3, 7)))
    return (
        shufflevector(t0, t2, Val((0, 1, 4, 5))), shufflevector(t1, t3, Val((0, 1, 4, 5))),
        shufflevector(t0, t2, Val((2, 3, 6, 7))), shufflevector(t1, t3, Val((2, 3, 6, 7))),
    )
end
# AVX2 vectorized transpose pack (W==4): B[:,jc:jc+wid) → P row-major via 4×4 transpose for full 4-row×4-col
# blocks, scalar tails/zero-pad. Replaces the scalar rowouter/column-outer pack (Fable: ~20-25% of the AVX2
# leaf's cycles). Same row-major P layout the slab reads — no microkernel change.
# `rev` folds the anti-transpose's row reversal (P row i ← B row KC-1-i) into the vectorised pack, so
# `trsm(side='L', uplo='U', transA='T')` keeps the 4×4 transpose instead of falling to the scalar pack.
# The block for P rows i0..i0+3 comes from B rows KC-4-i0..KC-1-i0 — one contiguous vector load, as
# before — with the LANES reversed so lane l holds B row KC-1-i0-l. After `_tr4x4`, y_l[v] = B row
# KC-1-i0-l, which is exactly P row i0+l. Row coverage stays disjoint: the vector part takes B rows
# KC-ng..KC-1 and the ragged tail takes 0..KC-1-ng.
#
# WHY IT EXISTS: routing `rev` to the scalar pack first (the cheap first cut) measured a 7-63% residual
# against the no-trans leaf on Zen3 — pack+unpack is 2·KC·n elements against KC²·n of solve, i.e. ~2/KC
# of the work, so a scalar pack an order slower than this one lands right on that residual. The "~1%"
# estimate that justified the scalar cut assumed the per-element cost stayed comparable; it does not.
@inline function _fused_packP_tr4!(
        Pp::Ptr{Float64}, pB::Ptr{Float64}, ldb::Int, jc::Int, wid::Int,
        KC::Int, NR::Int, sz::Int, rev::Bool = false
    )
    V = Vec{4, Float64}; ng = (KC >> 2) << 2; ncg = (wid >> 2) << 2
    @inbounds for i0 in 0:4:(ng - 1), vb in 0:4:(ncg - 1)
        b = pB + ((rev ? KC - 4 - i0 : i0) + (jc + vb) * ldb) * sz
        x0 = vload(V, b); x1 = vload(V, b + ldb * sz); x2 = vload(V, b + 2ldb * sz); x3 = vload(V, b + 3ldb * sz)
        y0, y1, y2, y3 = _tr4x4(x0, x1, x2, x3)
        # NO LANE PERMUTE. Load the block unreversed, then permute the STORE OFFSETS: with the block
        # taken from B rows KC-4-i0.., y_j = B row KC-4-i0+j, which belongs at P row i0+3-j. Reversing
        # lanes with `shufflevector` instead costs a cross-lane permute per vector (a full vpermpd at
        # 8 lanes) and measured a 22-24% REGRESSION on Zen5; this form is free.
        p = Pp + (i0 * NR + vb) * sz
        if rev
            vstore(y0, p + 3NR * sz); vstore(y1, p + 2NR * sz); vstore(y2, p + NR * sz); vstore(y3, p)
        else
            vstore(y0, p); vstore(y1, p + NR * sz); vstore(y2, p + 2NR * sz); vstore(y3, p + 3NR * sz)
        end
    end
    @inbounds for v in ncg:(wid - 1)                          # tail columns (contiguous B reads down the column)
        scol = pB + (jc + v) * ldb * sz; dcol = Pp + v * sz
        for i in 0:(KC - 1)
            unsafe_store!(dcol + i * NR * sz, unsafe_load(scol + (rev ? KC - 1 - i : i) * sz))
        end
    end
    @inbounds for i in ng:(KC - 1)                            # tail rows (only full-col groups left)
        for v in 0:(ncg - 1)
            unsafe_store!(
                Pp + (i * NR + v) * sz,
                unsafe_load(pB + ((rev ? KC - 1 - i : i) + (jc + v) * ldb) * sz)
            )
        end
    end
    return @inbounds for v in wid:(NR - 1), i in 0:(KC - 1)
        unsafe_store!(Pp + (i * NR + v) * sz, zero(Float64))
    end
end
# Mirror of the pack: after `_tr4x4`, x_v[l] is P row i0+l, and it belongs at B row KC-1-i0-l. Writing a
# contiguous vector at B row KC-4-i0 means slot j lands at KC-4-i0+j, so the stored lane order is the
# reverse of x_v — hence the same `shufflevector` on the STORE side.
@inline function _fused_unpackP_tr4!(
        Pp::Ptr{Float64}, pB::Ptr{Float64}, ldb::Int, jc::Int, wid::Int,
        KC::Int, NR::Int, sz::Int, rev::Bool = false
    )
    V = Vec{4, Float64}; ng = (KC >> 2) << 2; ncg = (wid >> 2) << 2
    @inbounds for i0 in 0:4:(ng - 1), vb in 0:4:(ncg - 1)
        p = Pp + (i0 * NR + vb) * sz
        # mirror of the pack: permute the LOAD offsets, not the lanes
        y0, y1, y2, y3 = if rev
            vload(V, p + 3NR * sz), vload(V, p + 2NR * sz), vload(V, p + NR * sz), vload(V, p)
        else
            vload(V, p), vload(V, p + NR * sz), vload(V, p + 2NR * sz), vload(V, p + 3NR * sz)
        end
        x0, x1, x2, x3 = _tr4x4(y0, y1, y2, y3)
        b = pB + ((rev ? KC - 4 - i0 : i0) + (jc + vb) * ldb) * sz
        vstore(x0, b); vstore(x1, b + ldb * sz); vstore(x2, b + 2ldb * sz); vstore(x3, b + 3ldb * sz)
    end
    @inbounds for v in ncg:(wid - 1)
        scol = Pp + v * sz; dcol = pB + (jc + v) * ldb * sz
        for i in 0:(KC - 1)
            unsafe_store!(dcol + (rev ? KC - 1 - i : i) * sz, unsafe_load(scol + i * NR * sz))
        end
    end
    return @inbounds for i in ng:(KC - 1)
        for v in 0:(ncg - 1)
            unsafe_store!(
                pB + ((rev ? KC - 1 - i : i) + (jc + v) * ldb) * sz,
                unsafe_load(Pp + (i * NR + v) * sz)
            )
        end
    end
end
# Pack B[:,jc:jc+wid) → P row-major (row i at Pp+i·NR) via 8×8 transpose for full 8-row × 8-col blocks;
# scalar column-outer for the ragged row/col tails and the wid:NR zero-pad. Contiguous B reads throughout.
# One 8x8 transposed block, factored out so the two visit orders below share an identical body.

@inline function _packP_tr_blk!(
        Pp::Ptr{Float64}, pB::Ptr{Float64}, ldb::Int, jc::Int, NR::Int, sz::Int, i0::Int, vb::Int,
        rev::Bool = false, KC::Int = 0
    )
    V = Vec{8, Float64}
    # rev: the block for P rows i0..i0+7 comes from B rows KC-8-i0..KC-1-i0, lanes reversed so lane l
    # holds B row KC-1-i0-l. See `_fused_packP_tr4!` for the derivation; this is the 8-wide mirror.
    b = pB + ((rev ? KC - 8 - i0 : i0) + (jc + vb) * ldb) * sz
    x0 = vload(V, b);             x1 = vload(V, b + ldb * sz);   x2 = vload(V, b + 2ldb * sz); x3 = vload(V, b + 3ldb * sz)
    x4 = vload(V, b + 4ldb * sz); x5 = vload(V, b + 5ldb * sz);  x6 = vload(V, b + 6ldb * sz); x7 = vload(V, b + 7ldb * sz)
    y0, y1, y2, y3, y4, y5, y6, y7 = _tr8x8(x0, x1, x2, x3, x4, x5, x6, x7)
    p = Pp + (i0 * NR + vb) * sz
    # store-offset permute, not a lane permute — see `_fused_packP_tr4!`
    if rev
        vstore(y0, p + 7NR * sz); vstore(y1, p + 6NR * sz); vstore(y2, p + 5NR * sz); vstore(y3, p + 4NR * sz)
        vstore(y4, p + 3NR * sz); vstore(y5, p + 2NR * sz); vstore(y6, p + NR * sz);  vstore(y7, p)
    else
        vstore(y0, p);            vstore(y1, p + NR * sz);  vstore(y2, p + 2NR * sz); vstore(y3, p + 3NR * sz)
        vstore(y4, p + 4NR * sz); vstore(y5, p + 5NR * sz); vstore(y6, p + 6NR * sz); vstore(y7, p + 7NR * sz)
    end
    return nothing
end

@inline function _fused_packP_tr!(
        Pp::Ptr{Float64}, pB::Ptr{Float64}, ldb::Int, jc::Int, wid::Int,
        KC::Int, NR::Int, sz::Int, rev::Bool = false
    )
    V = Vec{8, Float64}; ng = (KC >> 3) << 3; ncg = (wid >> 3) << 3
    # LOOP ORDER IS THE EXPERIMENT (_EXPFLAG[_EXP4]).
    # Shipped order is i0 (rows) OUTER, vb (columns) INNER: the inner step jumps 8*ldb bytes across the
    # whole panel width, then the outer loop RETURNS to re-sweep at the next row block — a repeatedly
    # restarting strided walk, which is the opposite of what a hardware prefetcher tracks. AOCL's pack is
    # a monotone ascending unit-stride sweep. Swapping to vb OUTER, i0 INNER gives, per 8-column group,
    # 8 concurrent unit-stride streams advancing one cache line per step, ascending through the panel.
    # Same loads, same stores, same transposes — only the visit order changes.
    if _EXPFLAG[_EXP4]
        @inbounds for vb in 0:8:(ncg - 1), i0 in 0:8:(ng - 1)
            _packP_tr_blk!(Pp, pB, ldb, jc, NR, sz, i0, vb, rev, KC)
        end
    else
        @inbounds for i0 in 0:8:(ng - 1), vb in 0:8:(ncg - 1)
            _packP_tr_blk!(Pp, pB, ldb, jc, NR, sz, i0, vb, rev, KC)
        end
    end
    @inbounds for v in ncg:(wid - 1)                          # tail columns (contiguous B reads down the column)
        scol = pB + (jc + v) * ldb * sz; dcol = Pp + v * sz
        for i in 0:(KC - 1)
            unsafe_store!(dcol + i * NR * sz, unsafe_load(scol + (rev ? KC - 1 - i : i) * sz))
        end
    end
    @inbounds for i in ng:(KC - 1)                            # tail rows (only full-col groups left to do)
        for v in 0:(ncg - 1)
            unsafe_store!(Pp + (i * NR + v) * sz, unsafe_load(pB + ((rev ? KC - 1 - i : i) + (jc + v) * ldb) * sz))
        end
    end
    return @inbounds for v in wid:(NR - 1), i in 0:(KC - 1)
        unsafe_store!(Pp + (i * NR + v) * sz, zero(Float64))
    end
end
@inline function _fused_unpackP_tr!(
        Pp::Ptr{Float64}, pB::Ptr{Float64}, ldb::Int, jc::Int, wid::Int,
        KC::Int, NR::Int, sz::Int, rev::Bool = false
    )
    V = Vec{8, Float64}; ng = (KC >> 3) << 3; ncg = (wid >> 3) << 3
    @inbounds for i0 in 0:8:(ng - 1), vb in 0:8:(ncg - 1)
        p = Pp + (i0 * NR + vb) * sz
        y0, y1, y2, y3, y4, y5, y6, y7 = if rev     # load-offset permute, not a lane permute
            vload(V, p + 7NR * sz), vload(V, p + 6NR * sz), vload(V, p + 5NR * sz), vload(V, p + 4NR * sz),
                vload(V, p + 3NR * sz), vload(V, p + 2NR * sz), vload(V, p + NR * sz), vload(V, p)
        else
            vload(V, p), vload(V, p + NR * sz), vload(V, p + 2NR * sz), vload(V, p + 3NR * sz),
                vload(V, p + 4NR * sz), vload(V, p + 5NR * sz), vload(V, p + 6NR * sz), vload(V, p + 7NR * sz)
        end
        x0, x1, x2, x3, x4, x5, x6, x7 = _tr8x8(y0, y1, y2, y3, y4, y5, y6, y7)
        b = pB + ((rev ? KC - 8 - i0 : i0) + (jc + vb) * ldb) * sz
        vstore(x0, b);           vstore(x1, b + ldb * sz);   vstore(x2, b + 2ldb * sz); vstore(x3, b + 3ldb * sz)
        vstore(x4, b + 4ldb * sz); vstore(x5, b + 5ldb * sz);  vstore(x6, b + 6ldb * sz); vstore(x7, b + 7ldb * sz)
    end
    @inbounds for v in ncg:(wid - 1)                          # tail columns (contiguous B writes down the column)
        scol = Pp + v * sz; dcol = pB + (jc + v) * ldb * sz
        for i in 0:(KC - 1)
            unsafe_store!(dcol + (rev ? KC - 1 - i : i) * sz, unsafe_load(scol + i * NR * sz))
        end
    end
    return @inbounds for i in ng:(KC - 1)                            # tail rows
        for v in 0:(ncg - 1)
            unsafe_store!(
                pB + ((rev ? KC - 1 - i : i) + (jc + v) * ldb) * sz,
                unsafe_load(Pp + (i * NR + v) * sz)
            )
        end
    end
end
# One fusedT stripe of TRUE width NRVe·W (no pad, no pack round-trip): mini-pack the ragged tail rows
# (rem<MR) for the full slabs' P-reuse, solve them, then run the fusedT slabs (read B direct, write B
# transposed). Val{NRVe} lets a RAGGED column stripe (wid = W or 2W, produced by n mod NR) run at its
# real width instead of the driver padding it to NR — that n-mod-NR padding was the ENTIRE small-n AOCL
# gap (s=32: 24-wide work for an 8-col tail ⇒ 1.5× flops ⇒ 0.67× ceiling; Fable-decomposed 2026-07-15).
@inline function _fusedT_stripe!(
        ::Val{NRVe}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int, pU::Ptr{T},
        ldu::Int, rp::Ptr{T}, KC::Int, nfull::Int, rem::Int, MR::Int, sz::Int
    ) where {T, NRVe}
    Ppw = NRVe * _vwidth(T)                               # P row stride = this stripe's real width
    if rem > 0
        b0 = nfull * MR
        @inbounds for v in 0:(Ppw - 1), i in 0:(rem - 1)
            unsafe_store!(Pp + ((b0 + i) * Ppw + v) * sz, unsafe_load(pB + ((b0 + i) + (jc + v) * ldb) * sz))
        end
        _gemmtrsm_u_tail!(Pp, Ppw, pU, ldu, rp, b0, KC, Val(NRVe))
        @inbounds for v in 0:(Ppw - 1), i in 0:(rem - 1)
            unsafe_store!(pB + ((b0 + i) + (jc + v) * ldb) * sz, unsafe_load(Pp + ((b0 + i) * Ppw + v) * sz))
        end
    end
    # INCREMENTAL B ADDRESSING, shipped on (Val(true)). Bit-identical — addressing only, arithmetic and
    # its order untouched (verified bit-for-bit at KC=128/256 n=240, KC=128 n=128, and ragged KC=170 n=96).
    # Measured leaf speedup, direct-call paired A/B at n=240: KC=64 0.9554, 128 0.9697, 192 0.9775,
    # 256 0.9779 — largest at small KC, as a per-slab FIXED cost must be. End-to-end at the gate shape
    # n=128: 0.9704 (SE 0.0025, n=92). At n>=512 it reads null because the leaf's TIME SHARE is only
    # 29%/15% there, so a 3% leaf win dilutes below resolution — that is dilution, not a dead arm.
    # Only ONE Val is instantiated so this costs no extra specialisation.
    for si in (nfull - 1):-1:0
        _gemmtrsm_u_slab_upk_fusedT!(Pp, Ppw, pB, ldb, jc, pU, ldu, rp, si * MR, KC, Val(MR), Val(NRVe), Val(true))
    end
    return
end

# TWO ADJACENT STRIPES, slabs interleaved — the n=32 ILP win generalised to any KC (_EXP8).
# Same shape as _fusedT_stripe! but each `si` step solves BOTH stripes in one body, so two independent
# back-substitution chains are in flight. `rem > 0` (ragged bottom rows) falls back to the single-stripe
# path: the tail needs its own mini-pack and is rare (KC not a multiple of MR).
@inline function _fusedT_stripe_pair!(
        ::Val{NRVe}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int, pU::Ptr{T},
        ldu::Int, rp::Ptr{T}, KC::Int, nfull::Int, MR::Int, sz::Int
    ) where {T, NRVe}
    for si in (nfull - 1):-1:0
        _gemmtrsm_u_slab_pair!(Pp, pB, ldb, jc, pU, ldu, rp, si * MR, KC, Val(MR), Val(NRVe))
    end
    return
end

# TINY-K SLAB: identical body to the general slab, but the gemm trip count is a literal `Val{NG}` and the
# P stride folds out of `Val{NRV}`. One specialization per (NG, NRV) actually reachable — NG runs over
# multiples of MR below the tiny-k cap, so this is a handful of small functions, not a copy of the sweep.
@generated function _gemmtrsm_u_slab_ng!(
        ::Val{NG}, ::Val{NRV}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int,
        Up::Ptr{T}, ldu::Int, rp::Ptr{T}, s::Int
    ) where {NG, NRV, T}
    W = _vwidth(T); MR = _GT_MR
    # Throw-body, never an assert: generation must succeed on AVX2 for StrictMode's inference dogfood
    # even though the caller's fusedT branch is runtime-dead there (same rule as the general slab).
    (W == 8 && MR == 8) ||
        return :(throw(AssertionError("tiny fusedT slab requires W==MR==8 (AVX-512 f64)")))
    body = _slab_upk_fusedT_body(T, MR, NRV, :s, nothing, NRV * W, NG)
    push!(body.args, :(return nothing))
    return body
end

# FALSIFIED LEVER — per-v slab (MR live accumulators instead of MR·NRV). DO NOT RETRY.
# The premise was sound and measured: the NRV=3 slab spills (asm scan, bench/probes/trsm_slab_spill.jl:
# 40-51 stack vmov with 23-38 RELOADS at NRV=3, 30-41 with 0-1 reloads at NRV=2, zero at NRV=1), and the
# v columns never couple, so sweeping them one at a time is the same arithmetic with half the registers.
# It LOSES on every shape — same-process ABBA, bench/probes/trsm_perv_ab.jl, Zen4 boost-locked:
#   k=32 n=32 1.0015 · k=32 n=24 1.0764 · k=32 n=64 1.1091 · k=24 n=24 1.1039 · k=16 n=16 1.0370
#   k=64 n=64 1.1953 · k=128 n=128 1.1031 · k=128 n=256 1.0939      (per-v/fused, >1 = per-v slower)
# WHY: back-substitution is a SERIAL chain and the fused slab hides its latency with NRV-wide ILP —
# NRV independent vector ops per step. Per-v runs that chain NRV times with none. The same effect is
# already on record for the fullpack path ("its MR×NRV=24 v-lanes across the MR rows already saturate
# ILP"). Spill traffic is real but second-order against back-sub latency; the register file is NOT the
# binding constraint here, the dependency chain is.
# WHAT THE SCAN DOES SUPPORT: NRV=2 is spill-free (0-1 reloads) AND keeps 2-wide ILP — that is the
# surviving lever, and it also removes the ragged Val(1) tail stripe that n=32 gets under NR=24
# (24+8 columns, so a quarter of them run at the very ILP the per-v result just showed is too thin).
#
# EXPERIMENT FLAG TABLE. Same-process A/B switches live here as INDICES into one pre-declared array,
# never as new `const` bindings. Reason is workflow, not style: Revise cannot introduce a new const into
# a loaded module, so every `const _FOO = Ref(false)` costs a full hot-session restart (~5 min of
# PureBLAS precompile) — that happened twice on 2026-08-09 and is pure dead time. Mutating an element of
# an existing array needs no restart, so an A/B knob added mid-session iterates in seconds. Generalises
# the `_TRSM_FUSEDT_ON` / `_TRSM_FULLPACK_ON` convention this file already uses. Read once per `trsm!`
# call (not per slab), so the load is free. Ships all-false: every index is an OFF-by-default probe knob.
#   [1] tiny-k stripe width NR=2W instead of NR=NRV·W
# Integer companion to _EXPFLAG, pre-declared for the same reason: a new const costs a full session
# restart (Revise leaves it unassigned, and the @eval workaround is unsafe when a @generated body reads
# it). Sweeps assign an ELEMENT.
#   _EXPINT[1]  extra Float64 slots between P and the U pack — workspace alignment (see the buf note)
#               FALSIFIED 2026-08-10: flat over a full L1-way period on both boxes. Kept inert (0) so the
#               negative result stays reproducible.
#   _EXPINT[2]  shifts gemm's unpacked/blocked cut (`_use_unpacked`) and trmm's `_TRMM_PACK_MIN`
#   _EXPINT[3]  complex-microkernel NR arm (`nrsel`): 0 = route, 6 = force NR=6
#   _EXPINT[4]  SME in-place-A block cap in elements (0 = derived default) — see `_sme_inplace_cap`
# WITNESS SLOTS exist because of the F1 failure on 2026-08-10: a pad sweep produced a clean, well-behaved,
# entirely believable null while the knob's branch was never in the call graph for that shape at all
# (square B at n=32 on AVX2 routes to `_trsm_dense_L!`). Reasoning about routing from the source is what
# FAILED; a witness is an execution fact. Zero the slot, run one untimed call, assert it is 1 — then
# measure. Never publish an A/B whose witness did not fire.
# A witness is PROBE SCAFFOLDING and is stripped once its campaign lands: unlike a knob (a read that
# const-folds or costs one predictable branch), a witness is an unconditional STORE to module-global
# state on a path that ships. Re-add one for the next campaign, in-session, via Revise — that is what the
# slot table is for. Removing the ztrsmR/ztrsm/trmm witnesses is why the gate was re-measured at the
# merge commit rather than at the commit that carried them.
#   _EXPINT[5]  trmm kc override (0 = derived default) — the AOCL/BLIS `bli_trmm_determine_kc` arm
#   _EXPINT[6]  unused
#   _EXPINT[7]  zgemm 3M MIN override (0 = _CGEMM_3M_MIN) — tests 3M below the shipped window
#   _EXPINT[8]  1 = restore the old `m >= _CHOLW` gate in `_trsm_dense_R!` (A/B arm; 0 ships: tile for any m)
#   _EXPINT[9]  1 = restore the PADDED W-lane slab for the fused side-L leaf's ragged column tail (A/B arm; 0 ships
#               the W÷2-lane tail, see `_gemmtrsm_u_slab_l!`)
#   _EXPINT[10] SME in-place-A column-panel cut (0 = `_SME_INPLACE_NJP`, negative = residency only) --
#               see `_sme_inplace_njp`
#   _EXPINT[11] witness: the widest column-panel count the cut above admitted (proves the arm was live)
#   _EXPINT[12] 1 = disable the COOPERATIVE A-pack (A/B arm; 0 ships: deal the `ic` blocks across the
#               workers into one shared buffer and meet at a barrier). With 1, every worker packs every
#               block into its own scratch, which is the redundant form the cooperative pack replaced --
#               more traffic, no barrier. Tests whether the barrier or the traffic dominates when the
#               operands come from DRAM rather than L3.
#   _EXPINT[13] witness: 1 = the cooperative branch ran, 2 = the private branch ran
#   _EXPINT[14] 1 = restore the PANEL-OUTER traversal in `_pack_A_simd!` (A/B arm;
#               0 ships: column-group-outer, see `_PACK_CG`). With 1, a pass reads one line from each
#               of `kce` columns at stride `lda`, which folds into one L1 set whenever the byte stride
#               is a multiple of `_L1_WAY_BYTES`. Tests the traversal against the fold directly.
#   _EXPINT[15] 1 = restore the FULL-HEIGHT `ic` loop in `_trgemm_packed!` (A/B arm; 0 ships: pack
#               only the rows the column block can reach). The surviving tiles are the same either
#               way, so this arm changes work done and not results — it prices the discarded copying,
#               which is nearly free on one thread and 7-19% of runtime on six.
#   _EXPINT[16] pool KEEP-AWAKE window override, in microseconds (0 = the host's window, negative =
#               none): how long an idle worker keeps its core busy before it sleeps. See `_mt_keepawake_ns`.
#   _EXPINT[17] A/B, 0 ships: 1 = `geev!` reduces A in place at an aliasing column stride (no
#               alias-free copy for the whole pipeline).
#   _EXPINT[18] 1 = LAPACK's `iparmq` shift/window set and nibble in `_dlaqr0!` (A/B arm; 0 ships
#               `_laqr_ns`, `_laqr_nw`, `_LAQR_NIBBLE_REC`).
#   _EXPINT[19] 1 = run the real QR iteration in place when the column stride would call for the
#               alias-free copy (A/B arm; 0 ships the copy). See `_hseqr_real!`.
#
# ⚠ EVERY CONSUMER READS THIS `@inbounds`. Adding a reader at index k WITHOUT growing this array is an
# OUT-OF-BOUNDS READ that no test will catch — `@inbounds` deletes the check, and a stale heap value
# that happens to be 0 looks exactly like "knob off". That is not hypothetical: on 2026-08-18 a revert
# removed a previous growth to 8 while a later commit re-added an `_EXPINT[7]` reader, shipping an OOB
# read in the complex-gemm dispatch. GROW THIS ARRAY IN THE SAME COMMIT AS ANY NEW INDEX.
const _EXPINT = fill(0, 19)
const _EXPFLAG = fill(false, 19)
# SLOT NAMES ARE DECLARED ONCE, HERE. A new experiment CLAIMS A FREE SLOT and writes method-body code
# only — no new binding, so Revise applies it in-session with zero recompile.
# Adding a named const per knob DEFEATS the table and costs a full restart each time: Revise declares a
# new top-level const without running its initializer, and the `@eval PureBLAS const X = n` workaround
# is unsafe when the const is read from a @generated body — it invalidates the generator, so JIT
# recompilation lands inside timed rounds (measured A/A sigma 0.008 -> 0.139). Do not add names below.
const _EXP1, _EXP2, _EXP3, _EXP4, _EXP5, _EXP6, _EXP7, _EXP8 = 1, 2, 3, 4, 5, 6, 7, 8
const _EXP9, _EXP10, _EXP11, _EXP12, _EXP13, _EXP14, _EXP15, _EXP16 = 9, 10, 11, 12, 13, 14, 15, 16
const _EXP17, _EXP18, _EXP19 = 17, 18, 19
# REGISTRY — update these COMMENTS, never the const list above:
#   _EXP1  tiny-k stripe NR=2W instead of NRV*W          FALSIFIED (loses up to 11%)
#   _EXP2  tiny-k cold-operand prefetch                  FALSIFIED (3.2% slower, destabilises the cell)
#   _EXP3  bypass the Val{NG} tiny chain (A/B arm)       Val{NG} CONFIRMED KEEP (5.2%, 5.7 SE, n=240)
#   _EXP4  _fused_packP_tr! columns-outer (sequential)   FALSIFIED (1.0025, n=240, powered null)
#   _EXP5  force the compact-U pack at tiny k (directA OFF) — miss PLACEMENT lever
#   _EXP6  subtract hoist — NOT WIRED (both-orders emission doubles every slab; >72 min build)
#   _EXP7  INVERTED: set true to DISABLE the interleaved pair (A/B arm). Pair ships ON.
#   _EXP8  INVERTED: set true to DISABLE paired adjacent stripes. Pairing SHIPS ON for
#          KC <= _TRSM_DBASE only — FALSIFIED at larger KC (6.2/4.2/2.6% slower at k=128/256/512).
#   _EXP9  LIVE — gates `_trmm!`'s packed side-L path (search `_TRMM_PACK_MIN`). NOT FREE, whatever
#          the rest of this entry once said: the note below describing it as "free again" survived a
#          later reuse, and a slot claimed on that word collides with a shipping arm rather than
#          conflicting visibly. `test/expint_lint.jl` now fails on exactly that — a slot this
#          registry calls free while src/ reads it.
#          It also once held a HALF-LIVE load schedule for the 8×8 transpose pack: issue the
#          eight B loads as two batches of four with `_tr8x8`'s first stage between, so only four
#          po2-aliased lines are live at once — the pattern Zen3's four-column pack runs and does not
#          suffer from. FALSIFIED, and the reason is worth keeping: +0.5% at n=512 against a +4.6%
#          ldb-pad ceiling, −0.7% at n=1024, control flat, output bit-identical. `code_native` shows why
#          — LLVM RE-MERGED the loads (7 of 8 still issue before the first shuffle), so the source-level
#          split never reached the machine. The loads are independent and the optimiser has no model of
#          L1 set pressure, so there is no way to hold a load schedule apart from Julia here.
#          CONSEQUENCE: the associativity model is NOT falsified, but any fix must change the ADDRESSES
#          (the access pattern) rather than the order. Do not retry a scheduling variant of this.
#          Then it held a STAGED PACK, which does change the addresses: copy the KC×wid panel through an
#          odd-ld scratch (pass 1 reads each B column as ONE long contiguous run, so nothing collides;
#          pass 2 transposes out of the scratch, whose stride is not a way-stride multiple). Both passes
#          vectorised, gated on `_alias_ld(ldb)`, bit-identical, wired at both pack call sites.
#          ALSO FALSIFIED, and decisively: packed path −1.3% at n=512 and −0.5% at n=1024 against
#          ldb-pad ceilings of +3.9% and +3.0%; fusedT +0.2%/+0.3%; n=384 control flat everywhere.
#          The extra streaming pass costs MORE than the ~18%-of-leaf aliasing it removes — the same
#          verdict the scalar column-outer pack got (−0.9%), and vectorising both passes did not change
#          it. Note also that fusedT SKIPS the pack entirely for full-width stripes (`fusedT && wid == W`
#          takes `_fusedT_stripe_k!` and continues), so no packing-level change can reach the shipped
#          AVX-512 path at the gate shape anyway.
#          STANDING CONCLUSION: three packing/scheduling escapes are now falsified (column-outer scalar,
#          load-schedule split, staged copy). The aliasing is real and worth 4.5% at n=512 / 2.0% at
#          n=1024, but capturing it requires a microkernel whose B access is not eight aliased columns —
#          i.e. a genuine row-lane family, not an edit to the pack. Do not attempt another pack variant.
#   _EXP10 LIVE — INVERTED, gates the side-R de-aliasing pad in `_trsm_right!` (search `_potrf_needs_pad`).
#          NOT FREE; see the _EXP9 entry for why this line used to say otherwise.
#          It also once lifted the `KC <= _TRSM_DBASE` cap on paired adjacent stripes, to test
#          whether pairing fails at KC=128 only because 2·MR·NRV = 48 accumulators spill against 32
#          registers — under a pinned NRV=2 a pair needs exactly 32 and cannot spill. FALSIFIED, and it
#          falsified the register explanation with it: lifting the cap costs −6.6/−5.7/−2.5% at
#          k=128/256/512 at NRV=3 (reproducing the recorded figures) but −10.8/−7.4/−4.1% at NRV=2,
#          i.e. pairing loses MORE where there is no spill. See the driver comment at the pairing gate
#          for the capacity model that does fit. NRV=2 is also worse unpaired (17.86 vs 18.44 GF at
#          n=128), so the shipped NRV=3 stands and no Preference change is warranted.
#          Previously — the A-side de-aliasing it gated SHIPPED unconditionally (see `_trsm_right!`),
#          on a derived predicate rather than a flag. Kept as a note because the measurements matter:
#          A-side de-aliasing for the fused side-R path (trsmR). At transA='T' the leaf reads A VERBATIM
#          at the caller's lda, and a quarter-period byte stride (lda=128 f64 ⇒ 1024 B) puts its columns
#          on the same L1 sets. Copies A's lower triangle into an `_odd_ld` arena borrow (the role that
#          was the `rpad` field) when the derived `_potrf_needs_pad` fires. Leaf sweep, Zen3, bs=128
#          m=128, ONLY A's lda moving:
#          128 (shipped) 41.59 GF | 129 49.14 | 130 48.57 | 132 50.11 | 136 48.81 | 144 49.75
#          => any non-po2 lda is +11.5..15.1%; control bs=96 (already non-po2) +1.5..2.9% = the floor.
#   _EXP11 LIVE — INVERTED, gates complex rank-k 3M (`_ctrk_3m_ok`). NOT FREE; see _EXP9.
#          It also once restored the ALWAYS-MASKED arm of `_trmm_cmplx_small_L!`/`_R!` (the
#          9th Val of `_uker_cmplx!`, FULL, hardwired false on every branch) so the full-height-tile
#          dispatch could be A/B'd IN ONE PROCESS. It was needed because the pre/post comparison was
#          otherwise cross-run on both sides and the two disagreed: a probe read +5.2% at ztrmm n=32 on
#          Zen4 while the gate cell moved 0.994 (ee450bc) -> 0.972 (9951b1d) against 0.49% anchor drift.
#          RESOLVED — 6 ABBA rounds, arms bit-identical: Zen3 +16.7%/+13.1% (n=8/32) with the AVX2
#          packed-path rows an exact 1.000 control, Zen4 +0.4%/+3.6%/+3.8%/+2.7% (n=8/32/48/128). The
#          fix is positive at every affected size on both boxes; the gate's 0.994 -> 0.972 was a
#          cross-run artifact. Flag stripped — it sat in the hottest tiny-n tile loop.
#          (Was the `_trsm_zrt_R!` witness during the ztrsmR campaign; stripped when that landed.)
#   _EXP12 ztrsmR leaf column-block width NC=8 instead of `_ZRT_NC`(=4), on the reasoning that the
#          leaf's B re-reads fall as k²/(2·NC) and 2·NC+2 = 18 vectors fits AVX-512's 32 zmm.
#          FALSIFIED (Zen4, bit-identical output): 1.125 / 1.008 / 1.004 / 1.002 / 1.000 at
#          n=32/128/256/512/1024, i.e. slower or null everywhere. `kernel_report` explains it — NC=8 has
#          the HIGHER arithmetic intensity (8.57 vs 5.85) and fewer mem ops per column (2.62 vs 3.25),
#          so the kernel was never short of load slots and the wider block bought nothing but pressure.
#          `_ZRT_NC`'s derivation is correct; arm removed.
#   _EXP13 ztrsmR leaf tile-loop ORDER: r0-outer/jb-inner instead of jb-outer/r0-inner. Legal either way
#          (a tile at jb consumes only columns < jb OF ITS OWN ROW BLOCK, and jb still ascends), and the
#          working set differs by two cache levels — jb-outer re-streams the whole m×k B panel (128 KiB
#          at n=128) from L2 per column block, r0-outer holds W×k = 8 KiB in L1.
#          FALSIFIED (Zen4, bit-identical output): 1.051 / 1.015 / 1.026 / 1.016 / 1.007 / 1.004 at
#          n=32..2048 — jb-outer wins at EVERY size. The L1 residency is real but irrelevant; jb-outer's
#          inner r0 sweep walks each column contiguously and the hardware prefetcher covers the L2
#          traffic, while r0-outer's jb sweep touches one 128-byte chunk per column at ldb stride.
#          Arm removed. Do not re-propose loop interchange here on a working-set argument alone.
#   _EXP14 INVERTED: set true to restore the old SCALAR-negate sign placement in `_zrt_tile!`. The
#          vector-negate fold (Val{FOLD}=true) SHIPS ON — see the `_zrt_tile!` header for the mechanism.
#          Static: the i-loop body goes from 2.95 to 1.96 instructions per useful FMA (vmovsd and vxorpd
#          gone, loads folded into vbroadcastsd memory operands, vfnmadd231pd picked up).
#          Measured Zen4, whole-op, residuals identical to the last digit: FOLD is faster by 13.9 / 6.8 /
#          3.6 / 1.8 / 0.9 / 0.35% at n=32/128/256/512/1024/2048 — a monotone decay that tracks the
#          leaf's shrinking share of the cell exactly, which is the signature of a real leaf win rather
#          than a shift in the surrounding `_gemm_subR!`.
#   _EXP15 was the _EXP14 sign fold carried to `_zgt_slab!` (complex side-L). REVERTED, arm removed —
#          not because it lost, but because it compiled to a BYTE-IDENTICAL loop: LLVM already emits
#          vfnmadd there (that kernel's negated splat is used TWICE, `_zrt_tile!`'s was used once).
#          See the `_zgt_slab!` header. Do not re-run the sibling audit on this kernel.
#   _EXP17 INVERTED: set true to DISABLE the SME in-place-A route (`_sme_inplace_a`) and pack A the
#          way the other cases do, so the two compare in one process. In place SHIPS ON under
#          `_sme_inplace_cap()`.
#   _EXP18 INVERTED: set true to DISABLE the SME in-place-B route (`_sme_inplace_b`), the mirror of
#          _EXP17 for the other operand. In place SHIPS ON under `_sme_inplace_cap()`.
#   _EXP19 INVERTED: set true to DISABLE the SME gemv-T route (`_sme_gemvt_eligible`) so the kernel
#          and the SIMD path it displaces can be compared in ONE process. SHIPS ON above
#          `_SME_GEMVT_MINM`.
#   _EXP16 INVERTED: set true to restore the UNFUSED `_ctrgemm_3m!` (three n×n P arrays + `_split3!`).
#          The FUSED driver ships. Kept A/B-able because Zen5 is unmeasured; fused uses the same kernels
#          with strictly less traffic, so it cannot lose (measured fused/unfused 0.83-1.00, both boxes).
#          Previously the `_trsm_cgt_L!` witness; stripped when that landed.
#   _EXP15 LIVE — INVERTED: set true to DISABLE the fused real bidiagonalization panel (`_brd_fuse`,
#          svd.jl) and run the two-sweep `_labrd!` at every size, so the two compare in one process.
#   (_EXP13 and _EXP15 were reused for the 3M band campaign — _EXP13 bypassed the unpacked branch,
#    _EXP15 lowered the rank-k 3M edge — and were freed afterwards. Both were needed at once: with a single
#    combined flag Zen4 compared 3M-vs-UNPACKED while Zen3 compared 3M-vs-PACKED, so the two apparent
#    "crossovers" were different trades. Splitting them is what showed the fitted 768/W was encoding a
#    baseline difference rather than physics. Keep that separation if the band is ever re-opened.)

# ILP LEVER (_EXP7) — TWO STRIPES INTERLEAVED, one body per slab index.
# At n = NR + W (the gate cell: 24 + 8 = 32) the leaf currently solves stripe0 then stripe1 SEQUENTIALLY,
# so exactly ONE back-substitution chain is ever in flight: 4 slabs x MR rows of serial dependency,
# twice. The two stripes are INDEPENDENT — nothing in stripe1 reads stripe0 — so emitting slab si of
# both into ONE body lets the scheduler overlap the two chains.
# WHY THIS AND NOT MORE TRAFFIC WORK: measured, PB's kernel is 6.8% FASTER than AOCL with pages resident
# (1631 vs 1743 ns) but pays 114 ns MORE first-touch cost (777 vs 663) and runs at IPC 1.16 vs 2.20.
# PB EXPOSES latency AOCL OVERLAPS. Seven traffic levers moved nothing because none shortens or
# duplicates a dependency chain. Recovering the exposure gap puts PB ~110 ns ahead (~4.5%).
# LAYOUT: both stripes share one P of row stride NR+W, stripe0 at P columns [0,NR), stripe1 at
# [NR,NR+W) — expressed through the existing `vbase`, so no new addressing. jc is 0 for both; stripe1's
# B columns fall out of vbase = NRV.
# REGISTER BUDGET: MR*(NRV+1) = 32 accumulators, exactly the AVX-512 file. Affordable on the evidence
# that NRV=3 already wins WHILE spilling 23-38 reloads — chains beat pressure on this kernel.
# NOTE the U pointer parameter MUST be named `Up`: the emitted slab body references `Up` directly
# (it is inlined here, not passed as an argument), so a `pU` parameter leaves the body resolving `Up`
# to a nonexistent module global and it fails at RUNTIME, not at generation.
@generated function _fusedT_pair_tiny!(
        ::Val{K}, ::Val{NRVe}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int,
        Up::Ptr{T}, ldu::Int, rp::Ptr{T}
    ) where {K, NRVe, T}
    W = _vwidth(T); MR = _GT_MR
    (W == 8 && MR == 8 && K % MR == 0) ||
        return :(throw(AssertionError("tiny fusedT pair requires W==MR==8 and K%MR==0")))
    ldp = (NRVe + 1) * W                       # one shared P: stripe0 [0,NRVe*W), stripe1 [NRVe*W, ldp)
    body = quote end
    for si in (K ÷ MR - 1):-1:0                # bottom slab first: back-substitution runs upward
        s = si * MR; ng = K - s - MR
        # stripe0: NRVe wide at P/B column base 0.  stripe1: 1 wide at base NRVe.
        append!(body.args, _slab_body_ord(T, MR, NRVe, s, K, ldp, ng, 0, false, :a).args)
        append!(body.args, _slab_body_ord(T, MR, 1, s, K, ldp, ng, NRVe, false, :b).args)
    end
    push!(body.args, :(return nothing))
    return body
end

# TINY-K STRIPE: the general stripe's `si` loop unrolled, so each slab gets its literal gemm trip count.
# This is the "exhaustive specialisation" AOCL's tiny-k trsm bypass ships as 29-79 KB of hand-written
# kernels; expressed as one generator it is the same coverage with none of the maintenance.
@inline @generated function _fusedT_stripe_tiny!(
        ::Val{K}, ::Val{NRVe}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int,
        pU::Ptr{T}, ldu::Int, rp::Ptr{T}
    ) where {K, NRVe, T}
    MR = _GT_MR
    K % MR == 0 || return :(throw(AssertionError("tiny fusedT stripe requires K%MR==0")))
    W = _vwidth(T); sz = sizeof(T)
    body = Expr(:block, Expr(:meta, :inline))
    # Cold-operand prefetch of this stripe's B block + the U triangle, RUNTIME-gated on _EXPFLAG so one
    # build serves both arms of the A/B (branch-switching cost ~7 min per arm-run: a checkout
    # invalidates the pkgimage, so each arm paid a full precompile plus a 243 MB pkgimage load).
    # The flag is tested in the EMITTED code, not in the generator — a generator-time test would bake
    # the choice in at first specialisation and the toggle would silently do nothing.
    pf = Expr(:block)
    for v in 0:(NRVe - 1), l in 0:(W - 1)
        col = v * W + l
        for r in 0:(cld(K * sz, 64) - 1)
            push!(pf.args, :(_prefetch(pB + ((jc + $col) * ldb) * $sz + $(r * 64))))
        end
    end
    for c in 0:(K - 1)                              # U column c holds rows 0..c (upper triangle)
        for r in 0:(cld((c + 1) * sz, 64) - 1)
            push!(pf.args, :(_prefetch(pU + ($c * ldu) * $sz + $(r * 64))))
        end
    end
    push!(body.args, :(_EXPFLAG[_EXP2] && $pf))
    for si in (K ÷ MR - 1):-1:0                     # bottom slab first: back-substitution runs upward
        args = :(Val($(K - si * MR - MR)), Val(NRVe), Pp, pB, ldb, jc, pU, ldu, rp, $(si * MR))
        push!(body.args, Expr(:call, :_gemmtrsm_u_slab_ng!, args.args...))
    end
    push!(body.args, :(return nothing))
    return body
end

# Route a stripe to the straight-line sweep when KC is one of the multiples of MR at or below the tiny-k
# entry cap `_TRSM_DBASE`. Both bounds are existing consts — no new tuning constant. The chain is emitted
# from them at generation time, so a pinned `_TRSM_DBASE` re-derives its own coverage, and every `Val` is
# a generation-time literal (trim-safe: no runtime→Val).
@inline @generated function _fusedT_stripe_k!(
        ::Val{NRVe}, Pp::Ptr{T}, pB::Ptr{T}, ldb::Int, jc::Int, pU::Ptr{T},
        ldu::Int, rp::Ptr{T}, KC::Int, nfull::Int, rem::Int, MR::Int, sz::Int
    ) where {T, NRVe}
    fall = :(return _fusedT_stripe!(Val(NRVe), Pp, pB, ldb, jc, pU, ldu, rp, KC, nfull, rem, MR, sz))
    if _vwidth(T) != 8 || _GT_MR != 8
        return quote
            $(Expr(:meta, :inline))
            $fall
        end
    end
    chain = Expr(:block)
    for K in _GT_MR:_GT_MR:_trsm_dbase()
        push!(
            chain.args,
            :(KC == $K && return _fusedT_stripe_tiny!(Val($K), Val(NRVe), Pp, pB, ldb, jc, pU, ldu, rp))
        )
    end
    return quote
        $(Expr(:meta, :inline))
        if rem == 0 && !_EXPFLAG[_EXP3]      # rem>0 needs the ragged-tail mini-pack: general path
            $chain
        end
        $fall
    end
end
# `rev` = solve the ANTI-TRANSPOSED problem. With J the row-reversal, J·Aᵀ·J is upper triangular when A
# is upper, and  Aᵀ X = B  ⟺  (J Aᵀ J)(J X) = J B.  So an upper/no-trans slab kernel serves transA='T'
# unchanged — only the PACK index maps flip. That is what makes this cheap: the slab, tail and
# back-substitution kernels below are untouched, and after packing they execute the same instructions on
# the same addresses as the no-trans case. Verified for all eight (uplo, trans, diag) combinations,
# relerr ≤ 3.4e-16.
#
# SCOPE, and why the gates say `up` rather than dropping the uplo test entirely. In general
# Ũ[i,j] = tr ? A[K-1-j, K-1-i] : A[K-1-i, K-1-j], so for `up` the flipped pack reads A's UPPER triangle
# (r ≤ c, contiguous by column, as below) while for `!up` it would have to read the LOWER one — a
# different walk. Only the two `up` cases are implemented and verified here: (up, !tr) keeps its existing
# behaviour with rev=false, and (up, tr) — exactly what upper Cholesky's
# trsm!(side='L', uplo='U', transA='T') needs — takes the flip. The `!up` pair still falls through to
# `_trsm_base_invL!` / the ½-split recursion and pays the same deficit; extending to them is a second
# pack walk, not a new kernel.
#
# `rev` here is the OPERATOR's uplo: the effective triangle is upper iff `up != tr`, so rev = !(up != tr),
# which for the two `up` cases the gates admit is simply `tr`. Getting that predicate backwards silently
# double-applies the swap and still runs — check it against the identity, do not eyeball it.
# When it is set: A is packed flipped, so `directA` cannot be used (the flip needs a negative row stride,
# which is not expressible as a (pointer, ldu) pair), and the vectorised B packs (`useT`/`useT4`/`fusedT`)
# are bypassed for the scalar ones — the reversal folds into their index arithmetic for free, whereas the
# transposing packs would each need a lane reversal. That costs O(KC·NR) per stripe against O(KC²·NR) of
# solve, ~1% at the KC=125 the Cholesky path uses; revisit only if a profile says otherwise.
function _trsm_fused_L!(unit::Bool, A, B, rev::Bool = false)
    T = eltype(B); KC = size(A, 1); n = size(B, 2); sz = sizeof(T)
    W = _vwidth(T); NRV = _GT_NRV; MR = _GT_MR; NR = NRV * W
    lda = stride(A, 2); ldb = stride(B, 2)
    nfull = KC ÷ MR; rem = KC - nfull * MR
    # Buffer = P (KC×NR row-major, L1) ‖ compact U (KC×ldu col-major) ‖ recip (KC). Packing U once per leaf
    # fixes the parent-matrix large-`lda` scatter + keeps the per-stripe U re-reads on a compact L2-resident
    # panel (else the off-diagonal gemm evicts it → DRAM). ldu is forced ODD (KC|1): the slab reads U down a
    # column at stride ldu·sz, and a po2 ldu (KC=128) collapses those onto few L1 sets — an odd ld can never
    # be a way-stride multiple, so the re-reads stay conflict-free (mirrors `_odd_ld`, arena.jl).
    ldu = KC | 1
    # P is sized for the WIDEST stripe layout any path here can use, not just NR. The interleaved-pair
    # paths share one P across two stripes: 2*NR columns for `_fusedT_stripe_pair!`, NR+W for the tiny
    # `_fusedT_pair_tiny!`. Sizing P at NR silently overflowed into the U-pack region — harmless only by
    # accident at k=32 (directA leaves that region unused and `rp` sits beyond the spill), which is
    # exactly the kind of luck that turns into a corruption bug the moment directA is false.
    #
    # The sizing above is a CORRECTNESS fix and nothing more. An earlier version of this comment claimed
    # the resulting OFFSET was performance-critical (Zen3 n=128 0.942->0.995, n=32 0.927->0.9165, "the
    # only change is the layout"). RETRACTED 2026-08-10 — both halves were wrong:
    #   * n=32 could not have been affected at all. Square B at n=32 on AVX2 fails the `_GT_TRANSPOSE`
    #     conjunct below and routes to `_trsm_dense_L!`, which never allocates this buffer. bench/plots.jl
    #     uses that same square shape, so the gate cell takes that path too. That delta was cross-run
    #     drift between two commits, i.e. exactly the cross-run comparison our own rules forbid.
    #   * n=128 does not survive a controlled test. `_EXPINT[1]` was swept over a FULL L1-way period
    #     (0..512 slots = 4096 B = one way of a 32K 8-way L1) on both boxes: flat 1.000, and at Zen3
    #     k=128 with a clean instrument (base SE 0.0012) flat to +-0.004. A P/U set-conflict mechanism
    #     would have to show structure over a full period. It shows none.
    # `_EXPINT[1]` is kept as an inert sweep knob (default 0) so the negative result stays reproducible.
    # Do NOT reopen "workspace alignment" as a trsm lever without a NEW mechanism and a live-knob witness.
    # ESCAPE AUDIT (@scope arn): `buf` does not leave this block, and nothing derived from it leaves this
    # function. It is sliced into the raw `Pp` (P stripe) / `pU` (compact U) / `rp` (reciprocals)
    # pointers, which go to `_fusedT_pair_tiny!`, `_fusedT_stripe_pair!`, `_fusedT_stripe_k!`,
    # `_fused_packP_tr!`/`_tr4!`, `_gemmtrsm_u_slab!` and `_gemmtrsm_u_tail!`. Every one of those takes
    # raw `Ptr`s plus dims, reads/writes through them and returns; none stores a pointer in a field, a
    # global or a closure, and none outlives its call. Only solved values reach the caller's `B`.
    # Borrowed ONCE at the routine's entry, above the `while jc < n` stripe loop (`@scope` forbids a
    # borrow inside a loop, and the length is loop-invariant anyway).
    # `@leafscope`: this function inlines the fused side-L kernels, and `trsm@50` measured 3-5% below its
    # pre-arena value on both Zen3 and Zen4 with the handler in place. Unlike `_trsm_rl_fused_drv!` the
    # spill count here did not move (14 either way), so if this recovers the loss the cost is the
    # handler's own enter/leave rather than register pressure — and if it does not, the cause is the
    # borrow or its layout, not the scope. Either way the measurement discriminates.
    @leafscope arn begin
        buf = borrow!(arn, T, KC * 2 * NR + _EXPINT[1] + KC * ldu + KC)
        GC.@preserve A B buf begin
            pA = pointer(A); pB = pointer(B); Pp = pointer(buf)
            # U and the reciprocals start past the WIDEST P layout (2*NR), not past NR — the paired stripes
            # write P columns up to 2*NR and would otherwise land on top of the U pack.
            pU = Pp + (KC * 2 * NR + _EXPINT[1]) * sz; rp = pU + KC * ldu * sz
            # DIRECT-A: skip the compact-U pack and read A's upper triangle in place — the slab reads
            # U[row,col] = A[row,col] at stride `lduse`, so pass pA/lda. Taken when the triangle fits L1, or
            # when the columns of A that hold it span at most half of L2 (`KC·lda` elements; PDM: Derived from
            # `_L2_BYTES`). A contiguous span of that size fills no L2 set past its associativity, so the
            # column-strided reads of the slabs cannot conflict there, and the pack (`KC²/2` stores) costs
            # more than it saves: Zen4, 20 operands in turn, direct over packed 1.045 at k = n = lda = 100,
            # 1.036 at 128, 1.032 at 170, 1.00 at n = 1000. A block of a wide parent keeps the pack: at
            # lda = 4096 direct reads 0.96 at k = 100 and 170.
            # _EXP5 forces the pack.
            directA = (KC * KC * sz <= _L1_BYTES || KC * lda * sz <= _L2_BYTES ÷ 2) && !_EXPFLAG[_EXP5] && !rev
            pUsrc = pA; lduse = lda
            if !directA
                if rev
                    # Ũ = J·Aᵀ·J, i.e. Ũ[i,j] = A[KC-1-j, KC-1-i]. Walk the SOURCE the same way as below
                    # (by column c, rows r ≤ c) so A is still read contiguously; only the writes into the
                    # compact panel become ldu-strided. i = KC-1-c, j = KC-1-r, and r ≤ c ⟹ i ≤ j, so the
                    # result is upper-triangular exactly as the kernels require.
                    @inbounds for c in 0:(KC - 1)
                        for r in 0:c
                            unsafe_store!(
                                pU, unsafe_load(pA, r + c * lda + 1),
                                (KC - 1 - c) + (KC - 1 - r) * ldu + 1
                            )
                        end
                    end
                else
                    @inbounds for c in 0:(KC - 1)                 # pack A's upper triangle → compact U (odd ldu)
                        for r in 0:c
                            unsafe_store!(pU, unsafe_load(pA, r + c * lda + 1), r + c * ldu + 1)
                        end
                    end
                end
                pUsrc = pU; lduse = ldu
            end
            @inbounds for i in 0:(KC - 1)                          # recips always packed (contiguous rp panel)
                ii = rev ? KC - 1 - i : i                          # Ũ[i,i] = A[KC-1-i, KC-1-i]
                unsafe_store!(rp, unit ? one(T) : inv(unsafe_load(pA, ii + ii * lda + 1)), i + 1)
            end
            # AVX-512 f64: vectorized 8×8-transpose pack (const-folds). NOTE: the transpose reads 8 B-columns at
            # stride ldb·sz simultaneously for the in-register 8×8 block — when ldb·sz is a big power-of-2 multiple
            # (po2 n) those 8 accesses share low-12 bits → 4K-aliasing stall (measured +3.5%@512 / +1.7%@1024 from
            # padding B). FALSIFIED fix: routing the aliased stride to the alias-free column-outer scalar pack
            # regressed −0.9% (the scalar per-element cost outweighs the aliasing) — do NOT retry. The residual is
            # structural. THE OLD CLAIM HERE WAS WRONG and it cost real time before anyone checked it: it said
            # AOCL "reads B via row-lane direct-B broadcasts (1 contiguous stream, no transpose)" and that
            # escaping the aliasing needs a row-lane microkernel family. DISASSEMBLING THE SHIPPED LIBRARY
            # REFUTES THAT (2026-08-12, AOCL_jll libblis-mt.so, not stripped). The BLOCKED kernel AOCL has
            # for this case — WHICH IS NOT PROVEN TO BE THE ONE IT RUNS AT n=128/256; see the dispatch note
            # below — is `bli_dgemmtrsm_u_zen4_asm_8x24`: a FUSED gemmtrsm at an 8×24 register tile — the
            # same structure and the same tile shape as ours (_GT_MR=8, _GT_NR=NRV·W=24). Opcode mix: 375
            # vfmadd231pd · 141 vbroadcastsd · 78 vmovupd + 56 vmovapd · 48 vshuff64x2 · 45 vmulpd ·
            # 24 vscatterqpd + 24 kxnorw · 24 vfmsub231pd · 21 vsubpd. It SHUFFLES (48 cross-lane permutes),
            # so "no transpose" is false, and it has ZERO gathers — reads come contiguously out of packed
            # panels and only the write-back to arbitrarily-strided C is scattered under an all-ones mask
            # (24 scatters × 8 lanes = 192 = exactly one 8×24 tile).
            # Corroborated from our side: the no-transpose formulation that DOES exist in-tree (trsv per
            # column, the AD/generic branch) measures 3.8–7.9× SLOWER, because putting rows in lanes pays the
            # full back-substitution chain once per COLUMN instead of amortising it across NR columns.
            # CONSEQUENCE: there is no row-lane microkernel to chase. Do not re-open "row-lane" on the
            # strength of the old comment again.
            #
            # DISPATCH IS UNVERIFIED, AND THIS IS THE OPEN QUESTION. Identifying the blocked kernel by symbol
            # shape proves the kernel EXISTS, not that it RUNS at our binding sizes. The same library ships a
            # separate unpacked small-matrix family — `bli_dtrsm_small_AltXB_AuXB_AVX512` (AuXB = A-upper·X=B,
            # i.e. exactly our case), `bli_trsm_small`, `bli_trsm_small_AVX512` — and `dtrsm_blis_impl`
            # contains a dimension-dispatch maze (constants 49/50/58/96/120/138/199/1020/1811/2499/3219/
            # 4299/13999 plus log10 calls, an indirect call) that plausibly routes n=128/256 there. That
            # kernel is scalar-heavy and does NO packing (census: 532 vmovsd, 372 vmulsd, 174 vsubsd, 74
            # vdivsd, 108 vfmadd231pd, 0 scatters). If it is what wins those cells, then the lever is ENTRY
            # AND PACKING OVERHEAD — the recurring culprit in this repo — and not macro-kernel strategy, and
            # every rate/IPC/tile comparison made against the blocked kernel was against the wrong code.
            # SETTLE THIS BEFORE ACTING ON n=128/256: decode the branch region of `dtrsm_blis_impl` for
            # (side=L, uplo=U, trans=N, m=n=128), or read `bla_trsm_amd.c` at the artifact's version, where
            # those thresholds appear as named constants. No benchmark needed.
            # `!rev` on the three transposing packs: each would need a lane reversal to fold in the flip
            # (an 8-lane `shufflevector` for useT/fusedT, a 4-lane one for useT4), and `fusedT` additionally
            # reads and writes B IN PLACE, so its reversal would have to be applied twice consistently. The
            # scalar packs get the flip for free in their index arithmetic. Cost is one O(KC·NR) pack per
            # stripe against O(KC²·NR) of solve — measure before reaching for the vector variants.
            # `!rev` on the 8-wide pack but NOT the 4-wide one below, because that is where they MEASURED
            # differently — potrfU native arm, µs, after the reversed packs landed:
            #     n            512     768    1000
            #     Zen3  W=4  lever 1084.9  3377.5  7700.6   native 1021.2  3187.4  6975.9   (+6.2/+6.0/+10.4%)
            #     neuro  W=8  lever 1709.7  5536.7 11996.1   native 2126.0  6759.3 14666.8   (−24/−22/−22%)
            # and Zen5's native at n=1000 was 12059.8 with the SCALAR pack before this, so the 8-wide
            # reversal made it worse, not better. Hypothesis (not verified): reversing 8 f64 lanes is a full
            # cross-lane vpermpd per vector — 16 per block across pack+unpack, on top of `_tr8x8`'s own
            # shuffles — where the 4-lane reversal is cheap. AVX-512 therefore keeps the scalar pack for rev,
            # which is what it did before and what measured better. The 8-wide reversed code stays (it is
            # correct, and verified) so a future profile can re-test it cheaply.
            useT = _GT_TRANSPOSE
            useT4 = (W == 4)                                             # AVX2: vectorized 4×4 transpose pack (lever 2)
            rowouter = useT ? true : _fused_pack_rowouter(ldb, NR, sz)   # AVX2/edges: scalar orientation predicate
            # `!rev` on fusedT and NOT on useT: the fusedT slabs SKIP the pack round-trip entirely (they read
            # B direct and write it back transposed), so they never see the reversal the pack applies and
            # would be silently wrong under rev. The plain useT/useT4 packs do carry it — see
            # `_packP_tr_blk!`/`_fused_packP_tr4!`. Reversing inside the fusedT slab generators is possible
            # (one lane reverse on load and on store) but it is the hairiest code here; do it only if a
            # profile says the pack round-trip is costing the rev path real time.
            fusedT = _TRSM_FUSEDT_ON[] && useT && !rev       # Lever 1: skip the pack round-trip (full stripes)
            # Tiny-k stripe width. At KC ≤ _TRSM_DBASE the NRV=3 slab is the ONLY spilling shape (asm scan:
            # 23-38 reloads at NRV=3, 0-1 at NRV=2, 0 at NRV=1) AND an NR=24 stripe leaves n=32 as 24+8, so a
            # quarter of the columns run as a Val(1) tail whose back-substitution has no ILP to hide its
            # serial chain — the exact deficit the falsified per-v experiment above quantified at +10-20%.
            # NR=2W makes n=32 two clean Val(2) stripes: spill-free AND 2-wide ILP. U is KC²/2 ≤ 4 KB here so
            # the extra per-stripe U re-read stays L1-resident, which is why this is a tiny-k-only choice.
            NRl = (_EXPFLAG[_EXP1] && KC <= _trsm_dbase()) ? 2 * W : NR
            # _EXP7 — ILP lever. At exactly n = NR+W with a tiny KC (the gate cell: k=32, n=32 = 24+8) solve
            # BOTH stripes in one paired body so their independent back-substitution chains overlap, instead
            # of running them back to back with only one chain ever in flight. Buffer note: the pair uses a
            # shared P of row stride NR+W, which is <= the KC*NR+... allocation already made above.
            # Pair path is ON by default now (measured 0.8522 paired/sequential, n=240, 22.7 SE,
            # bit-for-bit identical output). _EXP7 is retained INVERTED as the A/B disable so the
            # sequential arm stays reachable in-process.
            if !_EXPFLAG[_EXP7] && fusedT && rem == 0 && n == NR + W && KC == 32
                _fusedT_pair_tiny!(Val(32), Val(NRV), Pp, pB, ldb, 0, pUsrc, lduse, rp)
            else
                jc = 0
                while jc < n
                    wid = min(NRl, n - jc)                        # real columns this stripe (last may be < NRl)
                    # A ragged column tail of ≤ W÷2 columns runs at W÷2 lanes instead of padding to W: the pad lanes are
                    # dead work, and at NRV=1 there is no second chain for them to overlap. See `_gemmtrsm_u_slab_l!`.
                    narrowT = W == 8 && wid < W && 2 * wid <= W && (@inbounds _EXPINT[9]) != 1
                    # PAD WIDTH, not NR. The fusedT branches below take wid in {NR, 2W, W}; everything else
                    # falls here and USED TO BE PADDED OUT TO THE FULL NR with zeros, so a 2-column tail was
                    # solved as 24 columns — 12x the work. The comment above says "gate n is a multiple of W,
                    # so the tail is always 8 or 16 wide": TRUE when the ladder was all powers of two, FALSE
                    # since the non-po2 sizes landed. n=50 stripes 24+24+2 and n=100 stripes 24x4+4, and those
                    # 2- and 4-wide tails are exactly the red cells (Zen4 0.79, Zen5 0.80).
                    # The pad is internal to P — the unpack writes back only `wid` columns — so narrowing it to
                    # the smallest W-multiple covering wid is safe, and the solve already takes the stripe width
                    # as a compile-time Val(NRV). NRVp in 1:NRV, so a 3-way branch covers it.
                    NRp = narrowT ? W ÷ 2 : min(NR, cld(wid, W) * W)
                    NRVp = max(1, NRp ÷ W)
                    # fusedT handles any W-MULTIPLE stripe width at its TRUE NRV — the full NR (Val NRV) AND the
                    # ragged W / 2W tails that `n mod NR` produces — with NO padding (gate n is a multiple of W, so
                    # the tail is always 8 or 16 wide; that padding to NR was the whole small-n gap). Concrete-Val
                    # branches (trim-safe: no runtime→Val). Non-W-multiple wid falls to the pack path below.
                    # PAIR TWO ADJACENT FULL STRIPES so their back-substitution chains overlap.
                    # DOMAIN IS SMALL KC, and that is measured, not assumed: at KC <= _TRSM_DBASE each slab's
                    # gemm runs only ~12 trips on average and cannot hide the serial chain, so a second chain
                    # pays (n=32 gate 0.898 -> 1.105). At larger KC the gemm already runs up to KC-s-MR trips
                    # and supplies that independent work itself, so pairing only adds register pressure
                    # (2*MR*NRV = 48 live accumulators against 32) — measured 6.2% / 4.2% / 2.6% SLOWER at
                    # k=128 / 256 / 512, the penalty shrinking exactly as the gemm's share of the slab grows.
                    # Hence the guard is the existing tiny-k cap, not a size literal. `rem > 0` (ragged bottom
                    # rows) keeps the single-stripe path: the tail needs its own mini-pack.
                    #
                    # THE REGISTER EXPLANATION ABOVE IS REAL BUT NOT BINDING — an earlier revision of this note
                    # called it simply "wrong", which overstated it. The spill is there: an asm audit counts 78
                    # spill/reload vector moves in the paired slab's loop against ZERO in the shipped 24-accumulator
                    # one (same detector, so the zero is trustworthy). What is wrong is treating the spill as the
                    # CAUSE, because removing it does not help — see the NRV=2 arm below.
                    # Re-measured 2026-08-11 on today's code: lifting the cap costs
                    # −6.6/−5.7/−2.5% at k=128/256/512 at the shipped NRV=3 (reproducing the recorded figures),
                    # but −10.8/−7.4/−4.1% under a PINNED NRV=2 — where a pair holds exactly 32 accumulators and
                    # CANNOT spill. Pairing loses MORE where there is no spill, so spilling is not the cause.
                    # What does scale the right way is L1 capacity for P: the stripe panel is KC·NR·8 bytes =
                    # 24 KiB at KC=128/NRV=3 against a 32 KiB L1, and pairing doubles it to 48 KiB; at NRV=2 it
                    # is 16 KiB → 32 KiB paired, i.e. exactly L1 with nothing left for U or B. Pairing at large
                    # KC is a CAPACITY failure, not a register failure. (NRV=2 is also worse unpaired — 17.86 vs
                    # 18.44 GF at n=128 — so the shipped NRV=3 stands.) Do not retry pairing at KC=128 by
                    # shrinking NRV; it needs a smaller P footprint, which means a smaller KC for the paired path.
                    if !_EXPFLAG[_EXP8] && fusedT && rem == 0 && NRl == NR &&
                            KC <= _trsm_dbase() && jc + 2 * NR <= n
                        _fusedT_stripe_pair!(Val(NRV), Pp, pB, ldb, jc, pUsrc, lduse, rp, KC, nfull, MR, sz)
                        jc += 2 * NR; continue
                    end
                    if fusedT && wid == NRl && NRl == NR
                        _fusedT_stripe_k!(Val(NRV), Pp, pB, ldb, jc, pUsrc, lduse, rp, KC, nfull, rem, MR, sz)
                        jc += NR; continue
                    elseif fusedT && wid == 2 * W
                        _fusedT_stripe_k!(Val(2), Pp, pB, ldb, jc, pUsrc, lduse, rp, KC, nfull, rem, MR, sz)
                        jc += 2 * W; continue
                    elseif fusedT && wid == W
                        _fusedT_stripe_k!(Val(1), Pp, pB, ldb, jc, pUsrc, lduse, rp, KC, nfull, rem, MR, sz)
                        jc += W; continue
                    end
                    # The half-width tail has 4 lanes per row of P: the 4×4 transpose pack moves a 4-column tail
                    # by vectors, where the 8×8 one has no full group and copies element by element.
                    if useT && !narrowT
                        _fused_packP_tr!(Pp, pB, ldb, jc, wid, KC, NRp, sz, rev)
                    elseif useT4 || narrowT                       # vectorized 4×4 transpose pack
                        _fused_packP_tr4!(Pp, pB, ldb, jc, wid, KC, NRp, sz, rev)
                    elseif rowouter                               # contiguous P writes; B read strided (non-aliasing)
                        @inbounds for i in 0:(KC - 1)
                            # rev: P row i takes B row KC-1-i (the J·B of the anti-transpose identity)
                            srow = pB + ((rev ? KC - 1 - i : i) + jc * ldb) * sz; drow = Pp + i * NRp * sz
                            for v in 0:(wid - 1)
                                unsafe_store!(drow, unsafe_load(srow + v * ldb * sz), v + 1)
                            end
                            for v in wid:(NRp - 1)
                                unsafe_store!(drow, zero(T), v + 1)
                            end
                        end
                    else                                          # contiguous B reads; strided P writes (po2-immune)
                        @inbounds for v in 0:(wid - 1)
                            scol = pB + (jc + v) * ldb * sz; dcol = Pp + v * sz
                            for i in 0:(KC - 1)                      # rev: read B row KC-1-i into P row i
                                unsafe_store!(dcol + i * NRp * sz, unsafe_load(scol + (rev ? KC - 1 - i : i) * sz))
                            end
                        end
                        @inbounds for v in wid:(NRp - 1), i in 0:(KC - 1)
                            unsafe_store!(Pp + (i * NRp + v) * sz, zero(T))
                        end
                    end
                    # Solve at the NARROWED stripe width. Val must be a compile-time constant, so branch on
                    # NRVp (1:NRV) rather than splicing a runtime value — a runtime->Val is exactly the
                    # `invoke ::Any` shape juliac --trim rejects.
                    if narrowT
                        rem > 0 && _gemmtrsm_u_tail_l!(Pp, NRp, pUsrc, lduse, rp, nfull * MR, KC, Val(4))
                        for si in (nfull - 1):-1:0
                            _gemmtrsm_u_slab_l!(Pp, NRp, pUsrc, lduse, rp, si * MR, KC, Val(MR), Val(4))
                        end
                    elseif NRVp == 1
                        rem > 0 && _gemmtrsm_u_tail!(Pp, NRp, pUsrc, lduse, rp, nfull * MR, KC, Val(1))
                        for si in (nfull - 1):-1:0
                            _gemmtrsm_u_slab!(Pp, NRp, pUsrc, lduse, rp, si * MR, KC, Val(MR), Val(1))
                        end
                    elseif NRVp == 2
                        rem > 0 && _gemmtrsm_u_tail!(Pp, NRp, pUsrc, lduse, rp, nfull * MR, KC, Val(2))
                        for si in (nfull - 1):-1:0
                            _gemmtrsm_u_slab!(Pp, NRp, pUsrc, lduse, rp, si * MR, KC, Val(MR), Val(2))
                        end
                    else
                        rem > 0 && _gemmtrsm_u_tail!(Pp, NRp, pUsrc, lduse, rp, nfull * MR, KC, Val(NRV))
                        for si in (nfull - 1):-1:0
                            _gemmtrsm_u_slab!(Pp, NRp, pUsrc, lduse, rp, si * MR, KC, Val(MR), Val(NRV))
                        end
                    end
                    if useT && !narrowT
                        _fused_unpackP_tr!(Pp, pB, ldb, jc, wid, KC, NRp, sz, rev)
                    elseif useT4 || narrowT
                        _fused_unpackP_tr4!(Pp, pB, ldb, jc, wid, KC, NRp, sz, rev)
                    elseif rowouter
                        @inbounds for i in 0:(KC - 1)                 # unpack P → B row-outer (contiguous P reads)
                            # rev: P row i belongs at B row KC-1-i (undo the J of J·X)
                            srow = Pp + i * NRp * sz; drow = pB + ((rev ? KC - 1 - i : i) + jc * ldb) * sz
                            for v in 0:(wid - 1)
                                unsafe_store!(drow + v * ldb * sz, unsafe_load(srow, v + 1))
                            end
                        end
                    else
                        @inbounds for v in 0:(wid - 1)               # unpack column-outer (contiguous B writes)
                            scol = Pp + v * sz; dcol = pB + (jc + v) * ldb * sz
                            for i in 0:(KC - 1)                      # rev: P row i belongs at B row KC-1-i
                                unsafe_store!(dcol + (rev ? KC - 1 - i : i) * sz, unsafe_load(scol + i * NRp * sz))
                            end
                        end
                    end
                    # `wid`, not NR: this path packs/solves/unpacks exactly `wid` real columns. Identical to the
                    # old `jc += NR` whenever NRl == NR (wid < NR only on the final partial stripe, where
                    # wid == n-jc ends the loop either way), but required once NRl < NR — there `wid` can be a
                    # full NRl stripe with columns still to come, and advancing by NR would SKIP NR-NRl of them.
                    jc += wid
                end
            end                                   # else-branch of the _EXP7 paired-stripe dispatch
        end
    end                                       # @scope arn
    return B
end

# ===== Whole-k packed fused gemmtrsm (side-L, upper, no-trans) — the shared-panel design =====
# The single-leaf `_trsm_fused_L!` is fed KC≤_TRSM_FUSED_BASE (≈64) blocks by the recursion, then the
# off-diagonal coupling is a SEPARATE peak-dgemm `_gemm_sub!` that writes B UNPACKED — so every leaf
# boundary re-reads/re-packs B (measured 14–20% of the leaf) AND the small-KC leaves pay a large 1/k
# tax (back-sub latency ≈ MR/k, transpose-pack ≈ 1/k → ~40% overhead at KC=64). BLIS/AOCL avoid BOTH:
# one gemmtrsm sweep per stripe whose gemm portion accumulates against the WHOLE packed solved-X tail
# (no separate off-diagonal gemm, no re-pack), at whole-k so the 1/k tax vanishes. This is that sweep.
#
# U is packed ONCE per call into MR-row micropanels (unit-stride gemm reads, mirroring BLIS packed-A).
# MEASURED CAVEAT: packing did NOT lift the slab gemm — the whole-k sweep runs ~40.6 GF packed OR
# unpacked (the ~35 GF figure was the SMALL-KC recursion leaf, back-sub-latency-bound, not U-stride-
# bound). Kept as the structurally-correct BLIS shared-panel layout (substrate for the next lever); the
# residual to AOCL's 42 GF is the microkernel rate, not the re-pack (see the _TRSM_FULLPACK_ON note).
# Micro-panel si (rows [s,s+MR), s=si·MR) is MR×(k−s) column-major: MP_si[c·MR+r] = U[s+r, s+c], c∈[0,k−s).
# gemm reads U[s+r,kk] = MP_si[(kk−s)·MR+r] (kk≥s+MR); back-sub reads U[s+j,s+i] = MP_si[i·MR+j] (j<i).
# Below-diagonal diag-block entries (r>c) are stored but never read (upper-tri). Offset closed-form
# (no per-slab table): _mp_off(si) = MR·si·k − MR²·si·(si−1)/2. AVX-512-f64 only (needs the 8×8 pack).
@inline _mp_off(si::Int, k::Int, MR::Int) = MR * si * k - (MR * MR * si * (si - 1)) ÷ 2

# One MR-row slab × one NR-column stripe, reading U from its packed micropanel MPp (unit stride). Same
# structure as `_gemmtrsm_u_slab!` but the gemm kk-loop spans the FULL tail [s+MR,KC) (the whole solved-X
# panel, = the recursion's off-diagonal fused in) and U reads are unit-stride within the micropanel.
@inline @generated function _gemmtrsm_u_slab_packed!(
        Pp::Ptr{T}, ldp::Int, MPp::Ptr{T}, rp::Ptr{T},
        s::Int, KC::Int, ::Val{MR}, ::Val{NRV}
    ) where {T, MR, NRV}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    for r in 0:(MR - 1), v in 0:(NRV - 1)
        push!(body.args, :($(Symbol(:c, r, :_, v)) = zero($V)))
    end
    inner = quote end                                     # gemm: acc[r][v] += U[s+r,kk]·P[kk][v]
    push!(inner.args, :(ub = MPp + (kk - s) * $(MR * sz)))  # &MP_si[(kk−s)·MR] = U[s:,kk] column (MR contig)
    for v in 0:(NRV - 1)
        push!(inner.args, :($(Symbol(:x, v)) = vload($V, Pp + (kk * ldp + $(v * W)) * $sz)))
    end
    for r in 0:(MR - 1)
        push!(inner.args, :(u = $V(unsafe_load(ub + $(r * sz)))))
        for v in 0:(NRV - 1)
            cs = Symbol(:c, r, :_, v)
            push!(inner.args, :($cs = muladd(u, $(Symbol(:x, v)), $cs)))
        end
    end
    push!(
        body.args, :(
            for kk in UnitRange(s + $MR, KC - 1)
                $inner
            end
        )
    )
    for r in 0:(MR - 1), v in 0:(NRV - 1)                          # subtract: acc = B[s+r] − acc
        cs = Symbol(:c, r, :_, v)
        push!(body.args, :($cs = vload($V, Pp + ((s + $r) * ldp + $(v * W)) * $sz) - $cs))
    end
    for i in (MR - 1):-1:0                                     # back-substitution, critical-path-first
        push!(body.args, :(d = $V(unsafe_load(rp + (s + $i) * $sz))))
        for v in 0:(NRV - 1)
            push!(body.args, :($(Symbol(:c, i, :_, v)) = $(Symbol(:c, i, :_, v)) * d))
        end
        for j in (i - 1):-1:0
            push!(body.args, :(u = $V(unsafe_load(MPp + $((i * MR + j) * sz)))))
            for v in 0:(NRV - 1)
                cj = Symbol(:c, j, :_, v); ci = Symbol(:c, i, :_, v)
                push!(body.args, :($cj = muladd(-u, $ci, $cj)))
            end
        end
    end
    for r in 0:(MR - 1), v in 0:(NRV - 1)
        push!(body.args, :(vstore($(Symbol(:c, r, :_, v)), Pp + ((s + $r) * ldp + $(v * W)) * $sz)))
    end
    push!(body.args, :(return nothing))
    return body
end

# ── Fused first/last-touch-transpose slab (Lever 1: skip the P transpose round-trip) ──────────────
# Same math as `_gemmtrsm_u_slab_packed!` but reads its OWN MR rows STRAIGHT from B (in-register 8×8
# transpose) for the subtract, and writes the solved rows BOTH to P (row-major, so upper slabs' gemm
# reuses them) AND transposed back to B (col-major, final). Eliminates the standalone _fused_packP_tr!
# and _fused_unpackP_tr! passes (the pack round-trip = 9.4% of the stripe at k=128, decomposed). The
# gemm phase is UNCHANGED (contiguous vloads from row-major P, written once by the solving slab; no
# re-transpose on reuse — the P memoization Fable's design keeps). REQUIRES W==MR==8 (AVX-512 f64) and
# a FULL stripe (all NRV column-blocks real, no zero-pad) — the driver routes the ragged last stripe to
# the old pack path. jc = this stripe's first B-column; s = slab top row. Design: Fable consult 2026-07.
@inline @generated function _gemmtrsm_u_slab_fusedT!(
        Pp::Ptr{T}, ldp::Int, pB::Ptr{T}, ldb::Int, jc::Int,
        MPp::Ptr{T}, rp::Ptr{T}, s::Int, KC::Int, ::Val{MR}, ::Val{NRV}
    ) where {T, MR, NRV}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    # AVX-512-f64 (W==MR==8) only. Generate a throw-body (never an assert) for other widths so GENERATION
    # always succeeds: the driver's fusedT branch is runtime-dead off AVX-512 (gated by _GT_TRANSPOSE), but
    # StrictMode's full-inference dogfood still expands this @generated call on AVX2 — a generation-time
    # @assert there crashes CI (the W=4 runner). The throw-expr compiles cleanly and is never executed.
    (W == 8 && MR == 8) || return :(throw(AssertionError("fusedT slab requires W==MR==8 (AVX-512 f64)")))
    body = quote end
    for r in 0:(MR - 1), v in 0:(NRV - 1)
        push!(body.args, :($(Symbol(:c, r, :_, v)) = zero($V)))
    end
    inner = quote end                                     # gemm: acc[r][v] += U[s+r,kk]·P[kk][v]
    push!(inner.args, :(ub = MPp + (kk - s) * $(MR * sz)))
    for v in 0:(NRV - 1)
        push!(inner.args, :($(Symbol(:x, v)) = vload($V, Pp + (kk * ldp + $(v * W)) * $sz)))
    end
    for r in 0:(MR - 1)
        push!(inner.args, :(u = $V(unsafe_load(ub + $(r * sz)))))
        for v in 0:(NRV - 1)
            cs = Symbol(:c, r, :_, v)
            push!(inner.args, :($cs = muladd(u, $(Symbol(:x, v)), $cs)))
        end
    end
    push!(
        body.args, :(
            for kk in UnitRange(s + $MR, KC - 1)
                $inner
            end
        )
    )
    # subtract: read own MR rows of B directly (block v = 8 cols [jc+v·8, jc+v·8+8), 8-row vloads down
    # cols = contiguous), transpose in-register → row-vectors, acc = B[s+r] − acc. bc_l/br_r reused per v.
    for v in 0:(NRV - 1)
        for l in 0:(W - 1)
            push!(body.args, :($(Symbol(:bc, l)) = vload($V, pB + ((s) + (jc + $(v * W + l)) * ldb) * $sz)))
        end
        brs = Expr(:tuple, (Symbol(:br, l) for l in 0:(W - 1))...)
        bcs = (Symbol(:bc, l) for l in 0:(W - 1))
        push!(body.args, Expr(:(=), brs, :(_tr8x8($(bcs...)))))
        for r in 0:(MR - 1)
            cs = Symbol(:c, r, :_, v)
            push!(body.args, :($cs = $(Symbol(:br, r)) - $cs))
        end
    end
    for i in (MR - 1):-1:0                                     # back-substitution, critical-path-first
        push!(body.args, :(d = $V(unsafe_load(rp + (s + $i) * $sz))))
        for v in 0:(NRV - 1)
            push!(body.args, :($(Symbol(:c, i, :_, v)) = $(Symbol(:c, i, :_, v)) * d))
        end
        for j in (i - 1):-1:0
            push!(body.args, :(u = $V(unsafe_load(MPp + $((i * MR + j) * sz)))))
            for v in 0:(NRV - 1)
                cj = Symbol(:c, j, :_, v); ci = Symbol(:c, i, :_, v)
                push!(body.args, :($cj = muladd(-u, $ci, $cj)))
            end
        end
    end
    # store: solved rows → P row-major (for upper slabs' gemm reuse) AND transposed → B col-major (final).
    for v in 0:(NRV - 1)
        for r in 0:(MR - 1)
            push!(body.args, :(vstore($(Symbol(:c, r, :_, v)), Pp + ((s + $r) * ldp + $(v * W)) * $sz)))
        end
        ccs = Expr(:tuple, (Symbol(:cc, l) for l in 0:(W - 1))...)
        cvs = (Symbol(:c, r, :_, v) for r in 0:(MR - 1))
        push!(body.args, Expr(:(=), ccs, :(_tr8x8($(cvs...)))))
        for l in 0:(W - 1)
            push!(body.args, :(vstore($(Symbol(:cc, l)), pB + ((s) + (jc + $(v * W + l)) * ldb) * $sz)))
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Ragged bottom tail (rem<MR rows, no rows below → pure back-sub), reading the rem×rem packed micropanel
# MPt (col-major, ld=rem): U[base+jr,base+ir] = MPt[ir·rem+jr]. Rare (k not a multiple of MR).
@inline function _gemmtrsm_u_tail_packed!(
        Pp::Ptr{T}, ldp::Int, MPt::Ptr{T}, rp::Ptr{T},
        base::Int, KC::Int, rem::Int, ::Val{NRV}
    ) where {T, NRV}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    @inbounds for i in (KC - 1):-1:base
        ir = i - base; d = V(unsafe_load(rp + i * sz))
        for v in 0:(NRV - 1)
            q = Pp + (i * ldp + v * W) * sz
            ci = vload(V, q) * d; vstore(ci, q)
            for j in (i - 1):-1:base
                u = V(unsafe_load(MPt + (ir * rem + (j - base)) * sz))
                qj = Pp + (j * ldp + v * W) * sz
                vstore(muladd(-u, ci, vload(V, qj)), qj)
            end
        end
    end
    return nothing
end

# Pack A's upper triangle → MR-row micropanels (MP) + reciprocal diagonal (rp). One pass per trsm call.
function _pack_U_micro!(
        MP::Ptr{T}, rp::Ptr{T}, pA::Ptr{T}, lda::Int, k::Int, unit::Bool,
        MR::Int, nfull::Int, rem::Int
    ) where {T}
    sz = sizeof(T)
    @inbounds for si in 0:(nfull - 1)
        s = si * MR; moff = _mp_off(si, k, MR)
        for c in 0:(k - s - 1)
            dst = MP + (moff + c * MR) * sz
            src = pA + (s + (s + c) * lda) * sz            # &A[s, s+c]
            for r in 0:(MR - 1)
                unsafe_store!(dst + r * sz, unsafe_load(src + r * sz))
            end
        end
    end
    if rem > 0
        s = nfull * MR; moff = _mp_off(nfull, k, MR)
        @inbounds for c in 0:(rem - 1), r in 0:(rem - 1)
            unsafe_store!(MP + (moff + c * rem + r) * sz, unsafe_load(pA + ((s + r) + (s + c) * lda) * sz))
        end
    end
    @inbounds for i in 0:(k - 1)
        unsafe_store!(rp + i * sz, unit ? one(T) : inv(unsafe_load(pA + (i + i * lda) * sz)))
    end
    return nothing
end

# Whole-k driver: solve U·X=B in place, U upper k×k, B k×n wide — ONE packed sweep, NO recursion. P is
# k×NR row-major (per NR-column stripe, reused; L2-resident at gate k). U packed once (½L3-bounded, see
# _TRSM_FULLPACK_MAX). Column stripes OUTER / slabs INNER — P stays hot across a stripe's whole solve.
function _trsm_fused_full_L!(unit::Bool, A, B)
    T = eltype(B); k = size(A, 1); n = size(B, 2); sz = sizeof(T)
    W = _vwidth(T); NRV = _GT_NRV; MR = _GT_MR; NR = NRV * W
    lda = stride(A, 2); ldb = stride(B, 2)
    nfull = k ÷ MR; rem = k - nfull * MR
    packUlen = _mp_off(nfull, k, MR) + (rem > 0 ? rem * rem : 0)
    # ESCAPE AUDIT (@scope arn): as `_trsm_fused_L!` above. `buf` is sliced into the raw `Pp` / `MP` /
    # `rp` pointers, consumed by `_pack_U_micro!`, `_fused_packP_tr!`/`_unpackP_tr!`,
    # `_gemmtrsm_u_tail_packed!`, `_gemmtrsm_u_slab_packed!` and `_gemmtrsm_u_slab_fusedT!` — all raw-`Ptr`
    # kernels that read/write and return, storing no pointer anywhere. Nothing borrowed outlives the block
    # and only solved values land in the caller's `B`. One borrow at entry, above the stripe loop.
    @scope arn begin
        buf = borrow!(arn, T, k * NR + packUlen + k)
        GC.@preserve A B buf begin
            pA = pointer(A); pB = pointer(B); Pp = pointer(buf)
            MP = Pp + k * NR * sz; rp = MP + packUlen * sz
            _pack_U_micro!(MP, rp, pA, lda, k, unit, MR, nfull, rem)
            MPt = MP + _mp_off(nfull, k, MR) * sz
            jc = 0
            while jc < n
                wid = min(NR, n - jc)
                if _TRSM_FUSEDT_ON[] && wid == NR
                    # Fused first/last-touch transpose (Lever 1): no standalone pack/unpack. The ragged tail
                    # rows (rem<MR) still need to live in P for the full slabs' gemm reuse, so mini-pack them
                    # (rem×NR, tiny), solve, and unpack at stripe end; the full slabs read/write B directly.
                    if rem > 0
                        b0 = nfull * MR
                        @inbounds for v in 0:(NR - 1), i in 0:(rem - 1)                # pack tail rows B→P (contiguous cols)
                            unsafe_store!(Pp + ((b0 + i) * NR + v) * sz, unsafe_load(pB + ((b0 + i) + (jc + v) * ldb) * sz))
                        end
                        _gemmtrsm_u_tail_packed!(Pp, NR, MPt, rp, b0, k, rem, Val(NRV))
                        @inbounds for v in 0:(NR - 1), i in 0:(rem - 1)                # unpack tail rows P→B
                            unsafe_store!(pB + ((b0 + i) + (jc + v) * ldb) * sz, unsafe_load(Pp + ((b0 + i) * NR + v) * sz))
                        end
                    end
                    for si in (nfull - 1):-1:0
                        _gemmtrsm_u_slab_fusedT!(Pp, NR, pB, ldb, jc, MP + _mp_off(si, k, MR) * sz, rp, si * MR, k, Val(MR), Val(NRV))
                    end
                else
                    _fused_packP_tr!(Pp, pB, ldb, jc, wid, k, NR, sz)
                    rem > 0 && _gemmtrsm_u_tail_packed!(Pp, NR, MPt, rp, nfull * MR, k, rem, Val(NRV))
                    for si in (nfull - 1):-1:0
                        _gemmtrsm_u_slab_packed!(Pp, NR, MP + _mp_off(si, k, MR) * sz, rp, si * MR, k, Val(MR), Val(NRV))
                    end
                    _fused_unpackP_tr!(Pp, pB, ldb, jc, wid, k, NR, sz)
                end
                jc += NR
            end
        end
    end                                       # @scope arn
    return B
end
# Same-process A/B switch for the whole-k packed sweep vs the recursion+single-leaf path.
# DEFAULT OFF: the shared-panel restructure eliminates the re-pack round-trip and is correct, but measured
# only reaches AOCL PARITY (~0.97 large-n, ~0.87 small-n) — NOT the ≥1.0 mandate. The re-pack was NOT the
# binding lever: the fused-slab microkernel intrinsically runs ~40.6 GF vs PB's own dgemm 43 / AOCL trsm 42,
# worst at small n (PB 31 vs AOCL 37 @128). It also shows a noise-level regression at po2 n=512, which the
# no-regression contract forbids. Kept behind this toggle as the validated re-pack-free substrate.
# FALSIFIED levers (measured Zen4, boost-locked, in-process A/B — do NOT re-try; bench/
# trsm_fullpack_gf.jl reproduces): (1) INVERTED-DIAGONAL epilogue (precompute inv of the MR×MR diagonal
# block at pack time, replace the serial back-sub with X=Vss·acc) — REGRESSED small-k (k=128 30.2 vs
# back-sub 31.5 GF), converged at large-k. The back-sub is NOT latency-bound: its MR×NRV=24 v-lanes across
# the MR rows already saturate ILP, so removing the serial chain buys nothing while the diag inversion adds
# pack-time cost. (2) C-TILE PREFETCH of the MR own-rows [s,s+MR) of P at slab entry — MEASURED NO-OP at
# every size (P is L2-resident straight from _fused_packP_tr!, so the "cold subtract-read" it targeted was
# never cold). The residual is the slab MICROKERNEL RATE (large-k plateau 40.6 vs dgemm 43 / AOCL 42) plus
# the O(k·n) transpose-pack + O(k²) U-pack OVERHEAD that dominates small-k (k=128 31 GF, amortizes to 40.6
# by k≥384) — NOT the back-sub, NOT prefetch. Next lever = the slab gemm tile geometry (8×3=24 acc, near
# the 32-zmm limit) and/or skipping the P round-trip at small-k, not the epilogue. Flip to true for the A/B.
const _TRSM_FULLPACK_ON = Ref(false)
# Whole-k cutoff: packed-U micropanels hold the upper triangle ≈ k²/2 elements; bound to ½·L3 residency
# (req#8): (k²/2)·sizeof(T) ≤ _L3_BYTES/2 ⟹ k ≤ isqrt(_L3_BYTES ÷ sizeof(T)). Above → recursion bottoms here.
const _TRSM_FULLPACK_MAX = isqrt(_L3_BYTES ÷ sizeof(Float64))
# Lower crossover: the whole-k sweep's flat overheads (transpose-pack O(k·NR), back-sub O(MR)/slab) amortize
# only for large k; below it the ½-split recursion — which runs its off-diagonal at TRUE dgemm peak (43 GF)
# vs the fused slab's ~40.6 — wins. Crossover ≈ where the k×NR P-stripe exceeds ~2·L1 (whole-k must stream
# P from L2, erasing the recursion's small-leaf L1 locality edge, so its lower overhead takes over): k ≥
# 2·L1/(NR·sizeof). Measured Zen4 crossover is 256<k≤384; the formula gives ≈342. EMPIRICAL crossover —
# req#8 debt (derive+fleet-validate), Preferences-overridable. Measured net: 512 0.889→0.90, 1024 0.94→0.97.
# PDM: Derived — formula over detected consts: `cld(2 * _L1_BYTES, _GT_NR * sizeof(Float64))`, the k at which the P-stripe outgrows 2·L1
const _TRSM_FULLPACK_MIN = @load_preference(
    "trsm_fullpack_min",
    cld(2 * _L1_BYTES, _GT_NR * sizeof(Float64))
)::Int

# B := op(A)⁻¹·B for a lower triangular A, real, side 'L'. The transposed triangle is copied into an
# arena block as an upper triangle U = Aᵀ, and the fused kernel solves with U (`tr`) or with Uᵀ (not
# `tr`). The direct transposed form reads A along its rows; the direct plain form has no fused kernel.
# The copy and the kernel's packing are a fixed cost per call, so the plain form takes this route for
# wide right sides only (`_trsm_left!`).
function _trsm_fused_lower!(unit::Bool, A, B, tr::Bool)
    k = size(A, 1)
    @scope arn begin
        M = borrow!(arn, eltype(B), k, k)
        _mat_tri!(M, A, k, false, true, unit)
        _trsm_fused_L!(unit, M, B, !tr)
    end
    return B
end

# Whether the plain lower solve of order k with `n` right-side columns (the whole problem's count, at
# most `_trsm_ncut()`) takes `_trsm_fused_lower!`. `_trsm_dense_L!` has a tiled form from k > `_CHOLW`²
# and its callers cap k at `_trsm_dbase()`, so with `_trsm_dbase() <= _CHOLW`² (a constant: true for
# 8 lanes, false for 4) every dense leaf is the untiled rank-1 form, and the fused kernel is faster
# once the right side repays the copy of the triangle. The column bounds are measured, not derived
# (req8-ok): Zen4, time of the dense route / time of this route, k × n:
#     k        n=8    12    16    24    32    48    64
#     24      1.02  1.09  1.56  1.87  2.12  2.50  2.70
#     32      1.12  1.05  1.50  1.89  1.97  2.46  2.44
#     64      0.75  0.83  1.09  1.32  1.43  1.70  1.93
#     100     0.68  0.79  0.91  1.05  1.22  1.31  1.43
#     128     0.40  0.45  0.64  0.77  0.94  1.59  1.86
# Every cell inside the bounds is at 1.12 or above, with a unit diagonal too. Zen5 has the same
# predicate and is not measured.
@inline _trsm_lower_untiled(k::Int, n::Int) =
    _trsm_dbase() <= _CHOLW * _CHOLW && n >= 4 * _CHOLW && 3 * n >= k

# side 'L': B := op(A)⁻¹·B, A k×k (k=size(B,1)), unscaled.
#
# `nroute` IS THE WHOLE PROBLEM'S COLUMN COUNT, not this call's. A threaded caller hands each worker a
# column band of B, and every predicate below that keys on `size(B, 2)` selects an ALGORITHM — a
# different base, a different recursion floor — so a worker reading its own narrower width would take a
# route the serial solve does not and return different bits. Routing from `nroute` keeps the route a
# function of the problem instead of the worker count. `-1` means "not split": read the width from B.
function _trsm_left!(up::Bool, tr::Bool, cj::Bool, unit::Bool, A, B, nroute::Int = -1)
    k = size(A, 1)
    nrt = nroute < 0 ? size(B, 2) : nroute
    route = cj ? 0 : _tri_sme_route(true, k, nrt, A, B)
    if route == 2
        return _sme_trsm!(true, up, tr, unit, A, B)
    elseif route == 1
        return _trsm_base_invL!(up, tr, unit, A, B, nrt)
    elseif !cj && _tri_sme_split(k, nrt, A, B, true)
        # halve: the leaves and the product between them reach the coprocessor
    elseif eltype(B) <: BlasReal && !cj
        # narrow B → dense base (few axpy calls); wide B → invL base (gemm-efficient). n is invariant under
        # the side-L row split, so the choice is consistent through the recursion.
        if nrt <= _trsm_ncut()
            # Narrow B. Prefer the fused gemmtrsm leaf for eligible mid-k (_TRSM_FUSED_MIN ≤ k ≤ _TRSM_FUSED_BASE):
            # it beats BOTH the scalar dense base (k≤32) AND the ½-split recursion that k>32 would otherwise fall
            # to — the `n≤_TRSM_NCUT` guard was intercepting square k=48/64 into that recursion, whose leaves are
            # the scalar dense base (~15 GF) vs the fused leaf's ~26 GF. Measured Zen4 vs AOCL: k=48 0.53→0.94,
            # k=64 0.48→0.82, k=32 0.51→0.67. Tiny k / non-fusable / trans keep the dense base.
            # `_GT_TRANSPOSE` REMOVED 2026-08-10 — same reason as the tiny-k bypass in `trsm!` (see the long
            # note there): it is the fusedT slabs' capability bit, not a crossover, and it stranded AVX2 on
            # the dense base at k=48/64 where the leaf measures 20.7% / 25.9% faster on Zen3.
            if up && _TRSM_FUSED_ON[] &&
                    _TRSM_FUSED_MIN <= k <= _TRSM_FUSED_BASE && _trsm_fusable(A, B)
                return _trsm_fused_L!(unit, A, B, tr)
            end
            if !up && (tr || _trsm_lower_untiled(k, nrt)) && _TRSM_FUSED_ON[] &&
                    _TRSM_FUSED_MIN < k <= _TRSM_FUSED_BASE && _trsm_fusable(A, B)
                return _trsm_fused_lower!(unit, A, B, tr)
            end
            k <= _trsm_dbase() && return _trsm_dense_L!(up, tr, unit, A, B)
        elseif up && !tr && _GT_TRANSPOSE && _TRSM_FULLPACK_ON[] &&
                _TRSM_FULLPACK_MIN <= k <= _TRSM_FULLPACK_MAX && _trsm_fusable(A, B)
            # Whole-k packed sweep (shared solved-X panel, no recursion / re-pack). AVX-512-f64, large-k only.
            return _trsm_fused_full_L!(unit, A, B)
        elseif up && _TRSM_FUSED_ON[] && k <= _TRSM_FUSED_BASE && _trsm_fusable(A, B)
            # Fused gemmtrsm leaf (1× flop). Fires at EVERY k ≤ base diagonal block, INCLUDING the ones the
            # n≥256 recursion descends into (B width unbounded — the leaf stripes over B's columns). The
            # recursion's off-diagonal `_gemm_sub!` stays peak dgemm; only the diagonal block is fused (1× flop)
            # vs invL's 2×-flop k=32 leaves. The old `size(B,2) ≤ base` restriction (AVX2 only) sent wide-B
            # n≥256 to those k=32 invL leaves instead — the whole AVX2 n≥256 gap (Fable-diagnosed 2026-07-15;
            # AVX-512 was already unrestricted via _GT_TRANSPOSE, so this only changes AVX2).
            return _trsm_fused_L!(unit, A, B, tr)
        elseif !up && _TRSM_FUSED_ON[] && _TRSM_FUSED_MIN < k <= _TRSM_FUSED_BASE && _trsm_fusable(A, B)
            return _trsm_fused_lower!(unit, A, B, tr)
        elseif k <= _trsm_base()
            return _trsm_base_invL!(up, tr, unit, A, B, nrt)
        end
    elseif eltype(B) <: BlasComplex                       # complex base (else fall through → gemm-blocked split)
        # nrhs is invariant under the row-split → decide the base once. Wide B: trtri-on-inverse base (its
        # O(k³) invert is amortized by the big off-diagonal gemm). Narrow B (standalone 96/128): trtri
        # overhead is exposed, so recurse into small j-outer bases + gemm subtract (OB's structure).
        # The gemmtrsm leaf beats BOTH bases (and the recursion into them) for every k it covers, so it
        # is taken before the narrow/wide split rather than from inside it — at k=128 one leaf measured
        # 40.4 GF against 35.7 for the two-64-leaves-plus-gemm recursion this recbase would pick.
        if up && !tr && k <= _ZGT_BASE && _cgt_ok(A, B)
            return _trsm_cgt_L!(Val(false), unit, k, A, B)
        end
        # LOWER no-trans: the same leaf's native mirror. This is zgetrf's blocked panel solve (and getrs /
        # potrs / trtrs lower), which fell to `_trsm_cmplx_dLN!` at ~3× AOCL's time before this branch.
        if !up && !tr && k <= _ZGT_BASE && _cgt_ok(A, B)
            return _trsm_cgt_L!(Val(true), unit, k, A, B)
        end
        # Transposed and conjugate-transposed: the same leaf on a copy of op(A)'s triangle.
        if tr && k <= _ZGT_BASE && _cgt_ok(A, B)
            return _trsm_cgt_T!(up, cj, unit, k, A, B)
        end
        recbase = nrt <= _fh_ctrsm_ncut() ? _fh_ctrsm_rec_l() : _TRMM_BASE
        if k <= recbase
            return _strided1(B) ? _trsm_cmplx_small_L!(up, tr, cj, unit, k, A, B) :
                _trsm_cmplx_base_L!(up, tr, cj, unit, k, A, B)
        end
    elseif k <= _TRMM_BASE                                 # AD/generic: trsv per column
        @inbounds for c in axes(B, 2)
            _trsv!(up, tr, cj, unit, k, A, view(B, :, c), 1)
        end
        return B
    end
    h = _trsplit(k)
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):k, (h + 1):k)
    B1 = view(B, 1:h, :); B2 = view(B, (h + 1):k, :)
    if up != tr                                       # solve B2, then B1 -= off·B2, then solve B1
        off = tr ? view(A, (h + 1):k, 1:h) : view(A, 1:h, (h + 1):k)
        _trsm_left!(up, tr, cj, unit, A22, B2, nroute)
        _gemm_sub!(B1, off, B2, tr, cj, nroute)
        _trsm_left!(up, tr, cj, unit, A11, B1, nroute)
    else                                              # solve B1, then B2 -= off·B1, then solve B2
        off = tr ? view(A, 1:h, (h + 1):k) : view(A, (h + 1):k, 1:h)
        _trsm_left!(up, tr, cj, unit, A11, B1, nroute)
        _gemm_sub!(B2, off, B1, tr, cj, nroute)
        _trsm_left!(up, tr, cj, unit, A22, B2, nroute)
    end
    return B
end

# side 'R' base: X·op(A)=B by column substitution. up≠tr ⇒ ascending (feeds lower-index columns);
# up==tr ⇒ descending. Subtract solved columns, then divide by the diagonal (unless unit).
function _trsm_right_base!(up::Bool, tr::Bool, cj::Bool, unit::Bool, k::Int, A, B)
    m = size(B, 1)
    coef(i, j) = tr ? (cj ? conj(A[j, i]) : A[j, i]) : A[i, j]
    @inbounds if up != tr
        for j in 1:k
            for i in 1:(j - 1)
                _axpy_col!(B, j, -coef(i, j), i, m)
            end
            unit || _scal_col!(B, j, inv(coef(j, j)), m)
        end
    else
        for j in k:-1:1
            for i in (j + 1):k
                _axpy_col!(B, j, -coef(i, j), i, m)
            end
            unit || _scal_col!(B, j, inv(coef(j, j)), m)
        end
    end
    return B
end

# Register-tiled trsm-R base (f64, GENERAL up/tr/unit): solve X·op(A)=B, X/B m×k, vectorized over m (B rows,
# contiguous). Mirror of the side-L tile with rows↔solve-columns swapped: block NC=4 SOLVE-COLUMNS, downdate
# the block against the ALREADY-SOLVED columns in one W-wide sweep (reuse each solved column's m-vector across
# the 4 block-cols), then a scalar in-block NC×NC coupling solve. coef(j,l)=A[j,l] (tr) or A[l,j]. Each B
# element written ~once vs the dense base's ~k passes. Measured Zen3 (trsmR gate, lower-T): +64–113%. Bit-id.
@inline function _trsm_tile_R_f64!(up::Bool, tr::Bool, unit::Bool, pA::Ptr{Float64}, lda::Int, pB::Ptr{Float64}, ldb::Int, m::Int, k::Int)
    # One body per combination of the three options, each compiled with them constant and out of line:
    # the body works on pointers only, so every caller and operand form shares the same eight bodies. A
    # body inlined with `up` and `tr` as run-time values keeps their branches in its loops, and its
    # speed then depends on the function it is inlined into (n = 32, side R, lower, transposed: 885 ns
    # in the entry's body on `Matrix`, 927 ns on `PtrMatrix`, 802 ns for the constant form).
    if unit
        return up ? (tr ? _trsm_tile_R_body!(Val(true), Val(true), Val(true), pA, lda, pB, ldb, m, k) : _trsm_tile_R_body!(Val(true), Val(true), Val(false), pA, lda, pB, ldb, m, k)) :
            (tr ? _trsm_tile_R_body!(Val(true), Val(false), Val(true), pA, lda, pB, ldb, m, k) : _trsm_tile_R_body!(Val(true), Val(false), Val(false), pA, lda, pB, ldb, m, k))
    else
        return up ? (tr ? _trsm_tile_R_body!(Val(false), Val(true), Val(true), pA, lda, pB, ldb, m, k) : _trsm_tile_R_body!(Val(false), Val(true), Val(false), pA, lda, pB, ldb, m, k)) :
            (tr ? _trsm_tile_R_body!(Val(false), Val(false), Val(true), pA, lda, pB, ldb, m, k) : _trsm_tile_R_body!(Val(false), Val(false), Val(false), pA, lda, pB, ldb, m, k))
    end
end
@noinline function _trsm_tile_R_body!(::Val{UNIT}, ::Val{UP}, ::Val{TR}, pA::Ptr{Float64}, lda::Int, pB::Ptr{Float64}, ldb::Int, m::Int, k::Int) where {UNIT, UP, TR}
    unit = UNIT; up = UP; tr = TR
    W = _CHOLW; NC = 4; nb = k ÷ NC; asc = (up != tr)
    @inline cf(j, l) = tr ? unsafe_load(pA, _clidx(j, l, lda)) : unsafe_load(pA, _clidx(l, j, lda))
    @inline function doblock(j0)                             # block solve-cols j0..j0+3
        solved = asc ? (1:(j0 - 1)) : ((j0 + NC):k)
        # With nothing solved yet the downdate would read and rewrite the same values; skipping it keeps
        # empty trip-counting loops out of the compiled body.
        i = 1
        isempty(solved) || @inbounds while i + W - 1 <= m    # vectorized downdate of the 4 block-cols over m
            a0 = vload(_CVF, _cvptr(pB, i, j0, ldb));     a1 = vload(_CVF, _cvptr(pB, i, j0 + 1, ldb))
            a2 = vload(_CVF, _cvptr(pB, i, j0 + 2, ldb)); a3 = vload(_CVF, _cvptr(pB, i, j0 + 3, ldb))
            for l in solved
                xv = vload(_CVF, _cvptr(pB, i, l, ldb))
                a0 = muladd(_CVF(-cf(j0, l)), xv, a0); a1 = muladd(_CVF(-cf(j0 + 1, l)), xv, a1)
                a2 = muladd(_CVF(-cf(j0 + 2, l)), xv, a2); a3 = muladd(_CVF(-cf(j0 + 3, l)), xv, a3)
            end
            vstore(a0, _cvptr(pB, i, j0, ldb));     vstore(a1, _cvptr(pB, i, j0 + 1, ldb))
            vstore(a2, _cvptr(pB, i, j0 + 2, ldb)); vstore(a3, _cvptr(pB, i, j0 + 3, ldb)); i += W
        end
        # The 1..W-1 rows left after the full vectors, one pass: a single row is a one-lane vector, two or
        # more rows are one masked vector (inactive lanes are never accessed).
        @inbounds if i <= m && !isempty(solved)
            @inline function tail4(::Type{Vh}, msk, ii) where {Vh}
                a0 = _ldm(Vh, _cvptr(pB, ii, j0, ldb), msk);     a1 = _ldm(Vh, _cvptr(pB, ii, j0 + 1, ldb), msk)
                a2 = _ldm(Vh, _cvptr(pB, ii, j0 + 2, ldb), msk); a3 = _ldm(Vh, _cvptr(pB, ii, j0 + 3, ldb), msk)
                for l in solved
                    xv = _ldm(Vh, _cvptr(pB, ii, l, ldb), msk)
                    a0 = muladd(Vh(-cf(j0, l)), xv, a0); a1 = muladd(Vh(-cf(j0 + 1, l)), xv, a1)
                    a2 = muladd(Vh(-cf(j0 + 2, l)), xv, a2); a3 = muladd(Vh(-cf(j0 + 3, l)), xv, a3)
                end
                _stm(a0, _cvptr(pB, ii, j0, ldb), msk);     _stm(a1, _cvptr(pB, ii, j0 + 1, ldb), msk)
                _stm(a2, _cvptr(pB, ii, j0 + 2, ldb), msk); _stm(a3, _cvptr(pB, ii, j0 + 3, ldb), msk)
            end
            m - i == 0 ? tail4(Vec{1, Float64}, nothing, i) : tail4(_CVF, Vec(ntuple(l -> l, Val(W))) <= (m - i + 1), i)
        end
        return @inbounds for t in (asc ? (0:(NC - 1)) : ((NC - 1):-1:0))    # in-block 4×4 coupling solve, vectorized over m
            jj = j0 + t; d = unit ? 1.0 : inv(cf(jj, jj)); rng = asc ? (0:(t - 1)) : ((t + 1):(NC - 1)); i = 1
            (unit && isempty(rng)) && continue              # nothing to subtract and nothing to scale
            while i + W - 1 <= m
                x = vload(_CVF, _cvptr(pB, i, jj, ldb))
                for u in rng
                    x = muladd(_CVF(-cf(jj, j0 + u)), vload(_CVF, _cvptr(pB, i, j0 + u, ldb)), x)
                end
                unit || (x = x * _CVF(d)); vstore(x, _cvptr(pB, i, jj, ldb)); i += W
            end
            if i <= m                                        # the 1..W-1 rows left (see doblock)
                @inline function tail1(::Type{Vh}, msk, ii) where {Vh}
                    x = _ldm(Vh, _cvptr(pB, ii, jj, ldb), msk)
                    for u in rng
                        x = muladd(Vh(-cf(jj, j0 + u)), _ldm(Vh, _cvptr(pB, ii, j0 + u, ldb), msk), x)
                    end
                    unit || (x = x * Vh(d)); _stm(x, _cvptr(pB, ii, jj, ldb), msk)
                end
                m - i == 0 ? tail1(Vec{1, Float64}, nothing, i) : tail1(_CVF, Vec(ntuple(l -> l, Val(W))) <= (m - i + 1), i)
            end
        end
    end
    @inline function docol(j)                                # one tail solve-col (k not a multiple of NC)
        solved = asc ? (1:(j - 1)) : ((j + 1):k); d = unit ? 1.0 : inv(cf(j, j)); i = 1
        (unit && isempty(solved)) && return nothing         # nothing to subtract and nothing to scale
        @inbounds while i + W - 1 <= m
            x = vload(_CVF, _cvptr(pB, i, j, ldb))
            for l in solved
                x = muladd(_CVF(-cf(j, l)), vload(_CVF, _cvptr(pB, i, l, ldb)), x)
            end
            unit || (x = x * _CVF(d)); vstore(x, _cvptr(pB, i, j, ldb)); i += W
        end
        return @inbounds if i <= m                           # the 1..W-1 rows left (see doblock)
            @inline function tailc(::Type{Vh}, msk, ii) where {Vh}
                x = _ldm(Vh, _cvptr(pB, ii, j, ldb), msk)
                for l in solved
                    x = muladd(Vh(-cf(j, l)), _ldm(Vh, _cvptr(pB, ii, l, ldb), msk), x)
                end
                unit || (x = x * Vh(d)); _stm(x, _cvptr(pB, ii, j, ldb), msk)
            end
            m - i == 0 ? tailc(Vec{1, Float64}, nothing, i) : tailc(_CVF, Vec(ntuple(l -> l, Val(W))) <= (m - i + 1), i)
        end
    end
    # ORDER (as side-L): ascending ⇒ blocks low→high then tail cols; descending ⇒ tail cols (high) FIRST,
    # then blocks high→low (blocks downdate against the tail as "solved").
    if asc
        for bi in 1:nb
            doblock((bi - 1) * NC + 1)
        end
        for j in (nb * NC + 1):k
            docol(j)
        end
    else
        for j in (nb * NC == k ? (0:-1) : (k:-1:(nb * NC + 1)))
            docol(j)
        end
        for bi in nb:-1:1
            doblock((bi - 1) * NC + 1)
        end
    end
    return nothing
end

function _trsm_dense_R!(up::Bool, tr::Bool, unit::Bool, A, B)
    m = size(B, 1); k = size(A, 2); T = eltype(B); sz = sizeof(T); ldb = stride(B, 2)
    asc = (up != tr)
    # `_strided1`: getri!, `_pptrf_lower_blocked!` and banded_chol.jl:384/405 all reach here with arena
    # borrows now, and a `PtrMatrix` is not a `StridedMatrix`. Without this the side-R solve falls to the
    # per-column `_axpy_simd!`/`_scal_simd_ptr!` loop instead of the tile kernel, which side-R takes
    # unconditionally. kb `strided-gates-drop-pointer-operands-to-scalar`.
    # ANY m, not m >= W: with m < W rows the loop below is k²/2 axpy calls, a store→reload chain per pair.
    # That was the pptrf n = nb+1..nb+7 cliff (one 48 panel + a 1..7-row side-R solve against it). Zen4,
    # pptrfL tile/axpy-loop: 0.713 @49, 0.727 @50, 0.798 @52, 0.832 @55; n=48/56..64 and getrf@50 null.
    # Zen3 (W=4): 0.710 @49, 0.697 @50, 0.673 @51.
    # But only from k >= 8 = two of the tile's NC=4 solve-column blocks: at k=4 (one block) the tile LOSES on
    # short B. Zen4, trsm R,L,T,N tile/loop: k=4 m=1 0.879, m=2 1.300, m=4 1.210 | k=8 0.505/0.962/0.913 |
    # k=16 0.291/0.607/0.507 (bench/probes/review_closeout.jl).
    if T === Float64 && _strided1(A) && _strided1(B) &&
            k >= 4 && (m >= _CHOLW || (k >= 8 && iszero(@inbounds _EXPINT[8])))   # strided f64 → tile
        GC.@preserve A B _trsm_tile_R_f64!(up, tr, unit, pointer(A), stride(A, 2), pointer(B), ldb, m, k)
        return B
    end
    GC.@preserve A B begin
        pB = pointer(B)
        @inbounds for j in (asc ? (1:k) : (k:-1:1))
            pj = pB + (j - 1) * ldb * sz
            for l in (asc ? (1:(j - 1)) : ((j + 1):k))
                coef = tr ? A[j, l] : A[l, j]
                coef == zero(T) || _axpy_simd!(m, -coef, pB + (l - 1) * ldb * sz, pj)
            end
            unit || _scal_simd_ptr!(pj, m, inv(tr ? A[j, j] : A[j, j]))
        end
    end
    return B
end
# PDM: Literal — side-R fuse threshold, serving as both the one-panel ceiling and the recursion leaf. | tune: candidate; one value sets both the one-panel ceiling and the recursion leaf
const _TRSM_R_FUSE = @load_preference("trsm_r_fuse", 128)::Int  # ponytail: lower-T real-f64 side-R fused-panel base cap (= potrf NB); recurse above
@inline _trsm_r_fuse() = (f = _FKR_trsm_r_fuse[]; f >= 0 ? f : _TRSM_R_FUSE)
# BATCH-dim (m = B-rows) floor for the fused side-R panel. Its O(k²) triangle setup (invert-diagonal/pack)
# amortizes over O(m·k) solve work — tax = k/m — so it needs a FEW register-tiles of m, NOT the k-CEILING.
# The old guard `m > _TRSM_NCUT_R(128)` conflated this batch floor with the triangle ceiling, so EVERY square
# n≤128 (m=n≤128) missed its own best kernel → the Zen3 n=128 side-R dip (0.74 vs AOCL; the fused panel does
# 0.87). Derived: max(_CHOLW SIMD row-tile, k>>2 setup-amortization) ⇒ 32 at k=128, admits the square-128 gate.
# _CHOLW is µarch-derived (req#8). Fleet-safe: measured Zen3 n=128 0.74→0.87 AND Zen4
# 0.945→1.04 (both beat AOCL at n=64), 2026-07-16 — the fused panel is no-op-or-better at narrow m on both.
_trsm_r_mfloor(k::Int) = max(_CHOLW, k >> 2)
# Fused side-R lower driver: X·op(A)⁻¹ via the potrf panel leaf `_trsm_rl_split_f64!`, MC row-chunked.
# `Ar` (k×k used; k is still passed explicitly because the 'T' arm hands `A` itself, whose dims are the
# caller's) holds LOWER-TRANSPOSE-layout coefficients: A itself for op='T'; the reflected Ã=J·Aᵀ·J for
# op='N', built into an odd-ld arena borrow by `_trsm_right!`'s reflect arm, in which case
# `revB=true` hands the leaf a column-REVERSED view of B — base pointer at column k with a NEGATIVE column
# stride. `_cvptr`/`_clidx` are plain affine Ptr arithmetic, so a negative ld is legal and copies nothing.
# `scratch=true` solves each chunk into the odd-ld rpack (conflict-free solved-column re-reads) then copies
# back; `false` solves in place. Chosen by `k > _TRSM_DBASE` — DERIVE tier, and deliberately NOT a Measure
# knob. Fleet A/B at aliasing ldb (2026-07-26) shows both boxes agree in-place clearly wins at k≤32
# (Zen4 scratch/in-place 1.27–1.52, Zen3 1.18: the O(m·k) copy-back can't amortize against an O(m·k²)
# solve that small) and scratch is a win-or-wash at k≥48 (Zen3 0.68–0.79, Zen4 0.84 at k=48, ~1.0 at 128).
# A Measure-tier crossover was tried and REMOVED: Zen4 is NOT monotone in k (0.84 at k=48 but 1.13 at
# k=64), so "first k where scratch wins" has no stable answer — it returned different values in different
# processes on the same box, cost Zen3 'T' 1024×48 0.688, and no margin (5/10/15%) fixed it. Don't
# re-Measure this without first re-checking monotonicity.
function _trsm_rl_fused_drv!(Ar, B, k::Int, revB::Bool, scratch::Bool)
    m = size(B, 1); ldb0 = stride(B, 2)
    mc0 = max(_vwidth(Float64), (_L2_BYTES ÷ 2) ÷ (k * 8))   # MC row-chunk: the mc×k slab the k-repasses
    GC.@preserve Ar B begin                                  # re-read stays L2-resident (req#8; rows independent)
        pA = pointer(Ar); ldA = stride(Ar, 2)
        pB = pointer(B); ldb = ldb0
        if revB
            pB += (k - 1) * ldb0 * 8; ldb = -ldb0
        end
        if scratch
            # ESCAPE AUDIT (@scope arn): `S` does not leave this block. Only the raw `pS` derived from it
            # is used, by `_trsm_rl_split_f64!` (which solves the chunk INTO it) and by the vstore/vload
            # copy-back loop right here; that kernel takes a `Ptr{Float64}` + `lds`, writes through it and
            # returns, and stores no pointer. Nothing borrowed reaches `B` except solved values.
            # Borrowed once, above the `while i0 < m` chunk loop, and only on the arm that needs it.
            # ODD ld PRESERVED — `_odd_ld(mc0)` is `_trsm_rpack`'s own rule (rows+8, bumped to odd), and it
            # is load-bearing: an odd ld can never be a multiple of the power-of-2 L1 way stride, so the
            # leaf's re-reads of already-solved columns cannot collide in one cache set. The exact borrow
            # also pins `lds` to THIS call's mc0 instead of to whatever an earlier call had grown.
            # DISJOINT FROM THE CALLER'S PAD/REFLECT BUFFER by construction: `_trsm_right!` borrows those
            # in an OUTER scope, so this one starts past them — which is exactly the `rpad`-vs-`rpack`
            # split (the leaf writing its solution over the coefficients it is reading) that needed a
            # separate FIELD before.
            # `@leafscope`, NOT `@scope`, and this is the one site the distinction was measured on.
            # `_trsm_rl_split_f64!` is `@inline`d into this function and holds 18 live vectors; a Zen 3
            # core has 16. `@scope`'s `try`/`finally` lowers to an exception handler that LLVM must be
            # conservative around for the whole function, which took this function from 113 vector spills
            # to 172 and `trsmR@100/128` from 1.037/0.978 to 0.746/0.708. Dropping the handler put the
            # spill count back to 113 exactly and `trsmR@100` back to 1.035. AVX-512 boxes were never
            # affected — they have 14 spare vector registers — which is why the whole thing was
            # AVX2-only and invisible on the machine it was written on.
            @leafscope arn begin
                S = borrow!(arn, Float64, mc0, k, _odd_ld(mc0)); lds = stride(S, 2)
                GC.@preserve S begin
                    pS = pointer(S); i0 = 0
                    while i0 < m
                        mc = min(mc0, m - i0)
                        _trsm_rl_split_f64!(pA, ldA, pB + i0 * 8, ldb, pS, lds, k, mc)
                        @inbounds for c in 1:k                     # copy S[1:mc,c] → B[i0+1:i0+mc,c] (SIMD, trim-safe)
                            r = 1
                            while r + _CHOLW - 1 <= mc
                                vstore(vload(_CVF, _cvptr(pS, r, c, lds)), _cvptr(pB, i0 + r, c, ldb)); r += _CHOLW
                            end
                            while r <= mc
                                unsafe_store!(pB, unsafe_load(pS, _clidx(r, c, lds)), _clidx(i0 + r, c, ldb)); r += 1
                            end
                        end
                        i0 += mc
                    end
                end
            end                                                   # @scope arn
        else
            i0 = 0
            while i0 < m
                mc = min(mc0, m - i0)
                _trsm_rl_split_f64!(pA, ldA, pB + i0 * 8, ldb, pB + i0 * 8, ldb, k, mc)
                i0 += mc
            end
        end
    end
    return B
end

# ── Side-R tile solve: X·U = B with U = op(A) upper triangular, B solved in place ───────────────────
# Left-looking over columns. A tile is MR = 3 vectors of rows by NR columns. It is first updated with
# every solved column to its left, then solved against its own NR×NR triangle, and stored twice: in B,
# and in `X`, which keeps the solved columns of each group of MR rows next to each other. The tiles to
# its right read them there, so each element of B is loaded once and copied once; the recursion in
# `_trsm_right!` packs the solved half again at every level. Reading the solved columns in B instead
# costs Zen3 up to 19 % (B 256×512: 0.81 to 0.94 of the recursion, against 1.00 to 1.01 with the copy)
# and gains Zen4 at most 1.5 %.
#
# Rows go in blocks of `mc` with `mc·k` elements in half of L2, so the solved columns a tile reads are
# L2-resident. The coefficients of the whole triangle are packed once, NR columns side by side, and are
# read as broadcasts from memory. The k % NR ragged columns come first: the update of a tile at column K
# has length K, so there they cost at most NR steps instead of k.
#
# Every row goes through the same operations in the same order in every tile height and in the masked
# last tile, so the result does not depend on how the rows are split.
#
# PDM: Derived — 3 vectors of rows leave (registers − 3 row vectors − 1 broadcast) ÷ 3 columns of
# accumulators: 8 with 32 registers, 4 with 16. A power of two, so that packing uses square transposes.
const _TRSMR_NR = prevpow(2, (_NVREG - 4) ÷ 3)
# PDM: Derived — the largest triangle whose L2 row block still holds 4 tiles of rows.
const _TRSMR_KMAX = (_L2_BYTES ÷ 2) ÷ (sizeof(Float64) * 4 * 3 * _vwidth(Float64))

# One tile: VR vectors of rows (the last one masked to `mre` rows in total if MASK) by NR columns.
# `pB` is the tile in B, `pX` row 1 of the tile in the solved columns (column stride `ldx`), `co` the
# packed coefficients: K rows of NR, then the NR×NR triangle with negated off-diagonal elements and
# inverted diagonal. The solution is also written behind the K solved columns of `pX`.
# PF: how many columns ahead the solved columns are prefetched (0 = not at all).
@generated function _trsmr_tile!(
        ::Val{W}, ::Val{VR}, ::Val{NR}, ::Val{MASK}, ::Val{PF},
        pB::Ptr{T}, ldb::Int, pX::Ptr{T}, ldx::Int, co::Ptr{T}, K::Int, mre::Int
    ) where {W, VR, NR, MASK, PF, T}
    V = Vec{W, T}; sz = sizeof(T)
    a(v, c) = Symbol(:a, v, :_, c); x(v) = Symbol(:x, v)
    ld(p, v) = MASK && v == VR ? :(vload($V, $p + $((v - 1) * W * sz), msk)) : :(vload($V, $p + $((v - 1) * W * sz)))
    st(s, p, v) = MASK && v == VR ? :(vstore($s, $p + $((v - 1) * W * sz), msk)) : :(vstore($s, $p + $((v - 1) * W * sz)))
    body = quote end
    MASK && push!(body.args, :(msk = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...))) < (mre - $((VR - 1) * W))))
    for c in 1:NR
        push!(body.args, :($(Symbol(:b, c)) = pB + $((c - 1) * sz) * ldb))
        for o in 0:_CACHELINE:(VR * W * sz - 1)                  # B's lines arrive while the update runs
            push!(body.args, :(_prefetch($(Symbol(:b, c)) + $o)))
        end
        for v in 1:VR
            push!(body.args, :($(a(v, c)) = zero($V)))
        end
    end
    step = quote end
    for v in 1:VR
        push!(step.args, :($(x(v)) = $(ld(:p, v))))
    end
    if PF > 0
        for o in 0:_CACHELINE:(VR * W * sz - 1)
            push!(step.args, :(_prefetch(p + $(PF * sz) * ldx + $o)))
        end
    end
    for c in 1:NR
        push!(step.args, :(u = $V(unsafe_load(q, $c))))
        for v in 1:VR
            push!(step.args, :($(a(v, c)) = muladd($(x(v)), u, $(a(v, c)))))
        end
    end
    push!(
        body.args, quote
            p = pX; q = co
            for _ in 1:K
                $step
                p += ldx * $sz; q += $(NR * sz)
            end
        end
    )
    for c in 1:NR
        for v in 1:VR
            push!(body.args, :($(a(v, c)) = $(ld(Symbol(:b, c), v)) - $(a(v, c))))
        end
        for l in 1:(c - 1)
            push!(body.args, :(u = $V(unsafe_load(q, $((l - 1) * NR + c)))))
            for v in 1:VR
                push!(body.args, :($(a(v, c)) = muladd($(a(v, l)), u, $(a(v, c)))))
            end
        end
        push!(body.args, :(u = $V(unsafe_load(q, $((c - 1) * NR + c)))))
        for v in 1:VR
            push!(body.args, :($(a(v, c)) = $(a(v, c)) * u))
            push!(body.args, st(a(v, c), Symbol(:b, c), v))
        end
        for v in 1:VR
            push!(body.args, st(a(v, c), :(p + $((c - 1) * sz) * ldx), v))
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Coefficients of one tile of `w` columns after `K` solved ones, in the layout `_trsmr_tile!` reads.
@inline function _trsmr_pack!(co, off::Int, A, tr::Bool, unit::Bool, K::Int, w::Int)
    T = eltype(co)
    K > 0 && _pack_B!(co, A, 0, K, K, w, tr, w, off)
    o = off + K * w
    @inbounds for l in 1:w, c in 1:w
        co[o + (l - 1) * w + c] = l > c ? zero(T) : l < c ? -(tr ? A[K + c, K + l] : A[K + l, K + c]) :
            unit ? one(T) : inv(A[K + c, K + c])
    end
    return nothing
end

function _trsmr_tiles!(
        tr::Bool, unit::Bool, A, B, ::Val{W} = Val(_vwidth(eltype(B))), ::Val{NR} = Val(_TRSMR_NR),
        ::Val{PF} = Val(4)  # req8-ok: columns of prefetch distance, compared in bench/probes/trsm_right_tiles.jl
    ) where {W, NR, PF}
    T = eltype(B); sz = sizeof(T); m, k = size(B); MR = 3W
    nb1 = k % NR; q = k ÷ NR
    mc0 = _round_dn((_L2_BYTES ÷ 2) ÷ (k * sz), MR)
    vw = Val(W); vp = Val(PF)
    @scope arn begin
        co = borrow!(arn, T, nb1 * (nb1 + 1) ÷ 2 + NR * (q * (nb1 + NR) + NR * (q * (q - 1) ÷ 2)))
        X = borrow!(arn, T, min(mc0, cld(m, MR) * MR) * k)
        K = 0; off = 0
        while K < k
            w = K < nb1 ? 1 : NR
            _trsmr_pack!(co, off, A, tr, unit, K, w)
            off += (K + w) * w; K += w
        end
        GC.@preserve A B co X begin
            pB = pointer(B); ldb = stride(B, 2); pX = pointer(X); pc = pointer(co)
            for i0 in 0:mc0:(m - 1)
                mc = min(mc0, m - i0); K = 0; c = pc
                while K < k
                    w = K < nb1 ? 1 : NR
                    for r in 0:MR:(mc - 1)
                        bt = pB + (i0 + r + K * ldb) * sz
                        xt = pX + r * k * sz
                        mre = min(MR, mc - r)
                        if w == 1
                            _trsmr_tile_rows!(vw, Val(1), vp, bt, ldb, xt, MR, c, K, mre)
                        else
                            _trsmr_tile_rows!(vw, Val(NR), vp, bt, ldb, xt, MR, c, K, mre)
                        end
                    end
                    c += (K + w) * w * sz; K += w
                end
            end
        end
        nothing
    end
    return B
end
@inline function _trsmr_tile_rows!(vw::Val{W}, vn, vp, bt, ldb, xt, lx, c, K, mre) where {W}
    mre == 3W && return _trsmr_tile!(vw, Val(3), vn, Val(false), vp, bt, ldb, xt, lx, c, K, mre)  # req8-ok: 1 to 3 vectors of the 3-vector tile
    mre > 2W && return _trsmr_tile!(vw, Val(3), vn, Val(true), vp, bt, ldb, xt, lx, c, K, mre)  # req8-ok: 1 to 3 vectors of the 3-vector tile
    mre > W && return _trsmr_tile!(vw, Val(2), vn, Val(true), vp, bt, ldb, xt, lx, c, K, mre)  # req8-ok: 1 to 3 vectors of the 3-vector tile
    return _trsmr_tile!(vw, Val(1), vn, Val(true), vp, bt, ldb, xt, lx, c, K, mre)
end

# side 'R': B := B·op(A)⁻¹, A k×k (k=size(B,2)), unscaled.
# `nroute` IS THE WHOLE PROBLEM'S ROW COUNT — the side-R mirror of `_trsm_left!`'s column count.
# A threaded caller hands each worker a ROW band of B, and the predicates below select an algorithm,
# so a worker reading its own shorter height would take a route the unsplit solve does not.
#
# Unlike side L, no shape has yet been found where this changes the ANSWER: a row split was measured
# bit-identical to the whole across k in {32,64,128,512,1024} x m in {128,256,1024,2048} with the
# token both supplied and withheld. It is kept because the predicates select algorithms rather than
# block sizes, which is the property that made the side-L equivalent a real defect; a future base or
# crossover moves the boundary without touching this file.
function _trsm_right!(up::Bool, tr::Bool, cj::Bool, unit::Bool, A, B, nroute::Int = -1)
    mrt = nroute < 0 ? size(B, 1) : nroute
    k = size(A, 1)
    # Lower real-f64 fused base: the fused 12-acc substitution (the potrf panel kernel
    # `_trsm_rl_split_f64!`, MC row-chunked — verified relerr ~1e-15 across 56 variants) — no trtri, no
    # unpacked-gemm-into-tmp, no recurse-to-32. Fires on wide B (m > _TRSM_NCUT_R, ALL k≤fuse) AND on
    # narrow-but-square-ish B (k∈(_TRSM_DBASE,fuse], m ≥ the derived batch floor) — the latter closes the
    # n=128 side-R dip (was falling to the recursion + k=32 scalar bases). Recursion above fuse.
    # BOTH op='T' and op='N' now ride this leaf: X·A=B (lower, NO transpose) is the column-reversal
    # conjugate of the lower-transpose recurrence. With J the k×k reversal and cc = k+1−j,
    #   X[:,j] = (B[:,j] − Σ_{i>j} A[i,j]·X[:,i]) / A[j,j]              (descending j)
    # becomes, on Ã = J·Aᵀ·J (still lower: Ã[cc,κ] = A[k+1−κ, k+1−cc], κ<cc ⇒ row>col) and B·J,
    #   T[:,cc] = (src[:,cc] − Σ_{κ<cc} Ã[cc,κ]·T[:,κ]) / Ã[cc,cc]      (ascending cc, i = k+1−κ)
    # i.e. literally the leaf's own pass. B·J costs zero (negative column stride); Ã costs one O(k²/2)
    # triangle copy, ≪ the O(m·k²) solve. A pure pointer trick can NOT do it: `_clidx(cc,k,ld0)` hard-codes
    # cc's stride at 1, so no base/ld choice swaps which index carries the parameter. Verified relerr
    # ≤1.2e-15 incl. chunked, k%4≠0 (nb<4 remainder) and scalar tails, 2026-07-26.
    # op='N' additionally needs its O(k²) reflect copy to amortize. Measured decomposition (Zen4,
    # 2026-07-26): the reflected solve is exactly as fast as native 'T' (12.50 vs 12.65 µs at m=32,k=128;
    # 98.16 vs 98.64 at m=256) — the identity is FREE — so 100% of any op='N' deficit is that copy, which
    # costs 44%/21%/9% of the call at m=32/96/256 (k=128). Its per-element cost is governed by whether A's
    # k×k footprint stays L1-resident: at k≤64 (≤32 KB) the copy is cheap enough to pay at ANY m, above
    # that it needs the wide-B predicate to amortize. DERIVE tier (residency over `_L1_BYTES`, req#8) —
    # gating exactly here keeps every large-m win and avoids regressing m=32/96 at k=128 (0.96→0.68 and
    # 0.87→0.81 without it). Tiling the copy was tried and is uniformly SLOWER (see the loop's comment).
    # AN UPPER TRIANGLE IS THE SAME LEAF WITH THE COEFFICIENTS TRANSPOSED. The leaf's recurrence is
    # lower-transpose, and `Λ = Aᵀ` is lower whenever A is upper, so `X·A = B` is `X·Λᵀ = B` and
    # `X·Aᵀ = B` is `X·Λ = B`: each upper case is the lower case carrying the opposite transpose flag.
    # The only extra cost is one O(k²) triangle copy, which is the copy the lower non-transpose arm
    # already pays and is governed by the same amortization test. The alternative for an upper
    # triangle is the recursion below, whose trailing products only reach the SME route once a block
    # exceeds `2·_SME_MR`, so a narrow one would get neither the leaf nor the coprocessor: at
    # m=5000, k=50 the recursion issues ZERO SME products while a standalone product on the same
    # operand shape sustains 250 GF/s.
    # `lowtr` is the flag the leaf runs under; `needcopy` says whether the coefficients have to be
    # copied rather than read where they lie.
    lowtr = up ? !tr : tr
    needcopy = up || !tr
    # THE RECURSION IS THE BETTER ROUTE WHEN ITS TRAILING PRODUCTS LAND ON EXACT SME TILES, and the
    # leaf must decline there. `_sme_tile_ok` admits a tile whose both extents are whole `_SME_MR`
    # blocks from 2·_SME_MR, while a ragged tile of the same size is SLOWER than the NEON path it
    # displaces and does not turn until `_SME_MIN_EXACT` — so a `k` that halves into whole blocks
    # hands the coprocessor products worth several times the leaf's rate, and a `k` that does not
    # hands it products it loses on. Measured, both triangles, leaf time / recursion time at one
    # thread (below 1 = the leaf is right), m from k to 40·k:
    #     k=50  0.60-0.94   k=100 0.63-0.81   k=200 0.68-0.78   k=400 0.75-0.84
    #     k=128 1.12-1.56   k=512 1.07-1.37
    # The split is `k ÷ 2`, so the exact arm needs `k` to carry two whole blocks: hence the `2·_SME_MR`
    # modulus rather than `_SME_MR`. Asking the predicate keeps this tied to the tile rule instead of
    # restating a size of its own.
    sme_recur = _SME_F64 && _SME_ENTRY[] !== C_NULL && _strided1(A) &&
        k % (2 * _SME_MR) == 0 && mrt % _SME_MR == 0 &&
        _sme_tile_ok(mrt, _trsplit(k))
    # Between the leaf below and `_TRSMR_KMAX` the forward solves (op(A) upper) go to the tile solver. Its
    # packed triangle costs O(k²) against O(m·k²), hence the same tall-B test as for the leaf. A
    # coprocessor machine keeps the recursion, whose products run on the coprocessor.
    if !_SME_F64 && up != tr && eltype(B) === Float64 && _strided1(A) && _strided1(B) &&
            mrt > _trsm_ncut_r() && _trsm_r_fuse() < k <= _TRSMR_KMAX
        return _trsmr_tiles!(tr, unit, A, B, Val(_vwidth(Float64)), Val(_TRSMR_NR))
    end
    route = cj ? 0 : _tri_sme_route(false, k, mrt, A, B)
    if route == 2
        return _sme_trsm!(false, up, tr, unit, A, B)
    elseif route == 1
        return _trsm_base_invR!(up, tr, unit, A, B, mrt)
    end
    sme_recur |= !cj && _tri_sme_split(k, mrt, A, B, false)
    if !unit && !cj && !sme_recur && k <= _trsm_r_fuse() && eltype(B) === Float64 && _strided1(B) &&
            (!needcopy || k * k * sizeof(Float64) <= _L1_BYTES || mrt > _trsm_ncut_r()) &&
            (mrt > _trsm_ncut_r() || (k > _trsm_dbase() && mrt >= _trsm_r_mfloor(k)))
        # (No `Ar = A` seed here any more: it was dead once every arm gained its own `return`, and while
        # dead it still gave the `Ar` slot a second type, which is the whole cause of the boxing below.)
        # _EXP10 — A-SIDE de-aliasing. At transA='T' the `!tr` branch below does NOT fire, so A is handed
        # to the leaf VERBATIM at the caller's lda. For a square gate operand that is lda = k, and at
        # k=128 the byte stride is 1024 = a quarter L1 way period, which puts A's columns on the same
        # sets. MEASURED on Zen3 (AVX2), leaf GF at bs=128, m=128, only A's lda moving:
        #     lda 128 (shipped) 41.59 | 129 49.14 | 130 48.57 | 132 50.11 | 136 48.81 | 144 49.75
        # i.e. ANY non-po2 lda is +11.5..+15.1%, and the padded values land on the leaf's own
        # `1/GF = α + β/bs` trend (asymptote 47.8 GF) — bs=128 was a DIP, not a rate deficit.
        # CONTROL bs=96 (lda already non-po2): +1.5..+2.9%, the run-to-run floor.
        # This is NOT either of the two hypotheses already falsified for this cell: the de-aliasing work
        # tested `_alias_ld(stride(B,2))` — B's ldb, and only the FULL way period (512 doubles, so
        # lda=128 could never trip it) — and the _RL_MR work changed register pressure, not addressing.
        # Predicate REUSED, not invented: `_potrf_needs_pad` is the derived quarter-period + L2-residency
        # test (the residency half matters — `_chol_needs_pad` measured a pad LOSING at n=384 once the
        # block spills L2, because then the copy round-trip is pure traffic). The pad arm borrows at
        # `_odd_ld(k)`, which by construction can never be a way-stride multiple.
        # WHEN the pad pays — DERIVED, and NOT simply "whenever the stride aliases". Measured both boxes,
        # gate shape, end to end (pad/shipped, <1 = pad faster):
        #        n=128     n=256     n=512
        #   Zen3 0.8725    0.9411    0.8447      (AVX2, _NVREG=16)
        #   Zen4 1.0489    1.0115    0.9112      (AVX-512, _NVREG=32)
        # The SIGN INVERTS at n=128: a blanket predicate would have taken Zen4's passing 1.05 cell down
        # to ~1.00. The conflict only costs more than the copy when A's columns are actually RE-READ:
        #   * the leaf SPILLS (it holds _RL_MR*_CHOL_TILE accumulators + _CHOL_TILE T-vectors + ~2 more; at
        #     3*4+4+2 = 18 that exceeds AVX2's 16 ymm but not AVX-512's 32 zmm), so AVX2 re-reads A; or
        #   * A does not fit L2, so every re-read is an L3 trip regardless of register file.
        # Both terms are formulas over detected consts, not a µarch literal. This reproduces all six
        # measured cells above; per req#8b it is derive → validate → ship, and the validation is the
        # fleet A/B that produced the table.
        # GATED ON THE SPILL TERM ALONE. The pad is a TRADE (copy vs conflict), so the aliasing stride
        # is only half the test — it says a conflict exists, not that removing it beats the copy. What
        # decides that is whether A's columns are actually RE-READ, and the leaf only re-reads them when
        # it SPILLS: `_RL_MR_LIVE` = 3·_CHOL_TILE + _CHOL_TILE + 2 = 18 live vectors, over AVX2's 16 ymm and
        # under AVX-512's 32 zmm. Measured:
        #   Zen3 (spills)     — wins at EVERY size: +12.8/5.9/15.5/9.9/4.9/2.3% at n=128..4096,
        #                       gate worst 0.821 → 0.924, n=512 and n=1024 closed.
        #   Zen4 (no spill)   — n=128 the pad is 4.9% SLOWER (it would turn a passing 1.05 cell into
        #                       ~1.00), and n=512/1024/2048/4096 are NULL (1.0014/1.0009/0.9999/1.0003,
        #                       SE 0.0003..0.0039). So on a non-spilling box the pad buys nothing
        #                       anywhere and costs at small k.
        # An earlier version added `k²·sz > _L2_BYTES` to pad large A on non-spilling boxes too. That
        # came from ONE probe reading 0.9112 at Zen4 n=512; a tighter re-measure across four sizes could
        # not reproduce it, so the term was unvalidated and is removed rather than kept on a single
        # observation. Consequence: Zen4 now never pads, which is byte-identical to its pre-change
        # behaviour — the 0.958 → 0.944 seen on one Zen4 gate run was drift, not this change.
        # _EXP10 INVERTED: set true to DISABLE the pad, so the shipped arm stays A/B-able in-process.
        # Each arm calls the leaf DIRECTLY rather than assigning a shared `Ar` first. `Ar` used to take
        # three different types here — `A` (whatever the caller passed), the pad copy, and the reflected
        # copy — making it a union-typed local. With `A::Matrix` the union split and cost nothing; with
        # `A::SubArray` it BOXED, allocating one 64 B SubArray per call and silently breaking the
        # allocation-free half of trsm!'s strict contract for every caller that passes views (found via
        # pptrf!'s owned-workspace panels, which do exactly that). `@verify_strict` had not caught it
        # because it exercised `Matrix` arguments only. Splitting the branches keeps each call site
        # concretely typed; the leaf simply specializes per arm, which is what union-splitting was doing
        # on the Matrix path anyway.
        _rfuse = _alias_ld(stride(B, 2)) && k > _trsm_dbase()
        # ESCAPE AUDIT (@scope arn), both arms below: the borrowed coefficient copy does not leave its
        # block. It is written from `A` here, then passed DOWN into `_trsm_rl_fused_drv!` (handles may
        # travel; only the token may not), which reads it as `pA = pointer(Ar)` + `ldA` inside
        # `_trsm_rl_split_f64!` and never stores it. Both arms `return` from INSIDE the scope, which runs
        # the `finally` and rewinds — and, crucially, neither scope is live across `_trsm_right!`'s own
        # recursive tail below, so no arena is held per recursion level.
        # ODD ld PRESERVED (`_odd_ld(k)` — rows+8 bumped to odd), because the leaf re-reads solved columns
        # out of whichever buffer it is handed and a way-stride multiple would put them all in one L1 set.
        # DISJOINTNESS, which used to need two named FIELDS (`rpad`/`rrefl` vs `rpack`): the copy below is
        # held across `_trsm_rl_fused_drv!`, whose `scratch=true` arm borrows its own solve scratch — but
        # that borrow happens inside a NESTED scope, i.e. at arena bytes taken after these, so the leaf
        # can no longer write its solution over the coefficients it is reading. Same base pointer, same
        # ld, one buffer was the measured wrong-answer bug; separate borrows make it unrepresentable.
        if !up && tr && !_EXPFLAG[_EXP10] && _RL_MR_LIVE > _NVREG && _potrf_needs_pad(A, k)
            # AVX2-ONLY ARM (`_RL_MR_LIVE > _NVREG`): no AVX-512 box can execute it, so it is verified by
            # reading, not by running. Shape and stride are exactly what `_trsm_rpad` produced: a k×k
            # lower-triangle copy of A at an odd leading dimension.
            @scope arn begin
                S = borrow!(arn, Float64, k, k, _odd_ld(k))
                @inbounds for c in 1:k, r in c:k      # lower triangle only — the leaf reads nothing above it
                    S[r, c] = A[r, c]
                end
                return _trsm_rl_fused_drv!(S, B, k, !tr, _rfuse)
            end
        end
        if needcopy
            @scope arn begin
                Ar = borrow!(arn, Float64, k, k, _odd_ld(k))
                # Contiguous-WRITE order: the inner r-loop stores Ar[:,c] unit-stride and reads A with a
                # constant lda stride the prefetcher follows. Cache-BLOCKING this (8×8 tiles = one A line per
                # tile row) was tried and measured uniformly WORSE — 32×48 0.85→0.69, 256×48 1.01→0.97 vs AOCL
                # (Zen4, 2026-07-26): the tiles' computed triangular bounds cost more than the traffic they
                # save. Do not re-try tiling here without measuring.
                if up && !tr                          # X·A = B: the leaf's own form, read across the diagonal
                    @inbounds for c in 1:k, r in c:k
                        Ar[r, c] = A[c, r]
                    end
                elseif up                             # X·Aᵀ = B: across the diagonal, then the reversal
                    @inbounds for c in 1:k, r in c:k
                        Ar[r, c] = A[k + 1 - r, k + 1 - c]
                    end
                else
                    @inbounds for c in 1:k, r in c:k
                        Ar[r, c] = A[k + 1 - c, k + 1 - r]
                    end
                end
                return _trsm_rl_fused_drv!(Ar, B, k, !lowtr, _rfuse)
            end
        end
        return _trsm_rl_fused_drv!(A, B, k, !lowtr, _rfuse)
    end
    if eltype(B) <: BlasReal && !cj
        # narrow B (few rows) → dense column-substitution base; wide → invR/gemm base. m is invariant
        # under the side-R column split. (Same dense/gemm split as side L, routed by _TRSM_NCUT_R.)
        if mrt <= _trsm_ncut_r()
            k <= _trsm_dbase() && return _trsm_dense_R!(up, tr, unit, A, B)
        elseif k <= _trsm_base()
            return _trsm_base_invR!(up, tr, unit, A, B, mrt)
        end
    elseif eltype(B) <: BlasComplex
        # Non-trans: k≤64 uses the trtri-free direct base (beats OB; fixes the universal small-n collapse),
        # and 64<k recurses all the way down to it + gated _gemm_subR!. Measured (consistent harness, all
        # three µarchs) uniformly ≥ the invert+K-TRIM base for side-R — the trtri never amortizes here
        # (its O(k³/6) invert is 40–66% exposed even at k=256, where two 128-trtri bases capped 0.95 on AVX2
        # and direct-recurse beats the wide-B trtri path on AVX-512/Zen5 too). Trans keeps the ≤128 base.
        recbase = (!tr || cj) ? _fh_ctrsm_rec_l() : _TRMM_BASE   # transA='N'/'C' → direct-base recursion; 'T' → trtri base
        if k <= recbase
            return _strided1(B) ? _trsm_cmplx_small_R!(up, tr, cj, unit, k, A, B) :
                _trsm_cmplx_base_R!(up, tr, cj, unit, k, A, B)
        end
    elseif k <= _TRMM_BASE
        return _trsm_right_base!(up, tr, cj, unit, k, A, B)
    end
    h = _trsplit(k)
    A11 = view(A, 1:h, 1:h); A22 = view(A, (h + 1):k, (h + 1):k)
    B1 = view(B, :, 1:h); B2 = view(B, :, (h + 1):k)
    if up != tr                                       # solve B1, then B2 -= B1·off, then solve B2
        off = tr ? view(A, (h + 1):k, 1:h) : view(A, 1:h, (h + 1):k)
        _trsm_right!(up, tr, cj, unit, A11, B1, nroute)
        _gemm_subR!(B2, B1, off, tr, cj, nroute)
        _trsm_right!(up, tr, cj, unit, A22, B2, nroute)
    else                                              # solve B2, then B1 -= B2·off, then solve B1
        off = tr ? view(A, 1:h, (h + 1):k) : view(A, (h + 1):k, 1:h)
        _trsm_right!(up, tr, cj, unit, A22, B2, nroute)
        _gemm_subR!(B1, B2, off, tr, cj, nroute)
        _trsm_right!(up, tr, cj, unit, A11, B1, nroute)
    end
    return B
end

function _trsm!(side_left::Bool, up::Bool, tr::Bool, cj::Bool, unit::Bool, α::Number, A, B)
    # α==0 ⇒ B := 0, and reference ?trsm guarantees "A is not referenced and B need not be set". Both
    # halves matter: `_scal_all!` MULTIPLIES (dscal semantics), so an unset B holding Inf/NaN gives
    # 0·Inf = NaN instead of 0; and a caller is entitled to pass a singular A (say A[1,1]=0), whose
    # reciprocal in the solve below would then contaminate the zeros. Explicit zero-fill, no solve.
    # Not applied to AD types — see the matching note in `_gemm_core!` on `iszero(::Dual)`.
    if eltype(B) <: Union{BlasReal, BlasComplex} && _exactzero(α)
        fill!(B, zero(eltype(B)))
        return B
    end
    _exactone(α) || _scal_all!(B, α)
    side_left ? _trsm_left!(up, tr, cj, unit, A, B) : _trsm_right!(up, tr, cj, unit, A, B)
    return B
end

# ── THREADED trsm, side 'L' ────────────────────────────────────────────────────────────────────────
# EVERY COLUMN OF B IS AN INDEPENDENT SOLVE. `trsm!` already contains a per-column `trsv!` sweep for
# narrow B, and that loop is the proof: splitting B's columns cannot change any column's arithmetic,
# because no column reads another. A is read-only for every worker and the column bands of B are
# write-disjoint, so unlike the gemm chunk this one needs no barrier and no shared buffer.
#
# What the split MUST NOT change is which route each band takes — hence `nroute`, threaded from here
# through the whole recursion (see `_trsm_left!`).
#
# Workers, on the same amortisation floor as gemm because the fork-join price is the same price. The
# flop count is the triangular solve's `k²·n`, not a product's `2·m·n·k`; using gemm's count would
# admit calls at a fraction of the real work and pay a join the work cannot cover.
@inline function _trsm_workers(k::Int, n::Int)
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    flops = k * k * n
    (flops < _gemm_mt_work() || n < _NR) && return 1
    # Gate, not ration — the argument is at `_gemm_workers`.
    return max(1, min(nt, cld(n, _NR)))
end

# Whether `trsm!(B, A; side = 'L')` with α = 1 on a strided real k×n `B` goes straight to
# `_trsm_left!` — none of the staging branches ahead of it in `trsm!` (the tiny-k bypass, the
# per-column sweep for narrow B, the ragged-lane widening) takes the call. A caller that solves B in
# column bands through `_trsm_left!` with `nroute = n` computes what that `trsm!` call computes only
# when this holds, so it must mirror those three branch conditions.
@inline _trsm_plain_L(k::Int, n::Int, ::Type{T}) where {T} =
    (k > _trsm_dbase() || n > _trsm_ncut()) && n > _fh_trsm_narrow_max() && n >= _vwidth(T)

# side-L trmm's worker count. Identical to `_trsm_workers` but for the floor: the two ops share the
# `k²·n` flop count and the operand shape, and they do NOT share an amortisation point, because a
# product's columns parallelise where a substitution's do not. Measured at 125000 flops, six workers,
# bit-identical to serial: trmm returns 1.58/1.64/1.86 on Zen4/Zen3/Zen5 while trsm LOSES at 0.89x on
# Zen4. The derivation and the full gain-by-flops table are at the call site in `trmm!`.
#
# HALF, not a separate literal: the number this divides is the measured fork-join amortised at the
# detected FMA rate, and nothing about trmm changes either of those — what changes is how much of the
# call the pool can overlap, and one factor of two is what the measurements support. A third knob here
# would be a tuning parameter with no derivation behind it.
@inline function _trmm_workers_l(k::Int, n::Int)
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    flops = k * k * n
    (flops < _gemm_mt_work() ÷ 2 || n < _NR) && return 1
    # Gate, not ration — the argument is at `_gemm_workers`.
    return max(1, min(nt, cld(n, _NR)))
end

# One worker's column band. Called from `_gemm_run_chunk` (gemm.jl) on the pool's `_MT_KIND_TRSM` job,
# where `C` and `B` are the same matrix: trsm solves in place, so the pool's output and RHS coincide.
# `p.m` is B's row count, which for side 'L' is also A's dimension.
# ── THREADED trsm, side 'R' ────────────────────────────────────────────────────────────────────────
# The mirror of side L: `X·op(A) = B` makes every ROW of B an independent solve, so a row band is a
# whole problem and the bands are write-disjoint. This is the shape `potrf` needs — its lower
# factorization solves `A21·L11⁻ᵀ` with A21 tall and narrow, so the rows are the long dimension.
#
# Bands round to whole `_MR·W` blocks, the microkernel's ROW granularity, for the same reason the
# column split rounds to `_NR`: a band that is not a whole number of blocks runs a ragged edge kernel,
# which costs more than the imbalance it fixes.
@inline function _trsm_rchunk(m::Int, nw::Int, i::Int, ::Type{T}) where {T}
    mr = _MR * _vwidth(T)
    blocks = cld(m, mr)
    b0 = ((i - 1) * blocks) ÷ nw
    b1 = (i * blocks) ÷ nw
    i0 = b0 * mr
    return i0, min(m, b1 * mr) - i0
end

@inline function _trsm_workers_r(k::Int, m::Int, ::Type{T}) where {T}
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    flops = k * k * m
    (flops < _gemm_mt_work() || m < _MR * _vwidth(T)) && return 1
    # Gate, not ration — the argument is at `_gemm_workers`.
    return max(1, min(nt, cld(m, _MR * _vwidth(T))))
end

# side-R trmm's worker count: `_trsm_workers_r` with the same halved floor side L takes, and for the
# same reason. The row split is the mirror of side L's column split and amortises the same way, which
# the measurement bears out — forcing the pool at six workers, bit-identical to serial, gain by flop
# count on Zen4/Zen3:
#
#       32768   0.77 / 0.69      <- loses
#       64000   1.11 / 1.18
#      125000   1.57 / 1.24
#      262144   1.72 / 1.85
#
# The side-R SOLVE at 125000 flops is what the shared floor is set for; the side-R PRODUCT pays there
# on both boxes. Half admits 125000 and still refuses 64000.
@inline function _trmm_workers_r(k::Int, m::Int, ::Type{T}) where {T}
    nt = _MT_NTHREADS[]
    nt > 1 || return 1
    flops = k * k * m
    (flops < _gemm_mt_work() ÷ 2 || m < _MR * _vwidth(T)) && return 1
    # Gate, not ration — the argument is at `_gemm_workers`.
    return max(1, min(nt, cld(m, _MR * _vwidth(T))))
end

# A SIDE-R ROW BAND NARROWER THAN THE COPROCESSOR'S TILE WASTES MOST OF ITS WORK, so the pool is
# capped at the largest count whose every band clears `2 * _SME_MR`. The SME macrokernel pads rows to
# `cld(mce, _SME_MR) * _SME_MR` and takes a partial last tile, so a 4-row band does 16 rows of work,
# and twelve such bands multiply that waste across one coprocessor. At k=512, Float64 and twelve
# workers the narrowest bands at m=64, 128 and 256 are 4, 8 and 20 rows.
#
# WHICH ROW COUNTS IT BINDS ON FOLLOWS THE WORKER COUNT, not the shape alone. At k=512, Float64 it
# caps m=64 to two workers from four, six or twelve; m=128 to four, from six or twelve but not from
# four, which already leaves 32-row bands; and m=256 to eight from twelve only, because six workers
# leave 40. From m=512 up it never binds — twelve workers leave 40 rows there and 168 at m=2048.
#
# THIS IS A THROUGHPUT MEASURE, NOT A REPRODUCIBILITY ONE, AND A CAP COULD NOT BE ONE. Bands of 36,
# 40 and 44 rows all clear `2 * _SME_MR` and still make `_sme_tile_ok` answer differently from the
# undivided height, through its modulus clause: `_sme_tile_ok(80, 32)` is true because both operands
# are whole `_SME_MR` blocks, `_sme_tile_ok(40, 32)` is false because 40 is not one and `max(40, 32)`
# is under `_SME_MIN_EXACT`. Bit-identity across worker counts comes from resolving that predicate on
# the route token on every axis — `_gemm_core!` reduces over `(mrt, nrt, krt)` — and not from here.
#
# ASKED OF `_sme_eligible` RATHER THAN RESTATED, for the reason `_trmmr_sme_owns` gives: the cap
# spends worker counts, so it must not fire on a call gemm would route to NEON regardless. The
# sub-gemm is `_gemm_subR!(B2, B1, off, …)`, so its three operands are B, B and A, its `m` is B's
# undivided row count, and the widest `n` any recursion level gives it is the top split's remainder
# `cld(k, 2)`.
#
# `cj` IS FORWARDED BECAUSE `_gemm_subR!` CARRIES IT INTO THE `cB` SLOT and `_sme_eligible` declines
# any conjugated operand. The side-R entry admits `transA == 'C'` on a real B — for a real triangle
# it computes what `'T'` computes — so a conjugated call reaches here, takes the NEON route, and must
# not be capped for a coprocessor it never enters. Passing a bare `false` costs that call its workers
# and buys nothing. `tA` and `tB` stay `false` because `_sme_eligible` does not read them.
#
# Off SME `_SME_F64` is false, so this is identically the uncapped count and no other box's worker
# count moves.
# PDM: Derived — the sub-gemm's own eligibility, asked of `_sme_eligible` with that gemm's operands
# and shape, and a band floor read from `_sme_tile_ok` itself. | tune: n/a, follows _sme_eligible
@inline function _trsmr_sme_nw(::Type{T}, nwr::Int, k::Int, m::Int, A, B, cj::Bool) where {T}
    nwr > 1 || return nwr
    _sme_eligible(T, m, cld(k, 2), k, false, false, false, cj, B, B, A) || return nwr
    while nwr > 1
        short = false
        for i in 1:nwr
            short = _trsm_rchunk(m, nwr, i, T)[2] < 2 * _SME_MR
            short && break
        end
        short || break
        nwr -= 1
    end
    return nwr
end

@noinline function _trsmr_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _trsm_rchunk(p.m, nw, i, T)
    len > 0 || return nothing
    Ac = PtrMatrix{T}(p.Ap, p.n, p.n, p.lda)          # A is n×n for side R
    Bc = PtrMatrix{T}(p.Bp + i0 * sizeof(T), len, p.n, p.ldb)
    isone(p.alpha) || _scal_all!(Bc, p.alpha)
    # `p.m`, not `len`: route from the whole problem's ROW count.
    _trsm_right!(p.up, p.tA, p.cA, p.unit, Ac, Bc, p.m)
    return nothing
end

# Grow every worker's op(A) pack slot before the job is published. Called from the driver, inside the
# claim — never from a chunk body, which must not allocate.
@inline function _trmmr_prefit!(::Type{T}, k::Int, nw::Int) where {T <: BlasReal}
    blk = _trmmr_blk(T, k)
    for wi in 1:nw
        _trmmr_pack(T, wi, blk)
    end
    return nothing
end
_trmmr_prefit!(::Type{T}, ::Int, ::Int) where {T} = nothing   # non-real kinds never take this job

# ── THREADED trmm, side 'R' ────────────────────────────────────────────────────────────────────────
# `X := α·B·op(A)` reads B along its rows and writes them back in place, so a row band is a whole
# problem and the bands are write-disjoint — the mirror of the side-R solve above, and the same
# `_MR·W` granularity so every band but the last drives full microkernel tiles.
#
# THE BANDS PASS NO ROUTE TOKEN, AND THAT IS A CONSTRAINT ON WHERE THIS MAY BE ARMED.
# `_trmm_right!` routes on `size(A, 1)`, which a row split leaves alone, but its flat panel loop then
# issues `_gemm_core!` calls whose kernel switch reads the row extent — and that IS the band's row
# count, so a band would take a different route than the serial call. The token's `m` slot (`_rt_m`,
# core.jl) is what such a band would fill; `_trmm_right!`'s panel loop does not thread it through, so
# the entry arms this only above `_fh_trmm_rpack()`, where `_trmm_packedR!` owns the call and drives
# `_microkernel!` directly, with a `kc` fixed by `k` and no size-keyed branch anywhere below.
@noinline function _trmmr_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    i0, len = _trsm_rchunk(p.m, nw, i, T)
    len > 0 || return nothing
    Ac = PtrMatrix{T}(p.Ap, p.n, p.n, p.lda)          # A is n×n for side R
    Bc = PtrMatrix{T}(p.Bp + i0 * sizeof(T), len, p.n, p.ldb)
    # `i`: this worker's own pre-sized pack slot. `p.m`: the whole problem's ROW count, which every
    # `_gemm_core!` below reads in place of this band's — the flat panel loop and the halving recursion
    # both write column blocks of `Bc`, so the extent their kernel choice keys on is the one the split
    # divided.
    _trmm_right!(p.up, p.tA, p.cA, p.unit, Ac, Bc, i, p.m)
    isone(p.alpha) || _scal_all!(Bc, p.alpha)          # α after the product, as `trmm!` applies it
    return nothing
end

# ── THREADED trmm, side 'L' ────────────────────────────────────────────────────────────────────────
# A column band of B, the whole of A. For side L the columns of B are independent — column j of
# `op(A)·B` reads column j of B and all of A, and nothing is reduced across columns — so the bands
# share nothing and need no barrier. `_trmm_left_band!` picks the route from `k` and is the same
# function the serial entry calls, so a band and the unsplit call agree on the route and on where α
# is applied.
#
# `p.n` is the UNDIVIDED column count: the recursion's off-diagonal `_gemm_acc!` keys on `n`, and a
# band passing its own width could take a different gemm arm than the unsplit call (req #11). `i`
# selects this worker's pack slot for the packed route, which `_trmml_prefit!` sized in the driver;
# the recursion's bases borrow from the arena.
@noinline function _trmm_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, i)
    len > 0 || return nothing
    Ac = PtrMatrix{T}(p.Ap, p.m, p.m, p.lda)                       # A is m×m for side L
    Bc = PtrMatrix{T}(p.Bp + j0 * p.ldb * sizeof(T), p.m, len, p.ldb)
    _trmm_left_band!(p.up, p.tA, p.unit, p.alpha, Ac, Bc, p.n, i)
    return nothing
end

# One worker's column band of a side-L symm, WITH ITS OWN EXPANSION of the symmetric operand.
#
# The driver-expands form has the driver write one buffer and every worker read it, which costs the
# handoff of lines dirty in the driver's cache: measured on Zen4 at n=100, the two phases cost 1.88x
# their own sum at six workers and exactly 1.00x of it at ONE worker, so the expansion is not the
# problem and the sharing is. Six concurrent expansions cost about one expansion's wall-clock, so
# expanding per worker removes the handoff without paying six times over.
#
# `_symm_scr_mt` is `OncePerTask` and the workers ARE tasks, so each one gets its own buffer here —
# which is what makes the write and the read land on the same core. That ownership is also what
# guarantee 3 requires of a buffer a worker holds, and it is satisfied for a stronger reason than
# usual: this buffer never crosses a join at all.
#
# THE ROUTE TOKEN CARRIES THE UNDIVIDED EXTENTS. A size-keyed predicate reading the band's own column
# count would pick different arithmetic per worker and the bands would disagree bit for bit, which
# req#11 forbids; `(p.m, p.n, p.m)` is the whole problem's (m, n, k). It also keeps Strassen's own
# decision on the undivided shape, so the band cannot take the recursion when the whole call declined
# it — the driver only routes here when `_strassen_owns` is false for the undivided problem.
@noinline function _symm_run_chunk(p::GemmPool{T}, nw::Int, i::Int)::Nothing where {T}
    j0, len = _gemm_chunk(p.n, nw, i)
    len > 0 || return nothing
    n = p.m                                               # side L: A is m×m and m is C's row count
    Ad = view(_symm_scr_mt(T, n), 1:n, 1:n)               # THIS worker's own twin
    As = PtrMatrix{T}(p.Ap, n, n, p.lda)
    _symm_materialize!(Ad, p.up, false, As, n)
    Bc = PtrMatrix{T}(p.Bp + j0 * p.ldb * sizeof(T), n, len, p.ldb)
    Cc = PtrMatrix{T}(p.Cp + j0 * p.ldc * sizeof(T), p.m, len, p.ldc)
    _gemm_core!(
        Cc, Ad, Bc, p.alpha, p.beta, false, false, false, false,
        (p.m, p.n, p.m), _STR_FLOOR, 1
    )
    return nothing
end

@inline function _trsm_run_chunk(p::GemmPool{T}, nw::Int, i::Int) where {T}
    j0, len = _gemm_chunk(p.n, nw, _mt_band(nw, i))
    len > 0 || return nothing
    Ac = PtrMatrix{T}(p.Ap, p.m, p.m, p.lda)
    Bc = PtrMatrix{T}(p.Bp + j0 * p.ldb * sizeof(T), p.m, len, p.ldb)
    # `_trsm!`'s two steps are open-coded here rather than called, and that is NOT a style choice.
    # Giving `_trsm!` a ninth parameter — with or without a default — pushes `_gemm_core!` past the
    # optimiser's effort budget on the ForwardDiff path, reported as an `OptimizationFailureReport`
    # and caught by `test/dual_tests.jl`'s `@test_typestable` dogfood. `_trsm_left!` takes the extra
    # argument without that cost; `_trsm!` does not. Measured by bisection, one parameter at a time.
    #
    # α scales B elementwise, so applying it per band is exact. α = 0 cannot arrive here: the entry
    # in `trsm!` declines to split it, because the whole call is then a fill.
    isone(p.alpha) || _scal_all!(Bc, p.alpha)
    # `p.n`, not `len`: route from the whole problem.
    _trsm_left!(p.up, p.tA, p.cA, p.unit, Ac, Bc, p.n)
    return nothing
end

# When A's leading dim is a pure power of 2 (≥512), packing its triangular sub-views thrashes one cache
# set (column starts alias) — measured trsm 0.78–0.94 at ld∈{1024,2048} vs 1.0–1.12 at non-po2. Copying
# A once into a padded-ld scratch (ld=k+8) removes the conflict (B-padding doesn't help — it's the A
# sub-view packing). ponytail: only A needs it; B is solved in place. Cost O(k²) ≪ trsm O(k²n).
# A-pad for power-of-2 leading dims: on AVX2 the O(k²) copy costs MORE than the po2 cache-set aliasing it
# avoids — measured on an idle core (Zen3 is shared → use a free core), disabling it lifts trsm n=512
# 0.89→0.94, n=1024 0.95→0.98, n=2048 →1.02, and getrf (built on trsm) 0.88→0.96. The old "conflict is
# catastrophic 0.78→1.12, the copy pays" was a pre-clean (contended / pre-trtri-fix) measurement. Kept
# for AVX-512/other (untested there; trsm already gates), disabled on AVX2.
@inline _badld(ld::Int) = _vwidth(Float64) != 4 && ld >= 512 && (ld & (ld - 1)) == 0
# Aliasing leading dim: a multiple of the L1 WAY STRIDE (L1_BYTES ÷ assoc ÷ 8 doubles; x86 L1 ≈ 8-way) maps
# every matrix column to the same L1 set → conflict misses on repeated column re-reads. Generalizes _badld
# (po2-only): 1536 = 3·512 also aliases on a 32KB/8-way L1. Derived from detected L1 (req#8). Independent of
# vector width (cache geometry, not ISA) — used by the side-R fused leaf's pT-scratch pack.
# Doubles per L1 way. DERIVED from `_L1_WAY_BYTES`, which already divides by the DETECTED
# `_L1D_ASSOC` — do not re-derive it here.
#
# This was `max(64, _L1_BYTES ÷ 64)`, i.e. "÷8-way ÷8-byte/double" with the associativity HARDCODED to
# 8. That is right on every 32 KiB/8-way part BY COINCIDENCE and wrong anywhere else: Zen5 has a
# 48 KiB 12-way L1, so the old form gave 768 doubles (6144 B) where the true way stride is 512 doubles
# (4096 B). `_alias_ld` therefore tested multiples of 6144 on that box and MISSED every power-of-two
# leading dimension — exactly the strides that alias — so the side-R de-aliasing guard it gates never
# fired there. Found while chasing why gemv-N's m-inner panel loses only at po2 sizes on Zen5.
# Zen3/Zen4 values are unchanged (4096 B both ways); only Zen5 moves.
const _L1_WAY_D = _way_doubles(_L1_BYTES, _L1D_ASSOC)
@inline _alias_ld(ld::Int) = ld >= _L1_WAY_D && ld % _L1_WAY_D == 0
# FALSIFIED 2026-07-30 (Zen3, freq-locked, plots.jl): extending this to the QUARTER way period
# (`ld % (_L1_WAY_D>>2) == 0` gated on B being L2-resident, mirroring `_chol_needs_pad`'s fleet-measured
# criterion at lapack.jl:722-731) does NOT move trsmR — worst 0.82 → 0.81 vs AOCL, i.e. noise.
# The motivating correlation is real but NOT causal: the two sub-gate cells (ldb=128, 256) are exactly
# the two where `_alias_ld` is false, while ldb=512/1024 get the dealias arm and beat AOCL 1.27-1.66×.
# Whatever makes 512/1024 fast, it is not this predicate. Do not re-derive the quarter-period widening.
# Next suspect for trsmR n=128 is the fused leaf's hardcoded MR=3 × NC=_CHOL_TILE=4 = 12-accumulator top
# tier (lapack.jl:792-816): on AVX2's 16 ymm that is 12 accs + 3 T-vectors + 1 broadcast = exactly 16,
# with 10 loop-invariant broadcasts that must spill (UNVERIFIED — check with `spill_report` first).

# ── Alias-strategy self-tuning constant (PDM ladder, MEASURE tier — req#8b) ────────────────────────────
# On an L1-way-stride ldb the side-R leaf's solved-column re-reads collide in one set. Two cures exist:
# solve into the ODD-ld rpack scratch and copy back, or just solve in place and eat the conflicts. Which
# wins is NOT derivable from any detected const — it is the copy-back round-trip (m·k·8 B each way,
# chunk-size-independent) traded against the conflict rate, and it INVERTS SIGN across µarchs we own:
# Zen3 measured scratch +41–49% at m=512/1024/1536, while Zen4/Zen4 measures the same scratch
# arm a 15–45% net LOSS (in-place 33.9/37.3/37.3 vs arm 23.4/29.1/33.9 GF at k=16/32/64, m=ldb=1024,
# 2026-07-26). Sign inversion on benchmarked boxes is the ladder's explicit Measure tell — a literal or a
# µarch-gated literal would be wrong on any unseen machine. Candidate set is the 2 strategies; the probe
# shape is DERIVED (k = _TRSM_DBASE, m = ldb = 2·_L1_WAY_D ⇒ aliasing by construction, inside the fused
# range where the misses live). Pin `trsm_r_alias_scratch` — the trim/.so build MUST set it (a runtime
# benchmark is not trim-safe); `@static if` then compiles the measure branch out entirely.
# _l3_apad (po2-ld A-pad, ld=k+8) lives in the per-type L3Workspace (see src/workspace.jl).

# Side-L triangular solve op(A)·X = B for k ≤ H·W rows (W = lanes of one vector), any number of columns.
# B is taken W columns at a time and transposed in registers, W rows per transpose, so that row i of
# the block is one vector across the right-hand sides. The substitution is then one multiply by
# 1/A[i,i] and one multiply-add per row pair on whole rows, with A's entries as broadcast scalars, and
# B is read and written once.
# Solving B in place row by row instead stores every partial row and reloads it for the next one.
# `FWD` is the substitution direction (rows 1 → k). `tr` reads A transposed. Rows ≥ k + 1 and columns
# past n are loaded as zeros and never stored; nothing of A outside its k×k block is read.
# Each column's arithmetic is independent of n and of the column's position.
# Returns false, with B untouched, when the reciprocal of a diagonal entry is not a normal number
# (`_rcp_ok`); the caller then divides.
# PDM: Derived — W rows per register transpose (W row vectors of W lanes); H = 2 holds 2W row vectors,
# which with the accumulator and one broadcast fit 16 registers at W = 4 and 32 at W = 8.
# | tune: n/a
@generated function _trsm_tiny_L!(
        ::Val{FWD}, tr::Bool, unit::Bool, pA::Ptr{T}, lda::Int, pB::Ptr{T}, ldb::Int, k::Int, n::Int, ::Val{W}, ::Val{H}
    ) where {FWD, T, W, H}
    V = Vec{W, T}; sz = sizeof(T); R = H * W
    v = [Symbol(:v, i) for i in 1:R]; b = [Symbol(:b, i) for i in 1:R]; r = [Symbol(:r, i) for i in 1:R]
    mk = [Symbol(:mk, h) for h in 1:H]
    # op(A)[i, l] as a broadcast: A[i, l], or A[l, i] under `tr` (s1, s2 are the two strides in elements)
    co(i, l) = :($V(unsafe_load(pA, 1 + $(i - 1) * s1 + $(l - 1) * s2)))
    body = quote
        s1 = ifelse(tr, lda, 1); s2 = ifelse(tr, 1, lda)
        iota = Vec{$W, Int}($(ntuple(identity, W))); ok = true
    end
    for h in 1:H
        push!(body.args, :($(mk[h]) = iota + $((h - 1) * W) <= k))
    end
    for i in 1:R
        push!(body.args, :($(r[i]) = (!unit && k >= $i) ? inv(unsafe_load(pA, 1 + $(i - 1) * (lda + 1))) : one($T)))
        push!(body.args, :(ok &= _rcp_ok($(r[i]))))
    end
    push!(body.args, :(ok || return false))
    solve = Expr(:block)
    if FWD
        for i in 1:R
            st = Expr(:block, :(acc = $(b[i])))
            for l in 1:(i - 1)
                push!(st.args, :(acc = muladd(-$(co(i, l)), $(b[l]), acc)))
            end
            push!(st.args, :(unit || (acc *= $V($(r[i])))), :($(b[i]) = acc))
            push!(
                solve.args, :(
                    if k >= $i
                        $st
                    end
                )
            )
        end
    else
        for i in R:-1:1
            st = Expr(:block, :(unit || ($(b[i]) *= $V($(r[i])))))
            for l in 1:(i - 1)
                push!(st.args, :($(b[l]) = muladd(-$(co(l, i)), $(b[i]), $(b[l]))))
            end
            push!(
                solve.args, :(
                    if k >= $i
                        $st
                    end
                )
            )
        end
    end
    loads = Expr(:block); stores = Expr(:block); tin = Expr(:block); tout = Expr(:block)
    for h in 1:H
        o = (h - 1) * W
        for j in 1:W
            at = :(pc + $((j - 1) * sz) * ldb + $(o * sz)); m = :($(mk[h]) & Vec{$W, Bool}(nc >= $j))
            push!(loads.args, :($(v[o + j]) = vload($V, $at, $m)))
            push!(stores.args, :(vstore($(v[o + j]), $at, $m)))
        end
        vt = Expr(:tuple, v[(o + 1):(o + W)]...); bt = Expr(:tuple, b[(o + 1):(o + W)]...)
        push!(tin.args, :($bt = _transpose_regs($vt)))
        push!(tout.args, :($vt = _transpose_regs($bt)))
    end
    push!(
        body.args, quote
            c0 = 0
            while c0 < n
                nc = n - c0; pc = pB + c0 * ldb * $sz
                $loads
                $tin
                $solve
                $tout
                $stores
                c0 += $W
            end
            return true
        end
    )
    return body
end
# Row-vector groups `H` of `_trsm_tiny_L!`: the largest power of two whose H·W row vectors fit the
# registers beside the accumulator and one broadcast, and never below the 2 that vectors of four and
# eight Float64 lanes run with.
# PDM: Derived — formula over `_NVREG` and `_vwidth`: 2 on 16 registers, 2 | 4 | 8 for 8 | 4 | 2 lanes
# on 32. | tune: n/a
@inline _trsm_tiny_hmax(::Type{T}) where {T} = max(2, prevpow(2, (_NVREG - 2) ÷ _vwidth(T)))
# Largest k that `trsm!` gives to `_trsm_tiny_L!`. With two Float64 lanes and A not transposed the
# dense base is as fast from k = 5, so the kernel keeps k <= 2W there.
# Measured on an Apple part, two lanes, 512 operand sets per sample, ns per k×k solve, upper | lower:
#   transposed, fused leaf | this kernel:   k=6 55|74 → 24|24   8 80|109 → 37|34   12 172|215 → 125|121
#                                           16 337|396 → 237|228
#   not transposed, dense base | this kernel:   k=6 20|20 → 24|24   8 35|33 → 34|37   12 93|75 → 121|126
#   Float32 (four lanes), all four forms, dense base or fused leaf | this kernel:   k=12 218…302 → 93…96   16 392…655 → 157…166
# PDM: Literal — the small-order routing of this block, on where a Float64 vector has two lanes; measured on one Apple part, tables above and below. Off, `trsm!` gives the kernel k <= 2W and the fused leaf every upper solve from `_TRSM_FUSED_MIN`. | tune: candidate
const _TRSM_SMALL2 = @load_preference("trsm_small_two_lane", _vwidth(Float64) == 2)::Bool
# PDM: Literal — largest k of the kernel for two lanes and A not transposed: the measured crossover with the dense base, table above. | tune: candidate
const _TRSM_TINY_N_KMAX = @load_preference("trsm_tiny_n_kmax", 2 * _vwidth(Float64))::Int
@inline function _trsm_tiny_kmax(::Type{T}, tr::Bool) where {T}
    W = _vwidth(T)
    _TRSM_SMALL2 || return 2W
    return (tr || W != 2) ? W * _trsm_tiny_hmax(T) : min(_TRSM_TINY_N_KMAX, W * _trsm_tiny_hmax(T))
end
# Whether the small-k branch of `trsm!` gives an upper side-L solve to the fused leaf. With two
# Float64 lanes the leaf's setup is not repaid there: a transposed solve goes to `_trsm_tiny_L!`
# through its largest k, and one that is not transposed goes to the dense base up to k = 8W, and
# above that when B has at least k/2 columns.
# Measured as above, not transposed, fused leaf | dense base, k×k: k=8 70|35, 16 311|197, 24 764|563,
# 32 1533|1262; k×2: 8 38|22, 16 77|69, 32 190|305; k×4k (at most 64 columns): 8 261|117,
# 16 1214|789, 32 3047|2725.
# PDM: Literal — two lanes, A not transposed: the fused leaf is taken above this k (and only for B narrower than k/2), the measured crossover with the dense base, table above. | tune: candidate
const _TRSM_FUSED_N_KMIN = @load_preference("trsm_fused_n_kmin", 8 * _vwidth(Float64))::Int
@inline _trsm_fused_small(k::Int, n::Int, tr::Bool) =
    !(_TRSM_SMALL2 && _GT_W == 2) || (tr ? k > _trsm_tiny_kmax(Float64, true) : (k > _TRSM_FUSED_N_KMIN && 2n < k))   # req8-ok: the shape bound 2n < k is measured, table above

# Side-L triangular product B := op(A)·B for k ≤ H·W rows, any number of columns, with the layout of
# `_trsm_tiny_L!`: W columns of B at a time, transposed in registers so that row i of the block is
# one vector across the columns, A's entries as broadcast scalars, B read and written once. Nothing
# of A outside its triangle is read, so no copy of the triangle is made.
# `UPT` says that op(A) is upper triangular. Then row i takes the rows below it: each row l in
# ascending order is added to the rows above it and then scaled by its diagonal entry. For a lower
# op(A) the rows are formed last to first, each from the rows above it, which still hold B.
# Each column's arithmetic is independent of n and of the column's position.
@generated function _trmm_tiny_L!(
        ::Val{UPT}, tr::Bool, unit::Bool, pA::Ptr{T}, lda::Int, pB::Ptr{T}, ldb::Int, k::Int, n::Int, ::Val{W}, ::Val{H}
    ) where {UPT, T, W, H}
    V = Vec{W, T}; sz = sizeof(T); R = H * W
    v = [Symbol(:v, i) for i in 1:R]; b = [Symbol(:b, i) for i in 1:R]
    mk = [Symbol(:mk, h) for h in 1:H]
    co(i, l) = :($V(unsafe_load(pA, 1 + $(i - 1) * s1 + $(l - 1) * s2)))   # op(A)[i, l]
    body = quote
        s1 = ifelse(tr, lda, 1); s2 = ifelse(tr, 1, lda)
        iota = Vec{$W, Int}($(ntuple(identity, W)))
    end
    for h in 1:H
        push!(body.args, :($(mk[h]) = iota + $((h - 1) * W) <= k))
    end
    mul = Expr(:block)
    for l in (UPT ? (1:R) : (R:-1:1))
        st = Expr(:block)
        if UPT
            push!(st.args, :(t = $(b[l])))
            for i in 1:(l - 1)
                push!(st.args, :($(b[i]) = muladd($(co(i, l)), t, $(b[i]))))
            end
            push!(st.args, :(unit || ($(b[l]) = $(co(l, l)) * t)))
        else
            push!(st.args, :(acc = unit ? $(b[l]) : $(co(l, l)) * $(b[l])))
            for i in 1:(l - 1)
                push!(st.args, :(acc = muladd($(co(l, i)), $(b[i]), acc)))
            end
            push!(st.args, :($(b[l]) = acc))
        end
        push!(
            mul.args, :(
                if k >= $l
                    $st
                end
            )
        )
    end
    # A block of W whole columns loads and stores its whole row groups without a mask.
    loads = Expr(:block); stores = Expr(:block); floads = Expr(:block); fstores = Expr(:block)
    tin = Expr(:block); tout = Expr(:block)
    for h in 1:H
        o = (h - 1) * W
        for j in 1:W
            at = :(pc + $((j - 1) * sz) * ldb + $(o * sz)); m = :($(mk[h]) & Vec{$W, Bool}(nc >= $j))
            push!(loads.args, :($(v[o + j]) = vload($V, $at, $m)))
            push!(stores.args, :(vstore($(v[o + j]), $at, $m)))
            push!(floads.args, :($(v[o + j]) = k >= $(h * W) ? vload($V, $at) : vload($V, $at, $(mk[h]))))
            push!(fstores.args, :(k >= $(h * W) ? vstore($(v[o + j]), $at) : vstore($(v[o + j]), $at, $(mk[h]))))
        end
        vt = Expr(:tuple, v[(o + 1):(o + W)]...); bt = Expr(:tuple, b[(o + 1):(o + W)]...)
        push!(tin.args, :($bt = _transpose_regs($vt)))
        push!(tout.args, :($vt = _transpose_regs($bt)))
    end
    push!(
        body.args, quote
            c0 = 0
            while c0 < n
                nc = n - c0; pc = pB + c0 * ldb * $sz
                if nc >= $W
                    $floads
                else
                    $loads
                end
                $tin
                $mul
                $tout
                if nc >= $W
                    $fstores
                else
                    $stores
                end
                c0 += $W
            end
            return nothing
        end
    )
    return body
end

# Side-R triangular product B := B·op(A) for k ≤ H·W columns, any number of rows. The columns of B
# are the vectors: W rows of all k columns are held in registers, multiplied with A's entries as
# broadcast scalars, and stored. For an upper op(A) the columns are formed last to first, each from
# the columns before it; for a lower one each column in ascending order is added to the columns
# before it and then scaled. Each row's arithmetic is independent of m and of the row's position.
@generated function _trmm_tiny_R!(
        ::Val{UPT}, tr::Bool, unit::Bool, pA::Ptr{T}, lda::Int, pB::Ptr{T}, ldb::Int, m::Int, k::Int, ::Val{W}, ::Val{H}
    ) where {UPT, T, W, H}
    V = Vec{W, T}; sz = sizeof(T); R = H * W
    b = [Symbol(:b, i) for i in 1:R]
    co(i, l) = :($V(unsafe_load(pA, 1 + $(i - 1) * s1 + $(l - 1) * s2)))   # op(A)[i, l]
    mul = Expr(:block)
    for l in (UPT ? (R:-1:1) : (1:R))
        st = Expr(:block)
        if UPT
            push!(st.args, :(acc = unit ? $(b[l]) : $(co(l, l)) * $(b[l])))
            for i in 1:(l - 1)
                push!(st.args, :(acc = muladd($(co(i, l)), $(b[i]), acc)))
            end
            push!(st.args, :($(b[l]) = acc))
        else
            push!(st.args, :(t = $(b[l])))
            for i in 1:(l - 1)
                push!(st.args, :($(b[i]) = muladd($(co(l, i)), t, $(b[i]))))
            end
            push!(st.args, :(unit || ($(b[l]) = $(co(l, l)) * t)))
        end
        push!(
            mul.args, :(
                if k >= $l
                    $st
                end
            )
        )
    end
    # A strip of W whole rows loads and stores its columns without a mask.
    loads = Expr(:block); stores = Expr(:block); floads = Expr(:block); fstores = Expr(:block)
    for j in 1:R
        at = :(pr + $((j - 1) * sz) * ldb); mj = :(rm & Vec{$W, Bool}(k >= $j))
        push!(loads.args, :($(b[j]) = vload($V, $at, $mj)))
        push!(stores.args, :(vstore($(b[j]), $at, $mj)))
        push!(floads.args, :($(b[j]) = k >= $j ? vload($V, $at) : zero($V)))
        push!(fstores.args, :(k >= $j && vstore($(b[j]), $at)))
    end
    return quote
        s1 = ifelse(tr, lda, 1); s2 = ifelse(tr, 1, lda)
        iota = Vec{$W, Int}($(ntuple(identity, W)))
        r0 = 0
        while r0 < m
            rm = iota <= m - r0; pr = pB + r0 * $sz
            if m - r0 >= $W
                $floads
            else
                $loads
            end
            $mul
            if m - r0 >= $W
                $fstores
            else
                $stores
            end
            r0 += $W
        end
        return nothing
    end
end

# `_trmm_small!` gives a Float64 product on two-lane vectors to the two kernels above when A has at
# most 4W rows. The rule does not read the other extent of B, so a band of B takes the route of the
# whole. Apple, time of the
# tile route of `_trmm_small!` over time of these kernels, 512 operand sets restored before each
# sample, upper A, no transpose; the other extent of B is k | 4k:
#
#     k        5           6           7           8          10          12          16
#     L    2.7 | 1.8   3.1 | 1.3   - | 2.3     1.7 | 1.2   1.3 | 0.85  1.7 | 0.85  0.95 | 0.85
#     R    3.7 | 5.8   4.4 | 5.7   - | 5.6     1.8 | 1.4   1.8 | 1.7   2.1 | 2.2   1.0 | 0.95
#
# Four lanes of Float32 lose at k = 8 with 32 columns (0.80), so the route is two-lane Float64 only.
# PDM: Literal — on where a Float64 vector has two lanes; measured on one Apple part, table above. | tune: candidate
const _TRMM_TINY = @load_preference("trmm_tiny", _vwidth(Float64) == 2)::Bool
# PDM: Literal — largest k of the two kernels, the measured crossover with the tile route, table above; they hold at most 4W rows. | tune: candidate
const _TRMM_TINY_KMAX = @load_preference("trmm_tiny_kmax", 4 * _vwidth(Float64))::Int
@inline _trmm_tiny_ok(::Type{T}, k::Int) where {T} =
    _TRMM_TINY && T === Float64 && k <= min(_TRMM_TINY_KMAX, 4 * _vwidth(T))
@inline function _trmm_tiny!(side_left::Bool, up::Bool, tr::Bool, unit::Bool, A, B)
    T = eltype(B); W = _vwidth(T); k = size(A, 1); lda = stride(A, 2); ldb = stride(B, 2)
    GC.@preserve A B begin
        pA = pointer(A); pB = pointer(B)
        if side_left
            up != tr ? _trmm_tiny_L!(Val(true), tr, unit, pA, lda, pB, ldb, k, size(B, 2), Val(W), Val(4)) :
                _trmm_tiny_L!(Val(false), tr, unit, pA, lda, pB, ldb, k, size(B, 2), Val(W), Val(4))
        else
            up != tr ? _trmm_tiny_R!(Val(true), tr, unit, pA, lda, pB, ldb, size(B, 1), k, Val(W), Val(4)) :
                _trmm_tiny_R!(Val(false), tr, unit, pA, lda, pB, ldb, size(B, 1), k, Val(W), Val(4))
        end
    end
    return B
end

# Public: B := α·op(A)⁻¹·B (side 'L') or α·B·op(A)⁻¹ (side 'R'); A k×k triangular (uplo/transA/diag).
# A and B MUST agree in eltype before any BlasFloat fast path runs. Every such path — real and complex,
# both sides — reinterprets A through `pointer(A)` at B's element width, so a mismatched A is read at the
# wrong stride: measured Float32-A/Float64-B rel error 1.5e7, ComplexF32-A/ComplexF64-B either NaN or a
# silently wrong finite answer, and a Float64 A under a ComplexF64 B runs ~2× off its own allocation.
# Found by adversarial review 2026-08-02; the reference BLAS never has to consider it (one type per
# symbol), and Mode 1/LBT callers always match, which is why nothing caught it.
#
# MIXED ELEMENT TYPES with a BLAS-float B. Where `promote_type(TA, TB) === TB`, B can hold the answer
# and A is converted into arena scratch (`_tr_staged!`). Where it cannot (ComplexF64 A into a Float64
# B, or a Dual A under a Float64 B) the call throws `ArgumentError` (`_throw_l3_eltype`) rather than
# narrowing silently.
#
# NOT applied when B's eltype is outside BlasFloat: that is the generic/AD path (e.g. Float64 A with
# ForwardDiff.Dual B), which is type-generic scalar code and handles the mixture itself.
@gated ptr function trsm!(
        B::AbstractMatrix, A::AbstractMatrix; side::Char = 'L', uplo::Char = 'U',
        transA::Char = 'N', diag::Char = 'N', alpha::Number = true
    )
    Base.require_one_based_indexing(B, A)
    side = _l3_side(:trsm!, side); uplo = _l3_uplo(:trsm!, uplo)
    transA = _l3_trans(:trsm!, transA); diag = _l3_diag(:trsm!, diag)
    sl = side == 'L'
    k = sl ? size(B, 1) : size(B, 2)
    (size(A, 1) == size(A, 2) == k) || _throw_square(:trsm!, k)
    isempty(B) && return B
    # α==0 ⇒ B := 0, A not referenced and B not read (reference ?trsm). Above the dispatch, because the
    # narrow-B branch below scales and solves without passing through `_trsm!`.
    if _exactzero(alpha)
        fill!(B, zero(eltype(B)))
        return B
    end
    if _l3p_ok(B, A)                                                   # dual planes (docs/src/dual_l3.md §2.4); 'C' == 'T'
        rA = _root(A); rB = _root(B)
        GC.@preserve rA rB _trsm_dual!(sl, uplo == 'U', transA != 'N', diag == 'U', convert(eltype(B), alpha), _pm(A), _pm(B))
        return B
    end
    # The BLAS-float paths below read A and B through raw pointers at eltype(B); see the same branch
    # in `trmm!`. O(k² + k·n) of copying against the solve's O(k²·n).
    if eltype(B) <: BlasFloat && !(_strided1(B) && _strided1(A) && eltype(A) === eltype(B))
        promote_type(eltype(A), eltype(B)) === eltype(B) || _throw_l3_eltype(:trsm!, eltype(A), eltype(B))
        return _tr_staged!(trsm!, B, A, side, uplo, transA, diag, alpha, k)
    end
    # tiny-k fast path: skip the _trsm!/_trsm_left!/_trsm_right! dispatch chain (~3 non-inlined calls ≈ 60ns,
    # which dominates when the solve itself is only ~100ns) and go straight to the base kernel.
    # The bypass criterion is n-DEPENDENT for side-L, exactly as the side-R note below says of m.
    # Skipping ~60ns of dispatch only pays while the whole solve is itself O(100ns); with WIDE B the
    # solve is tens of µs and the bypass instead pins k ≤ _TRSM_DBASE to the SCALAR dense base, which
    # reads and writes B directly at its ld. Two costs, both measured on Zen4 F64 at k=32, n=256:
    #   • even at a friendly ld the dense base is 33.3 µs against the invL leaf's 18.4 µs (1.8× worse);
    #   • the direct B access is exposed to column-stride cache-set aliasing, so it degrades to 61.8 µs
    #     at ldb=256, 223.4 at 512, 73.1 at 768, 219.9 at 1024 — a 6.7× cliff. The blocked path is flat
    #     across that whole ld sweep, and k=40 (just above the bypass) shows no ld sensitivity at all,
    #     which is the control.
    # This was the entire nb=32→40 discontinuity in blocked gbtrf (0.91→1.20 vs OpenBLAS at kl≥256):
    # its panel trsm is exactly k=nb, n=ku, with ldb = 2kl+ku. Wide side-L now falls through to the
    # normal routing, which still reaches the fused leaf via _trsm_left! when it applies. Gated on the
    # same _TRSM_NCUT the narrow/wide split already uses, so no new tuning constant is introduced.
    if k <= _trsm_dbase() && eltype(B) <: BlasReal && transA != 'C' && _exactone(alpha) &&
            !(side == 'L' && size(B, 2) > _trsm_ncut()) &&
            !_sme_trsm_owns(side == 'L', k, side == 'L' ? size(B, 2) : size(B, 1), A, B)
        up = uplo == 'U'; tr = transA != 'N'; unit = diag == 'U'
        # SINGLE column, side-L: one trsv beats the dense base even down here. This path returns
        # before the narrow-B branch below, so without this the sweep never fires for k ≤ _TRSM_DBASE
        # — exactly the sizes most dominated by per-call overhead. Measured Zen4 (ns, dense base vs
        # trsv): k=8 151→121, k=16 251→211, k=24 361→311, k=32 481→421, i.e. 12–20% faster.
        # nrhs=1 ONLY: at nrhs=2 and 4 in this range the dense base wins (k=32: 711 vs 802, 751 vs
        # 1573), because it amortises across columns while the sweep re-walks A each time.
        if sl && size(B, 2) == 1 && _strided1(B)
            trsv!(A, view(B, :, 1); uplo = uplo, trans = transA, diag = diag)
            return B
        end
        # k in [_TRSM_FUSED_MIN, _TRSM_DBASE]: the fused gemmtrsm leaf beats the scalar dense base even here
        # (Zen4: k=24 15.9 vs 9.4, k=32 13.5 vs 11.1 GF) — take it too (side-L up-notrans, fusable),
        # keeping the low-overhead tiny entry. Below _TRSM_FUSED_MIN the dense base wins (setup unamortized).
        # `_GT_TRANSPOSE` REMOVED 2026-08-10. It is a CAPABILITY bit for the 8x8-transpose fusedT slabs
        # (_GT_W == 8), and it belongs inside the leaf — where it still is, at `useT` — not on the decision
        # to ENTER the leaf. Used here it silently pinned all of AVX2 to the scalar dense base, and the
        # comment that justified it recorded no AVX2 measurement. Direct-call A/B on Zen3, routing
        # bypassed, correctness checked first at max|dense-fused| ~ 1.3e-15:
        #     k=32  fused/dense 0.8381  SE 0.0018  n=105   (fused 16.2% FASTER)
        #     k=48  fused/dense 0.7935  SE 0.0015  n=56    (20.7% faster)
        #     k=64  fused/dense 0.7408  SE 0.0043  n=48    (25.9% faster)
        # The leaf was already production-proven on AVX2 via the wide-B branch (_trsm_left!), which calls it
        # with no such guard — so this deletes an unmeasured restriction, it does not enable new code.
        # Float32 is still excluded by `_trsm_fusable` (eltype(B) === Float64, measured -18% if fused), and
        # AVX-512 is unaffected because the conjunct was `true` there.
        if sl && up && _TRSM_FUSED_ON[] && k >= _TRSM_FUSED_MIN && _trsm_fused_small(k, size(B, 2), tr) &&
                _trsm_fusable(A, B)
            return _trsm_fused_L!(unit, A, B, tr)
        end
        # Side-L: the dispatch-skip criterion is n-DEPENDENT, exactly as the side-R note below says of
        # m. Skipping ~60ns of dispatch only pays while the whole solve is itself O(100ns); with wide B
        # the solve is tens of µs and the bypass instead pins k≤32 to the SCALAR dense base, which
        # reads and writes B directly at its ld. Two costs, both measured on Zen4 F64 at k=32, n=256:
        #   • even at a friendly ld the dense base is 33.3 µs vs the invL leaf's 18.4 µs (1.8× worse);
        #   • the direct B access is exposed to column-stride cache-set aliasing, so it degrades to
        #     61.8 µs at ldb=256, 223.4 at 512, 73.1 at 768, 219.9 at 1024 — a 6.7× cliff. The blocked
        #     path is flat across the same ld sweep, and k=40 (just above this bypass) shows no ld
        #     sensitivity at all, which is the control.
        # This was the whole nb=32→40 discontinuity in blocked gbtrf (0.91→1.20 vs OpenBLAS at kl≥256):
        # its panel trsm is exactly k=nb, n=ku, with ldb = 2kl+ku. Gate on the same _TRSM_NCUT the
        # narrow/wide split already uses below, so no new tuning constant appears.
        if sl && k <= _trsm_tiny_kmax(eltype(B), tr)
            W = _vwidth(eltype(B)); lda = stride(A, 2); ldb = stride(B, 2); n = size(B, 2)
            hmax = _trsm_tiny_hmax(eltype(B))
            done = GC.@preserve A B if k <= W
                up == tr ? _trsm_tiny_L!(Val(true), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(1)) :
                    _trsm_tiny_L!(Val(false), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(1))
            elseif hmax == 2 || k <= 2W
                up == tr ? _trsm_tiny_L!(Val(true), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(2)) :
                    _trsm_tiny_L!(Val(false), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(2))
            elseif hmax == 4 || k <= 4W
                up == tr ? _trsm_tiny_L!(Val(true), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(4)) :
                    _trsm_tiny_L!(Val(false), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(4))
            else   # req8-ok: the row-group count of the kernel, bounded by `_trsm_tiny_hmax`, not a tuning value
                up == tr ? _trsm_tiny_L!(Val(true), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(8)) :
                    _trsm_tiny_L!(Val(false), tr, unit, pointer(A), lda, pointer(B), ldb, k, n, Val(W), Val(8))   # req8-ok: as above
            end
            if !done                                 # `trsv!` divides where a reciprocal is not normal
                for j in axes(B, 2)
                    trsv!(A, view(B, :, j); uplo, trans = transA, diag)
                end
            end
            return B
        end
        if sl && !up && (tr || _trsm_lower_untiled(k, size(B, 2))) && _TRSM_FUSED_ON[] &&
                k > _TRSM_FUSED_MIN && _trsm_fusable(A, B)
            return _trsm_fused_lower!(unit, A, B, tr)
        end
        sl && return _trsm_dense_L!(up, tr, unit, A, B)
        # Side-R: the dispatch-skip criterion above is m-DEPENDENT — skipping ~60ns of dispatch only pays
        # while the whole solve is itself O(100ns). For m > _TRSM_NCUT_R the fused f64 leaf (reachable ONLY
        # through _trsm_right!) beats the dense base 1.29–1.62× at k=16/32 (Zen4, 2026-07-26), and this
        # bypass was the ENTIRE side-R transA='T' gap vs AOCL: n≤32 measured 0.61–0.96 while every n≥48
        # cell — which already reached the leaf — wins (1.03–1.57). Falling through also picks up the
        # `_alias_ld` handling the bypass skipped. Reuses the existing _TRSM_NCUT_R routing predicate, so
        # no new tuning constant is introduced (that const's own PDM debt is noted at its definition).
        if !up && !unit && eltype(B) === Float64 && _strided1(B) && size(B, 1) > _trsm_ncut_r()
            return _trsm_right!(up, tr, false, unit, A, B)
        end
        return _trsm_dense_R!(up, tr, unit, A, B)
    end
    # ── NARROW B (side='L'): sweep trsv per column instead of the blocked solve ────────────────────
    # The blocked path pays an O(k·nb²) setup — the triangular inverse of the diagonal blocks — that is
    # amortised over B's columns. With few columns it is never repaid, and the cost is near-constant in
    # nrhs: measured Zen4 k=1024, PB trsm took 1123 µs at nrhs=1 and 1197 µs at nrhs=8, i.e. eight
    # solves for the price of one. Against OpenBLAS that was 0.21 at nrhs=1 — while PB's own trsv beat
    # OB's trsm by 2.87× on the same shape. This was invisible because the trsm gate row uses SQUARE
    # operands, so the narrow-B regime had never been measured; it is also the whole reason getrs/potrs
    # measured 0.07–0.27 vs OpenBLAS (`A \ b` with one RHS is exactly nrhs=1).
    # Ratio trsm/per-column-trsv, Zen4 (>1 ⇒ sweep wins):
    #     k\nrhs      1      2      4      8     16     32
    #     256      2.18   1.75   1.55   0.48   0.48   0.84
    #     512      9.70   5.30   3.08   1.53   1.46   1.47
    #     1024    13.98   7.21   3.83   1.87   1.44   1.23
    #     2048    12.49   6.31   3.28   1.58   1.03   0.76
    # PDM Derive: the crossover scales with k because the setup does — nrhs* ≈ k/(4·_TRSM_DBASE),
    # _TRSM_DBASE being the already-derived dense-base width whose diagonal blocks are what gets
    # inverted. On Zen4 (base 32) that is k÷128, which is at or inside the measured crossover at every
    # k above — conservative by construction, and it captures the large wins (all of nrhs=1, out to
    # nrhs=16 at k=2048). Overridable via "trsm_narrow_max".
    # Only side='L': side='R' is narrow in its ROWS, a different kernel question, not measured here.
    if sl && _fh_trsm_narrow_max() > 0 && size(B, 2) <= _fh_trsm_narrow_max() &&
            _strided1(B) && size(B, 1) == k
        # trsv has no α; A⁻¹(αB) = α·A⁻¹B, so prescaling is exact. A loop, not `B .*= alpha`: the
        # broadcast's alias check carries a `copy(B)` path.
        if !_exactone(alpha)
            for I in eachindex(B)
                B[I] *= alpha
            end
        end
        @inbounds for j in 1:size(B, 2)
            trsv!(A, view(B, :, j); uplo = uplo, trans = transA, diag = diag)
        end
        return B
    end
    # ── RAGGED COLUMN TAIL: widen B to a full SIMD lane before solving ────────────────────────────
    # The blocked kernel processes B's columns in W-wide lanes and a partial lane costs a FULL lane —
    # so a B narrower than W pays per column what W columns would cost together. Measured Zen4
    # (W=8, k=512, µs): nrhs=1..7 cost 96/180/278/381/464/543/675 — i.e. ~95 µs PER COLUMN — while
    # nrhs=8 costs 94 in total. Eight columns for the price of one.
    # Widening the ragged B into scratch, solving once, and copying back collapses that:
    #     k=512   nrhs=3  278 → 97   nrhs=5  464 → 98   nrhs=7  675 → 100    (2.9–6.8× faster)
    #     k=1024  nrhs=3  945 → 407  nrhs=5 1407 → 405  nrhs=7 1712 → 401    (2.3–4.3×)
    # vs OpenBLAS those cells go 0.35/0.26/0.21 → 0.99/1.21/1.41.
    # This is the SAME defect the upper fused leaf had (fixed earlier by a per-stripe NRV downshift,
    # see the trsm-smalln-ragged-stripe note) — it survived here in the lower/notrans blocked path,
    # which is exactly the one getrs/potrs use, hence `A \ b` being the worst case of all.
    # ONLY nrhs < W, where the whole of B is one ragged lane. Above W the trade is not one-signed —
    # measured nrhs=9 padding to 16 is 0.57× (a 1-column tail becomes 7 fake columns) while nrhs=15
    # is 2.42× — so a general rule needs the per-lane cost model, not a rounding. Left alone.
    # The extra columns are ZEROED, not garbage: a triangular solve on a zero column yields zero and
    # cannot trap, whereas `undef` scratch could hold NaN/Inf and raise spurious FP exceptions.
    if sl && _strided1(B) && size(B, 1) == k && 1 < size(B, 2) < _vwidth(eltype(B)) &&
            eltype(B) <: BlasFloat
        nr = size(B, 2); w = _vwidth(eltype(B))
        # THIS IS THE NON-RECURSIVE ENTRY, and the borrow belongs here: `Bv` is held across `_trsm!`,
        # which recurses. Opening a scope inside that recursion would hold one staging buffer per level
        # (arena.jl measured 16 levels × 128 KiB → 3.05 MB, never released); opened here it is exactly
        # one, and the handle is threaded into the driver, which is what a handle is for.
        # ESCAPE AUDIT (@scope arn): `Bv` does not outlive the block. It is the RHS operand of `_trsm!`
        # and is copied back into the caller's `B` before the scope ends. `_trsm!` and everything under
        # it treat B as a value operand — they solve in place through `pointer`/`stride(·,2)` and store
        # nothing; `_strided1(::PtrMatrix)` is `true`, and `trsm!` has already gated `B` on `_strided1`,
        # so every fast path downstream still fires with a borrowed RHS.
        # SEPARATION PRESERVED BY CONSTRUCTION: this used to need its own `trsmw` FIELD, because the
        # complex path inside `_trsm!` claimed `trsm_tmp` for `_trtri!`'s output and would have
        # overwritten the staged RHS (measured relerr ~1.0 on ComplexF32, history-dependent). Those
        # inner claims are now borrows taken in NESTED scopes, i.e. arena bytes past this one, so the
        # collision is not expressible any more — but the note stays, because the reason the two must
        # not share is unchanged.
        @scope arn begin
            Bv = borrow!(arn, eltype(B), k, w)               # EXACT k×w
            @inbounds for j in 1:nr, i in 1:k                # stage the ragged RHS…
                Bv[i, j] = B[i, j]
            end
            @inbounds fill!(view(Bv, :, (nr + 1):w), zero(eltype(B)))   # …zeroed, never undef (see above)
            _trsm!(sl, uplo == 'U', transA != 'N', transA == 'C', diag == 'U', alpha, A, Bv)
            @inbounds for j in 1:nr, i in 1:k
                B[i, j] = Bv[i, j]
            end
        end
        return B
    end
    # NOTE: a po2-`lda` A-pad used to sit here — when stride(A,2) was a bad (power-of-two) stride, A
    # was copied into an odd-ld scratch (`_l3_apad`, ld = k+8) before the solve, to dodge cache-set
    # aliasing. It was REMOVED after measuring it: the copy is O(k²) and never repaid. Zen4, k=1024,
    # nopad vs pad, all sixteen combinations of side × uplo × transA × B-width:
    #     side-L narrow B  +198% / +71% / +229% / +69%      side-L wide B  +4% / +15% / +3% / +12%
    #     side-R narrow B  +346% / +103% / +357% / +101%    side-R wide B  +7% / +6% / +11% / tie
    # It is a loss everywhere — worst for narrow B, where an O(k²) copy is paid for an O(k·nrhs)
    # solve, but still a loss at nrhs = k. Removing it also slightly IMPROVES the square-B gate shape
    # (OB/PB at k=1024, nrhs=1024: 1.355 with the pad → 1.388 without).
    # Whatever aliasing motivated it is evidently already handled inside `_trsm!`'s own blocking; the
    # pad was paying a second time for it. `_l3_apad`/`L3Workspace.apad` are now unused by trsm and
    # kept only so the buffer and its rationale survive in one place if a future shape needs them.
    # THREADED SIDE-L: split B's columns. Placed here, below every staging branch above, because each
    # of those either returns or rewrites the operands — a split above them would hand workers a B the
    # serial path would not have solved. Below this point the operands are final.
    # `BlasReal`, not `BlasFloat`. The pool itself carries complex (`_gemm_poolvec`) and the complex
    # gemm route predicates do read the undivided width, so neither is the obstacle any more: what a
    # complex side-L split needs is the `_MT_KIND_TRSM` chunk seam and its lost-claim fallback — which
    # re-solves the WHOLE of B through `_trsm!` — shown to agree bit-for-bit on the complex routes, the
    # way `_trgemm_packed!`'s seam was shown for the real packed path.
    # THREADED SIDE-R: split B's rows. `potrf`'s lower factorization is the caller that needs this —
    # it solves `A21·L11⁻ᵀ` with A21 tall and narrow, and that solve does not thread without it.
    # `BlasReal`, NOT complex, and the reason is measured rather than assumed. Admitting complex here
    # breaks req#11 in three independent places, each because something below reads the band's own ROW
    # count where `mrt` only substitutes the column count:
    #   * the complex-gemm 3M window is `min(m, nrt, k) >= _fh_cgemm_3m_kmin()` with `m = size(C, 1)`, so a
    #     band narrower than kmin=16 declines Karatsuba while the unsplit solve takes it. The real
    #     split survives only because every real predicate is a `max`.
    #   * `_trsm_cmplx_small_R!` routes on `size(B, 1) >= _ZGT_W`, not `mrt`, and the last band can be
    #     a single row.
    #   * `_trsm_cmplx_dRN!`/`_dRC!` pick their axpy arm and scalar-tail length from the band's rows,
    #     which is `potrf`'s own `side='R', uplo='L', transA='C'` shape.
    # Measured on Zen4, ComplexF64, uplo 'U', transA 'N': B 41x1024 at alpha=3.7-1.25i and B 48x512 at
    # alpha=1 both diverge bitwise at every worker count 2..6. Square power-of-two B does NOT — every
    # band is then a multiple of the 8-row granule — which is why a square-only check passes it.
    # A solve the one-pass route on the matrix coprocessor takes (`_sme_trsm_owns`) is not split:
    # measured with four workers against one at order 64 | 128 | 256 | 512, time in microseconds:
    # 2.56 | 12.8 | 49.5 | 378 against 2.41 | 9.18 | 54.6 | 353.
    if !sl && !iszero(alpha) && eltype(B) <: BlasReal && _strided1(A) && _strided1(B) && size(B, 2) == k &&
            !_sme_trsm_owns(false, k, size(B, 1), A, B)
        nwr = _trsmr_sme_nw(
            eltype(B), _trsm_workers_r(k, size(B, 1), eltype(B)), k,
            size(B, 1), A, B, transA == 'C'
        )
        nwr = _tri_sme_nw(nwr, k, size(B, 1), A, B, false)
        if nwr > 1
            rA = _root(A); rB = _root(B)
            GC.@preserve rA rB _gemm_threaded!(
                _pm(B), _pm(A), _pm(B), convert(eltype(B), alpha), zero(eltype(B)),
                transA != 'N', false, transA == 'C', false, nwr,
                _MT_KIND_TRSMR, uplo == 'U', false, diag == 'U'
            )
            return B
        end
    end
    # `BlasReal` here too, and side L fails for a narrower reason than side R: its complex routes ARE
    # covered by `nrt`, but `_scal_all!` is not. It applies α flat when B is contiguous and per column
    # otherwise, and `_scal_pair_simd!`'s vector body uses an fma while its scalar tail uses the
    # two-rounding form — so where a band's flat run ends mid-vector and the unsplit one does not, the
    # last few elements take different arithmetic. Real α is immune (one rounding either way), which is
    # why the real split never saw it. For `ComplexF64` the band offsets happen to land on the vector
    # width and it is safe by coincidence; `ComplexF32` has twice the lanes and does not.
    # Measured on Zen4: `ComplexF32`, m=n=k=1001, α=3.7-1.25i diverges bitwise at worker counts 2, 4, 5
    # and 6, while the same shape at α=1 and every `ComplexF64` shape tried are bit-identical.
    if sl && !iszero(alpha) && eltype(B) <: BlasReal && _strided1(A) && _strided1(B) && size(B, 1) == k
        nw = _tri_sme_nw(_trsm_workers(k, size(B, 2)), k, size(B, 2), A, B, true)
        if nw > 1
            rA = _root(A); rB = _root(B)
            GC.@preserve rA rB _gemm_threaded!(
                _pm(B), _pm(A), _pm(B), convert(eltype(B), alpha), zero(eltype(B)),
                transA != 'N', false, transA == 'C', false, nw,
                _MT_KIND_TRSM, uplo == 'U', false, diag == 'U'
            )
            return B
        end
    end
    _trsm!(sl, uplo == 'U', transA != 'N', transA == 'C', diag == 'U', alpha, A, B)
    return B
end

# ──────────────────────────────────────────────────────────────────────────────────────────────
# syrk/herk: C := α·op(A)·op(A)ᴴ + β·C, C n×n, only the `uplo` triangle referenced/updated.
# trans 'N': op(A)=A (n×k) ⇒ A·Aᴴ. trans 'T'/'C': op(A)=Aᴴ (A k×n) ⇒ Aᴴ·A. syrk: ᵀ (no conj),
# any T<:Number. herk: Hermitian (conj), real α/β, diagonal forced real. Recursive: diagonal blocks
# recurse (scalar base), the off-diagonal block is a full gemm! — breadth-first correctness (gate later).
# PDM: Literal — syrk recursion base before the off-diagonal gemm. | tune: flat over 16..96
const _SYRK_BASE = @load_preference("syrk_base", 48)::Int
@inline _syrk_base() = (f = _FKR_syrk_base[]; f >= 0 ? f : _SYRK_BASE)

@inline _symstored(up::Bool, i, j) = up ? (i <= j) : (i >= j)
# β-prescale C's stored triangle. Branch-free, contiguous, triangle-only (was: all n² with a per-element
# _symstored branch — measured 22%/13%/8% of syrk! at n=32/128/256, the whole gate gap since the kernel
# already gates). β=1 is a no-op (skip); β=0 zeroes only the stored half.
function _syrk_scaleC!(C, up::Bool, β)
    _exactone(β) && return C
    T = eltype(C); n = size(C, 2); z = _exactzero(β)
    @inbounds for j in 1:n
        for i in (up ? (1:j) : (j:n))
            C[i, j] = z ? zero(T) : β * C[i, j]
        end
    end
    return C
end
# _L3_NB lives in src/workspace.jl. The NB×NB diagonal-block scratch that used to be the `diag` field
# (`_l3_tmp(T)`) is now an arena borrow of that same FIXED _L3_NB×_L3_NB shape — `borrow!(arn, T,
# _L3_NB, _L3_NB)`, arena.jl — taken at whichever routine needs it, never sized from the call.

# Triangular-store microkernel: same FMA as the gemm masked microkernel, but on store keeps only the
# stored-triangle entries — for a diagonal-straddling C-tile whose top-left global offset is (r0,c0),
# d0=c0-r0; upper keeps local row ≤ d0+j, lower keeps row ≥ d0+j (j = 0-based column). Accumulates into
# C, so K-accumulation across the gemm pc-loop stays correct (no temp needed).
@generated function _microkernel_tri!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int, alpha::T,
        mre::Int, nre::Int, d0::Int, upper::Bool, ::Val{MR}, ::Val{NR}, ::Val{B0} = Val(false)
    ) where {T, MR, NR, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    push!(body.args, :(av = $V(alpha)))
    push!(body.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j); push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        stores = quote end
        push!(stores.args, :(colp = C + $(j - 1) * ldc * $sz)); push!(stores.args, :(thr = d0 + $(j - 1)))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            st = B0 ? :(vstore(av * $cs, q, mk)) : :(vstore(muladd(av, $cs, vload($V, q, mk)), q, mk))
            push!(
                stores.args, :(
                    let base = $((mi - 1) * W), q = colp + $((mi - 1) * W * sz)
                        rows = lanes + base
                        mk = (rows < mre) & (upper ? (rows <= thr) : (rows >= thr))
                        $st
                    end
                )
            )
        end
        push!(
            body.args, :(
                if $(j - 1) < nre
                    $stores
                end
            )
        )
    end
    push!(body.args, :(return nothing))
    return body
end

# Two-product fused microkernel for syr2k: C += op(X1)op(Y1) + op(X2)op(Y2) for ONE C-tile, with a
# SINGLE C read-modify-write (not two). Both products' panels share the kc accumulation in the same
# registers; only at the end is C touched. This halves C traffic and (in :tri mode) the masked store
# vs running two separate microkernels per tile. MODE picks the store: :full / :masked / :tri.
@generated function _microkernel2!(
        C::Ptr{T}, ldc::Int, Ap1::Ptr{T}, Bp1::Ptr{T}, Ap2::Ptr{T},
        Bp2::Ptr{T}, kc::Int, alpha::T, mre::Int, nre::Int, d0::Int, upper::Bool,
        ::Val{MR}, ::Val{NR}, ::Val{MODE}, ::Val{B0} = Val(false)
    ) where {T, MR, NR, MODE, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    push!(body.args, :(av = $V(alpha)))
    if MODE !== :full
        push!(body.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    end
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $(j - 1) * ldc * $sz)))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap1 + (p * $MR + $(mi - 1)) * $(W * sz))))
        push!(inner.args, :($(Symbol(:e, mi)) = vload($V, Ap2 + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp1 + (p * $NR + $(j - 1)) * $sz))))
        push!(inner.args, :($(Symbol(:f, j)) = $V(unsafe_load(Bp2 + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
            push!(inner.args, :($cs = muladd($(Symbol(:e, mi)), $(Symbol(:f, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        stores = quote end
        push!(stores.args, :(colp = C + $(j - 1) * ldc * $sz))
        MODE === :tri && push!(stores.args, :(thr = d0 + $(j - 1)))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            if MODE === :full
                st = B0 ? :(vstore(av * $cs, q)) : :(vstore(muladd(av, $cs, vload($V, q)), q))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            $st
                        end
                    )
                )
            elseif MODE === :masked
                st = B0 ? :(vstore(av * $cs, q, mk)) : :(vstore(muladd(av, $cs, vload($V, q, mk)), q, mk))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            mk = (lanes + $((mi - 1) * W)) < mre; $st
                        end
                    )
                )
            else # :tri
                st = B0 ? :(vstore(av * $cs, q, mk)) : :(vstore(muladd(av, $cs, vload($V, q, mk)), q, mk))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            rows = lanes + $((mi - 1) * W)
                            mk = (rows < mre) & (upper ? (rows <= thr) : (rows >= thr))
                            $st
                        end
                    )
                )
            end
        end
        if MODE === :full
            push!(body.args, stores)
        else
            push!(
                body.args, :(
                    if $(j - 1) < nre
                        $stores
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Single-product α-at-store microkernel for the UNIFIED syrk path: C += α·(A·B), with α applied at the
# store (the unified path packs A once and reads it as both operands, so α cannot be folded into the
# pack — both operands would pick it up, giving α²). MODE: :full / :masked / :tri.
@generated function _microkernel_u!(
        C::Ptr{T}, ldc::Int, Ap::Ptr{T}, Bp::Ptr{T}, kc::Int, alpha::T,
        mre::Int, nre::Int, d0::Int, upper::Bool, ::Val{MR}, ::Val{NR}, ::Val{MODE}, ::Val{B0} = Val(false)
    ) where {T, MR, NR, MODE, B0}
    W = _vwidth(T); sz = sizeof(T); V = Vec{W, T}
    body = quote end
    push!(body.args, :(av = $V(alpha)))
    if MODE !== :full
        push!(body.args, :(lanes = Vec{$W, Int}($(Expr(:tuple, (0:(W - 1))...)))))
    end
    for j in 1:NR
        push!(body.args, :(_prefetch(C + $(j - 1) * ldc * $sz)))
    end
    for mi in 1:MR, j in 1:NR
        push!(body.args, :($(Symbol(:c, mi, :_, j)) = zero($V)))
    end
    inner = quote end
    for mi in 1:MR
        push!(inner.args, :($(Symbol(:a, mi)) = vload($V, Ap + (p * $MR + $(mi - 1)) * $(W * sz))))
    end
    for j in 1:NR
        push!(inner.args, :($(Symbol(:b, j)) = $V(unsafe_load(Bp + (p * $NR + $(j - 1)) * $sz))))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            push!(inner.args, :($cs = muladd($(Symbol(:a, mi)), $(Symbol(:b, j)), $cs)))
        end
    end
    push!(
        body.args, :(
            for p in 0:(kc - 1)
                $inner
            end
        )
    )
    for j in 1:NR
        stores = quote end
        push!(stores.args, :(colp = C + $(j - 1) * ldc * $sz))
        MODE === :tri && push!(stores.args, :(thr = d0 + $(j - 1)))
        for mi in 1:MR
            cs = Symbol(:c, mi, :_, j)
            if MODE === :full
                st = B0 ? :(vstore(av * $cs, q)) : :(vstore(muladd(av, $cs, vload($V, q)), q))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            $st
                        end
                    )
                )
            elseif MODE === :masked
                st = B0 ? :(vstore(av * $cs, q, mk)) : :(vstore(muladd(av, $cs, vload($V, q, mk)), q, mk))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            mk = (lanes + $((mi - 1) * W)) < mre; $st
                        end
                    )
                )
            else # :tri
                st = B0 ? :(vstore(av * $cs, q, mk)) : :(vstore(muladd(av, $cs, vload($V, q, mk)), q, mk))
                push!(
                    stores.args, :(
                        let q = colp + $((mi - 1) * W * sz)
                            rows = lanes + $((mi - 1) * W)
                            mk = (rows < mre) & (upper ? (rows <= thr) : (rows >= thr))
                            $st
                        end
                    )
                )
            end
        end
        if MODE === :full
            push!(body.args, stores)
        else
            push!(
                body.args, :(
                    if $(j - 1) < nre
                        $stores
                    end
                )
            )
        end
    end
    push!(body.args, :(return nothing))
    return body
end

# Single-pass packed syrk (the gate path for large n): syrk = gemm(A, Aᴴ) with a triangular C. Reuses
# gemm's packing + microkernel; classifies each micro-tile vs the diagonal — skip below-diagonal,
# regular/masked microkernel fully-stored, triangular-store microkernel straddling. Packs A once per
# (ic,pc) panel (reads A like a single gemm — no recursion re-reads). Real (BlasReal) only; α folded
# into the packed A by _pack_A!. C's stored triangle must be β-pre-scaled by the caller.
# ONE micro-tile of the triangular-output product, classified by its position against the diagonal.
#
# Split out of `_trgemm_packed!`'s innermost loop. Each of the four shape cases used to be written
# TWICE there, once per β-mode, because the β choice is a `Val` and the loop only had a runtime
# `Bool` — six leaves became twelve `b0 ? … : …` call sites and took that loop nest to depth 11.
# `B0` is a type parameter here, so each case is written once and the choice costs nothing.
@inline function _trgemm_tile!(
        ::Val{MR}, ::Val{NR}, ::Val{B0}, α::T, Cblk::Ptr{T}, ldc::Int, Apanel::Ptr{T}, Bpanel::Ptr{T},
        kce::Int, mre::Int, nre::Int, full::Bool, off::Int, up::Bool
    ) where {T <: BlasReal, MR, NR, B0}
    # DERIVE W from T, never take it as an `::Int` argument. `_vwidth(T)` const-folds, so `MR * W`
    # and `rem(mre, W)` fold too; passing W in makes them runtime values and the `div`/`rem` become
    # real integer divisions in the micro-tile loop. Measured: this function plus `_trgemm_tiles!`
    # emitted 6 `idiv` when W was an argument, 0 when derived.
    W = _vwidth(T)
    if full && mre == MR * W && nre == NR
        _microkernel!(Cblk, ldc, Apanel, Bpanel, kce, α, Val(MR), Val(NR), Val(B0))
    elseif full && nre == NR && rem(mre, W) == 0
        # W-ALIGNED PARTIAL ROWS → CLIP, don't mask. `_microkernel_masked!` is fully vectorized but
        # masks only the STORES: it runs all MR row-vectors through the whole k-loop and retires
        # `mre` rows, so a partial panel costs a FULL tile. `_microkernel_clip!` takes the
        # packed-panel stride (Val(MR)) separately from the live vector count (Val(vr)), so it reads
        # the same layout and computes only the vectors that exist. gemm has done this on both its
        # packed and unpacked paths for a while; the triangular kernel never picked it up.
        #
        # ⚠ SCOPE, measured and NARROWER than it first appears — read before citing this.
        # This branch does NOT fire for uplo='U', which is what the gate benchmarks. For upper
        # triangular the only partial row panel is the BOTTOM one, and every tile it owns is on the
        # diagonal (`full` is false), so it goes to `_microkernel_tri!` and never reaches here.
        # Verified: after this change syrk@100 read 0.899 (was 0.900) and syrk@2100 0.945 (was
        # 0.943), and the sawtooth probe's misaligned penalty was 19.6% -> 20.0% with every offset
        # moving ±2% in both directions — i.e. unchanged, with aligned n=64 as control. An earlier
        # version of this comment claimed the branch targeted those two cells. It does not; that
        # claim was falsified by the numbers above.
        #
        # It fires for uplo='L', where the bottom partial panel owns many FULL tiles — the
        # configuration potrf's trailing update issues (`syrk!(…, uplo='L')`). That benefit is
        # UNQUANTIFIED: potrf gates 1.049–1.99 on Zen3 with this in place, but it gated before too,
        # so the run does not isolate this branch. Kept because it is strictly fewer FMAs than the
        # masked tile it replaces and mirrors gemm's own guard exactly — not because a measurement
        # earned it.
        #
        # The sawtooth itself is real and is the residual gap (Zen3,
        # bench/probes/syrk_modmr_sawtooth.jl, n=49..72): cost/flop has period mr=8, offset 0 =
        # 1.061, offset 4 = 1.171, non-W offsets 1.20–1.36. Since this branch does not move it, the
        # upper-triangular waste lives in `_microkernel_tri!` and the diagonal blocks, NOT in the
        # masked kernel. That is where the next attempt should go.
        vr = div(mre, W)
        if vr == 1
            _microkernel_clip!(Cblk, ldc, Apanel, Bpanel, kce, α, Val(MR), Val(1), Val(NR), Val(B0))
        elseif vr == 2
            _microkernel_clip!(Cblk, ldc, Apanel, Bpanel, kce, α, Val(MR), Val(2), Val(NR), Val(B0))
        else
            _microkernel_masked!(Cblk, ldc, Apanel, Bpanel, kce, α, mre, nre, Val(MR), Val(NR), Val(B0))
        end
    elseif full
        _microkernel_masked!(Cblk, ldc, Apanel, Bpanel, kce, α, mre, nre, Val(MR), Val(NR), Val(B0))
    else
        _microkernel_tri!(Cblk, ldc, Apanel, Bpanel, kce, α, mre, nre, off, up, Val(MR), Val(NR), Val(B0))
    end
    return nothing
end

# The (jr, ir) micro-tile sweep over ONE packed (ic, pc) panel.
#
# `B0` — `OV && pc == 0`, i.e. whether this k-block overwrites C rather than accumulating — is
# constant for the whole panel, so the caller resolves it once and passes it as a type parameter.
# It used to be a runtime `Bool` re-tested at every micro-tile, inside the innermost of five loops.
function _trgemm_tiles!(
        ::Val{MR}, ::Val{NR}, ::Val{B0}, α::T, up::Bool, App::Ptr{T}, Bpp::Ptr{T}, Cp0::Ptr{T},
        ldc::Int, sz::Int, ic::Int, jc::Int, mce::Int, nce::Int, kce::Int
    ) where {T <: BlasReal, MR, NR, B0}
    # See `_trgemm_tile!`: W is DERIVED, not passed, so `mr`/`nr` stay compile-time and the
    # `div(ir, mr)` / `div(jr, nr)` in the tile loop below fold to shifts instead of `idiv`.
    W = _vwidth(T); mr = MR * W; nr = NR
    jr = 0
    while jr < nce
        nre = min(nr, nce - jr); ir = 0
        while ir < mce
            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
            if !skip
                Apanel = App + (div(ir, mr) * mr * kce) * sz
                Bpanel = Bpp + (div(jr, nr) * nr * kce) * sz
                Cblk = Ptr{T}(Cp0 + (r0 + c0 * ldc) * sz)
                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                _trgemm_tile!(
                    Val(MR), Val(NR), Val(B0), α, Cblk, ldc, Ptr{T}(Apanel), Ptr{T}(Bpanel),
                    kce, mre, nre, full, c0 - r0, up
                )
            end
            ir += mr
        end
        jr += nr
    end
    return nothing
end

# General triangular-C gemm: C[uplo-triangle] += α·op(X)·op(Y) (X→A-operand, Y→B-operand), n×n result.
# The reusable core behind syrk (Y=X) and syr2k (two passes). Real only; α folded into packed X.
# `jlo`/`jhi` restrict the work to COLUMNS [jlo, jhi) of C, defaulting to the whole matrix so every
# existing call is unchanged. This is the seam the threaded syrk splits on, and it is the whole of the
# plumbing: column blocks of a triangular C are WRITE-DISJOINT, and the triangle is resolved inside
# `_trgemm_tiles!` (from the absolute `ic`/`jc` it is handed), not by the column loop. So a worker that
# runs this body over its own column range computes exactly the tiles it owns and touches no other
# worker's output — nothing about the kernel, the packing or the β handling changes.
#
# `n` stays the FULL matrix order. It must: `mc`/`nc` are sized from it, and `_trgemm_tiles!` needs
# absolute column indices to know where the diagonal is. Only the loop bounds move.
function _trgemm_packed!(
        ::Val{MR}, ::Val{NR}, up::Bool, α::T, X, tXp::Bool, Y, tYp::Bool, C, k::Int,
        ::Val{OV} = Val(false), jlo::Int = 0, jhi::Int = size(C, 1)
    ) where {T <: BlasReal, MR, NR, OV}
    n = size(C, 1); W = _vwidth(T); mr = MR * W; nr = NR
    kc = min(_KC, k); mc = _at_mc_kc(_HW, T, kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    Ap, Bp = _gemm_scratch(T, cld(mc, mr) * mr * kc, cld(nc, nr) * nr * kc)
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C Ap Bp begin
        Cp0 = pointer(C); App = pointer(Ap); Bpp = pointer(Bp)
        jc = jlo
        while jc < jhi
            # CLAMP TO `jhi`, NOT `n`. With a column range this one token is the difference between a
            # partition and a WRITE RACE: the last block of a worker's range would otherwise run a full
            # `nc` wide and overwrite columns the next worker is computing. Unthreaded it is a no-op,
            # because `jhi == n`.
            nce = min(nc, jhi - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc)
                b0 = OV && pc == 0             # overwrite C on the FIRST k-block (β=0 fast path), else add
                _pack_B!(Bp, Y, pc, jc, kce, nce, tYp, nr)
                # PACK ONLY THE ROWS THIS COLUMN BLOCK CAN REACH. `_trgemm_tiles!` already drops the
                # tiles outside the stored triangle, but the pack above it ran the full height of A for
                # every block, so those rows were copied to be discarded. Upper storage holds `i <= j`,
                # so a block whose last column is `jc + nce - 1` cannot reach a row past it; lower holds
                # `i >= j`, so it cannot reach a row before `jc`. The surviving tiles, and therefore the
                # result, are identical — only the copying stops.
                #
                # It is worth the two tokens because the pack is nearly free on one thread and is not on
                # six: each worker repacks A for its own blocks, so the redundancy scales with the worker
                # count. Measured on Zen4 by stubbing `_pack_A!` out of this kernel entirely, 6 workers
                # against 1, syrk at n=1024/2048/4096: the pack is 7.7%/7.1%/19.0% of threaded runtime
                # and 0.4%/-0.4%/0.9% of serial.
                # `_EXPINT[15]` is the A/B arm: 1 restores the full-height loop.
                full = !iszero(@inbounds _EXPINT[15])
                ic = (up || full) ? 0 : (jc ÷ mc) * mc
                ilim = (up && !full) ? min(n, jc + nce) : n
                while ic < ilim
                    mce = min(mc, n - ic)
                    # PACK UNSCALED, APPLY α AT THE STORE, matching `_trgemm_packed_u!`. Folding α
                    # into the pack computes Σ(α·a)·b where the store form computes Σ α·(a·b); the
                    # two round differently for any α that is not ±2ʲ. Both kernels serve syrk and
                    # which one runs depends on size, ISA and thread count, so they must agree.
                    _pack_A!(Ap, X, ic, pc, mce, kce, tXp, one(T), mr)
                    # β-mode resolved ONCE per panel, not once per micro-tile. See `_trgemm_tiles!`.
                    b0 ?
                        _trgemm_tiles!(Val(MR), Val(NR), Val(true), α, up, App, Bpp, Cp0, ldc, sz, ic, jc, mce, nce, kce) :
                        _trgemm_tiles!(Val(MR), Val(NR), Val(false), α, up, App, Bpp, Cp0, ldc, sz, ic, jc, mce, nce, kce)
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# Single-pass packed triangular-output COMPLEX syrk/herk (the complex analogue of _trgemm_packed!):
# C[uplo] += α·op(X)·op(Y) (X→A-operand split-pack, Y→B-operand), n×n. Classifies each micro-tile vs
# the diagonal exactly like the real path (skip-below / full / straddle) — the classification is in
# complex row/col units and the interleaving is invisible to it. α is applied at the store (alr/ali/A1),
# NOT folded into the pack (syrk reads the same operand twice → folding would give α²; the complex pack
# has no α slot anyway). Always accumulates (B0=false); the caller β-pre-scales C's stored triangle via
# _syrk_scaleC! (herk!/syrk! already do). SA/SB are the operand conj signs (herk conjugates one side).
function _trgemm_cmplx_packed!(
        ::Val{SA}, ::Val{SB}, ::Val{NR}, ::Val{A1}, up::Bool,
        alr::T, ali::T, X, tXp::Bool, Y, tYp::Bool, C, k::Int
    ) where {SA, SB, NR, A1, T}
    n = size(C, 1); W = _vwidth(T); mr = _CMR * W; nr = NR
    kc = min(_CKC, k)
    mc = _at_mc_kc(_HW, eltype(C), kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, cld(mc, mr) * mr * kc, cld(nc, nr) * nr * kc)
    ldc = stride(C, 2); sz = sizeof(T)                 # ldc in COMPLEX elements (kernel does the ×2)
    GC.@preserve C ApR ApI BpR BpI begin
        Cp0 = Ptr{T}(pointer(C)); ARp = pointer(ApR); AIp = pointer(ApI)
        BRp = pointer(BpR); BIp = pointer(BpI)
        jc = 0
        while jc < n
            nce = min(nc, n - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc)
                _pack_B_cmplx!(BpR, BpI, Y, pc, jc, kce, nce, tYp, nr)
                ic = 0
                while ic < n
                    mce = min(mc, n - ic)
                    _pack_A_cmplx!(ApR, ApI, X, ic, pc, mce, kce, tXp, mr)
                    jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                aoff = div(ir, mr) * mr * kce * sz
                                boff = div(jr, nr) * nr * kce * sz
                                AR = Ptr{T}(ARp + aoff); AI = Ptr{T}(AIp + aoff)
                                BR = Ptr{T}(BRp + boff); BI = Ptr{T}(BIp + boff)
                                Cblk = Cp0 + (2 * r0 + 2 * c0 * ldc) * sz     # interleaved: ×2 HERE only
                                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                                if full && mre == mr && nre == nr
                                    _microkernel_cmplx!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        Val(_CMR), Val(NR), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                elseif full
                                    _microkernel_cmplx_masked!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        mre, nre, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                else
                                    _microkernel_cmplx_tri!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        mre, nre, c0 - r0, up, Val(_CMR), Val(NR), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                end
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# Unified single-pack complex triangular-output kernel (AVX2 mid-n lever). At the AVX2 tile CMR=1 the
# A-panel (mr=W rows) and B-panel (nr=W cols) layouts COINCIDE (mr==nr==W), so for herk/zsyrk (X===Y)
# ONE `_pack_A_cmplx!` of all n rows feeds BOTH operand roles (A read as W-vectors at div(r0,W)·pstr,
# B read as scalar broadcasts at div(c0,W)·pstr of the same buffer). NR=W=4 (not 6): divides every
# benched n (no column-remainder waste), and 8 accumulators + ar/ai/br/bi = 12 ymm leave 4 registers
# of headroom for the tri/masked store epilogue (the NR=6 path is a zero-headroom 16-ymm fit → epilogue
# spills). Kills the ~12% masked/padded-flop + spill waste that capped NR=6 mid-n at 0.80. Reuses the
# NR=4 `_microkernel_cmplx!` family verbatim. Fable-designed 2026-07-06 (OB-source-verified analysis).
# X≠Y (syr2k) packs each operand once into the two buffer pairs (2 packs, not the multi-path's per-role).
function _trgemm_cmplx_packed_u!(
        ::Val{SA}, ::Val{SB}, ::Val{A1}, up::Bool,
        alr::T, ali::T, X, tXp::Bool, Y, tYp::Bool, C, k::Int
    ) where {SA, SB, A1, T}
    n = size(C, 1); W = _vwidth(T); mr = _CMR * W; nr = W          # unified requires nr == mr (CMR=1)
    kc = min(_CKC, k)
    mc = _at_mc_kc(_HW, eltype(C), kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    plen = cld(n, mr) * mr * kc
    onepack = X === Y && tXp == !tYp                               # herk/zsyrk: B-pack == A-pack
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, plen, plen)
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C ApR ApI BpR BpI begin
        Cp0 = Ptr{T}(pointer(C)); ARp = pointer(ApR); AIp = pointer(ApI)
        BRp = onepack ? ARp : pointer(BpR); BIp = onepack ? AIp : pointer(BpI)
        jc = 0
        while jc < n
            nce = min(nc, n - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc); pstr = mr * kce
                _pack_A_cmplx!(ApR, ApI, X, 0, pc, n, kce, tXp, mr)         # ONE pack, all n rows
                onepack || _pack_A_cmplx!(BpR, BpI, Y, 0, pc, n, kce, !tYp, mr)
                ic = 0
                while ic < n
                    mce = min(mc, n - ic); jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                aoff = div(r0, mr) * pstr * sz
                                boff = div(c0, mr) * pstr * sz             # SAME layout (mr==nr)
                                AR = Ptr{T}(ARp + aoff); AI = Ptr{T}(AIp + aoff)
                                BR = Ptr{T}(BRp + boff); BI = Ptr{T}(BIp + boff)
                                Cblk = Cp0 + (2 * r0 + 2 * c0 * ldc) * sz
                                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                                if full && mre == mr && nre == nr
                                    _microkernel_cmplx!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        Val(_CMR), Val(W), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                elseif full
                                    _microkernel_cmplx_masked!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        mre, nre, Val(_CMR), Val(W), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                else
                                    _microkernel_cmplx_tri!(
                                        Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                                        mre, nre, c0 - r0, up, Val(_CMR), Val(W), Val(SA), Val(SB), Val(false), Val(A1)
                                    )
                                end
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# Fused two-product unified complex syr2k/her2k driver. C[tri] += α·op(X)op(Y)ᴴ + α₂·op(Y)op(X)ᴴ, each
# tile visited ONCE with the fused _microkernel2_cmplx! (both products → one register set → one RMW
# store; the two-CALL version regressed on doubled epilogues). Unified NR=W (CMR=1: mr==nr) so the X/Y
# packs share one panel format and serve both operand roles. α-FOLD: packA holds s·op(X), s = (SA==-1 ?
# conj(α) : α); the kernel conj signs then give product-1 coeff σA(s)=α and product-2 σB(s)=ᾱ (her2k)/α
# (syr2k). β·C by the caller. Fable-designed 2026-07-06.
function _trgemm_cmplx_packed2_u!(
        ::Val{SA}, ::Val{SB}, up::Bool, alr::T, ali::T,
        X, tXp::Bool, Y, tYp::Bool, C, k::Int
    ) where {SA, SB, T}
    n = size(C, 1); W = _vwidth(T); mr = _CMR * W; nr = W
    kc = min(_CKC, k)
    mc = _at_mc_kc(_HW, eltype(C), kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    plen = cld(n, mr) * mr * kc
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, plen, plen)
    sr = alr; si = SA == -1 ? -ali : ali                         # s = SA==-1 ? conj(α) : α (into X-pack)
    noscale = isone(sr) && iszero(si)
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C ApR ApI BpR BpI begin
        Cp0 = Ptr{T}(pointer(C)); ARp = pointer(ApR); AIp = pointer(ApI)
        BRp = pointer(BpR); BIp = pointer(BpI)
        jc = 0
        while jc < n
            nce = min(nc, n - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc); pstr = mr * kce
                if noscale                                                 # op(X) once (α folded below)
                    _pack_A_cmplx!(ApR, ApI, X, 0, pc, n, kce, tXp, mr)
                elseif !tXp && _strided1(X)                                # contiguous: fold α into the pack write
                    _pack_A_cmplx_simd_scaled!(ApR, ApI, X, 0, pc, n, kce, mr, sr, si)
                else                                                       # transposed/strided: two-pass
                    _pack_A_cmplx!(ApR, ApI, X, 0, pc, n, kce, tXp, mr)
                    _scale_pack_cmplx!(ApR, ApI, cld(n, mr) * pstr, sr, si)
                end
                _pack_A_cmplx!(BpR, BpI, Y, 0, pc, n, kce, !tYp, mr)        # op(Y) once
                ic = 0
                while ic < n
                    mce = min(mc, n - ic); jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                aoff = div(r0, mr) * pstr * sz; boff = div(c0, mr) * pstr * sz
                                P1AR = Ptr{T}(ARp + aoff); P1AI = Ptr{T}(AIp + aoff)   # P1: X rows r0
                                P1BR = Ptr{T}(BRp + boff); P1BI = Ptr{T}(BIp + boff)   # P1: Y cols c0
                                P2AR = Ptr{T}(BRp + aoff); P2AI = Ptr{T}(BIp + aoff)   # P2: Y rows r0
                                P2BR = Ptr{T}(ARp + boff); P2BI = Ptr{T}(AIp + boff)   # P2: X cols c0
                                Cblk = Cp0 + (2 * r0 + 2 * c0 * ldc) * sz
                                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                                if full && mre == mr && nre == nr
                                    _microkernel2_cmplx!(
                                        Cblk, ldc, P1AR, P1AI, P1BR, P1BI,
                                        P2AR, P2AI, P2BR, P2BI, kce, Val(_CMR), Val(W), Val(SA), Val(SB)
                                    )
                                elseif full
                                    _microkernel2_cmplx_masked!(
                                        Cblk, ldc, P1AR, P1AI, P1BR, P1BI,
                                        P2AR, P2AI, P2BR, P2BI, kce, mre, nre, Val(_CMR), Val(W), Val(SA), Val(SB)
                                    )
                                else
                                    _microkernel2_cmplx_tri!(
                                        Cblk, ldc, P1AR, P1AI, P1BR, P1BI,
                                        P2AR, P2AI, P2BR, P2BI, kce, mre, nre, c0 - r0, up,
                                        Val(_CMR), Val(W), Val(SA), Val(SB)
                                    )
                                end
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end
@inline function _csyr2k_fused!(up::Bool, tr::Bool, herm::Bool, alr::T, ali::T, X, Y, C, k::Int) where {T}
    return if !herm
        tr ? _trgemm_cmplx_packed2_u!(Val(1), Val(1), up, alr, ali, X, true, Y, false, C, k) :
            _trgemm_cmplx_packed2_u!(Val(1), Val(1), up, alr, ali, X, false, Y, true, C, k)
    elseif tr
        _trgemm_cmplx_packed2_u!(Val(-1), Val(1), up, alr, ali, X, true, Y, false, C, k)
    else
        _trgemm_cmplx_packed2_u!(Val(1), Val(-1), up, alr, ali, X, false, Y, true, C, k)
    end
end

# Add S's `uplo` triangle into C's; herm → force the diagonal real.
# @inline so the (possibly SubArray) C/S args passed from the D&C recursion don't escape to a
# non-inlined callee and heap-box — the recursion drivers rely on this to stay allocation-free.
@inline function _add_tri!(C, S, up::Bool, herm::Bool, b::Int)
    @inbounds for j in 1:b, i in (up ? (1:j) : (j:b))
        C[i, j] += S[i, j]
    end
    herm && @inbounds for i in 1:b
        C[i, i] = real(C[i, i])
    end
    return C
end
# Small-n unified single-pack cutoff. On AVX2 the multi-pack double-packs A (both operands) — its pack
# traffic dominates in cold cache at small n (measured: n=32 multi 0.90 vs unified 1.19). The unified
# single-pack halves that traffic and wins for small n, but is latency-starved (W=4 accs) at larger n
# (n=128 unified 0.73 vs multi 1.02) — so cap it low. AVX-512 uses unified everywhere (_unified_ok).
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 48 : 0`
const _SYRK_UNIFIED_MAX = @load_preference("syrk_unified_max", _vwidth(Float64) == 4 ? 48 : 0)::Int
# Forceable: the cap sits at 48 and the two measurements bracketing it are n=32 (unified 1.19 vs multi
# 0.90) and n=128 (unified 0.73 vs multi 1.02). n=50 — a red cell — falls in the untested gap just above
# the cap, so it has only ever run multi-pack. One A/B settles whether 48 is the right place to cut.
@inline _fh_syrk_unified_max() = (f = _FKR_syrk_unified_max[]; f >= 0 ? f : _SYRK_UNIFIED_MAX)
# Single-product triangular multi-pack row-tile MR. On AVX2 (W=4) the 12-acc gemm tile (MR=_MR=3) zero-pads
# the remainder row-panel at n not divisible by 12 → small/mid-n syrk/syr2k below gate (n=64 0.81, 128 0.94,
# 256 0.92 measured Zen3). MR=2 (mr=2W=8) divides those sizes AND keeps ample ILP (8 accs) for the
# single-product tri kernel → gates the whole AVX2 range (MR2 ≥ MR3 at every n=64..2048, exact correctness).
# Width-conditional: only F64/AVX2 (W=4); F32/AVX2 and all of AVX-512 keep _MR. Knob "syrk_mr".
# PDM: Literal — AVX2-only by construction: `_tri_mr(T) = _vwidth(T)==4 ? _SYRK_MR : _MR`, so AVX-512 uses gemm's derived _MR. | tune: n/a off AVX2
const _SYRK_MR = @load_preference("syrk_mr", 2)::Int
@inline _tri_mr(::Type{T}) where {T} = _vwidth(T) == 4 ? _SYRK_MR : _MR
# syrk = one triangular-C gemm (Y = X = A). syr2k = two (A·Bᴴ + B·Aᴴ); real ⇒ both use α.
# WHICH SYRK KERNEL — the ONE place that decides, shared by the serial entry and the threaded chunk.
# It was spelled out inline here and re-spelled in `_syrk_run_chunk`, and the two drifted: on AVX-512
# `_unified_ok(Float64)` is true, so serial ran the unified kernel while every threaded worker ran the
# multi-pack one — 3-12% slower, on the gate box, for nothing. Re-spelling a dispatch rule in a second
# place is the bug; a predicate both callers ask is the fix.
@inline _syrk_use_unified(::Type{T}, n::Int) where {T <: BlasReal} =
    _unified_ok(T) || (_unified_layout_ok(T) && n <= _fh_syrk_unified_max())

# `ov = Val(true)` overwrites C on the first k-block instead of accumulating, for a β=0 caller that
# skipped the zero pass. Both kernels take the same decision, so which one runs cannot change the bits.
@inline _syrk_packed!(up::Bool, tr::Bool, α::T, A, C, k::Int, ov::Val = Val(false)) where {T <: BlasReal} =
    _syrk_use_unified(T, size(C, 1)) ?
    _trgemm_packed_u!(up, α, A, tr, C, k, 0, size(C, 1), ov) :
    _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, α, A, tr, A, !tr, C, k, ov)

# Complex packed syrk/herk dispatch. X=Y=A (both operands the same array). tXp=tr, tYp=!tr (identical to
# real _syrk_packed!). Conj signs mirror _syrk_gemm!'s conjA=tr&&cc, conjB=!tr&&cc (cc=herm): herk
# conjugates the operand that is NOT transposed. zsyrk (herm=false) conjugates neither. A1 = (α==1) skips
# the store-time complex α-multiply. Post-pass forces C's diagonal real for herk (Hermitian: reference
# zherk zeroes the diagonal imaginary part on exit; β is real by herk!'s signature so β·C keeps it real).
@inline function _csyrk_packed!(up::Bool, tr::Bool, herm::Bool, α, A, C, k::Int)
    Tc = eltype(C); a = convert(Tc, α); alr = real(a); ali = imag(a); n = size(C, 1)
    nrv = (_CNR_SMALL != _CNR && max(n, k) <= _CGEMM_NRSMALL_MAX) ? Val(_CNR_SMALL) : Val(_CNR)
    isone(a) ? _csyrk_conj(Val(true), nrv, up, tr, herm, alr, ali, A, C, k) :
        _csyrk_conj(Val(false), nrv, up, tr, herm, alr, ali, A, C, k)
    herm && @inbounds for i in 1:n
        C[i, i] = real(C[i, i])
    end
    return C
end
@inline _csyrk_conj(::Val{A1}, nr::Val, up::Bool, tr::Bool, herm::Bool, alr::T, ali::T, A, C, k::Int) where {A1, T} =
    _ctrgemm_prod!(Val(A1), nr, up, tr, herm, alr, ali, A, A, C, k)   # syrk/herk: X = Y = A
# n at/below which the unified single-pack tri kernel (NR=W) beats the multi-pack NR=6 path. AVX2 only
# (the layouts coincide at CMR=1 ⇒ mr==nr==W; AVX-512 already gates 1.02-1.23, leave it). Knob per box.
# Cap at 512: unified wins n≤512 (128 0.80→0.99), but its full-n pack loses cache reuse vs the mc/nc-
# blocked multi path at n≥1024 (1024 0.937 vs multi 0.948) — hand large-n back to multi. AVX-512 → 0.
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 512 : 0`
const _CSYRK_UNIFIED_MAX = @load_preference("csyrk_unified_max", _vwidth(Float64) == 4 ? 512 : 0)::Int
# n at/above which the complex rank-k product uses Karatsuba-3M (3 REAL tri-output products on split re/im).
# 3M runs the gating real `_trgemm_packed!` machinery at 25% fewer flops; windowed to
# [_CSYRK_3M_MIN, _CGEMM_3M_MAX] with k ≥ _CGEMM_3M_KMIN.
#
# THIS IS A LITERAL, AND IT IS LABELLED ONE — read the history before changing it.
# It was 256, set on AVX2 with no AVX-512 data. Lowering it alone was a DEAD KNOB: for trans='N' the
# unpacked branch is tested first, and with `_CSYRK_UNPACK_MAX`=192 on W=8 the 3M route was unreachable
# below 192 (that shadowing is now removed — see `_ctrk_3m_ok`).
# The honest attempt to DERIVE it failed, twice, and the record matters more than the number:
#   * The crossover carries Δrate = 1/R_complex − 3/(4·R_real), a ratio of OUR OWN two microkernels
#     (complex is latency-bound on AVX2, throughput-bound on AVX-512). No cache/ISA constant predicts it.
#   * Measured crossovers moved OPPOSITE to every throughput model (Zen4 lower than Zen3, W=8 vs W=4).
#     `768/W` fit both points with no physical criterion — req#8b calls that a violation, not a Derive.
# FUSION CHANGED THE SITUATION but did NOT remove the threshold, and the reason is structural: fusing
# the split into the pack and the combine into the tile write-back removes both O(n²) PASSES, but the
# PACK ITSELF is O(nk) and 3M packs THREE panels where the complex baseline packs two. That +50% is
# O(nk) against O(n²k) of product, so overhead-per-flop still falls as 1/n. Three real products
# structurally require three real panels; the term cannot be removed.
# WHAT FUSION DID BUY: the crossover fell from ≈160 to ≈112 on Zen3 and below 64 on Zen4, so ONE value
# now serves both boxes — which was previously impossible (128 would have cost Zen3's zherk@128 8.2%).
# Measured fused/packed, freq-locked, k=n (bench/probes/sk13_fused_arm.jl):
#     n            64      96      128     192
#     Zen4 zsyrk  0.930   0.902   0.886   0.860      Zen3 zsyrk  1.099  1.018  0.956  0.903
#     Zen4 zherk  0.931   0.908   0.887   0.854      Zen3 zherk  1.106  1.021  0.963  0.909
# 128 is the smallest ladder point where BOTH boxes win. Zen4 forgoes its n=64/96 gains, which are not
# gate sizes. Re-measure both boxes before moving it; a value that helps one box and hurts the other is
# exactly what this constant existed to avoid.
# PDM: Literal — lower bound for the 3M path; below it the Karatsuba overhead dominates. | tune: candidate
const _CSYRK_3M_MIN = @load_preference("csyrk_3m_min", 128)::Int
@inline _fh_csyrk_3m_min() = (f = _FKR_csyrk_3m_min[]; f >= 0 ? f : _CSYRK_3M_MIN)
# Does the rank-k 3M window apply? Hoisted so the unpacked branch can YIELD to it — without this the
# unpacked path shadows 3M entirely for trans='N' at n ≤ _CSYRK_UNPACK_MAX (192 on AVX-512).
@inline _ctrk_3m_ok(n::Int, k::Int) =
    _fh_csyrk_3m_min() <= n <= _fh_cgemm_3m_max() && k >= _fh_cgemm_3m_kmin()

# C[tri] += α·(P1−P2 + i·(P3−P1−P2)) — triangular RMW combine of the 3 real Karatsuba products (caller
# pre-scaled β·C). Mirror of _combine3! (gemm.jl) restricted to the stored triangle (loop bounds only;
# Karatsuba is pointwise in C so the triangle restriction is exact). P's are real n×n top-left blocks.
function _combine3_tri!(C, P1, P2, P3, alpha::Tc, up::Bool, n::Int) where {Tc}
    Tr = real(Tc); ar = real(alpha); ai = imag(alpha)
    ldc = stride(C, 2); ldp = stride(P1, 2)
    GC.@preserve C P1 P2 P3 begin
        pc = Ptr{Tr}(pointer(C)); p1 = pointer(P1); p2 = pointer(P2); p3 = pointer(P3)
        @inbounds for j in 1:n
            cb = (j - 1) * ldc * 2; pb = (j - 1) * ldp
            lo = up ? 1 : j; hi = up ? j : n
            @simd for i in lo:hi
                a = unsafe_load(p1, pb + i); b = unsafe_load(p2, pb + i)
                zr = a - b; zi = unsafe_load(p3, pb + i) - a - b
                or = unsafe_load(pc, cb + 2i - 1); oi = unsafe_load(pc, cb + 2i)
                unsafe_store!(pc, or + ar * zr - ai * zi, cb + 2i - 1)
                unsafe_store!(pc, oi + ar * zi + ai * zr, cb + 2i)
            end
        end
    end
    return
end
# Karatsuba-3M triangular-output rank-k: C[tri] += α·op(X)·op(Y)ᴴ via 3 real tri-output products
# (P1=op(Xr)op(Yr), P2=op(Xi)op(Yi), P3=op(Xs)op(Ys)) through the gating real `_trgemm_packed!` (OV=true
# overwrite → no P pre-zero; off-triangle garbage is never read by the combine). conjX/conjY (herk's ᴴ)
# fold into the split's imag sign. tXp=tr, tYp=!tr ride the sub-products. α applied at the combine (subs
# run α=1). Reuses the 9-buffer 3M scratch + `_split3!`. Buffers are grow-only (n×k splits + 3 n×n P's).
function _ctrgemm_3m!(up::Bool, conjX::Bool, conjY::Bool, tXp::Bool, tYp::Bool, α::Tc, X, Y, C, k::Int) where {Tc}
    Tr = real(Tc); n = size(C, 1)
    rx = size(X, 1); cx = size(X, 2); ry = size(Y, 1); cy = size(Y, 2)
    t = _gemm_3m_scratch(Tr, rx * cx, ry * cy, n * n)
    GC.@preserve t begin
        w(i, r, c) = PtrMatrix(pointer(t[i]), r, c, r)   # isbits — see the note in `_gemm_3m!` (gemm.jl)
        Xr = w(1, rx, cx); Xi = w(2, rx, cx); Xs = w(3, rx, cx)
        _split3!(Xr, Xi, Xs, X, conjX, rx, cx)
        if X === Y && conjX == conjY                       # syrk/zsyrk: X,Y split identically — split once
            Yr, Yi, Ys = Xr, Xi, Xs
        else
            Yr = w(4, ry, cy); Yi = w(5, ry, cy); Ys = w(6, ry, cy)
            _split3!(Yr, Yi, Ys, Y, conjY, ry, cy)
        end
        P1 = w(7, n, n); P2 = w(8, n, n); P3 = w(9, n, n); o = one(Tr)
        _trgemm_packed!(Val(_tri_mr(Tr)), Val(_NR), up, o, Xr, tXp, Yr, tYp, P1, k, Val(true))
        _trgemm_packed!(Val(_tri_mr(Tr)), Val(_NR), up, o, Xi, tXp, Yi, tYp, P2, k, Val(true))
        _trgemm_packed!(Val(_tri_mr(Tr)), Val(_NR), up, o, Xs, tXp, Ys, tYp, P3, k, Val(true))
        _combine3_tri!(C, P1, P2, P3, α, up, n)
    end
    return C
end
# ── FUSED Karatsuba-3M rank-k: split INTO the pack, combine INTO the tile write-back ───────────────
# WHY THIS EXISTS: `_ctrgemm_3m!` above is correct but carries TWO O(n²)-class passes that the packed
# complex baseline does not — `_split3!` (read 2nk, write 3nk, which `_trgemm_packed!` then re-reads)
# and three full n×n P arrays that are RMW'd once per kc-slice and read again by `_combine3_tri!`.
# Those passes are the ENTIRE reason a size crossover exists: profitability is
#     flop saving O(n²k)   vs   pass overhead O(n²),
# so the ratio depends on n and a threshold appears. Locating that threshold turned out to be
# underivable — it carries Δrate = 1/R_complex − 3/(4·R_real), a ratio of OUR OWN two microkernels'
# rates (the complex kernel is latency-bound on AVX2 and throughput-bound on AVX-512), which no
# cache/ISA constant predicts. Measured 3m/packed crossovers: ≈64-96 on Zen4 (W=8), ≈130-190 on Zen3
# (W=4) — opposite in sign to every throughput model, and `768/W` fits both points with no criterion,
# which req#8b classifies as a violation rather than a derivation.
# So REMOVE the term instead of predicting it. With both passes fused there is no O(n²) cost left to
# form a ratio against O(n²k), and profitability becomes n-INDEPENDENT, as it is for complex gemm's
# 3M route (gemm.jl). That deletes `_CSYRK_3M_MIN` as a size knob for a structural reason.
#
# HOW THE SPLIT FUSES FOR FREE: `_pack_A_cmplx!`/`_pack_B_cmplx!` (gemm.jl) ALREADY deinterleave complex
# input into two REAL panels in one pass, in the same panel layout the real microkernel indexes. The
# third Karatsuba panel is S = R ± I, so it is derived from the PACKED panels — contiguous and
# cache-resident — by `_pack3_finish!` below, rather than by a second strided pass over the operand.
# That also means the existing SIMD pack kernels are reused untouched. The conj (herk's ᴴ) folds in
# here exactly as `_split3!`'s flag did: negate the I panel, then S = R + I.
#
# HOW THE COMBINE FUSES: `_combine3_tri!` is POINTWISE-LINEAR in P1/P2/P3, so it distributes over both
# kc-slices and tiles. The three n×n P arrays collapse to one mr×nr tile scratch; `_microkernel!` takes
# a raw pointer and arbitrary ldc, so that scratch is a legal target. C is then touched exactly once per
# tile per kc-slice — strictly LESS traffic than the P-array RMW plus the final combine pass.
# The triangle restriction moves OUT of the microkernel store (no `_microkernel_tri!`) and INTO the
# combine bounds, so straddling tiles compute a full mre×nre product and mask only when writing C.
#
# SAFETY FLOOR: identical kernels to `_ctrgemm_3m!` with strictly less memory traffic, so it cannot be
# slower than the unfused 3M at any n. "Wins at every n" is a STRUCTURAL argument, not a measurement —
# the tile round-trip costs ~2/kce extra L1 ops per FMA (n-independent, ≤12.5% at `_CGEMM_3M_KMIN`=16,
# <1% at kc=256) and the unpacked-vs-fused boundary on AVX-512 is a separate A/B.
@inline function _pack3_finish!(pR::Ptr{T}, pI::Ptr{T}, pS::Ptr{T}, len::Int, cj::Bool) where {T}
    if cj                                   # conjugated operand: I := -I, then S = R + I
        @inbounds @simd ivdep for i in 1:len
            r = unsafe_load(pR, i); v = -unsafe_load(pI, i)
            unsafe_store!(pI, v, i); unsafe_store!(pS, r + v, i)
        end
    else
        @inbounds @simd ivdep for i in 1:len
            unsafe_store!(pS, unsafe_load(pR, i) + unsafe_load(pI, i), i)
        end
    end
    return
end
# Combine one mre×nre tile of the three real products into complex C, masked to the `up` triangle.
# C is read as interleaved Tr pairs: element (r,c) sits at ((c)*ldc + r)*2 (0-based) in Tr units.
@inline function _combine3_tile!(
        Cp0::Ptr{Tr}, ldc::Int, p1::Ptr{Tr}, p2::Ptr{Tr}, p3::Ptr{Tr}, ldt::Int,
        mre::Int, nre::Int, r0::Int, c0::Int, up::Bool, ar::Tr, ai::Tr
    ) where {Tr}
    d = c0 - r0
    @inbounds for j in 0:(nre - 1)
        lo = up ? 0 : max(0, d + j)          # up: keep row ≤ col ⇒ i ≤ d+j;  lo: keep row ≥ col ⇒ i ≥ d+j
        hi = up ? min(mre - 1, d + j) : mre - 1
        lo > hi && continue
        cb = (r0 + (c0 + j) * ldc) * 2; tb = j * ldt
        @simd for i in lo:hi
            a = unsafe_load(p1, tb + i + 1); b = unsafe_load(p2, tb + i + 1)
            zr = a - b; zi = unsafe_load(p3, tb + i + 1) - a - b
            or = unsafe_load(Cp0, cb + 2i + 1); oi = unsafe_load(Cp0, cb + 2i + 2)
            unsafe_store!(Cp0, or + ar * zr - ai * zi, cb + 2i + 1)
            unsafe_store!(Cp0, oi + ar * zi + ai * zr, cb + 2i + 2)
        end
    end
    return
end
function _ctrgemm_3m_fused!(
        ::Val{MR}, ::Val{NR}, up::Bool, conjX::Bool, conjY::Bool,
        tXp::Bool, tYp::Bool, α::Tc, X, Y, C, k::Int
    ) where {Tc, MR, NR}
    Tr = real(Tc); n = size(C, 1); W = _vwidth(Tr); mr = MR * W; nr = NR
    kc = min(_KC, k); mc = _at_mc_kc(_HW, Tr, kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    lenA = cld(mc, mr) * mr * kc; lenB = cld(nc, nr) * nr * kc
    t = _gemm_3m_scratch(Tr, lenA, lenB, mr * nr)   # 1-3 A panels, 4-6 B panels, 7-9 tile scratch
    ldc = stride(C, 2); sz = sizeof(Tr); ar = real(α); ai = imag(α)
    GC.@preserve C t begin
        Cp0 = Ptr{Tr}(pointer(C))
        pAR = pointer(t[1]); pAI = pointer(t[2]); pAS = pointer(t[3])
        pBR = pointer(t[4]); pBI = pointer(t[5]); pBS = pointer(t[6])
        pT1 = pointer(t[7]); pT2 = pointer(t[8]); pT3 = pointer(t[9])
        jc = 0
        while jc < n
            nce = min(nc, n - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc)
                _pack_B_cmplx!(t[4], t[5], Y, pc, jc, kce, nce, tYp, nr)
                _pack3_finish!(pBR, pBI, pBS, cld(nce, nr) * nr * kce, conjY)
                ic = 0
                while ic < n
                    mce = min(mc, n - ic)
                    _pack_A_cmplx!(t[1], t[2], X, ic, pc, mce, kce, tXp, mr)
                    _pack3_finish!(pAR, pAI, pAS, cld(mce, mr) * mr * kce, conjX)
                    jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                ao = (div(ir, mr) * mr * kce) * sz; bo = (div(jr, nr) * nr * kce) * sz
                                if mre == mr && nre == nr        # triangle masking happens in the combine
                                    _microkernel!(pT1, mr, pAR + ao, pBR + bo, kce, Val(MR), Val(NR), Val(true))
                                    _microkernel!(pT2, mr, pAI + ao, pBI + bo, kce, Val(MR), Val(NR), Val(true))
                                    _microkernel!(pT3, mr, pAS + ao, pBS + bo, kce, Val(MR), Val(NR), Val(true))
                                else
                                    _microkernel_masked!(pT1, mr, pAR + ao, pBR + bo, kce, mre, nre, Val(MR), Val(NR), Val(true))
                                    _microkernel_masked!(pT2, mr, pAI + ao, pBI + bo, kce, mre, nre, Val(MR), Val(NR), Val(true))
                                    _microkernel_masked!(pT3, mr, pAS + ao, pBS + bo, kce, mre, nre, Val(MR), Val(NR), Val(true))
                                end
                                _combine3_tile!(Cp0, ldc, pT1, pT2, pT3, mr, mre, nre, r0, c0, up, ar, ai)
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end
# ONE triangular-C complex product C[tri] += α·op(X)·op(Y)ᴴ (skip/full/tri tiles). herm conjugates the
# ᴴ operand (tr='N' → Y via SB=-1; tr='C' → X via SA=-1); syrk conjugates neither. syrk/herk pass X=Y=A;
# syr2k/her2k call twice (A,B then B,A). Conj signs mirror _syrk_gemm!'s conjA=tr&&cc, conjB=!tr&&cc.
# X===Y (herk/zsyrk) on AVX2 mid-n → unified single-pack driver (NR=W, half the pack, no NR=6 spill).
@inline function _ctrgemm_prod!(
        ::Val{A1}, ::Val{NR}, up::Bool, tr::Bool, herm::Bool,
        alr::T, ali::T, X, Y, C, k::Int
    ) where {A1, NR, T}
    n = size(C, 1)
    # `_vwidth(T) == 4` REMOVED — see the derivation at `_CGEMM_3M_MIN` (gemm.jl): the 25% flop cut is
    # algebraic, so nothing physical made this width-dependent; the test was an artefact of only ever
    # having measured AVX2. Measured on Zen4 (W=8), 3m/base, bench/probes/sk1_3m_avx512.jl:
    #     n         128*    256    512    1024   2048
    #     zsyrk     1.000   0.842  0.874  0.832  0.811
    #     zherk     1.000   0.869  0.945  0.868  0.824
    #     zsyr2k    1.000   0.870  0.927  0.867  0.823
    #     zher2k    1.000   0.870  0.933  0.867  0.824
    # (* = CONTROL below `_CSYRK_3M_MIN`=256; all four tie at exactly 1.000 with relerr 0, proving the
    # arm was live.) `_EXPFLAG[_EXP11]` is INVERTED: 3M ships ON, the flag disables it for A/B.
    if !_EXPFLAG[_EXP11] && _ctrk_3m_ok(n, k)
        # large-n: Karatsuba-3M (the complex tri kernels plateau ~0.92 here). herk conjugates op(X) at
        # tr='C' (SA=-1) / op(Y) at tr='N' (SB=-1); syrk conjugates neither. tXp=tr, tYp=!tr.
        # The FUSED driver SHIPS (split folded into the pack, combine folded into the tile write-back);
        # `_EXPFLAG[_EXP16]` is INVERTED and selects the old unfused `_ctrgemm_3m!`, kept A/B-able
        # in-process because Zen5 has not been measured. Fused is never slower than unfused — same
        # kernels, strictly less traffic — measured fused/unfused 0.83-1.00 across both boxes.
        Tr = real(T)
        return _EXPFLAG[_EXP16] ?
            _ctrgemm_3m!(up, herm && tr, herm && !tr, tr, !tr, Complex(alr, ali), X, Y, C, k) :
            _ctrgemm_3m_fused!(
                Val(_tri_mr(Tr)), Val(_NR), up, herm && tr, herm && !tr, tr, !tr,
                Complex(alr, ali), X, Y, C, k
            )
    end
    if X === Y && _vwidth(T) == 4 && n <= _CSYRK_UNIFIED_MAX   # herk/zsyrk: single-pack win
        return _ctrgemm_prod_u!(Val(A1), up, tr, herm, alr, ali, X, Y, C, k)
    end
    return if !herm
        tr ? _trgemm_cmplx_packed!(Val(1), Val(1), Val(NR), Val(A1), up, alr, ali, X, true, Y, false, C, k) :
            _trgemm_cmplx_packed!(Val(1), Val(1), Val(NR), Val(A1), up, alr, ali, X, false, Y, true, C, k)
    elseif tr
        _trgemm_cmplx_packed!(Val(-1), Val(1), Val(NR), Val(A1), up, alr, ali, X, true, Y, false, C, k)
    else
        _trgemm_cmplx_packed!(Val(1), Val(-1), Val(NR), Val(A1), up, alr, ali, X, false, Y, true, C, k)
    end
end
@inline function _ctrgemm_prod_u!(
        ::Val{A1}, up::Bool, tr::Bool, herm::Bool,
        alr::T, ali::T, X, Y, C, k::Int
    ) where {A1, T}
    return if !herm
        tr ? _trgemm_cmplx_packed_u!(Val(1), Val(1), Val(A1), up, alr, ali, X, true, Y, false, C, k) :
            _trgemm_cmplx_packed_u!(Val(1), Val(1), Val(A1), up, alr, ali, X, false, Y, true, C, k)
    elseif tr
        _trgemm_cmplx_packed_u!(Val(-1), Val(1), Val(A1), up, alr, ali, X, true, Y, false, C, k)
    else
        _trgemm_cmplx_packed_u!(Val(1), Val(-1), Val(A1), up, alr, ali, X, false, Y, true, C, k)
    end
end
# Complex syr2k/her2k via the triangular-output kernel: C[tri] += α·op(A)op(B)ᴴ + α2·op(B)op(A)ᴴ
# (α2 = ᾱ for her2k, α for syr2k) as TWO tri-output products — only the stored triangle, no dense n×n
# temp (that was the 2× waste in _syr2k_acc!). β·C applied by the caller (_syrk_scaleC!). her2k forces
# the diagonal real on exit (both products sum to a real diagonal; this clears FP rounding).
# n at/below which complex syr2k/her2k uses the FUSED two-product unified driver (AVX2). Cap 512 mirrors
# _CSYRK_UNIFIED_MAX (large-n full-n pack loses cache reuse vs the blocked multi path). Knob per box.
# Cap 256: fused wins n≤256 (n≤64 beats OB, 128 0.86→0.92); at n≥512 its full-n pack loses cache reuse
# vs the mc/nc-blocked multi tri path (512 0.92 vs 0.944) — hand large-n back to multi. AVX-512 → 0.
# Fused cap lowered 256→192 on AVX2 so n≥256 syr2k/her2k reach the 3M branch in _ctrgemm_prod! (measured:
# n=256 3M = 1.04-1.06 vs fused 0.93-0.94). n≤128 stays fused (3M's two-pass overhead loses there: 0.89).
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 192 : 0`
const _CSYR2K_FUSED_MAX = @load_preference("csyr2k_fused_max", _vwidth(Float64) == 4 ? 192 : 0)::Int
@inline function _csyr2k_packed!(up::Bool, tr::Bool, herm::Bool, α, A, B, C, k::Int)
    Tc = eltype(C); a = convert(Tc, α); n = size(C, 1)
    if _vwidth(real(Tc)) == 4 && n <= _CSYR2K_FUSED_MAX && k > 0
        _csyr2k_fused!(up, tr, herm, real(a), imag(a), A, B, C, k)   # both products, one RMW/tile
    else
        a2 = herm ? conj(a) : a
        nrv = (_CNR_SMALL != _CNR && max(n, k) <= _CGEMM_NRSMALL_MAX) ? Val(_CNR_SMALL) : Val(_CNR)
        _csyr2k_prod!(nrv, up, tr, herm, real(a), imag(a), A, B, C, k)     # α·op(A)op(B)ᴴ
        _csyr2k_prod!(nrv, up, tr, herm, real(a2), imag(a2), B, A, C, k)   # α2·op(B)op(A)ᴴ
    end
    herm && @inbounds for i in 1:n
        C[i, i] = real(C[i, i])
    end
    return C
end
@inline _csyr2k_prod!(nr::Val, up::Bool, tr::Bool, herm::Bool, alr::T, ali::T, X, Y, C, k::Int) where {T} =
    (isone(alr) && iszero(ali)) ? _ctrgemm_prod!(Val(true), nr, up, tr, herm, alr, ali, X, Y, C, k) :
    _ctrgemm_prod!(Val(false), nr, up, tr, herm, alr, ali, X, Y, C, k)

# The fused two-product syr2k driver's four-buffer scratch (two A-packs, two B-packs) is the per-type
# L3Workspace `s2` field — `_syr2k_scratch(T, lenA, lenB)` grows and returns it (see src/workspace.jl).

# Fused two-product triangular-C gemm: C[tri] += α·op(X1)·op(Y1) + α·op(X2)·op(Y2). The core of syr2k.
# Both products are packed (X1,Y1,X2,Y2) and each C-tile is visited ONCE: _microkernel2! accumulates
# both products in registers and does a single C read-modify-write. Running two _trgemm_packed! passes
# instead touches every C-tile twice (the microkernel loads/stores C per call) — measured 2.05× a syrk
# vs OpenBLAS's ~1.93×. This fused tile-pass removes that second C round-trip.
function _trgemm_packed2!(
        up::Bool, α::T, X1, tX1::Bool, Y1, tY1::Bool,
        X2, tX2::Bool, Y2, tY2::Bool, C, k::Int, ::Val{MRV} = Val(_MR),
        ::Val{NRV} = Val(_NR), ::Val{OV} = Val(false),
        jlo::Int = 0, jhi::Int = size(C, 1)
    ) where {T <: BlasReal, MRV, NRV, OV}
    n = size(C, 1); W = _vwidth(T); mr = MRV * W; nr = NRV
    kc = min(_KC, k); mc = _at_mc_kc(_HW, T, kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    Ap1, Bp1, Ap2, Bp2 = _syr2k_scratch(T, cld(mc, mr) * mr * kc, cld(nc, nr) * nr * kc)
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C Ap1 Bp1 Ap2 Bp2 begin
        Cp0 = pointer(C); A1p = pointer(Ap1); B1p = pointer(Bp1); A2p = pointer(Ap2); B2p = pointer(Bp2)
        # CLAMP TO `jhi`, NOT `n` — the same seam `_trgemm_packed!` carries, and for the same reason:
        # with a column range, a last block sized against `n` would run past the range and write
        # columns another worker owns.
        jc = jlo
        while jc < jhi
            nce = min(nc, jhi - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc)
                b0 = OV && pc == 0             # overwrite C on the first k-block (β=0), else accumulate
                _pack_B!(Bp1, Y1, pc, jc, kce, nce, tY1, nr)
                _pack_B!(Bp2, Y2, pc, jc, kce, nce, tY2, nr)
                ic = 0
                while ic < n
                    mce = min(mc, n - ic)
                    _pack_A!(Ap1, X1, ic, pc, mce, kce, tX1, one(T), mr)
                    _pack_A!(Ap2, X2, ic, pc, mce, kce, tX2, one(T), mr)
                    jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                off = div(ir, mr) * mr * kce; boff = div(jr, nr) * nr * kce
                                a1 = A1p + off * sz; b1 = B1p + boff * sz
                                a2 = A2p + off * sz; b2 = B2p + boff * sz
                                Cblk = Ptr{T}(Cp0 + (r0 + c0 * ldc) * sz)
                                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                                if full && mre == mr && nre == nr
                                    b0 ? _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(MRV), Val(NRV), Val(:full), Val(true)) :
                                        _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(MRV), Val(NRV), Val(:full), Val(false))
                                elseif full
                                    b0 ? _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(MRV), Val(NRV), Val(:masked), Val(true)) :
                                        _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(MRV), Val(NRV), Val(:masked), Val(false))
                                else
                                    b0 ? _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, c0 - r0, up, Val(MRV), Val(NRV), Val(:tri), Val(true)) :
                                        _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, c0 - r0, up, Val(MRV), Val(NRV), Val(:tri), Val(false))
                                end
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end
# Unified single-pack needs the A-pack panel width (mr=W) to equal the B-pack width (nr=_NR) — an
# W×W tile, MR=1 — so it yields exactly W vector accumulators. That's a win only when W is large
# enough to hide FMA latency (W>=8, AVX-512: 8 accs). On AVX2 (W=4) it's just 4 accs = latency-
# STARVED, so there we fall to the multi-pack _trgemm_packed! with the wider _MR×_NR tile (12 accs
# on Zen3) — it double-packs A but that's cheaper than starving. (Zen3-swept 2026-07-02.)
# SPLIT INTO ITS TWO INDEPENDENT CLAUSES (2026-08-16) — they are not the same KIND of condition:
#
#   _unified_layout_ok  — a CORRECTNESS PRECONDITION of `_trgemm_packed_u!`. That kernel packs A once
#                         into `mr = W`-row panels and then indexes the SAME buffer two ways,
#                         `div(r0, mr)` for the A-operand and `div(c0, nr)` for the B-operand. The
#                         second derivation is only valid when `nr == mr`, i.e. `_NR == _vwidth(T)`.
#                         Violate it and the B-operand reads a panel that was never packed at that
#                         stride — an out-of-bounds read of the pack buffer.
#   _vwidth(T) >= 8     — a PERFORMANCE condition (ILP): W accumulators must hide FMA latency; on
#                         AVX2's W=4 the unified kernel is latency-starved and we prefer multi-pack.
#
# They were AND-ed into one predicate, and the `_SYRK_UNIFIED_MAX` small-n bypass at `_syrk_packed!`
# then OR-ed PAST the whole thing — waiving the correctness clause to buy the small-n performance the
# other clause was about. Today that is unreachable (`_SYRK_PACK_CUT` = 84 > `_SYRK_UNIFIED_MAX` = 48
# on AVX2; the cap is 0 on AVX-512, and F32/AVX2 is the mismatching case), but BOTH are
# `@load_preference` knobs, so a pinned build reaches it — the same shape as the `_cger_np` OOB write
# fixed in 76ffd06, where a guard sat on the cap instead of on the value every caller resolves through.
@inline _unified_layout_ok(::Type{T}) where {T} = _vwidth(T) == _NR
@inline _unified_ok(::Type{T}) where {T} = _unified_layout_ok(T) && _vwidth(T) >= 8

# The (jr, ir) micro-tile sweep over ONE packed panel of the unified syrk.
#
# Split out of `_trgemm_packed_u!` to flatten it: five nested BLIS loops plus the tile classification
# put that function at depth 8, and the five loops are the algorithm and cannot go. Unlike
# `_trgemm_packed!`, there is NO loop-invariant branch to hoist here — the β/α handling is inside
# `_microkernel_u!` and the three-way classification is already flat — so this is a readability split
# with no expected effect on generated code.
# `::Val{B0}` OVERWRITES C instead of accumulating — for the first k-block of a β=0 call, so the
# driver can drop its up-front zero pass rather than writing zeros and reading them straight back.
function _trgemm_tiles_u!(
        up::Bool, α::T, PA::Ptr{T}, Cp0::Ptr{T}, ldc::Int, sz::Int, pstr::Int,
        ic::Int, jc::Int, mce::Int, nce::Int, kce::Int, ::Val{B0} = Val(false)
    ) where {T <: BlasReal, B0}
    # DERIVED, not passed. The driver has `mr = W = _vwidth(T)` and `nr = _NR`, both compile-time
    # constants; taking them as `::Int` arguments made `div(r0, mr)` / `div(c0, nr)` below into real
    # integer divisions. Measured: 2 `idiv` when passed, 0 when derived.
    mr = _vwidth(T); nr = _NR
    jr = 0
    while jr < nce
        nre = min(nr, nce - jr); ir = 0
        while ir < mce
            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
            if !skip
                a = PA + div(r0, mr) * pstr * sz; b = PA + div(c0, nr) * pstr * sz
                Cblk = Ptr{T}(Cp0 + (r0 + c0 * ldc) * sz)
                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                if full && mre == mr && nre == nr
                    _microkernel_u!(Cblk, ldc, Ptr{T}(a), Ptr{T}(b), kce, α, mre, nre, 0, up, Val(1), Val(_NR), Val(:full), Val(B0))
                elseif full
                    _microkernel_u!(Cblk, ldc, Ptr{T}(a), Ptr{T}(b), kce, α, mre, nre, 0, up, Val(1), Val(_NR), Val(:masked), Val(B0))
                else
                    _microkernel_u!(Cblk, ldc, Ptr{T}(a), Ptr{T}(b), kce, α, mre, nre, c0 - r0, up, Val(1), Val(_NR), Val(:tri), Val(B0))
                end
            end
            ir += mr
        end
        jr += nr
    end
    return nothing
end

# Unified single-pack syrk: pack A ONCE into W-row panels; the A-operand (vector load, panel ir) and
# the B-operand (scalar broadcast, panel jr) both read that one buffer. 8×8 tile (MR=1) so both packs'
# layouts coincide; α applied at the store (shared buffer ⇒ can't fold α into the pack).
# `jlo`/`jhi`: the same column-range seam the other two triangular kernels have, defaulting to the
# whole matrix. This one matters most on AVX-512, where `_unified_ok(Float64)` is TRUE and this is the
# kernel the SERIAL syrk actually runs — the threaded path used to call `_trgemm_packed!` instead and
# paid 3-12% for a kernel the serial entry would never have chosen.
function _trgemm_packed_u!(
        up::Bool, α::T, A, tAp::Bool, C, k::Int, jlo::Int = 0, jhi::Int = size(C, 1),
        ::Val{OV} = Val(false)
    ) where {T <: BlasReal, OV}
    n = size(C, 1); W = _vwidth(T); mr = W; nr = _NR
    kc = min(_KC, k); mc = _at_mc_kc(_HW, T, kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    plen = cld(n, mr) * mr * kc
    pk = _syr2k_scratch(T, plen, plen); packA = pk[1]
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C packA begin
        Cp0 = pointer(C); PA = pointer(packA)
        jc = jlo
        while jc < jhi
            # Clamp to `jhi`, not `n` — otherwise a worker's last block runs a full `nc` wide and
            # overwrites the next worker's columns. No-op unthreaded, where `jhi == n`.
            nce = min(nc, jhi - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc); pstr = mr * kce
                _pack_A!(packA, A, 0, pc, n, kce, tAp, one(T), mr)
                b0 = OV && pc == 0             # overwrite C on the FIRST k-block (β=0), else accumulate
                ic = 0
                while ic < n
                    mce = min(mc, n - ic)
                    b0 ?
                        _trgemm_tiles_u!(up, α, PA, Cp0, ldc, sz, pstr, ic, jc, mce, nce, kce, Val(true)) :
                        _trgemm_tiles_u!(up, α, PA, Cp0, ldc, sz, pstr, ic, jc, mce, nce, kce, Val(false))
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# Unified single-pack syr2k: pack A and B ONCE each (W-row panels); the two products read them in
# swapped roles (A·Bᵀ: packA-rows·packB-cols; B·Aᵀ: packB-rows·packA-cols). 2 packs, not 4.
# `jlo`/`jhi` restrict this to COLUMNS [jlo, jhi) of C — the same seam `_trgemm_packed!` has, and the
# one the threaded syr2k splits on. This is the FUSED two-product kernel: it holds both products in
# registers and writes each C tile ONCE, so unlike the 2-pass route there is no second pass to keep on
# the same worker — a column range is simply owned end to end. `n` stays the full order because the
# `skip` test below needs absolute row/column indices to find the diagonal.
function _trgemm_packed2_u!(
        up::Bool, α::T, A, tAp::Bool, Bm, tBp::Bool, C, k::Int,
        jlo::Int = 0, jhi::Int = size(C, 1)
    ) where {T <: BlasReal}
    n = size(C, 1); W = _vwidth(T); mr = W; nr = _NR
    kc = min(_KC, k); mc = _at_mc_kc(_HW, T, kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(n, nr)
    plen = cld(n, mr) * mr * kc
    pk = _syr2k_scratch(T, plen, plen); packA = pk[1]; packB = pk[2]
    ldc = stride(C, 2); sz = sizeof(T)
    GC.@preserve C packA packB begin
        Cp0 = pointer(C); PA = pointer(packA); PB = pointer(packB)
        jc = jlo
        while jc < jhi
            # Clamp to `jhi`, not `n` — otherwise a worker's last block runs a full `nc` wide and
            # overwrites the next worker's columns. No-op unthreaded, where `jhi == n`.
            nce = min(nc, jhi - jc); pc = 0
            while pc < k
                kce = min(kc, k - pc); pstr = mr * kce
                _pack_A!(packA, A, 0, pc, n, kce, tAp, one(T), mr)
                _pack_A!(packB, Bm, 0, pc, n, kce, tBp, one(T), mr)
                ic = 0
                while ic < n
                    mce = min(mc, n - ic); jr = 0
                    while jr < nce
                        nre = min(nr, nce - jr); ir = 0
                        while ir < mce
                            mre = min(mr, mce - ir); r0 = ic + ir; c0 = jc + jr
                            skip = up ? (r0 > c0 + nre - 1) : (r0 + mre - 1 < c0)
                            if !skip
                                ip = div(r0, mr) * pstr * sz; jp = div(c0, nr) * pstr * sz
                                a1 = PA + ip; b1 = PB + jp; a2 = PB + ip; b2 = PA + jp
                                Cblk = Ptr{T}(Cp0 + (r0 + c0 * ldc) * sz)
                                full = up ? (r0 + mre - 1 <= c0) : (r0 >= c0 + nre - 1)
                                if full && mre == mr && nre == nr
                                    _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(1), Val(_NR), Val(:full))
                                elseif full
                                    _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, 0, up, Val(1), Val(_NR), Val(:masked))
                                else
                                    _microkernel2!(Cblk, ldc, Ptr{T}(a1), Ptr{T}(b1), Ptr{T}(a2), Ptr{T}(b2), kce, α, mre, nre, c0 - r0, up, Val(1), Val(_NR), Val(:tri))
                                end
                            end
                            ir += mr
                        end
                        jr += nr
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# The two-product _microkernel2! holds 2·MR A-vectors (both products' A packs), so it needs a SMALLER
# tile than gemm: MR·NR + 2·MR + 2 ≤ (vector registers). W=4/AVX2 (16 ymm): MR=2 → 8 accs+4+2=14 fits;
# gemm's MR=3 gives 12+6+2=20 → SPILL (the 0.65 large-n syr2k). W=8 (32 zmm): _MR=2 → 16+4+2=22, fine.
# Overridable "syr2k_mr". (syrk uses the single-product kernel, only MR A-vectors → gemm's tile fits.)
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 2 : _MR`
const _SYR2K_MR = @load_preference("syr2k_mr", _vwidth(Float64) == 4 ? 2 : _MR)::Int
# nr for the two-product tile (Preferences knob). Default _NR: widening to NR=5 with MR=2 was measured
# NEUTRAL-to-worse on Zen3 (n=256 unchanged, n=1024 0.985→0.96) — the tile wasn't ILP-starved, so keep _NR.
# PDM: Literal — drives its own microkernel, borrows gemm's _NR as a prior; unvalidated here. | tune: candidate
const _SYR2K_NR = @load_preference("syr2k_nr", _NR)::Int
# n above which syr2k does TWO full-kernel passes (OpenBLAS-style) instead of the fused two-product tile.
# On AVX2 the fused MR=2 tile has only 8 accumulators (ILP-starved on 16 regs); two _trgemm_packed! passes
# (12 accs each) win at n>128 despite 2× C traffic (measured: n=512 0.94→1.00, n=1024 0.95→1.02). AVX-512
# keeps the fused unified path (32 regs, not starved). Overridable "syr2k_2pass".
# PDM: Literal — AVX2-only by construction: the default is typemax(Int) on AVX-512, which disables the branch. | tune: n/a off AVX2
const _SYR2K_2PASS = @load_preference("syr2k_2pass", _vwidth(Float64) == 4 ? 128 : typemax(Int))::Int
# WHICH SYR2K KERNEL — the ONE place that decides, asked by the serial entry, the threaded chunk and
# the pool's lost-claim fallback alike.
#
# The rule was spelled in all three, and the copies did not agree. The chunk and the fallback ran
# `_trgemm_packed2_u!` unconditionally, which is wrong twice over:
#   * `_trgemm_packed2_u!` packs A in `_vwidth(T)`-row panels while its microkernel reads B as an
#     `_NR`-wide panel, so it is only CORRECT when `_vwidth(T) == _NR` (`_unified_layout_ok`). Where
#     that fails the threaded answer was wrong, not merely differently rounded.
#   * Fused and two-pass are not bit-identical at any α, 1.0 included: the fused microkernel carries
#     both products in one accumulator per k-step and applies α once at the store — C + α·Σ(ab⊕ef) —
#     while two passes compute (C + α·Σab) + α·Σef. Requirement 11 compares bit patterns, so a chunk
#     on a different route than serial breaks it even when both answers are good to 1e-15.
# Within the fused family `_u` and non-`_u` ARE interchangeable: same `_microkernel2!`, same per-element
# k order, same unscaled packs, α at the store. That is the only sense in which a chunk may run a
# different kernel than serial.
#
# `n` MUST be the whole problem's order, never a chunk width, or two workers pick different routes.
@inline function _syr2k_route(::Type{T}, n::Int) where {T <: BlasReal}
    _unified_ok(T) && return :unified
    n > _SYR2K_2PASS && return :twopass
    return :fused
end

# One column range [jlo, jhi) of a syr2k accumulation. C must already carry its β scaling, except on
# the two-pass route with β=0, where `β0` lets the first pass overwrite instead (worth the whole n=256
# gate gap: scaleC plus two adds is three C-touches at the L2-resonant size).
@inline function _syr2k_accumulate!(
        route::Symbol, up::Bool, tr::Bool, α::T, A, Bm, C, k::Int,
        jlo::Int, jhi::Int, β0::Bool
    ) where {T <: BlasReal}
    if route === :unified
        _trgemm_packed2_u!(up, α, A, tr, Bm, tr, C, k, jlo, jhi)
        return C
    end
    # Both operands take their shape from `tr`; what differs between the passes is the transpose FLAG.
    X1, tX1, Y1, tY1, X2, tX2, Y2, tY2 = tr ? (A, true, Bm, false, Bm, true, A, false) :
        (A, false, Bm, true, Bm, false, A, true)
    if route === :twopass
        β0 ? _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, α, X1, tX1, Y1, tY1, C, k, Val(true), jlo, jhi) :
            _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, α, X1, tX1, Y1, tY1, C, k, Val(false), jlo, jhi)
        # SAME column range, SAME worker: handing one pass to each worker would put two of them on one
        # range, a plain write race.
        _trgemm_packed!(Val(_tri_mr(T)), Val(_NR), up, α, X2, tX2, Y2, tY2, C, k, Val(false), jlo, jhi)
        return C
    end
    ov = β0 && jlo == 0 && jhi == size(C, 1)   # only a whole-matrix call may overwrite
    return ov ?
        _trgemm_packed2!(up, α, X1, tX1, Y1, tY1, X2, tX2, Y2, tY2, C, k, Val(_SYR2K_MR), Val(_SYR2K_NR), Val(true), jlo, jhi) :
        _trgemm_packed2!(up, α, X1, tX1, Y1, tY1, X2, tX2, Y2, tY2, C, k, Val(_SYR2K_MR), Val(_SYR2K_NR), Val(false), jlo, jhi)
end

@inline function _syr2k_packed!(up::Bool, tr::Bool, α::T, β::T, A, Bm, C, k::Int) where {T <: BlasReal}
    n = size(C, 1)
    route = _syr2k_route(T, n)
    β0 = iszero(β)
    # The two-pass route can overwrite on its first pass when β=0; the fused routes add into C, so
    # they need it pre-scaled (zeroed if β=0).
    (β0 && route === :twopass) || _syrk_scaleC!(C, up, β)
    _syr2k_accumulate!(route, up, tr, α, A, Bm, C, k, 0, n, β0)
    return C
end

# Recursive blocked syrk/herk (the gate path): split into 2×2; the two diagonal blocks recurse and the
# off-diagonal block is one large gemm! written straight into C's stored triangle (correct flops, no
# temp). Only the small diagonal BASE (≤ _SYRK_DBASE) goes through a gemm→temp + triangle-add, so the
# unavoidable "compute the full b×b but keep the triangle" waste is confined to tiny base blocks
# (≈ 2·DBASE/n of the flops). Large off-diagonal gemms keep the bulk at peak.
# Recursion base for the diagonal (gemm→temp + triangle-add wastes 2× flops on b×b; smaller base =
# more work in efficient off-diagonal gemms). Preferences-overridable "syrk_dbase" (Zen3 sweep).
# PDM: Literal — diagonal-block base; larger pushes work into efficient off-diagonal gemms. | tune: candidate
# `min(…, _L3_NB)` — the SAME hard clamp `_TRSM_BASE` (level3.jl:1391) carries, and for the same reason.
# This knob bounds the leaf that slices `view(scr, 1:n, 1:n)` out of the FIXED `_L3_NB × _L3_NB` `diag`
# borrow, so an unclamped value larger than `_L3_NB` slices past the end of that borrow. `_L3_NB` is
# itself derived and resolves to 80 on a 256 KiB-L2 part, while this knob is tagged `tune: candidate` and
# its own comment invites larger values — so 96 or 128 is inside the sweep range a user is told to try.
# Before the arena that misconfiguration threw a `BoundsError` at the slice; the clamp plus the restored
# `@boundscheck` on `view(::PtrMatrix, …)` (ptrmat.jl) are the two halves of keeping it loud.
# The clamp is repeated inside the live-knob hook because `_FKR_syrk_dbase[]` bypasses the const entirely.
#
# THE LEAF FILLS THE SCRATCH THE ARENA ALREADY RESERVES FOR IT. `_syrk_rec!` slices
# `view(scr, 1:n, 1:n)` out of a FIXED `_L3_NB × _L3_NB` borrow, so any base below `_L3_NB` leaves
# that buffer under-used AND multiplies the off-diagonal blocks, each of which becomes its own
# kernel call. `_L3_NB` is itself derived from cache residency, so this adapts to an unseen machine
# rather than encoding one.
#
# Measured on an M6, Float64 syrk at one thread, GFLOP/s by base (the recursion is only reached
# above `_SYRK_SME_MIN`; below it the packed path runs and the base does nothing, which is why
# n ≤ 256 is flat):
#
#     n      32      64      96     128
#   256    56.2    56.2    56.2    56.2   (packed — base unreachable)
#   384   127.0   177.3   188.7   188.7
#   512   137.4   223.4   223.3   238.9
#   768   190.4   269.0   287.6   287.7
#  1024   198.6   290.1   290.0   306.6
#  2048   226.1   273.0   273.4   283.5
#
# The clamp stays: it is now a no-op for the default, and still guards a user pin larger than the
# borrow, which would slice past its end.
# PDM: Derived — the leaf is bounded by the scratch the arena already reserves for it: `_L3_NB`. | tune: n/a, follows the borrow
const _SYRK_DBASE = min(@load_preference("syrk_dbase", _L3_NB)::Int, _L3_NB)
@inline _fh_syrk_dbase() = (f = _FKR_syrk_dbase[]; f >= 0 ? min(f, _L3_NB) : _SYRK_DBASE)
# n above which the single-pass packed syrk beats the gemm→temp recursion (the recursion base's 2×-flop
# diagonal waste + split overhead is why rank-k packs slightly EARLIER than gemm). DERIVED (req#8) via
# `_at_rank_k_pack_cut`, which is PATH-DEPENDENT — read cpuinfo.jl:212-227 for the authoritative form:
#   AVX2 multi-pack `_trgemm_packed!`  -> (7·(nvreg−4)·W)/4, reproduces Zen3 84 (measured: recursion wins
#     n≈40–80, packed decisive n≥96; the old literal 23 mis-routed n=48/80 and caused the Zen3 AOCL misses)
#   AVX-512 unified single-pack `_trgemm_packed_u!` -> W, because half the pack traffic makes packed win
#     from ≈W up.
# An earlier version of this comment predicted "Zen4/Zen5 392" from the ×7/4 form. That is FALSIFIED and no
# longer what the code computes: 392 mis-routed all n≤256 to the recursion and WAS the syrk n=128 gate miss
# (Zen5 0.88 / Zen4 0.91); packed is +14% there. Fleet-validated AVX-512 -> W. Overridable per machine.
# (OpenBLAS-style dense-scratch + scalar triangular copyback for the diagonal tile was A/B-tested here
# and measured EQUAL to the masked-store _microkernel_tri! on AVX2 — no gain, not adopted.)
# SPLIT FROM syr2k 2026-08-28. This used to be `_at_rank_k_pack_cut` — shared with syr2k on the stated
# grounds that both are the same register-capacity criterion. Measured on Zen3, they have OPPOSITE
# crossovers on the multi-pack path (syrk wants packed from n=32, syr2k wants recursion through n=50),
# so the shared 84 was costing syrk 5-15%. The full A/B table and the operand-count mechanism are at
# `_at_syrk_pack_cut` in cpuinfo.jl. The AVX-512 arm is unchanged (both ops still resolve to W there).
# PDM: Derived — formula over detected consts: `_at_syrk_pack_cut(_HW)`
const _SYRK_PACK_CUT = @load_preference("syrk_pack_cut", _at_syrk_pack_cut(_HW))::Int
@inline _fh_syrk_pack_cut() = (f = _FKR_syrk_pack_cut[]; f >= 0 ? f : _SYRK_PACK_CUT)
# n above which complex syrk/herk take the single-pass packed triangular path (no 2×-flop diagonal waste,
# no recursion — vs the wasteful _syrk_rec! below). TRANS-DEPENDENT crossover (measured, Zen4/Zen5):
# trans='N' recursion base packs A's contiguous columns via the fast SIMD deinterleave → it WINS small-n
# (n=8 gates 1.2× on AVX-512), packed wins n≥~24. trans='C'/'T' needs a transposed A-pack → recursion is
# slow at every small n while the packed path amortizes it, so packed wins uniformly (route it from ~n=4).
# Complex micro-tile is _CMR·W complex rows (AVX2 z: 4, AVX-512 z: 16). Per-machine Preferences knobs.
# PDM: Literal — trans='N': recurse below this rather than pack. | tune: candidate
const _CSYRK_PACK_CUT = @load_preference("csyrk_pack_cut", 16)::Int        # trans='N': recursion below this
@inline _fh_csyrk_pack_cut() = (f = _FKR_csyrk_pack_cut[]; f >= 0 ? f : _CSYRK_PACK_CUT)
# PDM: Literal — trans='C'/'T': packing wins almost always, hence the much lower cut. | tune: candidate
const _CSYRK_PACK_CUT_T = @load_preference("csyrk_pack_cut_t", 4)::Int     # trans='C'/'T': packed ~always
@inline _fh_csyrk_pack_cut_t() = (f = _FKR_csyrk_pack_cut_t[]; f >= 0 ? f : _CSYRK_PACK_CUT_T)
# trans='N' complex n≤this ⇒ unpacked triangular kernel (`_ctri_unpacked!`): the packed path's operand-pack
# + NR-remainder overhead and the recursion base's 2×-flop waste BOTH miss the gate at small n, while the
# unpacked complex microkernel (what zgemm rides) gates there. The cutoff is where the packed path's NR-tile
# amortization overtakes unpacked — a microkernel-ramp crossover, µarch-specific (NOT a cache formula), so
# it is `_vwidth`-keyed & Preferences-overridable. Measured boost-locked (bench/csyrk_avx2_calib.jl):
#  • AVX2 (W=4, Zen3): the recursion base (n≤_CSYRK_PACK_CUT=16) 2×-wastes → zherk/zsyrk n=16 DIP to 0.87-
#    0.91 (sub-gate). Unpacked-tri gates all 4 ops at n≤16 (herk 1.49/her2k 1.21) and beats the dip; packed
#    overtakes by n=24, so cutoff=16.  • AVX-512 (W=8): packed's edge overhead is larger → unpacked wins
#    broadly. Measured both boxes boost-locked: Zen4 (wm) unpacked ≥ packed to n=192 (packed reclaims n=256);
#    Zen5 (neuro) unpacked ≥ packed at EVERY n≤256. Cutoff 192 is safe on both (avoids Zen4's n=256 packed
#    preference) and lifts the n=128/192 complex rank-k the factorizations recurse through. (One formula for
#    both µarchs remains req#8 debt.)
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 16 : 192`
const _CSYRK_UNPACK_MAX = @load_preference("csyrk_unpack_max", _vwidth(Float64) == 4 ? 16 : 192)::Int

# ── Unpacked triangular-output complex rank-k/rank-2k (small-n, trans='N'). Routes herk/syrk (and, via two
# products, her2k/syr2k) through the SAME direct-read `_uker_cmplx!` as zgemm (no operand pack) but stores
# only the `up` triangle: off-diagonal tiles store full, the diagonal-straddling tile stores masked (TRI
# mode), below-triangle tiles are skipped (recovering the flops the recursion base wastes). trans='N' only
# (each product is X·Yᴴ: SA=1, TB=true, SB=herm?-1:1); β pre-applied by caller ⇒ accumulate (B0=false).
# Vals resolved to concrete via the sb/nr chain (type-stable + trim-safe).
@inline function _ctri_unpacked!(up::Bool, herm::Bool, α, A, C, k::Int)
    Tc = eltype(C); a = convert(Tc, α); n = size(C, 1)
    k == 0 && return C
    _ctri_sb!(up, herm, real(a), imag(a), A, A, C, k, n)               # rank-k: X = Y = A
    herm && @inbounds for i in 1:n
        C[i, i] = real(C[i, i])
    end        # Hermitian diagonal is real
    return C
end
# rank-2k: C[tri] += α·A·Bᴴ + α₂·B·Aᴴ (α₂ = conj(α) her2k, α syr2k). Two unpacked-tri products, one each.
@inline function _ctri2_unpacked!(up::Bool, herm::Bool, α, A, B, C, k::Int)
    Tc = eltype(C); a = convert(Tc, α); a2 = herm ? conj(a) : a; n = size(C, 1)
    k == 0 && return C
    _ctri_sb!(up, herm, real(a), imag(a), A, B, C, k, n)              # α·A·Bᴴ
    _ctri_sb!(up, herm, real(a2), imag(a2), B, A, C, k, n)            # α₂·B·Aᴴ
    herm && @inbounds for i in 1:n
        C[i, i] = real(C[i, i])
    end
    return C
end
@inline _ctri_sb!(up, herm, alr::T, ali::T, X, Y, C, k, n) where {T} = herm ?
    _ctri_nr!(up, Val(-1), alr, ali, X, Y, C, k, n) : _ctri_nr!(up, Val(1), alr, ali, X, Y, C, k, n)
@inline _ctri_nr!(up, sb::Val, alr::T, ali::T, X, Y, C, k, n) where {T} =
    (_CNR_SMALL != _CNR && max(n, k) <= _CGEMM_NRSMALL_MAX) ?
    _ctri_core!(Val(_CNR_SMALL), up, sb, alr, ali, X, Y, C, k, n) :
    _ctri_core!(Val(_CNR), up, sb, alr, ali, X, Y, C, k, n)
# One product's triangular tile sweep: C[tri] += α·X·Yᴴ. NR-col panels × mr-row tiles; classify each tile
# vs the stored (`up`) diagonal — skip (outside) / full (interior) / tri (straddling). Mirrors `_uker_sweep!`'s
# MR + edge choice + advance. X===Y for rank-k; distinct for each rank-2k product.
function _ctri_core!(
        ::Val{NR}, up::Bool, ::Val{SB}, alr::T, ali::T, X, Y, C, k::Int, n::Int
    ) where {NR, SB, T}
    ar = iszero(ali); a1 = ar && isone(alr)
    W = _vwidth(T); mr = _CMR * W
    ldx = stride(X, 2); ldy = stride(Y, 2); ldc = stride(C, 2)
    parX = parent(X); parY = parent(Y); parC = parent(C)
    GC.@preserve parX parY parC begin
        Xp = Ptr{T}(pointer(X)); Yp = Ptr{T}(pointer(Y)); Cp = Ptr{T}(pointer(C))
        jr = 0
        while jr < n
            nre = min(NR, n - jr)
            ir = 0
            while ir < n
                mre = min(mr, n - ir); nrv = cld(mre, W)
                below = up ? (ir >= jr + nre) : (ir + mre <= jr)         # tile entirely off the stored triangle
                full = up ? (ir + mre - 1 <= jr) : (ir >= jr + nre - 1) # tile entirely inside it
                if below
                    # skip: nothing stored
                elseif full && mre == mr
                    _uker_cmplx!(
                        Cp, ldc, Xp, ldx, ir, Yp, ldy, jr, k, alr, ali, mre, nre,
                        Val((_CMR, NR, true, 1, SB, true)), 0, true, false, a1, ar, false
                    )
                elseif full && nrv >= _CMR
                    _uker_cmplx!(
                        Cp, ldc, Xp, ldx, ir, Yp, ldy, jr, k, alr, ali, mre, nre,
                        Val((_CMR, NR, true, 1, SB, false)), 0, true, false, a1, ar, false
                    )
                elseif full
                    _uker_cmplx!(
                        Cp, ldc, Xp, ldx, ir, Yp, ldy, jr, k, alr, ali, mre, nre,
                        Val((1, NR, true, 1, SB, false)), 0, true, false, a1, ar, false
                    )
                elseif nrv >= _CMR                                       # diagonal-straddling ⇒ TRI masked store
                    _uker_cmplx!(
                        Cp, ldc, Xp, ldx, ir, Yp, ldy, jr, k, alr, ali, mre, nre,
                        Val((_CMR, NR, true, 1, SB, false)), jr - ir, up, false, a1, ar, true
                    )
                else
                    _uker_cmplx!(
                        Cp, ldc, Xp, ldx, ir, Yp, ldy, jr, k, alr, ali, mre, nre,
                        Val((1, NR, true, 1, SB, false)), jr - ir, up, false, a1, ar, true
                    )
                end
                ir += nrv >= _CMR ? mr : W
            end
            jr += NR
        end
    end
    return C
end

# Large real syrk → single-pass packed (gate); complex syrk/herk → unpacked-tri (small trans='N') or
# packed-tri; small → recursion.
# ABOVE THIS THE RECURSIVE ROUTE WINS, BECAUSE IT REACHES gemm AND THE PACKED PATH DOES NOT.
#
# `_syrk_packed!` is a single-product triangular kernel on the SIMD unit. `_syrk_rec!` splits the
# triangle and hands its off-diagonal blocks to `_gemm_core!`, which on a machine with SME runs an
# order of magnitude faster. The packed cut below was derived when gemm ran at 44 GFLOP/s on this
# box; it now runs at 500, and the trade inverts. Measured, same operands, one process
# (`bench/probes/sme_syrk_route.jl`):
#
#     n          128    256    384    512   1024   2048
#     packed    50.9   56.2   59.4   60.2   61.3   59.6   GFLOP/s   (flat: the NEON roofline)
#     via gemm  46.8   80.7  121.4  138.4  203.0  226.5
#     ratio     0.92   1.44   2.04   2.30   3.31   3.80
#
# The packed path is flat because it cannot reach the coprocessor at all.
#
# THE CUT IS THE GEOMETRY OF THE FIRST SPLIT, not a fitted size. `_rksplit` halves n onto a whole
# SME tile, so the first off-diagonal block is tile-exact and `_sme_tile_ok` judges it by
# `_SME_MIN_EXACT`; the block is `max(h, n-h)`, which clears that floor exactly when
# `n >= 2 * _SME_MIN_EXACT`. Below it the recursion's own first product cannot reach the
# coprocessor and there is nothing for the route to win with.
#
# Measured on an M6, recursion time / packed time, one thread — lower is better, and the boundary
# is where the derivation puts it:
#
#     n        64    80    96   112   128   144   160   192   224   256   272   320
#     rec/pack 0.81  0.67  0.61  0.55  0.52  0.53  0.50  0.44  0.40  0.38  0.36  0.34
#
# The 24x cut this replaces was derived before two fixes that changed the trade: the leaf now fills
# its borrow (`_SYRK_DBASE`), and the split lands on a tile (`_rksplit`). The n=144 and n=272
# anomalies its comment recorded were the unaligned split, not noise — they reproduced to two
# decimals and disappeared when the split was aligned.
#
# WHAT THIS DOES NOT REACH, so nobody re-derives it expecting more: aligning `h` does not align
# `n - h`, so a RAGGED n still hands its first block a ragged width and that block is judged by the
# `_SME_MIN` floor again. n=100 splits 48+52 and misses, where n=128 splits 64+64 and does not.
# Measured against Accelerate, pb/accel: n=128 went 0.13 -> 0.26 and n=256 0.15 -> 0.41, while
# n=100 moved only 0.13 -> 0.14. Nothing regressed, so the low cut is safe; closing the ragged
# sizes needs a kernel that takes a non-tile-multiple shape, not another cutoff.
#
# APPLIES ONLY WHERE SME IS PRESENT. Off it, `_SME_F64` is false and the packed path keeps every
# size, which is the measured-correct behaviour on the AMD fleet.
# PDM: Derived — the first split's off-diagonal block must clear the tile-exact floor: 2 x _SME_MIN_EXACT. | tune: n/a, follows the tile
const _SYRK_SME_MIN = @load_preference("syrk_sme_min", 2 * _SME_MIN_EXACT)::Int

@inline _syrk_prefer_packed(::Type{T}, n::Int) where {T} =
    n > _fh_syrk_pack_cut() && !(_SME_F64 && T === Float64 && n >= _SYRK_SME_MIN)

function _syrk_blocked!(up::Bool, tr::Bool, herm::Bool, α, A, C, k::Int)
    T = eltype(C)
    if k > 0 && _sme_syrk_owns(T, size(C, 1), C, A, A)
        return _sme_syrk!(up, tr, Float64(α), A, A, C, size(C, 1), k, false, false)
    elseif !herm && T <: BlasReal && _syrk_prefer_packed(T, size(C, 1)) && k > 0
        return _syrk_packed!(up, tr, convert(T, α), A, C, k)
    elseif T <: Union{ComplexF64, ComplexF32} && k > 0
        n = size(C, 1)
        # The unpacked branch YIELDS to the 3M window. It is tested before the packed path, and 3M lives
        # inside `_csyrk_packed!` → `_ctrgemm_prod!`, so without this `_CSYRK_UNPACK_MAX`=192 shadowed
        # 3M entirely below 192 on AVX-512 and lowering `_CSYRK_3M_MIN` was a dead knob.
        # `_strided1(A)` is REQUIRED, not an optimisation: `_ctri_unpacked!` reads the operand
        # DIRECTLY (`_ctri_core!` takes `stride(X,2)` and `pointer(X)`), so an operand that is not
        # pointer-able throws from inside the kernel. A complex `A'` is exactly that -- `Adjoint`
        # conjugates, so it is not a strided view and Base defines no `strides` for it, and
        # `herk!(C, A')` died with `MethodError(strides)` for every n <= 64 while n >= 128 silently
        # escaped to the packed path below. The packed and recursive paths both index generically,
        # so falling through is correct for any such operand.
        if !tr && _strided1(A) && n <= _CSYRK_UNPACK_MAX && !_ctrk_3m_ok(n, k)
            return _ctri_unpacked!(up, herm, α, A, C, k)
        elseif n > (tr ? _fh_csyrk_pack_cut_t() : _fh_csyrk_pack_cut())
            return _csyrk_packed!(up, tr, herm, α, A, C, k)
        end
    end
    # NON-RECURSIVE ENTRY: `_syrk_rec!` recurses, and it ALREADY threads this buffer down as `scr` (one
    # buffer for every level — the leaves' lifetimes never overlap, since a level's leaf work happens
    # before it hands `scr` on). So the scope belongs here, at the entry that calls the driver, not
    # inside the recursion where one borrow per level would accumulate.
    # ESCAPE AUDIT (@scope arn): `scr` does not leave the block. Inside `_syrk_rec!` it is only ever
    # `view(scr, 1:n, 1:n)`, used as `_syrk_gemm!`'s C operand and then as `_add_tri!`'s source; the
    # result is accumulated into the caller's `C` at the leaf. `_syrk_gemm!` is `_gemm_core!`, which
    # gates on `_strided1(C)` (gemm.jl:2791/2860) — `true` for a `PtrMatrix` view — and otherwise takes
    # only `pointer`/`stride(·,2)`; `_add_tri!` indexes. Neither retains the handle.
    # FIXED _L3_NB×_L3_NB (the `diag` role's shape), not sized from n: `_fh_syrk_dbase()` is what bounds
    # the leaf, and it is capped by that same _L3_NB.
    @scope arn begin
        _syrk_rec!(up, tr, herm, α, A, C, k, borrow!(arn, T, _L3_NB, _L3_NB), 0, size(C, 1))
    end
    return C
end
# One gemm sub-block through the @inline `_gemm_core!` (not the non-inlined kwarg gemm!): tr=false ⇒
# C += α·A·Bᵀ (transB), tr=true ⇒ C += α·Aᵀ·B (transA); cc conjugates for the herm (herk) case.
@inline function _syrk_gemm!(C, A, B, α::T, β::T, tr::Bool, cc::Bool) where {T}
    return _gemm_core!(C, A, B, α, β, tr, !tr, tr && cc, !tr && cc)
end
# Divide-and-conquer syrk/herk. The recursion carries integer offsets into the ORIGINAL A and C (same
# objects every level — free to pass) instead of fresh sub-block SubArrays, which are non-isbits and
# would heap-box when handed to the non-inlined recursive call. Sub-blocks are materialized as views
# only at the leaf / off-diagonal, feeding the @inline _syrk_gemm!/_add_tri! so they never escape.
# The A block is A's rows for trans='N' (C=A·Aᵀ), columns for trans='T' (C=Aᵀ·A) — built inside an
# `if tr` branch, NOT a `tr ? view(A,:,r) : view(A,r,:)` ternary: the two arms are different SubArray
# types, and merging them makes a non-isbits Union value, which cannot live on the stack and heap-
# boxes every view (this was the residual syrk/herk allocation). One concrete view type per arm stays
# stack-allocated, exactly like the (single-typed) C views.
function _syrk_rec!(up::Bool, tr::Bool, herm::Bool, α, A, C, k::Int, scr, off::Int, n::Int)
    T = eltype(C); a = convert(T, α); cc = herm
    if n <= _fh_syrk_dbase()
        tmp = view(scr, 1:n, 1:n)
        if tr
            Ab = view(A, :, (off + 1):(off + n))
            _syrk_gemm!(tmp, Ab, Ab, a, zero(T), true, cc)
        else
            Ab = view(A, (off + 1):(off + n), :)
            _syrk_gemm!(tmp, Ab, Ab, a, zero(T), false, cc)
        end
        _add_tri!(view(C, (off + 1):(off + n), (off + 1):(off + n)), tmp, up, herm, n)
        return C
    end
    h = _rksplit(n)
    _syrk_rec!(up, tr, herm, α, A, C, k, scr, off, h)
    _syrk_rec!(up, tr, herm, α, A, C, k, scr, off + h, n - h)
    Co = up ? view(C, (off + 1):(off + h), (off + h + 1):(off + n)) :   # same SubArray type both
        view(C, (off + h + 1):(off + n), (off + 1):(off + h))    # arms — merge is concrete
    if tr
        A1 = view(A, :, (off + 1):(off + h)); A2 = view(A, :, (off + h + 1):(off + n))
        up ? _syrk_gemm!(Co, A1, A2, a, one(T), true, cc) :
            _syrk_gemm!(Co, A2, A1, a, one(T), true, cc)
    else
        A1 = view(A, (off + 1):(off + h), :); A2 = view(A, (off + h + 1):(off + n), :)
        up ? _syrk_gemm!(Co, A1, A2, a, one(T), false, cc) :
            _syrk_gemm!(Co, A2, A1, a, one(T), false, cc)
    end
    return C
end

_syrk_dims(C, A, trans) = (
    n = size(C, 1); size(C, 2) == n ||
        throw(DimensionMismatch("syrk!: C must be square")); k = trans == 'N' ? size(A, 2) : size(A, 1);
    (trans == 'N' ? size(A, 1) : size(A, 2)) == n || throw(DimensionMismatch("syrk!: op(A) rows ≠ n")); (n, k)
)

@gated ptr function syrk!(
        C::AbstractMatrix, A::AbstractMatrix; uplo::Char = 'U', trans::Char = 'N',
        alpha::Number = true, beta::Number = false
    )
    Base.require_one_based_indexing(C, A)
    uplo = _l3_uplo(:syrk!, uplo); trans = _l3_trans(:syrk!, trans)
    # 'C' means 'T' for a real matrix; for a complex one it is not a symmetric update (reference ?syrk).
    trans == 'C' && (eltype(C) <: Complex || eltype(A) <: Complex) && _throw_trans_nt(:syrk!, trans)
    # syrk is SYMMETRIC: its vocabulary is 'N'/'T', a plain transpose. So `transpose(A)` folds, and so
    # does a REAL `A'` (adjoint == transpose there) -- but a COMPLEX `A'` means the conjugate transpose,
    # which 'T' does not express, so it must stay wrapped and take the generic path. `_lazyop` returns
    # 'C' in exactly that case, so testing for 'T' is the whole guard.
    if trans == 'N' && _lazyop(A) == 'T'
        return syrk!(C, parent(A); uplo, trans = 'T', alpha, beta)
    end
    n, k = _syrk_dims(C, A, trans); up = uplo == 'U'
    iszero(n) && return C
    # α==0 or k==0 ⇒ C := β·C on the stored triangle, A not referenced (reference ?syrk).
    if iszero(k) || _exactzero(alpha)
        _syrk_scaleC!(C, up, beta)
        return C
    end
    T = eltype(C)
    # The BLAS-float kernels write C and read A through raw pointers at eltype(C); see `_rk_staged!`.
    if T <: BlasFloat && !(_strided1(C) && eltype(A) === T)
        promote_type(eltype(A), T) === T || _throw_l3_eltype(:syrk!, eltype(A), T)
        return _rk_staged!(syrk!, C, A, uplo, trans, alpha, beta)
    end
    if _l3p_ok(C, A)                                                   # dual planes (docs/src/dual_l3.md §2.2)
        rA = _root(A); rC = _root(C)
        GC.@preserve rA rC _syrk_dual!(up, trans != 'N', convert(T, alpha), _pm(A), convert(T, beta), _pm(C), n)
        return C
    end
    # β=0 OVERWRITES on the first k-block instead of zeroing C and reading the zeros straight back. The
    # zero pass is serial and scalar, on the driver, inside the call: at n=2048 it is 16 MiB of
    # single-core stores, which the first k-block then re-reads as an accumulate. Restricted to the
    # exact route that honours it — the real packed kernels, which `_syrk_blocked!` below would pick
    # under these same conditions and which both take the decision — and to α≠0, where reference BLAS
    # returns zeros rather than 0·A·Aᵀ (0·NaN is NaN, 0·(−x) is −0).
    if _sme_syrk_owns(T, n, C, A, A)
        _exactzero(beta) || _syrk_scaleC!(C, up, beta)
        return _sme_syrk!(up, trans != 'N', Float64(alpha), A, A, C, n, k, _exactzero(beta), false)
    end
    ov = T <: BlasReal && _exactzero(beta) && !_exactzero(alpha) && k > 0 && _syrk_prefer_packed(T, size(C, 1))
    ov || _syrk_scaleC!(C, up, beta)
    # ── M4 PHASE 4: SPLIT THE TRIANGLE ACROSS THE POOL ─────────────────────────────────────────────
    # β is either already applied by `_syrk_scaleC!` above, or is zero and every chunk overwrites on
    # its first k-block; either way each worker's chunk writes only its own column range, so there is
    # no β ordering between workers to get wrong. The pool carries `zero(T)` for the overwrite and
    # `one(T)` for an accumulate into the pre-scaled C, which is what the chunk and its lost-claim
    # fallback both read.
    #
    # Restricted to the REAL PACKED path, which is the one `_trgemm_packed!`'s `jlo/jhi` seam was
    # verified on (64 partitions exact, positive control detects an omitted chunk). Complex, the
    # unpacked small-n route and the recursive fallback keep the serial driver: complex cannot reach a
    # threaded kernel at all today, and the others are below the amortisation floor anyway.
    #
    # `_strided1` on BOTH operands because the pool carries POINTERS, and `eltype(A) === T` for the
    # reason `gemm!` tests it — the chunk builds `PtrMatrix{T}` from `p.Ap`, so a mixed-type operand
    # would be reinterpreted rather than converted.
    nw = (T === Float64 || T === Float32) && eltype(A) === T &&
        _strided1(A) && _strided1(C) && _syrk_prefer_packed(eltype(C), size(C, 1)) && k > 0 ?
        _syrk_workers(size(C, 1), k) : 1
    if nw > 1
        rA = _root(A); rC = _root(C)
        GC.@preserve rA rC _gemm_threaded!(
            _pm(C), _pm(A), _pm(A), convert(T, alpha), ov ? zero(T) : one(T),
            trans != 'N', trans == 'N', false, false, nw, _MT_KIND_SYRK, up, false
        )
        return C
    end
    ov && (_syrk_packed!(up, trans != 'N', convert(T, alpha), A, C, k, Val(true)); return C)
    _syrk_blocked!(up, trans != 'N', false, alpha, A, C, k)
    return C
end
# NOTE `herk!` (the Hermitian, complex sibling) is NOT threaded and still calls `_syrk_blocked!`
# directly. That is a gap, not an oversight: complex cannot reach a threaded kernel at all today
# (`gemm!`'s guard is `Float64 || Float32`), so there is nothing for it to route to.
@gated ptr function herk!(
        C::AbstractMatrix, A::AbstractMatrix; uplo::Char = 'U', trans::Char = 'N',
        alpha::Real = true, beta::Real = false
    )
    Base.require_one_based_indexing(C, A)
    uplo = _l3_uplo(:herk!, uplo); trans = _l3_trans(:herk!, trans)
    # 'T' means 'C' for a real matrix; for a complex one it is not a Hermitian update (reference ?herk).
    trans == 'T' && (eltype(C) <: Complex || eltype(A) <: Complex) && _throw_l3_trans_nc(:herk!, trans)
    # herk is HERMITIAN: its vocabulary is 'N'/'C', the conjugate transpose. The mirror of syrk above --
    # `A'` folds at either eltype, while a COMPLEX `transpose(A)` does not (it means 'T', which herk
    # does not express) and stays wrapped.
    if trans == 'N' && _lazyop(A) == 'C'
        return herk!(C, parent(A); uplo, trans = 'C', alpha, beta)
    end
    # a Dual is Real: conj is the identity, so herk IS syrk (the dotc == dotu decision, docs/src/dual_l2.md §4.2)
    _pairT(eltype(C)) && return syrk!(C, A; uplo, trans = trans == 'C' ? 'T' : trans, alpha, beta)
    n, k = _syrk_dims(C, A, trans); up = uplo == 'U'
    iszero(n) && return C
    T = eltype(C)
    # α==0 or k==0 ⇒ C := β·C on the stored triangle with a real diagonal, A not referenced; with
    # β==1 as well C is left untouched (reference ?herk).
    (iszero(k) || _exactzero(alpha)) && return _herk_scale_only!(C, up, beta)
    # The BLAS-float kernels write C and read A through raw pointers at eltype(C); see `_rk_staged!`.
    if T <: BlasFloat && !(_strided1(C) && eltype(A) === T)
        promote_type(eltype(A), T) === T || _throw_l3_eltype(:herk!, eltype(A), T)
        return _rk_staged!(herk!, C, A, uplo, trans, alpha, beta)
    end
    _syrk_scaleC!(C, up, beta)
    _syrk_blocked!(up, trans != 'N', true, alpha, A, C, k)
    return C
end

# ──────────────────────────────────────────────────────────────────────────────────────────────
# symm/hemm: C := α·A·B + β·C (side 'L', A symmetric/Hermitian n×n) or C := α·B·A + β·C (side 'R',
# A m×m). Only the `uplo` triangle of A is referenced. Diagonal blocks recurse; the off-diagonal A
# block feeds both halves (once as-is, once transposed) via gemm! — the matrix analogue of symv.
@inline function _asym(up::Bool, herm::Bool, A, i, l)
    i == l && return herm ? oftype(A[i, i], real(A[i, i])) : A[i, i]
    return _symstored(up, i, l) ? A[i, l] : (herm ? conj(A[l, i]) : A[l, i])
end
# symm's output C is a FULL matrix (no triangle), so symm = gemm with a materialized full symmetric
# A — correct flops (NO 2× waste, unlike syrk). Materialize the symmetric/Hermitian A into a dense
# scratch (O(n²), amortized over the O(n²·m) gemm), then one gemm! carries α and β directly.
# One owner for each BLAS type: a field load and a compare. Every other element type borrows from the arena
# (`_symm_arena!`).
const _SYMM_SCR_F64 = Base.OncePerThread{Base.RefValue{Matrix{Float64}}}(() -> Ref(Matrix{Float64}(undef, 0, 0)))
const _SYMM_SCR_F32 = Base.OncePerThread{Base.RefValue{Matrix{Float32}}}(() -> Ref(Matrix{Float32}(undef, 0, 0)))
const _SYMM_SCR_C64 = Base.OncePerThread{Base.RefValue{Matrix{ComplexF64}}}(() -> Ref(Matrix{ComplexF64}(undef, 0, 0)))
const _SYMM_SCR_C32 = Base.OncePerThread{Base.RefValue{Matrix{ComplexF32}}}(() -> Ref(Matrix{ComplexF32}(undef, 0, 0)))
# PER-TASK TWINS, fetched ONLY when the call is about to thread. `_symm!` hands the materialized operand
# to the threaded gemm, whose join YIELDS, and a yielded task usually resumes on a DIFFERENT thread
# (measured: 39863 of 48000 yields migrated). A per-THREAD buffer can then be claimed by another task
# while the workers are still reading it — measured 5/96 concurrent `symm!` results wrong, 0/96 serial.
# Why a twin rather than converting the owners above: a per-task lookup costs ~13 ns more than a per-thread one. The
# threaded branch is by construction a call large enough for 13 ns to be invisible; the serial branch
# never yields, so it keeps the cheap per-thread owner and pays nothing.
const _SYMM_SCR_MT_F64 = Base.OncePerTask{Base.RefValue{Matrix{Float64}}}(() -> Ref(Matrix{Float64}(undef, 0, 0)))
const _SYMM_SCR_MT_F32 = Base.OncePerTask{Base.RefValue{Matrix{Float32}}}(() -> Ref(Matrix{Float32}(undef, 0, 0)))
# The owner lookup goes through `_opt` (workspace.jl): `Base.OncePerTask`'s call is
# `@inline get!(init, task_local_storage(), once)`, so an inlined lookup puts the task-local
# `IdDict{Any,Any}` — its `Memory{Any}` grow, its `jl_eqtable_*` lookups and the initializer's `Matrix` —
# in the DRIVER's own body. `_opt` is the registered first-touch barrier and the grow is `_ws_grow!`,
# so the barrier covers only the task's first touch. Only a threaded symm reaches these, which is by
# construction a call large enough for the extra call to be invisible.
@inline _symm_scr_mt(::Type{Float64}, n::Int) = _ws_grow!(_opt(_SYMM_SCR_MT_F64), n)
@inline _symm_scr_mt(::Type{Float32}, n::Int) = _ws_grow!(_opt(_SYMM_SCR_MT_F32), n)
# THIS FALLBACK IS A PER-THREAD OWNER AND MUST NEVER BE REACHED FROM A THREADED CALL. `Ad` is handed
# to the workers as an operand and so is held across the join; guarantee 3 puts such a buffer in the
# `OncePerTask` tier, which the two methods above satisfy and this one does not. What keeps it safe is
# `_symm!`'s OWN admission guard below, which admits `Float64`/`Float32` only — not `_gemm_threaded!`,
# whose bound now also admits complex. So admitting another element type to the symm split requires a
# `OncePerTask` owner for it HERE, in the same edit, or a threaded complex symm shares one buffer
# between tasks.
#
# It exists so the call site stays ONE type-stable expression instead of a branch inference has to
# prove unreachable.
@inline _symm_scr_mt(::Type{T}, n::Int) where {T} = _symm_scr(T, n)

# The owner lookup and the size test stay INLINE — a bare field load and a compare, which is what the
# const dispatch above is for — and only the cold GROW goes behind the barrier (`_ws_grow!`,
# workspace.jl's one growth point). Spelling the `Matrix{T}(undef, n, n)` here instead inlines it into
# `_symm!`, where the static all-paths proof has no barrier to attribute it to; moving the whole
# accessor behind the call instead would put a non-inlined call on the tiny-n symm/hemm path these
# const owners exist to keep free.
@inline function _symm_scr(::Type{Float64}, n::Int)
    r = _SYMM_SCR_F64()
    m = r[]
    return size(m, 1) < n ? _ws_grow!(r, n) : m
end
@inline function _symm_scr(::Type{Float32}, n::Int)
    r = _SYMM_SCR_F32()
    m = r[]
    return size(m, 1) < n ? _ws_grow!(r, n) : m
end
@inline function _symm_scr(::Type{ComplexF64}, n::Int)
    r = _SYMM_SCR_C64()
    m = r[]
    return size(m, 1) < n ? _ws_grow!(r, n) : m
end
@inline function _symm_scr(::Type{ComplexF32}, n::Int)
    r = _SYMM_SCR_C32()
    m = r[]
    return size(m, 1) < n ? _ws_grow!(r, n) : m
end
# Tile edge for the symmetric/Hermitian → dense fill. DERIVE tier: the mirror half is a TRANSPOSE, so
# the criterion is that a source tile and its destination tile are both L1-resident while the tile is
# being written — `2·NB²·sizeof(T) ≤ ½·L1` ⇒ `NB = √(L1 / (4·sizeof(T)))`. Clamped to [4, 64]: below 4
# the loop overhead dominates a tile, above 64 the tile stops fitting on any box in the fleet.
@inline _symm_tile(::Type{T}) where {T} = clamp(isqrt(_L1_BYTES ÷ (4 * sizeof(T))), 4, 64)

# Ad[ib:ihi, jb:jhi] := transpose of A[jb:jhi, ib:ihi], real elements, W×W blocks transposed in
# registers: W vector loads down W columns of A and W vector stores down W columns of Ad per W² elements,
# where the element loop loads each element from its own cache line. Rows and columns past the last
# full block go one element at a time.
@generated function _symm_mirror_tile!(
        dp::Ptr{T}, ldd::Int, ap::Ptr{T}, lda::Int, ib::Int, ihi::Int, jb::Int, jhi::Int, ::Val{W}
    ) where {T, W}
    V = Vec{W, T}; sz = sizeof(T)
    s = [Symbol(:s, q) for q in 1:W]; d = [Symbol(:d, q) for q in 1:W]
    loads = [:($(s[q]) = vload($V, ap + ((i + $(q - 2)) * lda + (j - 1)) * $sz)) for q in 1:W]
    stores = [:(vstore($(d[p]), dp + ((j + $(p - 2)) * ldd + (i - 1)) * $sz)) for p in 1:W]
    return quote
        j = jb
        while j + $(W - 1) <= jhi
            i = ib
            while i + $(W - 1) <= ihi
                $(loads...)
                $(Expr(:tuple, d...)) = _transpose_regs($(Expr(:tuple, s...)))
                $(stores...)
                i += $W
            end
            while i <= ihi
                for p in 0:$(W - 1)
                    unsafe_store!(dp + (j + p - 1) * ldd * $sz, unsafe_load(ap + (i - 1) * lda * $sz, j + p), i)
                end
                i += 1
            end
            j += $W
        end
        while j <= jhi
            for i in ib:ihi
                unsafe_store!(dp + (j - 1) * ldd * $sz, unsafe_load(ap + (i - 1) * lda * $sz, j), i)
            end
            j += 1
        end
        return nothing
    end
end

# The symmetric fill for real elements and unit-stride storage on both sides. Per NB columns: the
# stored run of each column is one contiguous copy, the mirrored rows inside the diagonal tile go one
# element at a time, and every tile in the other triangle is transposed by `_symm_mirror_tile!`.
function _symm_materialize_real!(Ad, up::Bool, A, n::Int, NB::Int)
    T = eltype(Ad); sz = sizeof(T); W = _vwidth(T)
    GC.@preserve Ad A begin
        dp = pointer(Ad); ap = pointer(A); ldd = stride(Ad, 2); lda = stride(A, 2)
        for jb in 1:NB:n
            jhi = min(jb + NB - 1, n)
            for j in jb:jhi
                s0, s1 = up ? (1, j) : (j, n)
                unsafe_copyto!(dp + ((j - 1) * ldd + s0 - 1) * sz, ap + ((j - 1) * lda + s0 - 1) * sz, s1 - s0 + 1)
                for i in (up ? ((j + 1):jhi) : (jb:(j - 1)))
                    unsafe_store!(dp + (j - 1) * ldd * sz, unsafe_load(ap + (i - 1) * lda * sz, j), i)
                end
            end
            for ib in (up ? ((jhi + 1):NB:n) : (1:NB:(jb - 1)))
                _symm_mirror_tile!(dp, ldd, ap, lda, ib, min(ib + NB - 1, n), jb, jhi, Val(W))
            end
        end
    end
    return Ad
end

# Symmetric/Hermitian → dense fill, TILED.
# The mirror half reads A[j,i] while writing Ad[i,j], i.e. a transpose, and a transpose done one column
# at a time touches a new cache line per element: at n=256 complex the row walk has stride n·16 = 4096 B,
# so every element costs its own line AND every line lands in the same L1 set. Measured cost of that:
# `symm/gemm` = 1.065/1.069/1.053/1.026 at n=128/256/512/1024 on Zen4 — ~6% at n=256, which is ~219 µs
# to move 2 MB, about 9 GB/s. That is the whole reason zsymm/zhemm miss AOCL at n≥128 while the zgemm
# they call GATES (1.018 at n=256): the wrapper, not the engine.
# Tiling fixes the reuse: within an NB×NB tile each fetched line of A serves NB values of j instead of
# one. Tiles strictly inside a triangle are uniform, so the hot path keeps the branch-free property the
# previous version was written for — only the diagonal tiles carry a per-element `_symstored` test.
function _symm_materialize!(Ad, up::Bool, herm::Bool, A, n::Int)
    NB = _symm_tile(eltype(Ad))
    # n ≤ NB ⇒ the WHOLE matrix is one diagonal tile, so the tiled loop below would put a per-element
    # `_symstored` test on every element and gain nothing: at that size A is already L1-resident and
    # there is no reuse to recover. Keep the branch-free two-loop form there. This is not hypothetical
    # — shipping the tiled version without this guard cost the tiny-n cells (zhemm@8 0.973→0.924,
    # measured), because the tile edge is 22 for ComplexF64 on a 32 KiB L1 and every gate size below it
    # collapsed to the diagonal case. The tiled path only pays once the row walk actually strides.
    if n <= NB
        # POINTER PATH — the destination is our own `_symm_scr` VIEW, and SubArray indexing on every
        # store is most of this function's cost at tiny n. Measured on Zen3 (ComplexF64, materialise
        # alone, floor-subtracted): writing into `view(scr,1:n,1:n)` vs into a plain `Matrix` costs
        #     n=4 69.5 vs 43.8 (1.59x) · n=8 171.5 vs 100.3 (1.71x) · n=16 1.29x · n=32 1.09x
        # i.e. ~71 ns of pure indexing overhead at n=8 — against a zhemm@8 gate gap of 78 ns. The gemm
        # that follows takes the same view and pays only 2.6 ns for it, so the cost is specific to the
        # per-element stores here, not to SubArrays in general. Raw pointers with the destination's own
        # leading dimension sidestep it and work for any `ld` (the scratch is grown, so ld >= n).
        Td = eltype(Ad)
        # `eltype(A) === Td`: both pointers below are stepped by `sizeof(Td)`; an A of another
        # element type takes the indexing loops after this branch, which convert.
        if _strided1(Ad) && _strided1(A) && eltype(A) === Td && isbitstype(Td)
            GC.@preserve Ad A begin
                dp = pointer(Ad); ap = pointer(A)
                # `Ptr + Int` is a BYTE offset in Julia, so column strides carry `sz`; the 2-arg
                # `unsafe_load(p, i)` / `unsafe_store!(p, v, i)` are 1-based ELEMENT indexed. Same
                # convention as the level2 kernels.
                sz = sizeof(Td)
                ldd = stride(Ad, 2) * sz; lda = stride(A, 2) * sz
                @inbounds for j in 1:n
                    dc = dp + (j - 1) * ldd                 # &Ad[1,j]  (element-indexed below)
                    ac = ap + (j - 1) * lda                 # &A[1,j]
                    if up
                        for i in 1:j                        # stored: contiguous down column j
                            unsafe_store!(dc, unsafe_load(ac, i), i)
                        end
                        for i in (j + 1):n                  # mirrored: A[j,i], a row walk
                            v = unsafe_load(ap + (i - 1) * lda, j)
                            unsafe_store!(dc, herm ? conj(v) : v, i)
                        end
                    else
                        for i in j:n
                            unsafe_store!(dc, unsafe_load(ac, i), i)
                        end
                        for i in 1:(j - 1)
                            v = unsafe_load(ap + (i - 1) * lda, j)
                            unsafe_store!(dc, herm ? conj(v) : v, i)
                        end
                    end
                end
                if herm
                    @inbounds for i in 1:n
                        d = dp + (i - 1) * ldd
                        unsafe_store!(d, Td(real(unsafe_load(d, i))), i)
                    end
                end
            end
            return Ad
        end
        @inbounds if up
            for j in 1:n
                @simd for i in 1:j
                    Ad[i, j] = A[i, j]
                end
                for i in (j + 1):n
                    Ad[i, j] = herm ? conj(A[j, i]) : A[j, i]
                end
            end
        else
            for j in 1:n
                @simd for i in j:n
                    Ad[i, j] = A[i, j]
                end
                for i in 1:(j - 1)
                    Ad[i, j] = herm ? conj(A[j, i]) : A[j, i]
                end
            end
        end
        herm && @inbounds for i in 1:n
            Ad[i, i] = real(Ad[i, i])
        end
        return Ad
    end
    if !herm && eltype(Ad) <: BlasReal && eltype(A) === eltype(Ad) && _strided1(Ad) && _strided1(A)
        return _symm_materialize_real!(Ad, up, A, n, NB)
    end
    @inbounds for jb in 1:NB:n
        jhi = min(jb + NB - 1, n)
        for ib in 1:NB:n
            ihi = min(ib + NB - 1, n)
            if ib == jb                                   # diagonal tile: straddles both triangles
                # The stored/mirrored split is a SINGLE crossing per column (at i == j), so walk two
                # contiguous runs instead of testing `_symstored` on every element — same move as the
                # branch-free β-prescale above. `ib == jb` ⇒ `ihi == jhi`, so `j` always lies in
                # `ib:ihi` and the run endpoints need no clamping; both `up ?` picks are loop-invariant
                # and hoist. Measured on this tile (Zen4, verified freq lock, duplicated-anchor null
                # control at 0.4%): 0.678 / 0.860 / 0.977 of the per-element branch at n = 64/128/256.
                # `ifelse` was measured too and is WORSE — it inverts to 1.048 at n=256, because LLVM
                # already partly if-converts this branch (14 → 21 cmov/blend, same jump count). Deleting
                # the test beats predicating it; see kb/findings/ifelse-branchless-mostly-not-applicable.
                for j in jb:jhi
                    s0, s1 = up ? (ib, j) : (j, ihi)          # rows read from A's stored triangle
                    m0, m1 = up ? (j + 1, ihi) : (ib, j - 1)  # rows mirrored from the other triangle
                    @simd for i in s0:s1
                        Ad[i, j] = A[i, j]
                    end
                    @simd for i in m0:m1
                        Ad[i, j] = herm ? conj(A[j, i]) : A[j, i]
                    end
                end
            elseif _symstored(up, ib, jb)                 # wholly stored: contiguous column runs
                for j in jb:jhi
                    @simd for i in ib:ihi
                        Ad[i, j] = A[i, j]
                    end
                end
            else                                          # wholly mirrored: transpose this tile
                for j in jb:jhi
                    @simd for i in ib:ihi
                        Ad[i, j] = herm ? conj(A[j, i]) : A[j, i]
                    end
                end
            end
        end
    end
    herm && @inbounds for i in 1:n
        Ad[i, i] = real(Ad[i, i])
    end
    return Ad
end
# Complex HERMITIAN A-pack (split re/im) for a diagonal-straddling OR full-mirror panel (hemm side-L):
# per panel-column the stored run reads A[i,gp] direct; the MIRROR run reads A[gp,i] CONJUGATED
# (A_herm[i,gp] = conj(A[gp,i])). No α (applied at the microkernel store).
# Full-stored panels use the SIMD _pack_A_cmplx! (tA=false) instead.
# `HERM` is the ONLY difference between the Hermitian and complex-symmetric packs: the mirrored half
# takes conj(A[j,i]) for Hermitian and A[j,i] unchanged for symmetric. It is a compile-time `Val` so the
# sign folds away rather than costing a branch per element, and so complex symm can share this path
# instead of materializing an n×n copy.
function _pack_A_sym_cmplx!(
        ApR::Vector{T}, ApI::Vector{T}, A, ic::Int, pc::Int, mce::Int, kce::Int,
        up::Bool, mr::Int, ::Val{HERM}
    ) where {T, HERM}
    np = cld(mce, mr)
    @inbounds for pi in 0:(np - 1)
        base = pi * mr * kce; pbase = pi * mr; rhi = min(mr, mce - pbase)
        for p in 0:(kce - 1)
            gp = pc + p; o = base + p * mr; ls = gp - ic - pbase
            if up                                          # stored r∈[0,st_end); mirror(conj) r∈[st_end,rhi)
                st_end = clamp(ls + 1, 0, rhi)
                for r in 0:(st_end - 1)
                    v = A[ic + pbase + r + 1, gp + 1]; ApR[o + r + 1] = real(v)
                    # HERMITIAN DIAGONAL IS REAL BY CONVENTION. r == ls is the diagonal element
                    # (ic+pbase+r == gp). Reference zhemm/zsymm never READ imag(A[i,i]) for the
                    # Hermitian case, so a caller may legitimately leave junk there — LinearAlgebra's
                    # own Hermitian wrapper does. Packing it verbatim made hemm! disagree with
                    # OpenBLAS by ~2-4.5e-2 for every n >= 33 (the packed path; n <= 32 takes the
                    # unpacked route and was correct, which is why this survived). hemv! and the
                    # _symm_materialize! path both already realify, so hemm! was the odd one out.
                    ApI[o + r + 1] = (HERM && r == ls) ? zero(T) : imag(v)
                end
                for r in st_end:(rhi - 1)
                    v = A[gp + 1, ic + pbase + r + 1]; ApR[o + r + 1] = real(v)
                    ApI[o + r + 1] = HERM ? -imag(v) : imag(v)
                end
            else                                           # mirror(conj) r∈[0,st_start); stored r∈[st_start,rhi)
                st_start = clamp(ls, 0, rhi)
                for r in 0:(st_start - 1)
                    v = A[gp + 1, ic + pbase + r + 1]; ApR[o + r + 1] = real(v)
                    ApI[o + r + 1] = HERM ? -imag(v) : imag(v)
                end
                for r in st_start:(rhi - 1)
                    v = A[ic + pbase + r + 1, gp + 1]; ApR[o + r + 1] = real(v)
                    ApI[o + r + 1] = (HERM && r == ls) ? zero(T) : imag(v)   # see the upper branch
                end
            end
            for r in rhi:(mr - 1)
                ApR[o + r + 1] = zero(T); ApI[o + r + 1] = zero(T)
            end
        end
    end
    return
end
# Single-pass packed complex hemm (side-L): C := α·A_herm·B + β·C. Standard packed complex gemm (all C
# tiles) but each A-panel is packed from the Hermitian TRIANGLE on the fly (stored → SIMD _pack_A_cmplx!;
# mirror/straddle → _pack_A_sym_cmplx! with conj) — reads the triangle ONCE, no materialize, no 2×
# A-traffic. α at the microkernel store (A1=false); β·C up front. Reuses _microkernel_cmplx!.
# Inner (ir,jr) microkernel sweep of the packed Hermitian/symmetric path, with B0 (overwrite C) and A1
# (α=1 ⇒ pure interleave store) as compile-time `Val`s. Split out of `_hemm_packed_L!` so the driver can
# branch ONCE into literal `Val`s per (b0, a1) instead of constructing `Val(b0)` at runtime, which would
# be a trim violation. Four concrete instantiations; the ISA-sized `Val(_CMR)`/`Val(_CNR)` are unchanged.
@inline function _hemm_pack_sweep!(
        ::Val{B0}, ::Val{A1}, Cp0::Ptr{T}, ldc::Int, ARp::Ptr{T}, AIp::Ptr{T}, BRp::Ptr{T}, BIp::Ptr{T},
        ic::Int, jc::Int, mce::Int, nce::Int, kce::Int, mr::Int, nr::Int, alr::T, ali::T, sz::Int
    ) where {T, B0, A1}
    jr = 0
    while jr < nce
        nre = min(nr, nce - jr); ir = 0
        while ir < mce
            mre = min(mr, mce - ir)
            AR = Ptr{T}(ARp + div(ir, mr) * mr * kce * sz); AI = Ptr{T}(AIp + div(ir, mr) * mr * kce * sz)
            BR = Ptr{T}(BRp + div(jr, nr) * nr * kce * sz); BI = Ptr{T}(BIp + div(jr, nr) * nr * kce * sz)
            Cblk = Cp0 + (2 * (ic + ir) + 2 * (jc + jr) * ldc) * sz
            if mre == mr && nre == nr
                _microkernel_cmplx!(
                    Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                    Val(_CMR), Val(_CNR), Val(1), Val(1), Val(B0), Val(A1)
                )
            else
                _microkernel_cmplx_masked!(
                    Cblk, ldc, AR, AI, BR, BI, kce, alr, ali,
                    mre, nre, Val(_CMR), Val(_CNR), Val(1), Val(1), Val(B0), Val(A1)
                )
            end
            ir += mr
        end
        jr += nr
    end
    return nothing
end
function _hemm_packed_L!(up::Bool, α, β, A, B, C, ::Val{HERM} = Val(true)) where {HERM}
    Tc = eltype(C); T = real(Tc); n = size(C, 1); m = size(C, 2); W = _vwidth(T); mr = _CMR * W; nr = _CNR
    kc = min(_CKC, n)
    mc = _at_mc_kc(_HW, eltype(C), kc, mr, cld(n, mr) * mr)
    nc = _gemm_nc(m, nr)                  # `m` is this driver's COLUMN count — the `jc` loop runs to it
    ApR, ApI, BpR, BpI = _gemm_scratch_cmplx(T, cld(mc, mr) * mr * kc, cld(nc, nr) * nr * kc)
    # β=0 ⇒ the first kc-block OVERWRITES C (Val{B0}), so the n² pre-scaling pass is dead work. Skipping
    # it is also what makes β=0 correct on a C holding NaN/Inf: overwrite, never 0·C. Mirrors the gemm
    # driver's `b0first` (gemm.jl:1658).
    b0first = iszero(convert(Tc, β))
    b0first || _scale_C!(C, n, m, convert(Tc, β))
    ldc = stride(C, 2); sz = sizeof(T)
    alr = real(convert(Tc, α)); ali = imag(convert(Tc, α))
    a1 = isone(convert(Tc, α))            # α=1 ⇒ pure interleave store, no multiply (gemm.jl:1737)
    GC.@preserve C ApR ApI BpR BpI begin
        Cp0 = Ptr{T}(pointer(C)); ARp = pointer(ApR); AIp = pointer(ApI); BRp = pointer(BpR); BIp = pointer(BpI)
        jc = 0
        while jc < m
            nce = min(nc, m - jc); pc = 0
            while pc < n
                kce = min(kc, n - pc)
                _pack_B_cmplx!(BpR, BpI, B, pc, jc, kce, nce, false, nr)
                b0 = b0first && pc == 0       # overwrite only on the FIRST k-block; the rest accumulate
                ic = 0
                while ic < n
                    mce = min(mc, n - ic); a_hi = ic + mce - 1; p_hi = pc + kce - 1
                    # Read A[i,gp] direct (SIMD) when the panel lies in the stored triangle. A panel that
                    # touches the diagonal (a_hi == pc, or ic == p_hi) is excluded for Hermitian A: the
                    # direct read would keep the diagonal's imaginary part, which hemm must ignore.
                    stored = up ? (HERM ? a_hi < pc : a_hi <= pc) : (HERM ? ic > p_hi : ic >= p_hi)
                    stored ? _pack_A_cmplx!(ApR, ApI, A, ic, pc, mce, kce, false, mr) :
                        _pack_A_sym_cmplx!(ApR, ApI, A, ic, pc, mce, kce, up, mr, Val(HERM))
                    # B0/A1 were hardwired false here while `_gemm_cmplx_impl!` dispatches both. The gate
                    # benchmark runs α=1, β=0 (plots.jl:879), i.e. EXACTLY the case both specializations
                    # exist for, so this fork paid an n² zeroing pass plus a first-kc-block C read-back
                    # that the gemm driver skips, and a complex multiply per store that α=1 makes free.
                    # `b0`/`a1` are branched into literal `Val`s (never `Val(b0)`) — the trim-safe
                    # concrete-Val dispatch the driver uses at gemm.jl:707.
                    if b0
                        a1 ?
                            _hemm_pack_sweep!(
                                Val(true), Val(true), Cp0, ldc, ARp, AIp, BRp, BIp,
                                ic, jc, mce, nce, kce, mr, nr, alr, ali, sz
                            ) :
                            _hemm_pack_sweep!(
                                Val(true), Val(false), Cp0, ldc, ARp, AIp, BRp, BIp,
                                ic, jc, mce, nce, kce, mr, nr, alr, ali, sz
                            )
                    else
                        a1 ?
                            _hemm_pack_sweep!(
                                Val(false), Val(true), Cp0, ldc, ARp, AIp, BRp, BIp,
                                ic, jc, mce, nce, kce, mr, nr, alr, ali, sz
                            ) :
                            _hemm_pack_sweep!(
                                Val(false), Val(false), Cp0, ldc, ARp, AIp, BRp, BIp,
                                ic, jc, mce, nce, kce, mr, nr, alr, ali, sz
                            )
                    end
                    ic += mc
                end
                pc += kc
            end
            jc += nc
        end
    end
    return C
end

# n above which complex hemm side-L uses the packed Hermitian kernel (reads the triangle once, on-the-fly
# conj-mirror pack). The packed path is the OLD classic-4M kernel (measured 0.85-0.90 at n=64-128 AVX2);
# the materialize path routes to _gemm_core!'s Karatsuba-3M at mid-n — the SAME path complex symm already
# gates on (zsymm n=128 = 1.06). So on AVX2 raise the cut past the whole gate range: hemm rides
# materialize+3M like symm. (AVX-512 keeps 32 — 3M path is AVX2-only; leave the gating classic path.)
# PDM: Derived — formula over detected consts: `_vwidth(Float64) == 4 ? 4096 : 32`
const _CHEMM_PACK_CUT = @load_preference("chemm_pack_cut", _vwidth(Float64) == 4 ? 4096 : 32)::Int
# Complex NON-Hermitian symm side-L uses the SAME packed kernel (`_hemm_packed_L!` with HERM=false):
# identical blocking, identical microkernel, the only difference is that the mirrored half of the A-pack
# does not conjugate. Same criterion ⇒ same cut, so this DEFAULTS TO `_CHEMM_PACK_CUT` rather than
# introducing a second literal; it carries its own preference name only so the two can be pinned apart
# if a box ever wants that. Before this, complex symm had no packed path at all and always materialized
# an n×n copy — measured symm/gemm = 1.045 at n=256 even after the materialize was tiled, against a
# zsymm gate of 0.976 there.
# TIER NOTE: inherited, not derived. The packed-vs-materialize margin for hemm on AVX-512 was measured
# small (packed faster by 0.9% at n=256 and 2.6% at n=512, ~neutral at 128/1024/2048), so the cut is
# Pin-tier debt on BOTH knobs, not a validated optimum. Deriving it needs a packed-vs-materialize sweep
# per box; do that before treating 32 as meaningful.
# PDM: Derived — same packed kernel as chemm, differing only by conjugation. | tune: n/a, follows chemm
const _CSYMM_PACK_CUT = @load_preference("csymm_pack_cut", _CHEMM_PACK_CUT)::Int
# `_symm!`'s column split is a THREADED ENTRY, and an SME-owned product must decline the pool there:
# `_gemm_threaded!` reaches `_gemm_core_body!` once per chunk, so by the time the body asks
# `_sme_eligible` the split has already happened and the chunks queue behind one coprocessor instead
# of dividing the work. `_sme_owns` carries the measurement; `gemm!` applies the same term at its own
# threaded entry (gemm.jl, beside `!_strassen_owns`).
#
# THE MATERIALIZED OPERAND IS NOT AVAILABLE YET, AND DOES NOT NEED TO BE. Threading is decided before
# the buffer is chosen, because a threaded call must materialize into the per-task twin. The predicate
# reads that operand slot only through `_strided1`, and the panel `_symm_materialize!` fills is a
# contiguous n×n view either way — measured identical on `_symm_scr`, on `_symm_scr_mt` and on `B` at
# every size and both element types. `B` stands in the slot because the admission already requires
# `_strided1(B)`; naming the scratch instead would size the serial buffer on every call, including the
# threaded ones that never use it.
#
# Off SME `_SME_F64` is false, so this is identically false and no other box's route moves — the whole
# term const-folds away there.
# PDM: Derived — the materialized product's own SME ownership, asked of `_sme_owns` with that product's
# shape, rather than a size threshold: the split is declined exactly when the coprocessor would claim
# the call. | tune: n/a, follows _sme_owns
@inline _symm_sme_owns(::Type{T}, m::Int, nc::Int, n::Int, C, B) where {T} =
    _sme_owns(T, m, nc, n, false, false, false, false, C, B, B)

# Largest `n` at which a PER-WORKER expansion of the symmetric operand beats one shared expansion.
#
# The per-worker form trades `nw` copies of an n×n buffer for the removal of a cross-core handoff, so it
# pays exactly while those `nw` buffers still live in cache together. Half of L3 is the share to leave
# them, the same policy `_l1_block`'s ½ states for its own level, and solving
# `nw·n²·sizeof(T) ≤ ½·L3` for n is the whole rule — no size literal, and it moves with the detected
# L3 and with the worker count.
#
# Measured on Zen4 (16 MB L3, six workers ⇒ this returns 418), per-worker over shared, bit-identical at
# every size: 1.54x at n=100, 1.66x at 128, 1.45x at 192, 1.34x at 224, 1.27x at 320, 1.25x at 384,
# 1.15x at 448, then 0.79x at 480 and 512. The rule lands between 448 and 480 as it should, erring to
# the side of refusing a size that still wins slightly rather than admitting one that loses.
# PDM: Derived — cache residency of `nw` private buffers against the detected L3; no candidate set and
# nothing to measure once the residency criterion is fixed. | tune: none
@inline _symm_perworker_max(::Type{T}, nw::Int) where {T} =
    floor(Int, sqrt(_L3_BYTES / (2 * max(1, nw) * sizeof(T))))

function _symm!(side_left::Bool, up::Bool, herm::Bool, α, β, A, B, C)
    n = size(A, 1)
    # Complex side-L in the 3M window → fuse the reflection into the 3M A-split (no materialize, no n²
    # complex scratch). Deletes the materialize tax that dominated mid-n hemm/symm. Concrete-complex only
    # (generic T<:Number / AD path falls through to materialize+_gemm_core!).
    # (n≤40 tried a direct triangle sweep — measured SLOWER than materialize: its many small _uker calls +
    # branchy panel fill cost more than one gemm at tiny n. Reverted; tiny-n stays on materialize.)
    # `mixed`: an operand whose element type differs from C's. The pointer routes below (3M, packed,
    # per-worker expansion) read A and B at eltype(C), so a mixed call declines them and takes
    # materialize + `_gemm_core!`, which convert.
    mixed = !_all_eltype(eltype(C), A, B)
    if side_left && !mixed && eltype(C) <: BlasComplex && _strided1(A) && _strided1(B) && _strided1(C)
        m2 = size(B, 2)
        if _fh_cgemm_3m_min() <= max(n, m2) <= _fh_cgemm_3m_max() && min(n, m2) >= _fh_cgemm_3m_kmin()
            return _hemm_3m_L!(up, herm, α, β, A, B, C)
        end
    end
    # REAL symm ALWAYS MATERIALIZES, and the packed symmetric kernel is not on its route at all.
    # symm has the SAME flop count as gemm (2·n²·m) — symmetry saves A-traffic, not arithmetic — so it
    # should run at gemm's speed, and on the packed kernel it did not:
    #
    #     Zen4   n=2048   PB gemm 0.3552s   PB symm 0.4150s   (symm 16.8% SLOWER, same flops)
    #                  n=4096   PB gemm 2.5319s   PB symm 3.3013s   (symm 30.4% SLOWER)
    #     AOCL for contrast     n=2048   its gemm 0.4530  its symm 0.4014  (theirs is FASTER than gemm)
    #
    # Measured again 2026-09-20 on the gate itself, packed against materialize: 1.041 at n=1024, 1.133
    # at 2048, 1.278 at 4096, all in packed's favour to lose. The materialize is O(n²) against an O(n³)
    # product — ~33.5 MB at n=2048, ~0.7 ms at ~50 GB/s, against a 415 ms call, i.e. 0.16%.
    #
    # Complex still has packed paths of its own below; the real ones are gone.
    if herm && !mixed && eltype(C) <: BlasComplex && side_left && n > _CHEMM_PACK_CUT &&
            _strided1(B) && _strided1(C)                     # packed Hermitian (no materialize, triangle once)
        return _hemm_packed_L!(up, α, β, A, B, C, Val(true))
    elseif !herm && !mixed && eltype(C) <: BlasComplex && side_left && n > _CSYMM_PACK_CUT &&
            _strided1(B) && _strided1(C)                 # packed complex-symmetric: no materialize
        return _hemm_packed_L!(up, α, β, A, B, C, Val(false))
    end
    # Decide threading BEFORE choosing the buffer: a threaded call must materialize into the PER-TASK
    # twin, because the buffer is handed to workers and the driver's join yields (see `_symm_scr_mt`).
    # A caller's live arena borrows stay its own across that join: an arena inside a scope has one
    # owner task (arena.jl).
    T = eltype(C)
    T <: BlasFloat || return _symm_arena!(side_left, up, herm, convert(T, α), convert(T, β), A, B, C)
    # `eltype(B) === T` because `_gemm_threaded!` takes three `PtrMatrix{T}`; `Ad` is built at `T`, but a
    # mixed-type B would be a MethodError where `_gemm_core!` promotes. (`gemm!` guards the same way.)
    nw = (T === Float64 || T === Float32) && eltype(B) === T &&
        _strided1(B) && _strided1(C) &&
        !_symm_sme_owns(T, size(C, 1), size(C, 2), n, C, B) ?
        _gemm_workers(size(C, 1), size(C, 2), n) : 1
    # PER-WORKER EXPANSION, when it pays. The driver-expands form below has one buffer written by the
    # driver and read by every worker, and that handoff — not the expansion — is what costs: 1.88x the
    # sum of the two phases at n=100 on Zen4, and exactly 1.00x of it at ONE worker. `_MT_KIND_SYMM`
    # moves the expansion into the chunk, where each worker writes and reads its own `OncePerTask`
    # buffer on one core. Measured against this path, bit-identical at every size: 1.54x at n=100,
    # 1.66x at 128, 1.45x at 192, 1.25x at 384, 1.15x at 448, and 0.79x at 480 — so it is gated.
    #
    # Real only, because the chunk expands with `herm = false`; complex side L already has its own
    # no-materialize 3M route above, and complex side R keeps this path.
    if side_left && T <: BlasReal && nw > 1 && !mixed && _strided1(A) &&
            n <= _symm_perworker_max(T, nw) &&
            !_strassen_owns(T, size(C, 1), size(C, 2), n, false, false, A, B, _STR_FLOOR)
        rA = _root(A); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC _gemm_threaded!(
            _pm(C), _pm(A), _pm(B), convert(T, α), convert(T, β),
            false, false, false, false, nw, _MT_KIND_SYMM, up, false, false
        )
        return C
    end
    # When the matrix unit takes the product it also expands the operand, into a scratch of whole
    # vectors of rows: it reads a matrix the core has just written slowly. The expansion kernel
    # is Float64 only.
    if T === Float64 && !mixed && _strided1(A) && _symm_sme_owns(T, size(C, 1), size(C, 2), n, C, B) &&
            _SME_SYRK_ENTRY[] !== C_NULL
        Ad = view(_symm_scr(T, cld(n, _SME_L) * _SME_L), 1:n, 1:n)
        _sme_symexp!(Ad, up, A, n)
    else
        Ad = view(nw > 1 ? _symm_scr_mt(T, n) : _symm_scr(T, n), 1:n, 1:n)
        _symm_materialize!(Ad, up, herm, A, n)
    end
    aT = convert(T, α); bT = convert(T, β)  # straight to the dispatch core, both real &
    # ── M4: SPLIT THIS, BECAUSE IT IS A GEMM ────────────────────────────────────────────────────────
    # Once the symmetric operand is materialized, this call is an ordinary NN product — the block above
    # says exactly that, which is why Strassen is allowed to claim it — so it deserves the same column
    # split `gemm!` has. It did not have one: `_gemm_core!` sits BELOW the split point (gemm.jl), and
    # "skip the kwarg layer" predates M4. symm is the safest of the six L3 ops to split: the output is a
    # FULL matrix (no triangle ⇒ no write conflict), there is no recursion, and the symmetric operand is
    # read-only for every worker.
    #
    # THE SPLIT STAYS BELOW `_symm_materialize!`. Above it, every worker would build its own n×n copy of
    # A — O(n²) duplicated per worker, and on side-L each worker needs ALL of A, not a slice.
    #
    # `Ad` is handed to the workers as an OPERAND, which is why it comes from the PER-TASK twin whenever
    # `nw > 1` (chosen above, before the materialize). An earlier version of this comment argued the
    # per-thread buffer was safe because a WORKER landing on the driver's thread never claims
    # `_SYMM_SCR`. That is true and beside the point: the driver's join yields, the task migrates, and an
    # unrelated task on the vacated thread takes the buffer the workers are still reading. Measured
    # before the twin: 5/96 concurrent `symm!` results wrong, worst relative error 1.65, against 0/96
    # serial. The `GC.@preserve` roots the storage; it never protected the CONTENTS.
    # AND IT STAYS BELOW THE RECURSION. A Strassen-eligible product is not column-split, because the
    # recursion halves n and a worker holding a slice would run a different algorithm than a serial
    # call — see the note at the same decision in `gemm!`. Asked through `_strassen_owns` so this site
    # cannot drift from the conditions `_gemm_core!` will actually apply.
    #
    # `aT`/`bT` here are the converted α and β, not transpose flags — both operands go in untransposed.
    # Both branches thread; the shape picks between them, never the worker count. A Strassen-eligible
    # product threads inside the recursion instead of being column-split — see the same decision in
    # `gemm!`, and `_strassen_leaf!` for why that is still bit-identical.
    Xd, Yd = side_left ? (Ad, B) : (B, Ad)
    if nw > 1 && !_strassen_owns(eltype(C), size(C, 1), size(C, 2), size(Yd, 1), false, false, Xd, Yd, _STR_FLOOR)
        rA = _root(Ad); rB = _root(B); rC = _root(C)
        GC.@preserve rA rB rC begin
            side_left ?
                _gemm_threaded!(_pm(C), _pm(Ad), _pm(B), aT, bT, false, false, false, false, nw) :
                _gemm_threaded!(_pm(C), _pm(B), _pm(Ad), aT, bT, false, false, false, false, nw)
        end
    else
        side_left ? _gemm_core!(C, Ad, B, aT, bT, false, false, false, false, _RT_NONE, _STR_FLOOR, nw) :
            _gemm_core!(C, B, Ad, aT, bT, false, false, false, false, _RT_NONE, _STR_FLOOR, nw)
    end
    return C
end
# `_symm!` for an element type outside the four BLAS types. The expanded operand is an arena borrow; the
# product may thread inside `gemm!`; the arena stays this task's until the scope exits, so the borrow
# stays valid across the join.
# ESCAPE AUDIT: `Ad` goes to `_symm_materialize!`, which writes it, and to `gemm!` as an operand;
# neither keeps it.
function _symm_arena!(side_left::Bool, up::Bool, herm::Bool, α::T, β::T, A, B, C::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    @scope arn begin
        Ad = borrow!(arn, T, n, n)
        _symm_materialize!(Ad, up, herm, A, n)
        # `gemm!`, not `_gemm_core!`: only the former sends dual numbers to the real kernels, plane by plane.
        side_left ? gemm!(C, Ad, B; alpha = α, beta = β) : gemm!(C, B, Ad; alpha = α, beta = β)
    end
    return C
end
function _symm_check(side_left, A, B, C)
    (size(C) == size(B)) || throw(DimensionMismatch("symm!: C and B must match"))
    k = side_left ? size(B, 1) : size(B, 2)
    return (size(A, 1) == size(A, 2) == k) || _throw_square(:symm!, k)
end
@gated function symm!(
        C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix; side::Char = 'L',
        uplo::Char = 'U', alpha::Number = true, beta::Number = false
    )
    Base.require_one_based_indexing(C, A, B)
    side = _l3_side(:symm!, side); uplo = _l3_uplo(:symm!, uplo)
    _symm_check(side == 'L', A, B, C)
    isempty(C) && return C
    # α==0 ⇒ C := β·C, A and B not referenced (reference ?symm).
    _exactzero(alpha) && return _l3_scale_full!(C, beta)
    _symm!(side == 'L', uplo == 'U', false, alpha, beta, A, B, C)
    return C
end
@gated function hemm!(
        C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix; side::Char = 'L',
        uplo::Char = 'U', alpha::Number = true, beta::Number = false
    )
    Base.require_one_based_indexing(C, A, B)
    side = _l3_side(:hemm!, side); uplo = _l3_uplo(:hemm!, uplo)
    _symm_check(side == 'L', A, B, C)
    isempty(C) && return C
    # α==0 ⇒ C := β·C, A and B not referenced (reference ?hemm).
    _exactzero(alpha) && return _l3_scale_full!(C, beta)
    _symm!(side == 'L', uplo == 'U', true, alpha, beta, A, B, C)
    return C
end

# ──────────────────────────────────────────────────────────────────────────────────────────────
# syr2k/her2k: C := α·op(A)·op(B)ᴴ + (α or ᾱ)·op(B)·op(A)ᴴ + β·C, only `uplo` triangle of C.
# trans 'N': A,B are n×k (A·Bᴴ + B·Aᴴ). 'T'/'C': A,B are k×n (Aᴴ·B + Bᴴ·A). her2k: conj + β real +
# diagonal real, second term uses ᾱ. Diagonal blocks recurse; off-diagonal = two gemm!s.
# gemm-temp base (the gate path): both rank-k products into an n×n temp, then triangle-add.
# Same 0-alloc shape as _syrk_rec!: integer `off,n` into the ORIGINAL A/B/C (no fresh sub-block
# SubArrays through the non-inlined recursive call), views materialized only at the leaf /
# off-diagonal inside `if tr` branches (one concrete SubArray type per arm — the merged
# `tr ? view(A,:,r) : view(A,r,:)` ternary is a non-isbits Union that heap-boxes), and all gemms
# through the @inline _syrk_gemm! (not the non-inlined kwarg gemm!).
function _syr2k_acc!(up::Bool, tr::Bool, herm::Bool, α, A, B, C, k::Int, scr, off::Int, n::Int)
    T = eltype(C); a = convert(T, α); a2 = herm ? conj(a) : a; cc = herm
    if n <= _fh_syrk_dbase()
        r = (off + 1):(off + n); tmp = view(scr, 1:n, 1:n)
        # ONE product M = α·op(A)·op(B)ᴴ (her2k conjugates via cc; syr2k/real = plain transpose), then a
        # symmetrized triangle-add for the 2nd product op(B)op(A)ᴴ = Mᴴ (Mᵀ for syr2k/real): since
        # conj(M[j,i]) = ᾱ·(op(B)op(A)ᴴ)[i,j], the add is C += M[i,j] + conj(M[j,i]) (her2k) / M[j,i]
        # (syr2k). Halves the base gemm work vs the old two-`_syrk_gemm!` path — now the complex base
        # too, not just real (was the tiny-n zsyr2k/zher2k red). her2k diagonal → real (M + conj(M)).
        if tr
            Ab = view(A, :, r); Bb = view(B, :, r); _syrk_gemm!(tmp, Ab, Bb, a, zero(T), true, cc)
        else
            Ab = view(A, r, :); Bb = view(B, r, :); _syrk_gemm!(tmp, Ab, Bb, a, zero(T), false, cc)
        end
        Cd = view(C, r, r)
        if herm
            @inbounds for j in 1:n, i in (up ? (1:j) : (j:n))
                Cd[i, j] += tmp[i, j] + conj(tmp[j, i])
            end
            @inbounds for i in 1:n
                Cd[i, i] = real(Cd[i, i])
            end   # clear rounding imag on the diagonal
        else
            @inbounds for j in 1:n, i in (up ? (1:j) : (j:n))
                Cd[i, j] += tmp[i, j] + tmp[j, i]
            end
        end
        return C           # NOT `return _add_tri!(...)`: that returns the SubArray, making the
    end                    # recursion's return type Union{Matrix,SubArray} — boxes at every level
    h = _rksplit(n)
    _syr2k_acc!(up, tr, herm, α, A, B, C, k, scr, off, h)
    _syr2k_acc!(up, tr, herm, α, A, B, C, k, scr, off + h, n - h)
    Co = up ? view(C, (off + 1):(off + h), (off + h + 1):(off + n)) :   # same SubArray type both
        view(C, (off + h + 1):(off + n), (off + 1):(off + h))    # arms — merge is concrete
    # up: C12 += α·op(A1)op(B2)ᴴ + α2·op(B1)op(A2)ᴴ; low: C21 += α·op(A2)op(B1)ᴴ + α2·op(B2)op(A1)ᴴ
    if tr
        A1 = view(A, :, (off + 1):(off + h)); A2 = view(A, :, (off + h + 1):(off + n))
        B1 = view(B, :, (off + 1):(off + h)); B2 = view(B, :, (off + h + 1):(off + n))
        if up
            _syrk_gemm!(Co, A1, B2, a, one(T), true, cc); _syrk_gemm!(Co, B1, A2, a2, one(T), true, cc)
        else
            _syrk_gemm!(Co, A2, B1, a, one(T), true, cc); _syrk_gemm!(Co, B2, A1, a2, one(T), true, cc)
        end
    else
        A1 = view(A, (off + 1):(off + h), :); A2 = view(A, (off + h + 1):(off + n), :)
        B1 = view(B, (off + 1):(off + h), :); B2 = view(B, (off + h + 1):(off + n), :)
        if up
            _syrk_gemm!(Co, A1, B2, a, one(T), false, cc); _syrk_gemm!(Co, B1, A2, a2, one(T), false, cc)
        else
            _syrk_gemm!(Co, A2, B1, a, one(T), false, cc); _syrk_gemm!(Co, B2, A1, a2, one(T), false, cc)
        end
    end
    return C
end
function _syr2k_dims(C, A, B, trans)
    n = size(C, 1); (size(C, 2) == n && size(A) == size(B)) || throw(DimensionMismatch("syr2k!: shapes"))
    k = trans == 'N' ? size(A, 2) : size(A, 1)
    (trans == 'N' ? size(A, 1) : size(A, 2)) == n || throw(DimensionMismatch("syr2k!: op(A) rows ≠ n"))
    return (n, k)
end
# n above which syr2k uses the single-pass fused packed kernel (else the gemm-temp recursion). Same
# REGISTER-capacity criterion as syrk → shares `_at_rank_k_pack_cut` = (7·(nvreg−4)·W)/4 (see cpuinfo.jl).
# Reproduces Zen3 84 (measured: recursion wins n≤80, packed wins n≥96 — the old literal 96 routed n=96 to
# the slower recursion; 84 routes it to packed). Predicts Zen4/Zen5 392 (was a _GEMM_UNPACK_MAX placeholder).
# Overridable "syr2k_pack_cut".
# PDM: Derived — formula over detected consts: `_at_rank_k_pack_cut(_HW)`
const _SYR2K_PACK_CUT = @load_preference("syr2k_pack_cut", _at_rank_k_pack_cut(_HW))::Int
@inline _fh_syr2k_pack_cut() = (f = _FKR_syr2k_pack_cut[]; f >= 0 ? f : _SYR2K_PACK_CUT)
# Complex syr2k/her2k: n above which the two-product tri-output packed kernel beats the gemm-temp
# recursion (which computes a dense n×n temp per diagonal block — the 2× waste).
#
# ⚠ WAS `_vwidth(Float64) == 4 ? 8 : 8` — BOTH BRANCHES 8. A fake formula: it read as a width
# derivation and const-folded to the literal 8 on every machine, while the comment claimed "Tuned per
# machine". Collapsed to the constant it always was; this is a RECLASSIFICATION, byte-for-byte
# behaviour-neutral (verified: both branches evaluate to 8, and `_vwidth(Float64)` is 4 on AVX2 / 8 on
# AVX-512, so no box ever took a different arm). The same shape as the `_at_brd_nb(hw) = 8` fake
# formula retired on 2026-08-19 — a knob that takes a hardware input and ignores it.
#
# HONEST STATUS: the value 8 is NOT a measured optimum. It has never been swept — it could not be,
# since both arms were identical, so any A/B "confirming" it compared 8 against 8. What IS true is
# that the shipped behaviour has always been 8 and the gate passes on it (zsyr2k Zen4 1.031 vs AOCL,
# 2026-08-20 fleet run). Treat it as validated-by-gate, not as tuned.
# A cut of 8 is also plausibly algorithm-intrinsic rather than cache-derived: it is the n below which
# the packed kernel's setup cannot amortise at all, and its siblings sit at 16 (`csyrk_pack_cut`) and
# 4 (`csyrk_pack_cut_t`) — same order, no width scaling in any of the three.
# PDM: Literal — never swept: the retired ternary had two identical arms. Validated by gate only. | tune: unswept
const _CSYR2K_PACK_CUT = @load_preference("csyr2k_pack_cut", 8)::Int   # req8-ok: see above
@inline _fh_csyr2k_pack_cut() = (f = _FKR_csyr2k_pack_cut[]; f >= 0 ? f : _CSYR2K_PACK_CUT)
# The syr2k counterpart of `_syrk_prefer_packed`. It once had its OWN cut at 12*MR = 192, because the
# recursive route measured WORSE below that:
#
#     n          112    144    176    192    256    512   1024   2048
#     was       0.90   0.77   0.84   1.73   1.97   2.90   3.91   4.19    (via gemm / packed)
#
# THAT MEASUREMENT WAS CORRECT AND IS NOW WRONG, because the arm it lost to has moved: gemm since
# reads operand A, and then B, in place rather than through a packed panel, and those land hardest at
# exactly these sizes (gemm@128 went 0.68 to 0.918 against Accelerate). Re-measured, same probe
# shape, both arms in one process (`bench/probes/sme_syr2k_route_recheck.jl`):
#
#     n          112    128    144    160    176    320
#     now       5.14   5.63   5.83   6.22   6.37   1.07    (via gemm / packed)
#     GF/s pkd  50.7   51.6   53.1   53.7   54.6    322
#     GF/s gemm  260    291    310    334    348    344
#
# The packed kernel is pinned near 50 GF/s across that whole window — NEON speed — while the route it
# was preferred over now reaches the matrix unit. So the cut collapses onto syrk's, which is the
# same criterion stated once: the first split's off-diagonal block must clear the tile-exact floor.
#
# ⚠ THE GENERAL HAZARD THIS RECORDS: a Measured cut between two kernels is only as current as the
# SLOWER arm. Improving gemm silently invalidates every routing decision that was calibrated against
# it, and nothing in the build notices — the cut keeps choosing what used to be faster. When gemm
# moves, re-run this probe.
# PDM: Derived — the first split's off-diagonal block must clear the tile-exact floor, 2 x _SME_MIN_EXACT; the same criterion as `_SYRK_SME_MIN`. | tune: n/a, follows the tile
const _SYR2K_SME_MIN = @load_preference("syr2k_sme_min", 2 * _SME_MIN_EXACT)::Int

@inline _syr2k_prefer_packed(::Type{T}, n::Int) where {T} =
    n > _fh_syr2k_pack_cut() && !(_SME_F64 && T === Float64 && n >= _SYR2K_SME_MIN)

@gated ptr function syr2k!(
        C::AbstractMatrix, A::AbstractMatrix, Bm::AbstractMatrix; uplo::Char = 'U',
        trans::Char = 'N', alpha::Number = true, beta::Number = false
    )
    Base.require_one_based_indexing(C, A, Bm)
    uplo = _l3_uplo(:syr2k!, uplo); trans = _l3_trans(:syr2k!, trans)
    # 'C' means 'T' for real matrices; for complex ones it is not a symmetric update (reference ?syr2k).
    trans == 'C' && (eltype(C) <: Complex || eltype(A) <: Complex || eltype(Bm) <: Complex) &&
        _throw_trans_nt(:syr2k!, trans)
    # Both operands share ONE trans char, so they fold together or not at all. Vocabulary as syrk.
    if trans == 'N' && _lazyop(A) == 'T' && _lazyop(Bm) == 'T'
        return syr2k!(C, parent(A), parent(Bm); uplo, trans = 'T', alpha, beta)
    end
    n, k = _syr2k_dims(C, A, Bm, trans); up = uplo == 'U'
    iszero(n) && return C
    # α==0 or k==0 ⇒ C := β·C on the stored triangle, A and B not referenced (reference ?syr2k).
    if iszero(k) || _exactzero(alpha)
        _syrk_scaleC!(C, up, beta)
        return C
    end
    # The BLAS-float kernels write C and read A, B through raw pointers at eltype(C); see `_r2k_staged!`.
    if eltype(C) <: BlasFloat && !(_strided1(C) && _all_eltype(eltype(C), A, Bm))
        promote_type(eltype(A), eltype(Bm), eltype(C)) === eltype(C) ||
            _throw_l3_eltype(:syr2k!, promote_type(eltype(A), eltype(Bm)), eltype(C))
        return _r2k_staged!(syr2k!, C, A, Bm, uplo, trans, alpha, beta)
    end
    # ── M4 PHASE 4: SPLIT THE TRIANGLE ─────────────────────────────────────────────────────────────
    # `_syrk_run_chunk` asks `_syr2k_route` — the same predicate this entry asks — so threaded and
    # serial run the same route by construction rather than by two copies of a rule agreeing.
    #
    # A FIRST ATTEMPT GATED THIS ON THE TWO-PASS ROUTE AND WAS DEAD CODE: on this fleet `_unified_ok`
    # is true for Float64 and `_SYR2K_2PASS` is `typemax(Int)`, so syr2k ALWAYS takes the fused route.
    # The dispatch witness caught it — sixteen clean rows with `dispatch: 0`, every one vacuous. That
    # is the whole reason the witness runs before the table.
    #
    # BOTH PASSES STAY ON ONE WORKER (`sym2`). syr2k is C := αABᵀ + αBAᵀ + βC — two rank-k updates over
    # the SAME C. Handing one pass to each worker would put two workers on one column range: a plain
    # data race. The fused kernel sidesteps it by writing each tile once; the 2-pass route needs the
    # single-owner rule, and gets it.
    #
    # β is applied here, so each chunk is a pure accumulate and no worker has to sequence against β.
    Tr = eltype(C)
    if _sme_syrk_owns(Tr, n, C, A, Bm)
        _exactzero(beta) || _syrk_scaleC!(C, up, beta)
        return _sme_syrk!(up, trans != 'N', Float64(alpha), A, Bm, C, n, k, _exactzero(beta), true)
    end
    nw2 = (Tr === Float64 || Tr === Float32) && eltype(A) === Tr && eltype(Bm) === Tr &&
        _strided1(A) && _strided1(Bm) && _strided1(C) &&
        _syr2k_prefer_packed(Tr, n) && k > 0 ?
        _syrk_workers(n, 2 * k) : 1        # 2k: syr2k does TWO rank-k passes, so twice the flops
    if nw2 > 1
        _syrk_scaleC!(C, up, convert(Tr, beta))
        rA = _root(A); rB = _root(Bm); rC = _root(C)
        GC.@preserve rA rB rC _gemm_threaded!(
            _pm(C), _pm(A), _pm(Bm), convert(Tr, alpha), one(Tr),   # one: C is pre-scaled, accumulate
            trans != 'N', trans != 'N', false, false, nw2, _MT_KIND_SYRK, up, true
        )
        return C
    end
    if eltype(C) <: BlasReal && _syr2k_prefer_packed(eltype(C), n) && k > 0
        _syr2k_packed!(up, trans != 'N', convert(eltype(C), alpha), convert(eltype(C), beta), A, Bm, C, k)
    elseif eltype(C) <: BlasComplex && trans == 'N' && _strided1(A) && _strided1(Bm) &&
            0 < n <= _CSYRK_UNPACK_MAX && k > 0 && !_ctrk_3m_ok(n, k)
        # Both operands must be pointer-able: `_ctri2_unpacked!` reads them directly. See the same
        # guard in `_syrk_blocked!` for why (a complex `A'` has no `strides` method).
        _syrk_scaleC!(C, up, beta)                                     # small-n trans='N': unpacked-tri (2 products)
        _ctri2_unpacked!(up, false, alpha, A, Bm, C, k)
    elseif eltype(C) <: BlasComplex && n > _fh_csyr2k_pack_cut() && k > 0
        _syrk_scaleC!(C, up, beta)
        _csyr2k_packed!(up, trans != 'N', false, alpha, A, Bm, C, k)
    else
        _syrk_scaleC!(C, up, beta)
        # NON-RECURSIVE ENTRY, same shape as `_syrk_blocked!` above: `_syr2k_acc!` recurses and already
        # threads this buffer down as `scr`, so the scope is opened here and the handle passed in.
        # ESCAPE AUDIT (@scope arn): `scr` never leaves the block. Inside the driver it is only
        # `view(scr, 1:n, 1:n)` — `_syrk_gemm!`'s C operand (that is `_gemm_core!`, gated on
        # `_strided1(C)`, which `PtrMatrix` satisfies), then read elementwise into the caller's `C`.
        # No callee stores it. FIXED _L3_NB×_L3_NB, the `diag` role's shape.
        @scope arn begin
            _syr2k_acc!(
                up, trans != 'N', false, alpha, A, Bm, C, k,
                borrow!(arn, eltype(C), _L3_NB, _L3_NB), 0, n
            )
        end
    end
    return C
end
@gated ptr function her2k!(
        C::AbstractMatrix, A::AbstractMatrix, Bm::AbstractMatrix; uplo::Char = 'U',
        trans::Char = 'N', alpha::Number = true, beta::Real = false
    )
    Base.require_one_based_indexing(C, A, Bm)
    uplo = _l3_uplo(:her2k!, uplo); trans = _l3_trans(:her2k!, trans)
    # 'T' means 'C' for real matrices; for complex ones it is not a Hermitian update (reference ?her2k).
    trans == 'T' && (eltype(C) <: Complex || eltype(A) <: Complex || eltype(Bm) <: Complex) &&
        _throw_l3_trans_nc(:her2k!, trans)
    # Both operands share ONE trans char, so they fold together or not at all. Vocabulary as herk.
    if trans == 'N' && _lazyop(A) == 'C' && _lazyop(Bm) == 'C'
        return her2k!(C, parent(A), parent(Bm); uplo, trans = 'C', alpha, beta)
    end
    n, k = _syr2k_dims(C, A, Bm, trans); up = uplo == 'U'
    iszero(n) && return C
    # α==0 or k==0 ⇒ C := β·C on the stored triangle with a real diagonal, A and B not referenced;
    # with β==1 as well C is left untouched (reference ?her2k).
    (iszero(k) || _exactzero(alpha)) && return _herk_scale_only!(C, up, beta)
    # The BLAS-float kernels write C and read A, B through raw pointers at eltype(C); see `_r2k_staged!`.
    if eltype(C) <: BlasFloat && !(_strided1(C) && _all_eltype(eltype(C), A, Bm))
        promote_type(eltype(A), eltype(Bm), eltype(C)) === eltype(C) ||
            _throw_l3_eltype(:her2k!, promote_type(eltype(A), eltype(Bm)), eltype(C))
        return _r2k_staged!(her2k!, C, A, Bm, uplo, trans, alpha, beta)
    end
    _syrk_scaleC!(C, up, beta)
    if eltype(C) <: BlasComplex && trans == 'N' && _strided1(A) && _strided1(Bm) &&
            0 < n <= _CSYRK_UNPACK_MAX && k > 0 && !_ctrk_3m_ok(n, k)
        # Both operands must be pointer-able: `_ctri2_unpacked!` reads them directly. See the same
        # guard in `_syrk_blocked!` for why (a complex `A'` has no `strides` method).
        return (_ctri2_unpacked!(up, true, alpha, A, Bm, C, k); C)     # small-n trans='N': unpacked-tri (2 products)
    elseif eltype(C) <: BlasComplex && n > _fh_csyr2k_pack_cut() && k > 0
        return (_csyr2k_packed!(up, trans != 'N', true, alpha, A, Bm, C, k); C)
    end
    # NON-RECURSIVE ENTRY; see the audit on the `syr2k!` arm above — identical handle, identical callees.
    @scope arn begin
        _syr2k_acc!(
            up, trans != 'N', true, alpha, A, Bm, C, k,
            borrow!(arn, eltype(C), _L3_NB, _L3_NB), 0, n
        )
    end
    return C
end
